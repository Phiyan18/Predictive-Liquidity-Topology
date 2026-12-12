"""
Phase 10 - economics: does the topological signal reduce ADVERSE SELECTION on passive quotes?
Quote-pulling is the defensible use case (sniping needs far lower latency).

At every sample time t a passive bid and ask are posted at the touch.  A quote is "filled" in step t+1 if a trade
printed through/at its price (targets.py).  Markout = mid(t+1+h) - fill price (maker perspective, bps).
Policies compared on the SAME rows:
   always   : never pull
   signal   : pull both quotes when the signature fires at t
   random   : pull with the same probability, independent of the data  <- the control that matters
Pull latency d ~ lognormal(median, sigma) ms; a cancel saves the quote with prob max(0, 1 - d/grid_ms)
(fill time inside the step is unknown/uniform).  Queue position: a fill is only accepted with prob queue_fill_prob.
These are OPTIMISTIC simplifications - treat results as an upper bound, validate with paper trading.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import polars as pl
import config as C
import evaluate as E

SIG_FEATURE, SIG_Q = "lo_h0_maxp", 0.90


def _fills(df, h, rng, fee, qprob):
    fb = (df["fill_b"].to_numpy() == 1) & (rng.random(len(df)) < qprob)
    fa = (df["fill_a"].to_numpy() == 1) & (rng.random(len(df)) < qprob)
    mb, ma = df[f"mo_b_{h}"].to_numpy() - fee, df[f"mo_a_{h}"].to_numpy() - fee
    return fb & np.isfinite(mb), fa & np.isfinite(ma), mb, ma


def run(inst="fut", horizon=10, unlock_test=False, fee_bps=0.0, queue_fill_prob=0.35,
        lat_ms_median=40.0, lat_sigma=0.6, n_rep=50, out_dir=C.REPORTS, final=False):
    df = E.load_dataset(inst, unlock_test or final).filter(
        pl.col(SIG_FEATURE).is_finite() & pl.col(f"mo_b_{horizon}").is_not_null())
    n = df.height
    if final:                                                  # threshold from dev+val, evaluate on TEST days only
        trn = df.filter(pl.col("split") != "test")
        oos = df.filter(pl.col("split") == "test")
        if oos.height == 0 or trn.height == 0:
            raise SystemExit("--final needs both dev/val and processed TEST days")
        thr = float(np.quantile(trn[SIG_FEATURE].to_numpy(), SIG_Q))
    else:
        cut = int(0.6 * n)                                     # threshold from the first 60% (by time), evaluate on the rest
        thr = float(np.quantile(df[SIG_FEATURE].to_numpy()[:cut], SIG_Q))
        oos = df[cut:]
    sig = oos[SIG_FEATURE].to_numpy() >= thr
    p_sig = float(sig.mean())
    print(f"rows={n} OOS rows={oos.height}  signature={SIG_FEATURE}>={thr:.3f}  fires on {100 * p_sig:.1f}% of OOS rows")
    print(f"assumptions: fee={fee_bps}bps/fill  queue_fill_prob={queue_fill_prob}  cancel latency median {lat_ms_median}ms")
    grid = C.PROTO.grid_ms
    res = {k: [] for k in ("always", "signal", "random")}
    fills_store = []
    ts_oos = oos["grid_ms"].to_numpy()
    rng = np.random.default_rng(0)
    for r in range(n_rep):
        fb, fa, mb, ma = _fills(oos, horizon, rng, fee_bps, queue_fill_prob)
        lat = rng.lognormal(np.log(lat_ms_median), lat_sigma, oos.height)
        saved_prob = np.clip(1 - lat / grid, 0, 1)
        saved = rng.random(oos.height) < saved_prob
        pol = {"always": np.zeros(oos.height, bool), "signal": sig, "random": rng.random(oos.height) < p_sig}
        for name, pulled in pol.items():
            keep = ~(pulled & saved)
            mk = np.concatenate([mb[fb & keep], ma[fa & keep]])
            res[name].append((len(mk), float(mk.sum()), float(mk.mean()) if len(mk) else np.nan))
            if r == 0:
                fills_store.append(pl.DataFrame({"policy": [name] * len(mk),
                                                 "grid_ms": np.concatenate([ts_oos[fb & keep], ts_oos[fa & keep]]),
                                                 "side": ["bid"] * int((fb & keep).sum()) + ["ask"] * int((fa & keep).sum()),
                                                 "markout_bps": mk}))
    rows = []
    for name, v in res.items():
        v = np.array(v)
        rows.append(dict(policy=name, fills=float(v[:, 0].mean()), total_net_bps=float(v[:, 1].mean()),
                         mean_markout_bps=float(np.nanmean(v[:, 2])), sd_total=float(v[:, 1].std())))
    out = pl.DataFrame(rows)
    print(out)
    a, s, rd = (out.filter(pl.col("policy") == k).row(0, named=True) for k in ("always", "signal", "random"))
    print("\nsignal vs random pulling: d(total net) = %+.2f bps  (random control: %+.2f; sd across reps %.2f)" %
          (s["total_net_bps"] - a["total_net_bps"], rd["total_net_bps"] - a["total_net_bps"], s["sd_total"]))
    print("mean markout per fill: always %.3f | signal %.3f | random %.3f bps  "
          "(signal should beat random, else the 'edge' is just fewer fills)" %
          (a["mean_markout_bps"], s["mean_markout_bps"], rd["mean_markout_bps"]))

    # signal half-life vs compute latency (the latency-budget table)
    x = (df[SIG_FEATURE].to_numpy() >= thr).astype(float)
    x = x - x.mean()
    ac = [float((x[:-k] * x[k:]).mean() / (x.var() + 1e-12)) for k in range(1, 31)]
    hl = next((k + 1 for k, v in enumerate(ac) if v < 0.5), None)
    import tda_features as T, numpy as _np
    Z = _np.log1p(_np.random.default_rng(0).lognormal(0, .6, (C.PROTO.window, 2 * C.PROTO.n_bins)))
    t0 = time.perf_counter()
    for _ in range(50):
        T.window_features(Z, C.PROTO, None, C.PROTO.n_bins)
    ms = (time.perf_counter() - t0) / 50 * 1000
    print("\nLATENCY BUDGET: PH features take %.1f ms/window (python, 1 core); signature autocorrelation half-life ~ %s s"
          % (ms, "%.1f" % (hl * C.PROTO.stride * C.PROTO.grid_ms / 1000) if hl else ">30"))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out.write_csv(Path(out_dir) / "sim_policies.csv")
    if fills_store:
        pl.concat(fills_store).write_parquet(Path(out_dir) / "sim_fills.parquet")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--fee-bps", type=float, default=0.0)
    ap.add_argument("--queue-fill-prob", type=float, default=0.35)
    ap.add_argument("--lat-ms", type=float, default=40.0)
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--final", action="store_true", help="threshold from dev+val, evaluate on test days only (run once)")
    a = ap.parse_args()
    run(a.inst, a.horizon, a.unlock_test, a.fee_bps, a.queue_fill_prob, a.lat_ms, final=a.final)
