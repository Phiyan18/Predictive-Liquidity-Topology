"""
Phase 7 - prove the MECHANISM, not just a correlation.
 1. Sweep event study: after a large aggressive burst, does depth on the swept side refill more slowly,
    and does the price keep moving, when a topological vacuum signature was present BEFORE the sweep?
 2. Dose-response: does larger persistence mean larger / faster subsequent moves? (monotonic = supportive)
 3. Localisation: where (bps from mid) do the most persistent basins sit?
Signature = lo_h0_maxp above its pooled q90 (edit SIG_FEATURE / SIG_Q).  Uses only dev+val days unless --unlock-test.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu, spearmanr
import config as C
import common as U

SIG_FEATURE, SIG_Q = "lo_h0_maxp", 0.90
SWEEP_Q = 0.999
REFILL_FRAC, MAX_STEPS = 0.8, 100


def _days(inst, unlock):
    out = []
    quarantined = U.load_quarantine(inst)
    for p in sorted(C.work_dir(inst, "tda").glob("*.parquet")):
        d = p.stem
        if d in quarantined:
            continue
        if C.split_of(d) == "test" and not unlock:
            continue
        if (C.work_dir(inst, "panel") / p.name).exists() and (C.work_dir(inst, "targets") / p.name).exists():
            out.append(d)
    return out


def run(inst="fut", horizon=10, unlock_test=False, out_dir=C.REPORTS, final=False):
    all_days = _days(inst, unlock_test or final)
    if not all_days:
        raise SystemExit("no processed days")
    thr_days = [d for d in all_days if not final or C.split_of(d) != "test"]      # thresholds never see test days in --final
    days = [d for d in all_days if not final or C.split_of(d) == "test"]           # events/dose-response: test days only in --final
    if not days or not thr_days:
        raise SystemExit("--final needs both dev/val and processed TEST days")
    tda_thr = pl.concat([pl.read_parquet(C.work_dir(inst, "tda") / f"{d}.parquet") for d in thr_days], how="diagonal_relaxed")
    tda_all = pl.concat([pl.read_parquet(C.work_dir(inst, "tda") / f"{d}.parquet") for d in days], how="diagonal_relaxed")
    sig_thr = float(tda_thr[SIG_FEATURE].drop_nans().drop_nulls().quantile(SIG_Q))
    vols = []
    for d in thr_days:
        P = U.load_panel(C.work_dir(inst, "panel") / f"{d}.parquet")
        vols.append(np.maximum(P["buy_vol"], P["sell_vol"]))
    sweep_thr = float(np.quantile(np.concatenate(vols), SWEEP_Q))
    print(f"days={len(days)}  signature: {SIG_FEATURE} >= {sig_thr:.3f} (q{SIG_Q})   sweep: step volume >= {sweep_thr:.3f}")

    ev = []
    for d in days:
        P = U.load_panel(C.work_dir(inst, "panel") / f"{d}.parquet")
        tda = pl.read_parquet(C.work_dir(inst, "tda") / f"{d}.parquet")
        if tda.height == 0:
            continue
        tick = float(P["meta"]["tick"]); K = P["depth"].shape[1] // 2
        grid = P["grid_ms"]; n = len(grid)
        mid = 0.5 * (P["bid_tick"] + P["ask_tick"]) * tick
        step_of = {int(g): i for i, g in enumerate(grid)}
        s_idx = np.array([step_of.get(int(g), -1) for g in tda["grid_ms"]])
        sv = tda[SIG_FEATURE].to_numpy()
        bv, sl = P["buy_vol"], P["sell_vol"]
        steps = np.nonzero(np.maximum(bv, sl) >= sweep_thr)[0]
        last = -10**9
        for t in steps:
            if t - last < MAX_STEPS or t < 10 or t + MAX_STEPS + 1 >= n or not P["valid"][t - 10:t + MAX_STEPS + 1].all():
                continue
            last = t
            j = np.searchsorted(s_idx, t - 1, side="right") - 1          # latest TDA sample strictly before the sweep
            if j < 0 or t - s_idx[j] > 50 or not np.isfinite(sv[j]):
                continue
            buy = bv[t] >= sl[t]
            near = P["depth"][:, K:K + 4].sum(1) if buy else P["depth"][:, :4].sum(1)   # swept side near depth
            pre = near[t - 5:t].mean()
            if pre <= 0:
                continue
            after = near[t + 1:t + 1 + MAX_STEPS]
            hit = np.nonzero(after >= REFILL_FRAC * pre)[0]
            refill = int(hit[0] + 1) if len(hit) else MAX_STEPS + 1
            sgn = 1.0 if buy else -1.0
            ev.append(dict(day=d, t=int(t), sig=float(sv[j]), sig_on=bool(sv[j] >= sig_thr), side="buy" if buy else "sell",
                           refill=refill, censored=not len(hit),
                           move10=sgn * (mid[t + 10] - mid[t - 1]) / mid[t - 1] * 1e4,
                           move50=sgn * (mid[t + 50] - mid[t - 1]) / mid[t - 1] * 1e4))
    E = pl.DataFrame(ev) if ev else None
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print("\n== 1. SWEEP EVENT STUDY ==")
    if E is None or E.height < 10:
        print(f"only {0 if E is None else E.height} usable sweeps - need more days (or lower SWEEP_Q)")
    else:
        g = (E.group_by("sig_on").agg(pl.len().alias("n"), pl.col("refill").median().alias("median_refill_steps"),
                                      (pl.col("refill") <= 10).mean().alias("refilled_1s"),
                                      (pl.col("refill") <= 50).mean().alias("refilled_5s"),
                                      pl.col("move10").mean().alias("mean_signed_move_1s_bps"),
                                      pl.col("move50").mean().alias("mean_signed_move_5s_bps")).sort("sig_on"))
        print(g)
        a = E.filter(pl.col("sig_on"))["refill"].to_numpy(); b = E.filter(~pl.col("sig_on"))["refill"].to_numpy()
        if len(a) > 3 and len(b) > 3:
            print("Mann-Whitney (refill time, signature vs none): p = %.4f  (H: signature -> SLOWER refill)" %
                  mannwhitneyu(a, b, alternative="greater").pvalue)
        E.write_csv(Path(out_dir) / "mechanism_sweeps.csv")

    print("\n== 2. DOSE-RESPONSE (signature size vs forward move) ==")
    tg = pl.concat([pl.read_parquet(C.work_dir(inst, "targets") / f"{d}.parquet") for d in days], how="diagonal_relaxed")
    J = tda_all.join(tg, on="grid_ms").drop_nulls([SIG_FEATURE, f"ret_{horizon}"])
    J = J.filter(pl.col(SIG_FEATURE).is_finite() & pl.col(f"ret_{horizon}").is_finite() & pl.col(f"rv_{horizon}").is_finite())
    if J.height > 100:
        J = J.with_columns(pl.col(SIG_FEATURE).rank("ordinal").alias("_r")).with_columns(
            (pl.col("_r") * 10 / (J.height + 1)).floor().cast(pl.Int8).alias("decile"))
        dr = (J.group_by("decile").agg(pl.len().alias("n"), pl.col(SIG_FEATURE).mean().alias("sig_mean"),
                                       pl.col(f"ret_{horizon}").abs().mean().alias("mean_abs_ret_bps"),
                                       pl.col(f"rv_{horizon}").mean().alias("mean_rv_bps")).sort("decile"))
        print(dr)
        rho = spearmanr(J[SIG_FEATURE].to_numpy(), np.abs(J[f"ret_{horizon}"].to_numpy()))[0]
        print(f"Spearman(signature, |fwd return|@{horizon}) = {rho:.4f}   (monotone increase across deciles supports the story)")
        dr.write_csv(Path(out_dir) / "mechanism_dose_response.csv")
    else:
        print("not enough rows")

    print("\n== 3. LOCALISATION of the most persistent basin (top decile) ==")
    top = tda_all.filter(pl.col(SIG_FEATURE) >= sig_thr)["lo_min_loc_dist_bps"].drop_nans().drop_nulls().to_numpy()
    if len(top):
        h, edges = np.histogram(top, bins=np.arange(-50, 55, 10))
        for c, lo in zip(h, edges[:-1]):
            print(f"  {lo:+4.0f}..{lo + 10:+4.0f} bps from mid: {int(c):6d}  {'#' * int(40 * c / max(h.max(), 1))}")
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--final", action="store_true", help="thresholds from dev+val, events from test days only (run once)")
    a = ap.parse_args()
    run(a.inst, a.horizon, a.unlock_test, final=a.final)
