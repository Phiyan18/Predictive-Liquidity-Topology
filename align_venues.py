"""
Stage B / Phase 2 + 3 + 7(c): cross-venue alignment, basis, lead-lag, price discovery.
Works on the 100 ms panels of any two instruments (e.g. 'fut' and 'spot').

  python align_venues.py leadlag --a fut --b spot --day 2026-10-14
CAUTION: the grid is 100 ms, so lag resolution is 100 ms.  Event times are ms-resolution; a real lead-lag
below ~100 ms needs a finer grid (rebuild panels with PROTO.grid_ms = 20) - and mind clock skew first.
"""
from __future__ import annotations
import argparse
import numpy as np
import polars as pl
from scipy.linalg import null_space
import config as C
import common as U


def _mid(P):
    tick = float(P["meta"]["tick"])
    return 0.5 * (P["bid_tick"] + P["ask_tick"]) * tick


def cross_panel(a: str, b: str, day: str) -> pl.DataFrame:
    """Aligned (as-of) frame for two instruments on the shared grid."""
    Pa = U.load_panel(C.work_dir(a, "panel") / f"{day}.parquet")
    Pb = U.load_panel(C.work_dir(b, "panel") / f"{day}.parquet")
    n = min(len(Pa["grid_ms"]), len(Pb["grid_ms"]))
    assert (Pa["grid_ms"][:n] == Pb["grid_ms"][:n]).all(), "grids differ"
    ma, mb = _mid(Pa)[:n], _mid(Pb)[:n]
    K = Pa["depth"].shape[1] // 2
    nb_a, na_a = Pa["depth"][:n, :4].sum(1), Pa["depth"][:n, K:K + 4].sum(1)
    nb_b, na_b = Pb["depth"][:n, :4].sum(1), Pb["depth"][:n, K:K + 4].sum(1)
    imb = lambda x, y: (x - y) / (x + y + 1e-9)
    return pl.DataFrame({
        "grid_ms": Pa["grid_ms"][:n], "valid": Pa["valid"][:n] & Pb["valid"][:n],
        f"mid_{a}": ma, f"mid_{b}": mb,
        "basis_bps": (ma - mb) / np.where(mb > 0, mb, np.nan) * 1e4,
        f"imb4_{a}": imb(nb_a, na_a), f"imb4_{b}": imb(nb_b, na_b),
        f"ofi1_{a}": Pa["ofi1"][:n], f"ofi1_{b}": Pb["ofi1"][:n],
    })


def lead_lag(ret_a: np.ndarray, ret_b: np.ndarray, max_lag: int = 20, segments=None) -> pl.DataFrame:
    """corr(ret_a[t], ret_b[t+k]); a peak at k>0  =>  A leads B by k grid steps."""
    out = []
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            x, y = ret_a[:len(ret_a) - k], ret_b[k:]
        else:
            x, y = ret_a[-k:], ret_b[:len(ret_b) + k]
        m = np.isfinite(x) & np.isfinite(y)
        if segments is not None and k:
            same = segments[abs(k):] == segments[:-abs(k)]
            m &= same
        out.append(dict(lag_steps=k, corr=float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 10 else np.nan))
    return pl.DataFrame(out)


def gonzalo_granger(logp: np.ndarray, k_ar_diff: int = 5, coint_rank: int | None = None) -> np.ndarray:
    """Permanent-component (price-discovery) weights from a VECM; logp: (T, n_venues) log prices.
    Larger weight = that venue contributes more to the common efficient price."""
    from statsmodels.tsa.vector_ar.vecm import VECM
    r = coint_rank or (logp.shape[1] - 1)
    alpha = VECM(logp, k_ar_diff=k_ar_diff, coint_rank=r, deterministic="n").fit().alpha
    v = null_space(alpha.T)[:, 0]
    return v / v.sum()


def run_leadlag(a, b, day, max_lag=20):
    table, curves = alignment_table(a, b, max_lag, days=[day], write=False)
    print(curves)
    print(table)


def contiguous_stats(df, a, b, max_lag):
    times = df["grid_ms"].to_numpy()
    segments = np.r_[0, np.cumsum(np.diff(times) != C.PROTO.grid_ms)]
    logs = np.log(df.select(f"mid_{a}", f"mid_{b}").to_numpy())
    returns = np.diff(logs, axis=0) * 1e4
    returns[np.diff(segments) != 0] = np.nan
    ll = lead_lag(returns[:, 0], returns[:, 1], max_lag, segments[1:])

    seconds = times % 1000 == 0
    bas = df["basis_bps"].to_numpy()[seconds]
    sec_segments = segments[seconds]
    paired = np.diff(sec_segments) == 0
    phi = np.nan
    if paired.sum() > 1:
        x, y = bas[:-1][paired], bas[1:][paired]
        if x.std() > 0 and y.std() > 0:
            phi = float(np.corrcoef(x, y)[0, 1])
    # The VECM requires a regularly spaced series.
    longest = np.bincount(sec_segments).argmax() if sec_segments.size else -1
    return ll, bas, phi, logs[seconds][sec_segments == longest]


def alignment_table(a: str, b: str, max_lag: int = 20, days: list | None = None, min_steps: int = 2000, write=True):
    """Per-day alignment diagnostics -> (table, lead-lag curves).  Peak lag > 0 means venue `a` leads venue `b`."""
    from cross_features import tag, common_days
    rows, curves = [], []
    for d in (common_days(a, b) if days is None else days):
        if days is None and C.split_of(d) not in ("dev", "val"):
            continue
        try:
            df = cross_panel(a, b, d).filter(pl.col("valid") & (pl.col(f"mid_{a}") > 0) & (pl.col(f"mid_{b}") > 0))
            if df.height < min_steps:
                continue
            ll, bas, phi, continuous_logs = contiguous_stats(df, a, b, max_lag)
            best = ll.filter(pl.col("corr").is_finite()).sort("corr", descending=True).row(0, named=True)
            hl = float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan
            try:
                w = gonzalo_granger(continuous_logs)
                if not (np.isfinite(w).all() and (w >= -0.25).all() and (w <= 1.25).all()):
                    w = np.array([np.nan, np.nan])        # venues not cointegrated that day -> weights are not meaningful
            except Exception:
                w = np.array([np.nan, np.nan])
            rows.append(dict(day=d, n_valid_steps=df.height, best_lag_steps=best["lag_steps"], best_lag_ms=best["lag_steps"] * C.PROTO.grid_ms, peak_corr=best["corr"],
                             corr_lag0=float(ll.filter(pl.col("lag_steps") == 0)["corr"][0]), gg_weight_a=float(w[0]), gg_weight_b=float(w[1]),
                             basis_mean_bps=float(bas.mean()), basis_sd_bps=float(bas.std()), basis_ar1_1s=phi, basis_halflife_s=hl))
            curves.append(ll.with_columns(pl.lit(d).alias("day")))
        except Exception as e:
            print(f"  alignment {d}: skipped ({type(e).__name__}: {e})")
    out_dir = C.work_dir(tag(a, b), "alignment")
    T = pl.DataFrame(rows) if rows else pl.DataFrame({"day": []})
    Cv = pl.concat(curves) if curves else pl.DataFrame({"day": []})
    if write and days is None:
        T.write_csv(out_dir / "alignment_dev_val_v2.csv"); Cv.write_parquet(out_dir / "leadlag_dev_val_v2.parquet")
    return T, Cv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["leadlag"])
    ap.add_argument("--a", default="fut"); ap.add_argument("--b", default="spot")
    ap.add_argument("--day", required=True); ap.add_argument("--max-lag", type=int, default=20)
    x = ap.parse_args()
    run_leadlag(x.a, x.b, x.day, x.max_lag)
