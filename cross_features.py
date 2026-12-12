"""
Stage B - cross-venue features and targets on the shared sampling grid (e.g. futures vs spot).
Per sample time t (both venues' books valid over the whole window):
  basis_bps            (mid_a - mid_b) / mid_b  in bps
  basis_chg_10/40      past change of the basis over 1 s / 4 s
  past_ret_a/b_10      each venue's own past 1-second return (bps);  past_ret_gap_10 = b - a  (catch-up signal)
  dbasis_h             FUTURE change of the basis over h steps   <- cross-venue dislocation target
  ret_a_h / ret_b_h    future return of each venue
No look-ahead: features use data <= t; targets use data > t only.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
import config as C
import common as U


def tag(a: str, b: str) -> str:
    return f"{a}+{b}"


def day_cross_features(a: str, b: str, day: str, proto=C.PROTO) -> pl.DataFrame:
    Pa = U.load_panel(C.work_dir(a, "panel") / f"{day}.parquet")
    Pb = U.load_panel(C.work_dir(b, "panel") / f"{day}.parquet")
    n = min(len(Pa["grid_ms"]), len(Pb["grid_ms"]))
    assert (Pa["grid_ms"][:n] == Pb["grid_ms"][:n]).all(), "time grids differ"
    valid = Pa["valid"][:n] & Pb["valid"][:n]
    ma = 0.5 * (Pa["bid_tick"][:n] + Pa["ask_tick"][:n]).astype(np.float64) * float(Pa["meta"]["tick"])
    mb = 0.5 * (Pb["bid_tick"][:n] + Pb["ask_tick"][:n]).astype(np.float64) * float(Pb["meta"]["tick"])
    ok_mid = valid & (ma > 0) & (mb > 0)
    basis = np.where(ok_mid, (ma - mb) / np.where(mb > 0, mb, 1) * 1e4, np.nan)
    la = np.where(ok_mid, np.log(np.where(ma > 0, ma, 1)), np.nan)
    lb = np.where(ok_mid, np.log(np.where(mb > 0, mb, 1)), np.nan)
    idx = U.sample_indices(ok_mid, proto.window, proto.stride)
    if len(idx) == 0:
        return pl.DataFrame({"grid_ms": []})
    csv = np.cumsum(~ok_mid)
    F = {"grid_ms": Pa["grid_ms"][:n][idx], "basis_bps": basis[idx]}
    for lag in (10, 40):
        F[f"basis_chg_{lag}"] = basis[idx] - basis[idx - lag]
    pa_, pb_ = (la[idx] - la[idx - 10]) * 1e4, (lb[idx] - lb[idx - 10]) * 1e4
    F["past_ret_a_10"], F["past_ret_b_10"], F["past_ret_gap_10"] = pa_, pb_, pb_ - pa_
    for h in proto.horizons:
        j = np.minimum(idx + h, n - 1)
        ok = (idx + h < n) & ok_mid[j] & ((csv[j] - csv[idx]) == 0)
        F[f"dbasis_{h}"] = np.where(ok, basis[j] - basis[idx], np.nan)
        F[f"ret_a_{h}"] = np.where(ok, (la[j] - la[idx]) * 1e4, np.nan)
        F[f"ret_b_{h}"] = np.where(ok, (lb[j] - lb[idx]) * 1e4, np.nan)
    return pl.DataFrame(F)


def _job(args):
    a, b, day = args
    t0 = time.time()
    out = C.work_dir(tag(a, b), "cross") / f"{day}.parquet"
    try:
        df = day_cross_features(a, b, day)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, round(time.time() - t0, 1), None
    except Exception as e:
        return day, 0, round(time.time() - t0, 1), f"{type(e).__name__}: {e}"


def common_days(a: str, b: str) -> list[str]:
    qa, qb = U.load_quarantine(a), U.load_quarantine(b)
    sa = {p.stem for p in C.work_dir(a, "panel").glob("*.parquet")} - qa
    sb = {p.stem for p in C.work_dir(b, "panel").glob("*.parquet")} - qb
    return sorted(sa & sb)


def run(a: str, b: str, workers: int = 2) -> int:
    todo = [d for d in common_days(a, b) if not (C.work_dir(tag(a, b), "cross") / f"{d}.parquet").exists()]
    if not todo:
        return 0
    with U.pool(workers) as ex:
        for d, n, s, err in ex.map(_job, [(a, b, d) for d in todo]):
            print(f"  cross {d}: " + ("ERROR " + err if err else f"{n} rows in {s}s"), flush=True)
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="fut"); ap.add_argument("--b", default="spot"); ap.add_argument("--workers", type=int, default=2)
    x = ap.parse_args()
    run(x.a, x.b, x.workers)
