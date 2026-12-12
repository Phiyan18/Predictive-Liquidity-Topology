"""
Phase 3 - targets (forward-looking by construction; features never see them).
Per sample time t (same grid as features):
  ret_h     forward mid return (bps) over h steps
  rv_h      forward realised volatility over (t, t+h]  (sqrt of summed squared 1-step returns, bps)
  fill_b/a  hypothetical passive quote at the touch placed at t, 'filled' during step t+1 if a trade
            printed through/at the quote price (OPTIMISTIC: ignores queue position)
  mo_b_h / mo_a_h  signed markout (bps) of that hypothetical fill, measured against mid at t+1+h
            (positive = good for the maker; negative = adverse selection)
  hour_utc, near_funding  (Binance perp funding at 00/08/16 UTC) for regime splits
"""
from __future__ import annotations
import time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
import config as C
import common as U


def day_targets(panel_path, proto=C.PROTO) -> pl.DataFrame:
    P = U.load_panel(panel_path)
    tick = float(P["meta"]["tick"])
    n = len(P["grid_ms"])
    idx = U.sample_indices(P["valid"], proto.window, proto.stride)
    if len(idx) == 0:
        return pl.DataFrame({"grid_ms": []})
    bid = P["bid_tick"].astype(np.float64) * tick
    ask = P["ask_tick"].astype(np.float64) * tick
    mid = 0.5 * (bid + ask)
    valid = P["valid"]
    lr = np.zeros(n); lr[1:] = np.diff(np.log(np.where(mid > 0, mid, np.nan))) * 1e4
    lr = np.nan_to_num(lr)
    cs2 = np.cumsum(lr ** 2)
    csv = np.cumsum(~valid)                                  # count of invalid steps (to reject spans over gaps)
    F = {"grid_ms": P["grid_ms"][idx]}

    def ok(t, h):
        j = t + h
        inb = j < n
        jj = np.minimum(j, n - 1)
        return inb & valid[jj] & ((csv[jj] - csv[t]) == 0)

    for h in proto.horizons:
        j = np.minimum(idx + h, n - 1)
        m = ok(idx, h)
        ret = (np.log(mid[j]) - np.log(mid[idx])) * 1e4
        rv = np.sqrt(np.maximum(cs2[j] - cs2[idx], 0.0))
        F[f"ret_{h}"] = np.where(m, ret, np.nan)
        F[f"rv_{h}"] = np.where(m, rv, np.nan)

    # hypothetical passive quotes at touch, filled in step t+1
    j1 = np.minimum(idx + 1, n - 1)
    smin, bmax = P["sell_min_px"][j1], P["buy_max_px"][j1]
    fill_b = np.isfinite(smin) & (smin <= bid[idx] + 1e-9)
    fill_a = np.isfinite(bmax) & (bmax >= ask[idx] - 1e-9)
    F["fill_b"], F["fill_a"] = fill_b.astype(np.int8), fill_a.astype(np.int8)
    for h in proto.horizons:
        j = np.minimum(idx + 1 + h, n - 1)
        m = ok(idx, 1 + h)
        F[f"mo_b_{h}"] = np.where(m, (mid[j] - bid[idx]) / mid[idx] * 1e4, np.nan)   # bought at bid
        F[f"mo_a_{h}"] = np.where(m, (ask[idx] - mid[j]) / mid[idx] * 1e4, np.nan)   # sold at ask

    sec = (P["grid_ms"][idx] // 1000) % 86400
    F["hour_utc"] = (sec // 3600).astype(np.int8)
    dist = np.minimum.reduce([np.abs(sec - s) for s in (0, 8 * 3600, 16 * 3600, 86400)])
    F["near_funding"] = (dist <= 300).astype(np.int8)
    return pl.DataFrame(F)


def _job(args):
    inst, day = args
    t0 = time.time()
    pp = C.work_dir(inst, "panel") / f"{day}.parquet"
    out = C.work_dir(inst, "targets") / f"{day}.parquet"
    try:
        df = day_targets(pp)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, round(time.time() - t0, 1), None
    except Exception as e:
        return day, 0, round(time.time() - t0, 1), f"{type(e).__name__}: {e}"


def pending(inst: str) -> list[str]:
    po, fo = C.work_dir(inst, "panel"), C.work_dir(inst, "targets")
    q = U.load_quarantine(inst)
    return [p.stem for p in sorted(po.glob("*.parquet")) if p.stem not in q and not (fo / p.name).exists()]


def run(inst: str, workers: int = 2) -> int:
    days = pending(inst)
    if not days:
        return 0
    with U.pool(workers) as ex:
        for d, n, s, err in ex.map(_job, [(inst, d) for d in days]):
            print(d, "ERROR " + err if err else f"{n} rows in {s}s")
    return len(days)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.inst, a.workers)
