"""
Phase 6A - cubical persistent homology on the (time x price-bin) depth surface.

Surface for the window ending at t:   Z[r, c] = log1p( depth / window_median ),
  rows r = time steps t-W+1 .. t,  columns c = price bins  [far bid ... near bid | near ask ... far ask].
Sublevel filtration => LOW depth appears first:
  H0 bars = connected basins of thin liquidity (a "vacuum"); persistence = barrier height around it.
  H1 bars = rings of thin liquidity enclosing a thicker island.
Only data up to t is used (no look-ahead). Same sample timestamps as features.py (common.sample_indices).
"""
from __future__ import annotations
import sys, time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
import gudhi

import config as C
import common as U

MIN_P_DIST = 0.02          # ignore bars shorter than this when computing diagram distances (speed)


def _clipped(iv: np.ndarray, cap: float) -> np.ndarray:
    """Replace the infinite death of the essential class by `cap` (standard truncation).
    The essential H0 class of a sublevel filtration is the DEEPEST basin - for a liquidity vacuum
    that is exactly the object of interest, so it must not be dropped."""
    if not len(iv):
        return np.zeros((0, 2))
    iv = iv.copy()
    iv[~np.isfinite(iv[:, 1]), 1] = cap
    return iv


def _stats(iv: np.ndarray, proto, sign: float = 1.0) -> dict:
    """sign=-1 for the superlevel family: Betti levels are then expressed in Z units."""
    p = iv[:, 1] - iv[:, 0] if len(iv) else np.zeros(0)
    tot = float(p.sum())
    ent = float(-(p / tot * np.log(p / tot)).sum()) if tot > 0 else 0.0
    out = dict(total=tot, maxp=float(p.max()) if len(p) else 0.0,
               n_bars=int((p > proto.bar_thr).sum()), entropy=ent)
    for lv in proto.betti_levels:
        s = sign * lv
        out[f"betti@{lv}"] = int(((iv[:, 0] <= s) & (iv[:, 1] > s)).sum()) if len(iv) else 0
    return out


def _bneck(a: np.ndarray, b: np.ndarray) -> float:
    a = a[(a[:, 1] - a[:, 0]) > MIN_P_DIST] if len(a) else a
    b = b[(b[:, 1] - b[:, 0]) > MIN_P_DIST] if len(b) else b
    return float(gudhi.bottleneck_distance(a, b, 0.01))


def _col_to_bps(c: int, K: int, bw: float) -> float:
    return float(-(K - 1 - c + 0.5) * bw) if c < K else float((c - K + 0.5) * bw)


def window_features(Z: np.ndarray, proto, prev: dict | None, K: int) -> tuple[dict, dict]:
    """
    Z: (W, 2K) surface (rows = time, cols = price bins far-bid ... far-ask).
    Families (all with the essential class clipped, so the deepest basin / highest ridge is included):
      lo_h0_* : SUBLEVEL H0  - basins of thin liquidity (vacuums). maxp ~ how much thinner than the book.
      lo_h1_* : SUBLEVEL H1  - rings of thin liquidity around a thicker island.
      hi_h0_* : SUPERLEVEL H0 - separate ridges of thick book split by a valley (near vs far depth cut apart).
    plus lo_min_loc_*: location of the deepest basin (distance from mid in bps, age in grid steps).
    """
    diags, f = {}, {}
    zmax, zmin = float(Z.max()), float(Z.min())
    cc = gudhi.CubicalComplex(top_dimensional_cells=Z)
    cc.compute_persistence()
    for dim in (0, 1):
        iv = _clipped(cc.persistence_intervals_in_dimension(dim), zmax)
        diags[f"lo{dim}"] = iv
        for k, v in _stats(iv, proto).items():
            f[f"lo_h{dim}_{k}"] = v
    cs = gudhi.CubicalComplex(top_dimensional_cells=-Z)
    cs.compute_persistence()
    iv = _clipped(cs.persistence_intervals_in_dimension(0), -zmin)
    diags["hi0"] = iv
    for k, v in _stats(iv, proto, sign=-1.0).items():
        f[f"hi_h0_{k}"] = v
    f["z_min"], f["z_max"] = zmin, zmax

    for key, name in (("lo0", "lo_h0"), ("lo1", "lo_h1"), ("hi0", "hi_h0")):
        f[f"{name}_bneck"] = _bneck(prev[key], diags[key]) if prev is not None else np.nan

    near = np.argwhere(Z <= zmin + 0.05)                          # cells of the deepest basin (plateau-safe)
    f["lo_min_loc_dist_bps"] = _col_to_bps(int(np.median(near[:, 1])), K, proto.bin_bps)
    f["lo_min_loc_age"] = float(Z.shape[0] - 1 - np.median(near[:, 0]))
    return f, diags


def surface(D: np.ndarray, t: int, W: int) -> np.ndarray | None:
    win = D[t - W + 1:t + 1].astype(np.float64)
    med = np.median(win)
    if not np.isfinite(med) or med < 1e-6:
        return None
    return np.log1p(win / med)


def day_tda(panel_path, proto=C.PROTO, part=None) -> pl.DataFrame:
    """part=(lo, hi): only compute samples lo..hi of the day (used for within-day parallelism)."""
    P = U.load_panel(panel_path)
    K = P["depth"].shape[1] // 2
    D = U.profile_order(P["depth"])
    idx = U.sample_indices(P["valid"], proto.window, proto.stride)
    if part is not None:
        idx = idx[part[0]:part[1]]
    rows, prev, prev_t = [], None, None
    for t in idx:
        Z = surface(D, int(t), proto.window)
        if Z is None:
            prev, prev_t = None, None
            continue
        pv = prev if (prev is not None and prev_t is not None and t - prev_t == proto.stride) else None
        f, diags = window_features(Z, proto, pv, K)
        f["grid_ms"] = int(P["grid_ms"][t])
        rows.append(f)
        prev, prev_t = diags, int(t)
    return pl.DataFrame(rows) if rows else pl.DataFrame({"grid_ms": []})


def _chunk_job(args):
    path, part = args
    return day_tda(path, C.PROTO, part)


def day_tda_parallel(panel_path, workers: int) -> pl.DataFrame:
    """One day split into `workers` contiguous time chunks. Identical features, except the diagram-change
    (bottleneck) value of the first sample of each chunk is NaN (no previous diagram)."""
    import pyarrow.parquet as pq
    valid = pq.read_table(panel_path, columns=["valid"])["valid"].to_numpy(zero_copy_only=False)
    n = len(U.sample_indices(valid, C.PROTO.window, C.PROTO.stride))
    if n == 0:
        return pl.DataFrame({"grid_ms": []})
    edges = np.linspace(0, n, workers + 1).astype(int)
    parts = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    with U.pool(len(parts)) as ex:
        frames = list(ex.map(_chunk_job, [(panel_path, p) for p in parts]))
    return pl.concat([f for f in frames if f.height], how="diagonal_relaxed").sort("grid_ms")


def _job_parallel(args):
    inst, day, workers = args
    t0 = time.time()
    pp = C.work_dir(inst, "panel") / f"{day}.parquet"
    out = C.work_dir(inst, "tda") / f"{day}.parquet"
    try:
        df = day_tda_parallel(pp, workers)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, round(time.time() - t0, 1), None
    except Exception as e:
        return day, 0, round(time.time() - t0, 1), f"{type(e).__name__}: {e}"


def _job(args):
    inst, day = args
    t0 = time.time()
    pp = C.work_dir(inst, "panel") / f"{day}.parquet"
    out = C.work_dir(inst, "tda") / f"{day}.parquet"
    try:
        df = day_tda(pp)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, round(time.time() - t0, 1), None
    except Exception as e:
        return day, 0, round(time.time() - t0, 1), f"{type(e).__name__}: {e}"


def pending(inst: str) -> list[str]:
    po, to = C.work_dir(inst, "panel"), C.work_dir(inst, "tda")
    q = U.load_quarantine(inst)
    return [p.stem for p in sorted(po.glob("*.parquet")) if p.stem not in q and not (to / p.name).exists()]


def run(inst: str, workers: int = 2) -> int:
    days = pending(inst)
    if not days:
        return 0
    if workers > 1 and len(days) < workers:                       # fewer days than cores: split each day over time instead
        for d in days:
            _, n, s, err = _job_parallel((inst, d, workers))
            print(d, "ERROR " + err if err else f"{n} windows in {s}s (split over {workers} workers)")
        return len(days)
    with U.pool(workers) as ex:
        for d, n, s, err in ex.map(_job, [(inst, d) for d in days]):
            print(d, "ERROR " + err if err else f"{n} windows in {s}s")
    return len(days)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.inst, a.workers)
