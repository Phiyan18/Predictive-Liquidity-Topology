"""
Stage B / Phase 6 (cross-venue):  3D cubical persistence on (venue x time x price-bin).
Each venue's depth is normalised by ITS OWN window median (contract sizes differ), then
Z[v, r, c] = log1p(depth / median_v).  Adjacent venues at the same time and price are neighbours in the grid,
so a basin that spans venues is ONE connected component - that is the multi-venue vacuum of the original idea.
Venue order in `insts` matters only for the location output.  Price bins are relative to each venue's own mid
(basis of a few bps stays inside a 2.5 bps bin only approximately - state this limitation in the write-up).
    python tda_cross.py --insts fut spot --workers 2
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
import gudhi
import config as C
import common as U
import tda_features as T

WC, WSTRIDE = 10, 5          # 10 time rows, 5 grid steps apart  => covers the same 5 s as the single-venue window


def cross_surface(Ds: list[np.ndarray], t: int) -> np.ndarray | None:
    rows = np.arange(t - (WC - 1) * WSTRIDE, t + 1, WSTRIDE)
    slabs = []
    for D in Ds:
        win = D[rows].astype(np.float64)
        med = np.median(D[t - (WC * WSTRIDE) + 1:t + 1])
        if not np.isfinite(med) or med < 1e-6:
            return None
        slabs.append(np.log1p(win / med))
    return np.stack(slabs, 0)                                   # (V, WC, 2K)


def cross_features(Z: np.ndarray, proto) -> dict:
    zmax = float(Z.max()); zmin = float(Z.min())
    cc = gudhi.CubicalComplex(top_dimensional_cells=Z)
    cc.compute_persistence()
    f = {}
    for dim in (0, 1):
        iv = T._clipped(cc.persistence_intervals_in_dimension(dim), zmax)
        for k, v in T._stats(iv, proto).items():
            f[f"x_h{dim}_{k}"] = v
    near = Z <= 0.25
    f["x_nv_low"] = int(near[:, -3:, :].any(axis=(1, 2)).sum())                 # venues with a vacuum in the latest rows
    f["x_low_frac"] = float(near.mean())
    f["x_min_venue"] = int(np.unravel_index(int(np.argmin(Z)), Z.shape)[0])
    f["x_z_min"] = zmin
    return f


def day_cross(insts: list[str], day: str, proto=C.PROTO) -> pl.DataFrame:
    Ps = [U.load_panel(C.work_dir(i, "panel") / f"{day}.parquet") for i in insts]
    n = min(len(P["grid_ms"]) for P in Ps)
    valid = np.logical_and.reduce([P["valid"][:n] for P in Ps])
    Ds = [U.profile_order(P["depth"][:n]) for P in Ps]
    idx = U.sample_indices(valid, WC * WSTRIDE, proto.stride)
    rows = []
    for t in idx:
        Z = cross_surface(Ds, int(t))
        if Z is None:
            continue
        f = cross_features(Z, proto); f["grid_ms"] = int(Ps[0]["grid_ms"][t]); rows.append(f)
    return pl.DataFrame(rows) if rows else pl.DataFrame({"grid_ms": []})


def _job(args):
    insts, day, tag = args
    out = C.work_dir(tag, "tda_cross") / f"{day}.parquet"
    try:
        df = day_cross(insts, day)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, None
    except Exception as e:
        return day, 0, f"{type(e).__name__}: {e}"


def run(insts: list[str], workers: int = 2):
    tag = "+".join(insts)
    days = sorted(set.intersection(*[{p.stem for p in C.work_dir(i, "panel").glob("*.parquet")} - U.load_quarantine(i) for i in insts]))
    todo = [d for d in days if not (C.work_dir(tag, "tda_cross") / f"{d}.parquet").exists()]
    with U.pool(workers) as ex:
        for d, n, err in ex.map(_job, [(insts, d, tag) for d in todo]):
            print(d, "ERROR " + err if err else f"{n} windows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--insts", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.insts, a.workers)
