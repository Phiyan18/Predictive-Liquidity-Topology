"""
Phase 4 - baselines at the SAME timestamps as the TDA features (common.sample_indices).

Groups (used by evaluate.py for the ablation):
  core   : spread, imbalances, depth, trade flow, volatility, momentum, activity
  ofi    : single- and multi-level order-flow imbalance (Cont-Kukanov-Stoikov), rolling sums
  shape  : NON-topological structure features of comparable complexity
           - 1D profile: low-depth run length / count / fraction, slope, curvature, eigen-structure
           - 2D window : four-connected components of the thresholded surface = the
             "morphology WITHOUT persistence" control. If TDA does not beat this, persistence adds nothing.
Only data up to t is used.
"""
from __future__ import annotations
import time, argparse
from pathlib import Path
from concurrent.futures import as_completed
import numpy as np
import polars as pl
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view
from threadpoolctl import threadpool_limits

import config as C
import common as U


EPS = 1e-9


def rsum(x: np.ndarray, w: int) -> np.ndarray:
    """sum of x over the last w steps (t-w+1..t); NaN for t < w."""
    cs = np.cumsum(np.nan_to_num(x.astype(np.float64)))
    out = np.full(len(x), np.nan)
    out[w:] = cs[w:] - cs[:-w]
    out[w - 1] = cs[w - 1]
    return out


@njit(cache=True)
def _runs(row_mask):
    """longest run and number of runs of True."""
    best, cur, n = 0, 0, 0
    for v in row_mask:
        if v:
            cur += 1
            if cur == 1:
                n += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best, n


def _profile_shape(Dp: np.ndarray, bin_bps: float) -> dict:
    """Dp: (n, 2K) profile far-bid..far-ask. 1D non-topological structure of the CURRENT book."""
    n, K2 = Dp.shape
    K = K2 // 2
    med = np.median(Dp, axis=1) + EPS
    low = Dp < 0.3 * med[:, None]
    gap_run = np.zeros(n); n_low_runs = np.zeros(n)
    for i in range(n):
        g, c = _runs(low[i])
        gap_run[i], n_low_runs[i] = g, c
    y = np.log1p(Dp / med[:, None])
    x = np.arange(K, dtype=np.float64)
    out = dict(gap_run=gap_run, n_low_runs=n_low_runs, low_frac=low.mean(1),
               depth_cv=Dp.std(1) / (Dp.mean(1) + EPS))
    V = np.vander(x, 3)                                            # [x^2, x, 1]
    pinv = np.linalg.pinv(V)                                       # (3, K)
    for name, Y in (("b", y[:, :K][:, ::-1]), ("a", y[:, K:])):    # near -> far on each side
        coef = Y @ pinv.T                                          # (n, 3)
        out[f"curv_{name}"] = coef[:, 0]
        out[f"slope_{name}"] = coef[:, 1]
    return out


def _eig_features(G: np.ndarray, idx: np.ndarray, W: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """G: (T, g) log-depth by bin group. Eigen-structure of the group correlation matrix over the last W steps."""
    sw = sliding_window_view(G, W, axis=0)                         # (T-W+1, g, W)
    e1 = np.full(len(idx), np.nan); ent = np.full(len(idx), np.nan)
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk] - (W - 1)
        X = sw[ii].astype(np.float64)                              # (m, g, W)
        X = X - X.mean(2, keepdims=True)
        sd = X.std(2) + EPS
        cov = np.einsum("mgw,mhw->mgh", X, X) / (W - 1)
        corr = cov / (sd[:, :, None] * sd[:, None, :])
        ev = np.linalg.eigvalsh(corr)
        ev = np.clip(ev, 0, None); ev = ev / (ev.sum(1, keepdims=True) + EPS)
        e1[s:s + chunk] = ev[:, -1]
        ent[s:s + chunk] = -(ev * np.log(ev + EPS)).sum(1)
    return e1, ent


@njit(cache=True)
def _components(mask, width):
    """Consume a flat boolean mask using four-neighbour flood fill."""
    stack = np.empty(mask.size, np.int32)
    count = largest = total = 0
    for start in range(mask.size):
        if not mask[start]:
            continue
        count += 1
        size = 0
        stack[0] = start
        top = 1
        mask[start] = False
        while top:
            top -= 1
            i = int(stack[top])
            size += 1
            for j in (i - width, i + width,
                      i - 1 if i % width else -1,
                      i + 1 if i % width != width - 1 else -1):
                if 0 <= j < mask.size and mask[j]:
                    mask[j] = False
                    stack[top] = j
                    top += 1
        largest = max(largest, size)
        total += size
    return count, largest / mask.size, total / mask.size


def _morphology(D, idx, W):
    windows = sliding_window_view(D, W, axis=0).swapaxes(1, 2)
    out = np.full((len(idx), 3), np.nan)
    for start in range(0, len(idx), 128):
        rows = windows[idx[start:start + 128] - W + 1].reshape(-1, W * D.shape[1]).astype(np.float64)
        med = np.median(rows, axis=1)
        good = np.isfinite(med) & (med >= 1e-6)
        rows /= np.where(good, med, 1.)[:, None]
        np.log1p(rows, out=rows)
        masks = rows < 0.25
        for i in np.flatnonzero(good):
            out[start + i] = _components(masks[i], D.shape[1])
    return out.T


def day_features(panel_path, proto=C.PROTO) -> pl.DataFrame:
    cols = ["grid_ms", "valid", "bid_tick", "ask_tick", "depth", "buy_vol", "sell_vol", "n_trades", "n_msg"]
    cols += [f"{name}{l+1}" for name in ("bq", "aq", "ofi") for l in range(proto.n_levels)]
    P = U.load_panel(panel_path, columns=cols)
    tick = float(P["meta"]["tick"])
    K = P["depth"].shape[1] // 2
    W, L = proto.window, proto.n_levels
    idx = U.sample_indices(P["valid"], W, proto.stride)
    if len(idx) == 0:
        return pl.DataFrame({"grid_ms": []})
    bid = P["bid_tick"].astype(np.float64) * tick
    ask = P["ask_tick"].astype(np.float64) * tick
    mid = 0.5 * (bid + ask)
    ret = np.zeros(len(mid)); ret[1:] = np.diff(np.log(np.where(mid > 0, mid, np.nan))) * 1e4
    ret = np.nan_to_num(ret)
    depth = P["depth"][idx].astype(np.float64)
    nb, na = depth[:, :K], depth[:, K:]
    bq = np.stack([P[f"bq{l+1}"][idx] for l in range(L)], 1).astype(np.float64)
    aq = np.stack([P[f"aq{l+1}"][idx] for l in range(L)], 1).astype(np.float64)
    F = {"grid_ms": P["grid_ms"][idx]}

    # ---------------- core
    F["spread_bps"] = ((ask[idx] - bid[idx]) / mid[idx] * 1e4)
    F["imb_l1"] = ((bq[:, 0] - aq[:, 0]) / (bq[:, 0] + aq[:, 0] + EPS))
    F["imb_l5"] = ((bq.sum(1) - aq.sum(1)) / (bq.sum(1) + aq.sum(1) + EPS))
    for n in (1, 4, 10, 20):
        sb, sa = nb[:, :n].sum(1), na[:, :n].sum(1)
        F[f"imb_b{n}"] = ((sb - sa) / (sb + sa + EPS))
    F["log_depth_near"] = np.log1p(nb[:, :4].sum(1) + na[:, :4].sum(1))
    F["log_depth_far"] = np.log1p(nb[:, 4:].sum(1) + na[:, 4:].sum(1))
    bv, sv = P["buy_vol"].astype(np.float64), P["sell_vol"].astype(np.float64)
    ntr = P["n_trades"].astype(np.float64)
    for w in (10, 50):
        b, s = rsum(bv, w), rsum(sv, w)
        F[f"tfi_s{w}"] = ((b - s) / (b + s + EPS))[idx]
        F[f"vol_s{w}"] = (b + s)[idx]
        F[f"ntr_s{w}"] = rsum(ntr, w)[idx]
    F["nmsg_s10"] = rsum(P["n_msg"].astype(np.float64), 10)[idx]
    r2 = ret ** 2
    for w in (10, 50, 300):
        F[f"rv_s{w}"] = np.sqrt(rsum(r2, w))[idx]
    for w in (10, 50):
        F[f"mom_s{w}"] = rsum(ret, w)[idx]
    F["mid"] = mid[idx]

    # ---------------- ofi
    ofi = np.stack([P[f"ofi{l+1}"] for l in range(L)], 1).astype(np.float64)
    for l in range(L):
        F[f"ofi{l+1}"] = ofi[idx, l]
    ofi_ml = ofi.sum(1)
    for w in (10, 50):
        F[f"ofi1_s{w}"] = rsum(ofi[:, 0], w)[idx]
        F[f"ofiML_s{w}"] = rsum(ofi_ml, w)[idx]

    # ---------------- shape (non-topological)
    Dp = U.profile_order(depth)
    for k, v in _profile_shape(Dp, proto.bin_bps).items():
        F[f"shape_{k}"] = v
    ng = 8
    g = (2 * K) // ng
    Dfull = U.profile_order(P.pop("depth"))
    del P, depth, nb, na, Dp, ofi, bq, aq
    G = np.log1p(Dfull[:, :g * ng].reshape(len(Dfull), ng, g).sum(2, dtype=np.float64))
    e1, ent = _eig_features(G, idx, W)
    F["shape_eig1_frac"], F["shape_eig_entropy"] = e1, ent
    # 2D morphology WITHOUT persistence: connected components of the thresholded (time x price) window
    ncc, area, lowfrac2d = _morphology(Dfull, idx, W)
    F["shape_cc_n"], F["shape_cc_maxarea"], F["shape_lowfrac2d"] = ncc, area, lowfrac2d
    return pl.DataFrame(F)


def _job(args):
    inst, day = args
    t0 = time.time()
    pp = C.work_dir(inst, "panel") / f"{day}.parquet"
    out = C.work_dir(inst, "features") / f"{day}.parquet"
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            df = day_features(pp)
        df.write_parquet(str(out) + ".tmp"); Path(str(out) + ".tmp").replace(out)
        return day, df.height, round(time.time() - t0, 1), None
    except Exception as e:
        return day, 0, round(time.time() - t0, 1), f"{type(e).__name__}: {e}"


def pending(inst: str) -> list[str]:
    po, fo = C.work_dir(inst, "panel"), C.work_dir(inst, "features")
    q = U.load_quarantine(inst)
    return [p.stem for p in sorted(po.glob("*.parquet")) if p.stem not in q and not (fo / p.name).exists()]


def run(inst: str, workers: int = 2) -> int:
    days = pending(inst)
    if not days:
        return 0
    workers = min(len(days), max(1, workers))
    print(f"[{inst}] features: {len(days)} days, {workers} workers", flush=True)
    errors = []
    with U.pool(workers) as ex:
        jobs = [ex.submit(_job, (inst, d)) for d in days]
        for i, job in enumerate(as_completed(jobs), 1):
            d, n, s, err = job.result()
            print(f"[{i}/{len(days)}] {d}", "ERROR " + err if err else f"{n} rows in {s}s", flush=True)
            if err:
                errors.append(d)
    if errors:
        raise RuntimeError(f"Feature generation failed for {inst}: {errors}")
    return len(days)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.inst, a.workers)
