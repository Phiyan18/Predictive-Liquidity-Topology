"""
Raw (orderbook + trades) day  ->  compact 100 ms panel parquet.

Phase 1 (validation) + Phase 2 (book reconstruction, as-of grid) in one pass.
 * integer ticks everywhere (no float price keys)
 * update-ID chain check (futures: pu == prev u ; spot: U == prev u + 1)
 * as-of sampling: grid step k sees every message with event_time <= grid_k; trades are binned
   to the same step (grid_{k-1}, grid_k]  ->  no look-ahead
 * multi-level OFI (levels 1..L, Cont-Kukanov-Stoikov) accumulated per grid step
"""
from __future__ import annotations
import json, sys, time, argparse
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from numba import njit

import config as C
import common as U

BOOK_COLS = ["event_time", "event_type", "first_update_id", "final_update_id",
             "prev_final_update_id", "last_update_id", "side", "price", "quantity"]
TRADE_COLS = ["trade_time", "price", "quantity", "is_buyer_maker"]


@dataclass(frozen=True)
class Cfg:
    tick: float = 0.1
    chain_mode: str = "futures"
    grid_ms: int = C.PROTO.grid_ms
    n_bins: int = C.PROTO.n_bins
    bin_bps: float = C.PROTO.bin_bps
    n_levels: int = C.PROTO.n_levels
    snap_label: str = "snapshot"
    band: float = 0.30                # keep only prices within +-30% of the opening mid (levels far outside are irrelevant)
    day_ms: int = 86_400_000          # shrink only in tests


# ------------------------------------------------------------------ numba core
@njit(cache=True)
def _scan_down(a, i):
    while i > 0 and a[i] <= 0.0:
        i -= 1
    return i


@njit(cache=True)
def _scan_up(a, i):
    n = a.shape[0]
    while i < n - 1 and a[i] <= 0.0:
        i += 1
    return i


@njit(cache=True)
def _top_levels(arr, start, step, L, px, q):
    n = arr.shape[0]
    i = start
    c = 0
    while c < L and i >= 0 and i < n:
        if arr[i] > 0.0:
            px[c] = i
            q[c] = arr[i]
            c += 1
        i += step
    while c < L:
        px[c] = -1
        q[c] = 0.0
        c += 1


@njit(cache=True, fastmath={'reassoc'})  # allow SIMD reductions into the float32 depth bins
def _record(k, bid, ask, bb, ba, K, bin_frac, depth, nb_px, nb_q, na_px, na_q,
            o_bb, o_ba, o_bq, o_aq, o_bdx, o_adx, L, lo_off):
    nt = bid.shape[0]
    mid_i = (bb + ba) // 2
    wb = int((0.5 * (bb + ba) + lo_off) * bin_frac + 0.5)
    if wb < 1:
        wb = 1
    for j in range(K):
        hi = mid_i - j * wb
        lo = mid_i - (j + 1) * wb + 1
        if lo < 0:
            lo = 0
        s = 0.0
        for t in range(lo, hi + 1):
            s += bid[t]
        depth[k, j] = s
        lo2 = mid_i + j * wb + 1
        hi2 = mid_i + (j + 1) * wb
        if hi2 > nt - 1:
            hi2 = nt - 1
        s2 = 0.0
        for t in range(lo2, hi2 + 1):
            s2 += ask[t]
        depth[k, K + j] = s2
    o_bb[k] = bb
    o_ba[k] = ba
    for l in range(L):
        o_bq[k, l] = nb_q[l]
        o_aq[k, l] = na_q[l]
        o_bdx[k, l] = (bb - nb_px[l]) if nb_px[l] >= 0 else 0
        o_adx[k, l] = (na_px[l] - ba) if na_px[l] >= 0 else 0


@njit(cache=True)
def _advance(k, t_limit, day_start, grid_ms, n_grid, dirty, nmsg, ofi_acc, bid, ask, bb, ba, K, bin_frac,
             depth, nb_px, nb_q, na_px, na_q, o_bb, o_ba, o_bq, o_aq, o_bdx, o_adx, o_ofi, o_nmsg, L, lo_off):
    """Record every grid step whose time is < t_limit using the CURRENT book (as-of sampling)."""
    while k < n_grid and day_start + k * grid_ms < t_limit:
        if dirty or k == 0:
            _record(k, bid, ask, bb, ba, K, bin_frac, depth, nb_px, nb_q, na_px, na_q,
                    o_bb, o_ba, o_bq, o_aq, o_bdx, o_adx, L, lo_off)
        else:
            depth[k, :] = depth[k - 1, :]
            o_bb[k] = o_bb[k - 1]; o_ba[k] = o_ba[k - 1]
            o_bq[k, :] = o_bq[k - 1, :]; o_aq[k, :] = o_aq[k - 1, :]
            o_bdx[k, :] = o_bdx[k - 1, :]; o_adx[k, :] = o_adx[k - 1, :]
        for l in range(L):
            o_ofi[k, l] = ofi_acc[l]
            ofi_acc[l] = 0.0
        o_nmsg[k] = nmsg
        nmsg = 0
        dirty = False
        k += 1
    return k, dirty, nmsg


@njit(cache=True)
def _apply_snapshot(si, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, have_old, win):
    """Overwrite the book with snapshot si, but only inside the price range the snapshot covers
    (bids >= its lowest bid, asks <= its highest ask) - a depth-limited snapshot must not wipe deeper levels.
    Before overwriting, compare with the replayed book in a +-win tick window around mid:
    (#mismatching ticks, #non-empty ticks).  A correct replay => mismatch ~ 0 for every snapshot that is not
    preceded by a data gap."""
    nt = bid.shape[0]
    tmp_b[:] = 0.0
    tmp_a[:] = 0.0
    bmin = nt
    amax = -1
    for r in range(s_off[si], s_off[si + 1]):
        tk = s_tick[r]
        if s_bid[r] == 1:
            tmp_b[tk] = s_qty[r]
            if tk < bmin:
                bmin = tk
        else:
            tmp_a[tk] = s_qty[r]
            if tk > amax:
                amax = tk
    mism = 0
    nz = 0
    if have_old:
        bbo = _scan_down(bid, nt - 1)
        bao = _scan_up(ask, 0)
        mid = (bbo + bao) // 2
        lo = mid - win
        if lo < 0:
            lo = 0
        hi = mid + win
        if hi > nt:
            hi = nt
        for t in range(lo, hi):
            if (t >= bmin and tmp_b[t] > 0.0) or (t <= amax and tmp_a[t] > 0.0):
                nz += 1
            if (t >= bmin and abs(bid[t] - tmp_b[t]) > 1e-9) or (t <= amax and abs(ask[t] - tmp_a[t]) > 1e-9):
                mism += 1
    for t in range(bmin, nt):
        bid[t] = tmp_b[t]
    for t in range(0, amax + 1):
        ask[t] = tmp_a[t]
    return mism, nz


@njit(cache=True)
def replay(nt, s_bid, s_tick, s_qty, s_off, s_id, s_time, u_time, u_fid, u_bid, u_tick, u_qty,
           day_start, grid_ms, n_grid, K, bin_frac, L, lo_off, reset_at=None):
    """Snapshot 0 initialises the book. Later snapshots RE-ANCHOR it: snapshot j is applied just before the first
    message whose final_update_id > s_id[j] (Binance sync rule), at time s_time[j] for grid purposes."""
    n_snap = s_id.shape[0]
    bid = np.zeros(nt)
    ask = np.zeros(nt)
    tmp_b = np.zeros(nt)
    tmp_a = np.zeros(nt)
    _apply_snapshot(0, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, False, 0)
    bb = _scan_down(bid, nt - 1)
    ba = _scan_up(ask, 0)

    pb_px = np.empty(L, np.int64); pb_q = np.empty(L)
    pa_px = np.empty(L, np.int64); pa_q = np.empty(L)
    nb_px = np.empty(L, np.int64); nb_q = np.empty(L)
    na_px = np.empty(L, np.int64); na_q = np.empty(L)
    _top_levels(bid, bb, -1, L, nb_px, nb_q)
    _top_levels(ask, ba, 1, L, na_px, na_q)

    depth = np.zeros((n_grid, 2 * K), np.float32)
    o_bb = np.zeros(n_grid, np.int64)
    o_ba = np.zeros(n_grid, np.int64)
    o_bq = np.zeros((n_grid, L), np.float32)
    o_aq = np.zeros((n_grid, L), np.float32)
    o_bdx = np.zeros((n_grid, L), np.int16)
    o_adx = np.zeros((n_grid, L), np.int16)
    o_ofi = np.zeros((n_grid, L), np.float32)
    o_nmsg = np.zeros(n_grid, np.int32)
    snap_mism = np.full(n_snap, -1, np.int64)
    snap_nz = np.zeros(n_snap, np.int64)

    ofi_acc = np.zeros(L)
    nmsg = 0
    crossed = 0
    dirty = True
    k = 0
    ns = 1
    last_t = np.int64(-1) << 40
    n = u_time.shape[0]
    i = 0
    while i < n:
        f = u_fid[i]
        if f <= s_id[0]:                                   # older than the initial snapshot: already contained in it
            j = i
            while j < n and u_fid[j] == f:
                j += 1
            i = j
            continue
        # ---- re-anchor on every snapshot that precedes this message in update-id order
        while ns < n_snap and s_id[ns] < f:
            ts = s_time[ns]
            if ts < last_t:
                ts = last_t
            k, dirty, nmsg = _advance(k, ts, day_start, grid_ms, n_grid, dirty, nmsg, ofi_acc, bid, ask, bb, ba,
                                      K, bin_frac, depth, nb_px, nb_q, na_px, na_q, o_bb, o_ba, o_bq, o_aq,
                                      o_bdx, o_adx, o_ofi, o_nmsg, L, lo_off)
            if reset_at is not None and reset_at[ns]:
                bid.fill(0.0)
                ask.fill(0.0)
            mm, nzv = _apply_snapshot(ns, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, True, 3000)
            snap_mism[ns] = mm
            snap_nz[ns] = nzv
            bb = _scan_down(bid, nt - 1)
            ba = _scan_up(ask, 0)
            _top_levels(bid, bb, -1, L, nb_px, nb_q)
            _top_levels(ask, ba, 1, L, na_px, na_q)
            dirty = True
            ns += 1
        j = i
        while j < n and u_fid[j] == f:
            j += 1
        t = u_time[i]
        if t < last_t:
            t = last_t
        last_t = t
        k, dirty, nmsg = _advance(k, t, day_start, grid_ms, n_grid, dirty, nmsg, ofi_acc, bid, ask, bb, ba,
                                  K, bin_frac, depth, nb_px, nb_q, na_px, na_q, o_bb, o_ba, o_bq, o_aq,
                                  o_bdx, o_adx, o_ofi, o_nmsg, L, lo_off)
        for r in range(i, j):
            tk = u_tick[r]
            q = u_qty[r]
            if u_bid[r] == 1:
                bid[tk] = q
                if q > 0.0:
                    if tk > bb:
                        bb = tk
                elif tk == bb:
                    bb = _scan_down(bid, bb)
            else:
                ask[tk] = q
                if q > 0.0:
                    if tk < ba:
                        ba = tk
                elif tk == ba:
                    ba = _scan_up(ask, ba)
        pb_px[:] = nb_px; pb_q[:] = nb_q; pa_px[:] = na_px; pa_q[:] = na_q
        _top_levels(bid, bb, -1, L, nb_px, nb_q)
        _top_levels(ask, ba, 1, L, na_px, na_q)
        for l in range(L):
            e = 0.0
            if nb_px[l] >= 0 and pb_px[l] >= 0:
                if nb_px[l] > pb_px[l]:
                    e += nb_q[l]
                elif nb_px[l] == pb_px[l]:
                    e += nb_q[l] - pb_q[l]
                else:
                    e -= pb_q[l]
            if na_px[l] >= 0 and pa_px[l] >= 0:
                if na_px[l] < pa_px[l]:
                    e -= na_q[l]
                elif na_px[l] == pa_px[l]:
                    e -= na_q[l] - pa_q[l]
                else:
                    e += pa_q[l]
            ofi_acc[l] += e
        nmsg += 1
        dirty = True
        if bb >= ba:
            crossed += 1
        i = j
    # snapshots after the last message, then flush the rest of the day
    while ns < n_snap:
        ts = s_time[ns]
        if ts < last_t:
            ts = last_t
        k, dirty, nmsg = _advance(k, ts, day_start, grid_ms, n_grid, dirty, nmsg, ofi_acc, bid, ask, bb, ba,
                                  K, bin_frac, depth, nb_px, nb_q, na_px, na_q, o_bb, o_ba, o_bq, o_aq,
                                  o_bdx, o_adx, o_ofi, o_nmsg, L, lo_off)
        if reset_at is not None and reset_at[ns]:
            bid.fill(0.0)
            ask.fill(0.0)
        mm, nzv = _apply_snapshot(ns, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, True, 3000)
        snap_mism[ns] = mm
        snap_nz[ns] = nzv
        bb = _scan_down(bid, nt - 1)
        ba = _scan_up(ask, 0)
        _top_levels(bid, bb, -1, L, nb_px, nb_q)
        _top_levels(ask, ba, 1, L, na_px, na_q)
        dirty = True
        ns += 1
    k, dirty, nmsg = _advance(k, np.int64(1) << 62, day_start, grid_ms, n_grid, dirty, nmsg, ofi_acc, bid, ask,
                              bb, ba, K, bin_frac, depth, nb_px, nb_q, na_px, na_q, o_bb, o_ba, o_bq, o_aq,
                              o_bdx, o_adx, o_ofi, o_nmsg, L, lo_off)
    return depth, o_bb, o_ba, o_bq, o_aq, o_bdx, o_adx, o_ofi, o_nmsg, crossed, snap_mism, snap_nz


@njit(cache=True)
def final_state(nt, s_bid, s_tick, s_qty, s_off, s_id, u_time, u_fid, u_bid, u_tick, u_qty, reset_at=None):
    """Apply every snapshot (re-anchoring) and every update; return the book at the END of the file:
    (bid qty by tick, ask qty by tick, last update id applied, event time of the last message)."""
    n_snap = s_id.shape[0]
    bid = np.zeros(nt); ask = np.zeros(nt); tmp_b = np.zeros(nt); tmp_a = np.zeros(nt)
    _apply_snapshot(0, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, False, 0)
    last_id = s_id[0]
    last_t = np.int64(0)
    ns = 1
    n = u_fid.shape[0]
    i = 0
    while i < n:
        f = u_fid[i]
        if f <= s_id[0]:
            i += 1
            continue
        while ns < n_snap and s_id[ns] < f:
            if reset_at is not None and reset_at[ns]:
                bid.fill(0.0)
                ask.fill(0.0)
            _apply_snapshot(ns, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, True, 3000)
            if s_id[ns] > last_id:
                last_id = s_id[ns]
            ns += 1
        j = i
        while j < n and u_fid[j] == f:
            j += 1
        for r in range(i, j):
            if u_bid[r] == 1:
                bid[u_tick[r]] = u_qty[r]
            else:
                ask[u_tick[r]] = u_qty[r]
        last_id = f
        last_t = u_time[i]
        i = j
    while ns < n_snap:
        if reset_at is not None and reset_at[ns]:
            bid.fill(0.0)
            ask.fill(0.0)
        _apply_snapshot(ns, s_bid, s_tick, s_qty, s_off, bid, ask, tmp_b, tmp_a, True, 3000)
        if s_id[ns] > last_id:
            last_id = s_id[ns]
        ns += 1
    return bid, ask, last_id, last_t


# ------------------------------------------------------------------ loading
def _ticks(col, tick):
    return (pl.col(col) / tick).round(0).cast(pl.Int64)


def _num(col, dtype):
    """pyarrow column (string OR numeric) -> numpy, nulls -> -1/0.  Works on one batch at a time."""
    return pc.cast(col, dtype).fill_null(-1 if pa.types.is_integer(dtype) else 0).to_numpy(zero_copy_only=False)


def _col(batch, name, dtype):
    """Like _num, but a column that does not exist in this provider's file becomes -1 (e.g. spot has no prev_final_update_id)."""
    if name in batch.schema.names:
        return _num(batch[name], dtype)
    return np.full(batch.num_rows, -1, np.int64 if pa.types.is_integer(dtype) else np.float64)


def _lower(col):
    return pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(col, pa.string())))


def first_mid(path, cfg: Cfg, batch_rows: int = 500_000, max_batches: int = 600) -> float:
    """Mid price of the FIRST snapshot, wherever it sits in the file (stats tell us which row groups to read;
    if statistics are missing we scan from the start).  Only the first contiguous block of snapshot rows is used."""
    pf = pq.ParquetFile(path)
    rg0 = U.first_snapshot_row_group(path)
    if rg0 is None:
        raise ValueError("this file contains no snapshot rows: the book cannot be reconstructed - re-download the day or ignore it "
                         "(run  python scan_snapshots.py  to see which days are affected)")
    kw = {"row_groups": list(range(rg0, pf.metadata.num_row_groups))}
    bid_max, ask_min = -np.inf, np.inf
    in_run = False
    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_rows, columns=["event_type", "side", "price"], **kw)):
        is_snap = pc.equal(_lower(batch["event_type"]), cfg.snap_label).to_numpy(zero_copy_only=False)
        if not in_run:
            idx = np.nonzero(is_snap)[0]
            if len(idx) == 0:
                if bi >= max_batches:
                    break
                continue
            start, in_run = int(idx[0]), True
        else:
            start = 0
        seg = is_snap[start:]
        non = np.nonzero(~seg)[0]
        end = start + (int(non[0]) if len(non) else len(seg))
        price = _num(batch["price"], pa.float64())[start:end]
        bid = pc.equal(_lower(batch["side"]), "bid").to_numpy(zero_copy_only=False)[start:end]
        if bid.any():
            bid_max = max(bid_max, float(price[bid].max()))
        if (~bid).any():
            ask_min = min(ask_min, float(price[~bid].min()))
        if len(non):
            break
    if not (np.isfinite(bid_max) and np.isfinite(ask_min)):
        raise ValueError("cannot determine the opening mid price: no complete bid/ask snapshot found in this file")
    return 0.5 * (bid_max + ask_min)


def load_book(path, cfg: Cfg, batch_rows: int = 1_000_000) -> dict:
    """STREAMING loader: the file (can be >140M rows, numbers stored as text) is read in batches and converted
    straight into compact numpy arrays (~30 bytes per update row). Never materialises the whole table.
    Prices are mapped to integer ticks and confined to a band around the opening mid (dense-array size stays small
    even for a 0.01 tick); the update-id chain is checked on ALL messages, including those outside the band."""
    mid0 = first_mid(path, cfg)
    lo_tick = int(np.floor(mid0 * (1 - cfg.band) / cfg.tick))
    hi_tick = int(np.ceil(mid0 * (1 + cfg.band) / cfg.tick))
    pf = pq.ParquetFile(path)
    n_total = pf.metadata.num_rows
    u_time = np.empty(n_total, np.int64); u_fid = np.empty(n_total, np.int64)
    u_bid = np.empty(n_total, np.int8); u_tick = np.empty(n_total, np.int32); u_qty = np.empty(n_total, np.float64)
    nu = 0
    snap_chunks = {k: [] for k in ("id", "t", "bid", "tick", "qty")}
    msg_chunks = {k: [] for k in ("fid", "pu", "fu", "t")}
    carry_fid = None
    ev_seen = set()
    n_zero = 0
    n_out_band = 0
    has_chain_cols = all(c in pf.schema_arrow.names for c in ("first_update_id", "final_update_id"))
    i64, f64 = pa.int64(), pa.float64()
    for batch in pf.iter_batches(batch_size=batch_rows, columns=[c for c in BOOK_COLS if c in pf.schema_arrow.names]):
        evc = _lower(batch["event_type"])
        ev_seen.update(pc.unique(evc).to_pylist())
        is_snap = pc.equal(evc, cfg.snap_label).to_numpy(zero_copy_only=False)
        if is_snap.any() and (_col(batch, "last_update_id", i64)[is_snap] < 0).any():
            raise ValueError("Snapshot missing last_update_id. Check for mislabeled updates before replay.")
        side_bid = pc.equal(_lower(batch["side"]), "bid").to_numpy(zero_copy_only=False)
        price = _num(batch["price"], f64); qty = _num(batch["quantity"], f64)
        tick_abs = np.rint(price / cfg.tick).astype(np.int64)
        inb = (tick_abs >= lo_tick) & (tick_abs <= hi_tick)
        tick = (tick_abs - lo_tick).astype(np.int32)
        et = _col(batch, "event_time", i64)
        sm = is_snap & inb
        if sm.any():
            snap_chunks["id"].append(_col(batch, "last_update_id", i64)[sm]); snap_chunks["t"].append(et[sm])
            snap_chunks["bid"].append(side_bid[sm].astype(np.int8)); snap_chunks["tick"].append(tick[sm])
            snap_chunks["qty"].append(qty[sm])
        ns = ~is_snap
        if ns.any():
            fid_ns = _col(batch, "final_update_id", i64)[ns]
            # message boundaries from ALL update rows (a message = consecutive rows sharing final_update_id)
            start = np.ones(len(fid_ns), bool)
            start[1:] = fid_ns[1:] != fid_ns[:-1]
            if carry_fid is not None and fid_ns[0] == carry_fid:
                start[0] = False
            carry_fid = int(fid_ns[-1])
            si = np.nonzero(start)[0]
            msg_chunks["fid"].append(fid_ns[si])
            msg_chunks["pu"].append(_col(batch, "prev_final_update_id", i64)[ns][si])
            msg_chunks["fu"].append(_col(batch, "first_update_id", i64)[ns][si])
            msg_chunks["t"].append(et[ns][si])
            n_zero += int((qty[ns] == 0).sum())
            m = ns & inb
            n_out_band += int((ns & ~inb).sum())
            if m.any():
                fid = _col(batch, "final_update_id", i64)[m]
                k = len(fid)
                u_time[nu:nu + k] = et[m]; u_fid[nu:nu + k] = fid; u_bid[nu:nu + k] = side_bid[m]
                u_tick[nu:nu + k] = tick[m]; u_qty[nu:nu + k] = qty[m]
                nu += k
    if not snap_chunks["id"]:
        raise ValueError(f"no snapshot rows (event_type=='{cfg.snap_label}') inside the price band; event types present: {sorted(ev_seen)}")
    u_time, u_fid, u_bid, u_tick, u_qty = (x[:nu] for x in (u_time, u_fid, u_bid, u_tick, u_qty))

    # ---- snapshots: group by id (sorted)
    sid_row = np.concatenate(snap_chunks["id"]); st_row = np.concatenate(snap_chunks["t"])
    s_bid = np.concatenate(snap_chunks["bid"]); s_tick = np.concatenate(snap_chunks["tick"])
    s_qty = np.concatenate(snap_chunks["qty"])
    del snap_chunks
    if (np.diff(sid_row) < 0).any():                                  # rare: snapshots not in id order
        o = np.argsort(sid_row, kind="stable")
        sid_row, st_row, s_bid, s_tick, s_qty = sid_row[o], st_row[o], s_bid[o], s_tick[o], s_qty[o]
    chg = np.concatenate([[True], sid_row[1:] != sid_row[:-1]])
    first = np.nonzero(chg)[0]
    s_id = sid_row[first]; s_time = st_row[first]
    s_off = np.concatenate([first, [len(sid_row)]]).astype(np.int64)
    s_n = np.diff(s_off)

    # ---- updates must be in update-id order (they normally are); fall back to a stable sort if not
    n_unsorted = int((np.diff(u_fid) < 0).sum())
    if n_unsorted:
        print(f"  WARNING: {n_unsorted} out-of-order update rows; sorting (uses extra memory)")
        o = np.argsort(u_fid, kind="stable")
        u_time, u_fid, u_bid, u_tick, u_qty = u_time[o], u_fid[o], u_bid[o], u_tick[o], u_qty[o]
        del o
        start = np.ones(len(u_fid), bool); start[1:] = u_fid[1:] != u_fid[:-1]
        mf, mt = u_fid[start], u_time[start]
        mpu = np.full(len(mf), -1, np.int64); mfu = np.full(len(mf), -1, np.int64)   # chain info unavailable -> no gaps flagged
    else:
        mf = np.concatenate(msg_chunks["fid"]); mpu = np.concatenate(msg_chunks["pu"])
        mfu = np.concatenate(msg_chunks["fu"]); mt = np.concatenate(msg_chunks["t"])
    keep = mf > s_id[0]                                               # messages older than the first snapshot are skipped
    mf, mpu, mfu, mt = mf[keep], mpu[keep], mfu[keep], mt[keep]
    prev_fid = np.concatenate([[-1], mf[:-1]]); prev_t = np.concatenate([[-1], mt[:-1]])
    if cfg.chain_mode == "futures":
        bad = (mpu != prev_fid) & (mpu >= 0); need = mpu
    else:
        bad = (mfu != prev_fid + 1) & (mfu >= 0); need = mfu - 1
    if len(bad):
        bad[0] = False
    gi = np.nonzero(bad)[0]
    iv = []
    reset_at = np.zeros(len(s_id), dtype=np.bool_)
    if len(gi):
        j = np.searchsorted(s_id, need[gi], side="left")
        reset_at[j[j < len(s_id)]] = True
        for g, jj in zip(gi, j):
            end = int(s_time[jj]) if jj < len(s_id) else 1 << 62
            iv.append((int(prev_t[g]), max(end, int(prev_t[g]))))
    return dict(
        event_types=sorted(ev_seen), n_snapshots=len(s_id), snap_rows_median=int(np.median(s_n)),
        s_id=s_id, s_time=s_time, s_off=s_off, snap_time=int(s_time[0]),
        reset_at=reset_at, silences=[(int(mt[i]) + 60000, int(mt[i+1])) for i in np.flatnonzero(np.diff(mt) > 60000)], invalid=iv, n_gaps=len(gi), n_msgs=int(keep.sum()), n_rows=n_total, n_zero_qty=n_zero,
        s_bid=s_bid, s_tick=s_tick, s_qty=s_qty,
        u_time=u_time, u_fid=u_fid, u_bid=u_bid, u_tick=u_tick, u_qty=u_qty,
        nt=hi_tick - lo_tick + 2, lo_tick=lo_tick, mid0=mid0, n_out_band=n_out_band, chain_cols=has_chain_cols)


def agg_trades(tr: pl.DataFrame, day_start: int, cfg: Cfg, n_grid: int) -> dict:
    g = cfg.grid_ms
    out = {n: np.zeros(n_grid, np.float32) for n in ("buy_vol", "sell_vol", "n_trades", "max_qty")}
    for n in ("trade_vwap", "sell_min_px", "buy_max_px"):
        out[n] = np.full(n_grid, np.nan, np.float64)
    if tr.height == 0:
        return out
    df = (tr.with_columns(((pl.col("trade_time") - day_start + g - 1) // g).alias("k"))
            .filter((pl.col("k") >= 0) & (pl.col("k") < n_grid))
            .group_by("k").agg(
                pl.col("quantity").filter(~pl.col("is_buyer_maker")).sum().alias("buy_vol"),
                pl.col("quantity").filter(pl.col("is_buyer_maker")).sum().alias("sell_vol"),
                pl.len().alias("n_trades"),
                pl.col("quantity").max().alias("max_qty"),
                (pl.col("price") * pl.col("quantity")).filter(pl.col("price") > 0).sum().alias("pq"),
                pl.col("quantity").filter(pl.col("price") > 0).sum().alias("q"),
                pl.col("price").filter(pl.col("is_buyer_maker") & (pl.col("price") > 0)).min().alias("sell_min_px"),
                pl.col("price").filter(~pl.col("is_buyer_maker") & (pl.col("price") > 0)).max().alias("buy_max_px")))
    idx = df["k"].to_numpy()
    for n in ("buy_vol", "sell_vol", "n_trades", "max_qty"):
        out[n][idx] = df[n].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["trade_vwap"][idx] = df["pq"].to_numpy() / df["q"].to_numpy()
    out["sell_min_px"][idx] = df["sell_min_px"].to_numpy(allow_copy=True)
    out["buy_max_px"][idx] = df["buy_max_px"].to_numpy(allow_copy=True)
    return out


def trade_book_sanity(tr: pl.DataFrame, day_start: int, cfg: Cfg, bb, ba, valid, margin_usd=1.0) -> float:
    if tr.height == 0:
        return float("nan")
    g = cfg.grid_ms
    t = tr["trade_time"].to_numpy()
    k = ((t - day_start + g - 1) // g).astype(np.int64)
    ok = (k >= 1) & (k < len(bb))
    ok[ok] &= valid[k[ok]] & valid[k[ok] - 1]                    # only judge trades while the book is believed valid
    k = k[ok]
    if len(k) == 0:
        return float("nan")
    pt = np.rint(tr["price"].to_numpy()[ok] / cfg.tick).astype(np.int64)
    margin_ticks = int(round(margin_usd / cfg.tick))
    lo = np.minimum(bb[k - 1], bb[k]) - margin_ticks
    hi = np.maximum(ba[k - 1], ba[k]) + margin_ticks
    return float(np.mean((pt >= lo) & (pt <= hi)))


def trade_book_sanity_tol(tr: pl.DataFrame, day_start: int, cfg: Cfg, bb, ba, valid, tol_steps: int = 2, margin_usd: float = 1.0) -> float:
    """Share of trades whose price lies inside [lowest best-bid, highest best-ask] seen within +-tol_steps grid steps (+-200 ms
    at 100 ms) with a price margin.  Exchange streams are batched, so a same-step comparison under-reports."""
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    if tr.height == 0:
        return float("nan")
    g = cfg.grid_ms
    BIG = 1 << 40
    lo = np.where(valid, bb, BIG).astype(np.int64); hi = np.where(valid, ba, -BIG).astype(np.int64)
    lo_f = minimum_filter1d(lo, size=2 * tol_steps + 1, mode="nearest"); hi_f = maximum_filter1d(hi, size=2 * tol_steps + 1, mode="nearest")
    t = tr["trade_time"].to_numpy()
    k = ((t - day_start + g - 1) // g).astype(np.int64)
    ok = (k >= 0) & (k < len(bb))
    k = k[ok]
    has = lo_f[k] < BIG
    if not has.any():
        return float("nan")
    pt = np.rint(tr["price"].to_numpy()[ok] / cfg.tick).astype(np.int64)
    m = int(round(margin_usd / cfg.tick))
    inside = (pt >= lo_f[k] - m) & (pt <= hi_f[k] + m)
    return float(np.mean(inside[has]))


# ------------------------------------------------------------------ one day
def process_day(book_path, trades_path, out_path, day: str, cfg: Cfg) -> dict:
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {day}: reading order book (streaming, can take a few minutes)...", flush=True)
    b = load_book(book_path, cfg)
    print(f"[{time.strftime('%H:%M:%S')}] {day}: loaded {b['n_rows']:,} rows, {b['n_snapshots']} snapshots, {b['n_gaps']} gaps -> replaying book...", flush=True)
    day_start = U.day_start_ms(day)
    n_grid = cfg.day_ms // cfg.grid_ms
    K, L = cfg.n_bins, cfg.n_levels
    (depth, bb, ba, bq, aq, bdx, adx, ofi, nmsg, crossed_msgs, snap_mism, snap_nz) = replay(
        b["nt"], b["s_bid"], b["s_tick"], b["s_qty"], b["s_off"], b["s_id"], b["s_time"],
        b["u_time"], b["u_fid"], b["u_bid"], b["u_tick"], b["u_qty"],
        day_start, cfg.grid_ms, n_grid, K, cfg.bin_bps * 1e-4, L, b["lo_tick"], b["reset_at"])

    grid = day_start + np.arange(n_grid, dtype=np.int64) * cfg.grid_ms
    valid0 = grid >= b["snap_time"]
    for (s0, e0) in b["invalid"]:                                # gap -> invalid until the next re-anchoring snapshot
        valid0 &= ~((grid >= s0) & (grid < e0))
    for start, end in b["silences"]:
        valid0 &= ~((grid >= start) & (grid < end))
    sane = (bb > 0) & (ba > bb)                                  # (indices are relative to the band floor)
    crossed_valid = int((valid0 & ~sane).sum())
    valid = valid0 & sane
    bb_abs = np.where(valid, bb + b["lo_tick"], 0).astype(np.int64)    # absolute ticks; 0 = no usable book at this step
    ba_abs = np.where(valid, ba + b["lo_tick"], 0).astype(np.int64)

    # A reconnect can publish several snapshots before updates resume. None
    # of those observations has an uninterrupted replay to compare against.
    checkable = ~b["reset_at"][1:]
    snapshot_times = b["s_time"][1:]
    for start, end in b["invalid"]:
        checkable &= ~((snapshot_times > start) & (snapshot_times <= end))
    fr = snap_mism[1:] / (snap_nz[1:] + 1.0)
    clean = fr[checkable]
    inv_sec = sum(min(e, day_start + cfg.day_ms) - max(s0, day_start) for s0, e in b["invalid"] if e > day_start) / 1000.0

    tr = U.normalize_trades(pl.read_parquet(trades_path, columns=TRADE_COLS))
    n_bad_px = int(tr.filter(~(pl.col("price") > 0).fill_null(False)).height)          # null / zero / negative trade prices: kept in volumes, excluded from price statistics
    ta = agg_trades(tr, day_start, cfg, n_grid)
    tr_px = tr.filter(pl.col("price") > 0)
    sanity = trade_book_sanity(tr_px, day_start, cfg, bb_abs, ba_abs, valid)
    sanity_tol = trade_book_sanity_tol(tr_px, day_start, cfg, bb_abs, ba_abs, valid)

    cols = {"grid_ms": grid, "valid": valid,
            "bid_tick": bb_abs.astype(np.int32), "ask_tick": ba_abs.astype(np.int32),
            "n_msg": nmsg, **ta}
    for l in range(L):
        cols[f"bq{l+1}"] = bq[:, l]
        cols[f"aq{l+1}"] = aq[:, l]
        cols[f"ofi{l+1}"] = ofi[:, l]
        if l > 0:
            cols[f"bdx{l+1}"] = bdx[:, l]
            cols[f"adx{l+1}"] = adx[:, l]
    cols["depth"] = pa.FixedSizeListArray.from_arrays(pa.array(depth.ravel()), 2 * K)
    tbl = pa.table(cols).replace_schema_metadata(
        {"tick": str(cfg.tick), "grid_ms": str(cfg.grid_ms), "n_bins": str(K),
         "bin_bps": str(cfg.bin_bps), "n_levels": str(L),
         "layout": "depth = [bid bins near->far | ask bins near->far]"})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(tbl, tmp, compression="zstd", compression_level=6)
    tmp.replace(out_path)                                        # atomic: never a half-written panel
    return dict(date=day, n_rows=b["n_rows"], n_msgs=b["n_msgs"], n_snapshots=b["n_snapshots"],
                snap_rows_median=b["snap_rows_median"], event_types=b["event_types"], n_zero_qty=b["n_zero_qty"],
                n_gaps=b["n_gaps"], invalid_sec=round(inv_sec, 1),
                crossed=crossed_valid, crossed_msgs=int(crossed_msgs),
                snap_mismatch_median=round(float(np.median(clean)), 5) if len(clean) else None,
                snap_mismatch_p90=round(float(np.quantile(clean, 0.9)), 5) if len(clean) else None,
                snaps_bad=int((clean > 0.01).sum()), snaps_checked=int(len(clean)),
                snaps_uncheckable_gap=int((~checkable).sum()),
                valid_frac=round(float(valid.mean()), 5), trade_in_book=round(sanity, 5), trade_in_book_tol=round(sanity_tol, 5), n_bad_trade_price=n_bad_px,
                n_trades=tr.height, n_out_band_rows=b["n_out_band"], mid0=round(float(b["mid0"]), 2), chain_cols=bool(b["chain_cols"]),
                tick=cfg.tick, chain_mode=cfg.chain_mode, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ batch driver
def _job(args):
    inst, day, force_cfg = args
    ins = C.INSTRUMENTS[inst]
    cfg = Cfg(tick=ins.tick, chain_mode=ins.chain_mode, **force_cfg)
    out = C.work_dir(inst, "panel") / f"{day}.parquet"
    try:
        m = process_day(C.raw_path(inst, "orderbook", day), C.raw_path(inst, "trades", day),
                        out, day, cfg)
        m["status"] = "ok"
    except Exception as e:                                       # keep the batch alive
        m = dict(date=day, status="error", error=f"{type(e).__name__}: {e}")
    return inst, m


def pending_days(inst: str, only: list[str] | None = None, settle_s: float = 30.0,
                 force: bool = False, verbose: bool = True) -> list[str]:
    """Raw days that still need a panel. Explains every skip (silence used to look like a hang)."""
    ins = C.INSTRUMENTS[inst]
    out_dir = C.work_dir(inst, "panel")
    ob_dir = C.DATA_ROOT / ins.folder / "orderbook"
    files = sorted(ob_dir.glob("*.parquet"))
    say = print if verbose else (lambda *a, **k: None)
    if not files:
        say(f"no orderbook parquet files found in {ob_dir}  (check config.DATA_ROOT / INSTRUMENTS folder)")
    days, seen = [], set()
    for p in files:
        d = U.date_of(p)
        if only and d not in only:
            continue
        seen.add(d)
        out = out_dir / f"{d}.parquet"
        if out.exists() and not force:
            say(f"  {d}: SKIPPED - panel already exists ({out}). Use --force to rebuild it.")
            continue
        tp = C.raw_path(inst, "trades", d)
        if not tp.exists():
            say(f"  {d}: SKIPPED - trades file missing: {tp}"); continue
        if U.snapshot_presence(p) is False:
            say(f"  {d}: SKIPPED - the order-book file contains NO snapshot rows, so the book cannot be reconstructed (re-download or ignore this day)")
            continue
        bad = [n for n, f in (("orderbook", p), ("trades", tp)) if not U.file_ready(f, settle_s)]
        if bad:
            say(f"  {d}: SKIPPED - {' and '.join(bad)} file looks incomplete or was modified < {settle_s:.0f}s ago "
                f"(still downloading?). Re-run with --settle 0 if the download is finished.")
            continue
        days.append(d)
    for d in (only or []):
        if d not in seen:
            say(f"  {d}: no orderbook file for this date in {ob_dir}")
    return days


def run(inst: str, workers: int = 1, only=None, settle_s: float = 30.0, cfg_over=None, force: bool = False) -> int:
    days = pending_days(inst, only, settle_s, force)
    if not days:
        print("panel: nothing to process.")
        return 0
    print(f"panel: processing {len(days)} day(s) with {workers} worker(s): {days}", flush=True)
    mf = C.work_dir(inst, "panel") / "manifest.jsonl"
    with U.pool(workers) as ex, open(mf, "a") as f:
        for _, m in ex.map(_job, [(inst, d, cfg_over or {}) for d in days]):
            f.write(json.dumps(m) + "\n"); f.flush()
            print(m, flush=True)
    return len(days)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--workers", type=int, default=1, help="each worker needs ~5-10 GB RAM for a 140M-row day")
    ap.add_argument("--days", nargs="*")
    ap.add_argument("--settle", type=float, default=30.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(a.inst, a.workers, a.days, a.settle, force=a.force)
