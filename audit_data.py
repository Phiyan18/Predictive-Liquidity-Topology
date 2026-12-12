#!/usr/bin/env python
"""
audit_data.py - ONE file that audits the data, finds every problem and says exactly what is wrong and what to do about it.

    python audit_data.py                          # both venues: inventory + a spread sample of days + the worst days from the pipeline manifests
    python audit_data.py --all --workers 3        # every day (slow: streams every order-book file)
    python audit_data.py --venues fut --days 2026-07-12 2026-07-13
    python audit_data.py --level 1                # instant: inventory, calendar, snapshot presence (file metadata only)
    python audit_data.py --level 2                # + stream each order-book/trades file: snapshots, update-ID chain, gaps, silence, ordering
    python audit_data.py --level 3                # (default) + timing audit of trades against the rebuilt book (needs the panel stage)

What it checks
  ENVIRONMENT   python/packages/RAM/disk, config window and splits                                (via health.py)
  INVENTORY     files per day, pairing, readable parquet, odd sizes, calendar holes, days outside the window
  SNAPSHOTS     presence, position in file, count, cadence, size per snapshot, depth-limited snapshots, days that cannot be rebuilt
  UPDATE-ID CHAIN   gaps (list with times, sizes, how long until a snapshot repaired each), wrong chain rule, periodic gap patterns,
                predicted valid fraction per day and per hour, unrepaired tails
  TIME          ordering, duplicates, silent feed periods, day coverage, receive-vs-event clock offset
  TRADES        id continuity, duplicates, aggressor share, price/size sanity, time order
  BOOK vs TRADES   share of trades inside the rebuilt book under timing tolerances (+-0/100/200/500/1000 ms, $0/$1/$5), by hour,
                side, size, and by time since the last re-anchor -> tells timing skew from a genuinely wrong book
  CROSS-VENUE   overlapping days, clock offsets
Output  reports/data_audit/<timestamp>/
  audit.log (everything, with evidence)   issues.csv (one row per issue: severity, code, day, evidence, ACTION)
  days_<venue>.csv   gaps_<venue>.csv   snapshots_<venue>.csv   timing_<venue>.csv   audit.html (tables + charts)   audit.md (checklist)
Severity  ERROR = unusable / will corrupt results   WARN = usable, look at it   INFO = good to know
"""
from __future__ import annotations
import argparse, base64, datetime as dt, io, json, logging, sys, time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import config as C
import common as U
import health

DAY_MS = 86_400_000
SEV_RANK = {"ERROR": 3, "WARN": 2, "INFO": 1}

# ------------------------------------------------------------------------------------------------------ what to do about each code
ACTIONS = {
    "NO_SNAPSHOT": "The file has only update rows, so the book has no starting state. Re-download the day with the same settings that produced a day with snapshots, "
                   "OR rebuild the start from the previous day: python make_snapshot_from_previous_day.py --venue <v> --day <day> --dry-run (needs the previous day to have a snapshot and no id gap between the days). Never start from an empty book.",
    "LATE_FIRST_SNAPSHOT": "The day's first snapshot arrives hours into the day, so the book is UNKNOWN before it although updates are present. Carry the book over from the previous day: python make_snapshot_from_previous_day.py --venue <v> --auto  (needs the previous day to exist and to be one continuous update-id stream), then rebuild those panels with --force.",
    "BAD_TRADE_PRICE": "Some trades have a null, zero or negative price. The pipeline keeps their volume but excludes them from price statistics (vwap, fill proxies, trade-vs-book). Verify their trade IDs against the source.",
    "ZERO_SIZE_RECORD": "Zero-price, zero-quantity rows are preserved for ID checks and excluded from trade statistics.",
    "SNAPSHOT_NOT_FIRST": "No action: the pipeline finds the snapshot wherever it sits and ignores the stale updates before it.",
    "SNAPSHOT_DEPTH_LIMITED": "After a gap, depth starts with the repairing snapshot and subsequent updates. On a continuous stream, deeper levels survive a limited snapshot.",
    "SNAPSHOT_SPARSE": "Sparse snapshots limit recovery after an ID break. The day table shows actual panel coverage where available. Additional independent snapshots or missing exchange updates are needed to recover a gap.",
    "UNREPAIRED_GAP": "An update-ID gap occurred and no later snapshot repaired it: everything after it is unusable. Re-download the end of the day / the next day's start, or accept the shortened day.",
    "LOW_VALID": "Predicted usable share of the day is low (gaps with slow repair). Keep only if you accept partial days; otherwise re-download. Check the hour heatmap for WHEN the data is invalid.",
    "MANY_GAPS": "Hundreds of update-ID gaps = the recorder lost messages repeatedly (network, rate limiting, reconnect loops). Check the downloader/recorder logs for these times; re-download with a more reliable connection.",
    "GAPS": "A few update-ID gaps are normal on a real feed; each invalidates the book until the next snapshot. Nothing to do unless the valid fraction is low.",
    "GAPS_CLUSTERED": "Check whether the concentration on this day recurs across dates before attributing it to a scheduled event.",
    "SLOW_REPAIR": "After updates resume, the book stays invalid until a snapshot covers the missing IDs. See repair_delay_s for this wait and invalid_s for the total interruption.",
    "WRONG_CHAIN_RULE": "The configured update-ID rule (futures vs spot) does not match this venue's data. Set chain_mode in config.INSTRUMENTS (or run run_all.py --auto-config) and re-run the panel stage with --force.",
    "CHAIN_UNRELIABLE": "Neither chain rule fits: update ids in this file are not a clean continuous stream. Inspect first_update_id/final_update_id/prev_final_update_id of consecutive rows; the gap detection for this venue is unreliable.",
    "ORDER_VIOLATION": "Update ids are not in increasing order in the file. The pipeline sorts them (extra memory) but the recorder may have mixed streams; check the source.",
    "DUPLICATE_MESSAGES": "The same update id appears more than once. Duplicates are harmless for absolute quantities but indicate overlapping downloads; deduplicate the files if possible.",
    "TIME_DISORDER": "Event times go backwards between consecutive updates. Usually harmless (pipeline orders by update id) but check for mixed sources.",
    "FEED_SILENCE": "The feed was silent for a long time (outage). The book is stale during it. After 60 seconds without updates the panel masks the book until updates resume; ID gaps additionally require a fresh snapshot.",
    "INCOMPLETE_DAY": "The file does not cover the whole UTC day. The missing part is unusable; check the download range / day boundaries.",
    "NEGATIVE_QTY": "Negative quantities: the file is corrupt or the format is not what the pipeline assumes. Do not use until understood.",
    "BAD_PRICE": "Non-positive prices found: corrupt rows. Do not use until understood.",
    "NO_ZERO_QTY": "No zero-quantity updates: level removal semantics unclear; the replayed book will accumulate stale levels. Check how removals are encoded.",
    "CLOCK_OFFSET": "Large receive-minus-event time offset or spread. Use exchange event_time (the pipeline does); do not align venues on receive time.",
    "TRADE_ID_GAPS": "Trade ids are not consecutive: trades are missing (or the id is not a sequence). Volume-based features for this day are biased low.",
    "TRADE_DUPLICATES": "Duplicate trade ids: trades are counted twice. Deduplicate the trades file.",
    "TRADE_DISORDER": "Trade times go backwards. Usually harmless.",
    "AGGRESSOR_SKEW": "The seller/buyer-aggressor split is extreme: check the meaning of is_buyer_maker for this venue.",
    "TRADES_OUTSIDE_BOOK": "Too many trades print outside the rebuilt book even with timing tolerance: the replayed book (or the trades file) is wrong for this day. Check snapshot agreement and the chain rule first.",
    "TRADES_TIMING_SKEW": "Trades look 'outside the book' only because the two streams are not time-aligned at 100 ms (batching/latency). The tolerant metric (+-200 ms, $1) is the right one; no data fault.",
    "TRADES_STALE_AFTER_REPAIR": "Trades are mostly outside the book in the first seconds after each re-anchoring: the book is not settled right after a snapshot. Consider discarding the first 5-30 s after each repair.",
    "MANIFEST_MISMATCH": "Measured coverage also excludes crossed books. Check the manifest and panel settings. Rebuild: python run_pipeline.py panel --days <day> --force.",
    "CALENDAR_HOLE": "Calendar days are missing between downloaded days. Re-run the downloader for them (cross-venue analysis needs overlapping days).",
    "OUTSIDE_WINDOW": "Downloaded days fall outside the config window and are labelled 'outside'. Set LAST_DAY and N_DAYS in config.py to cover the data (the preflight prints the exact lines).",
    "ENVIRONMENT": "See the check text.",
    "UNIFORM_ARTEFACT": "The same shortfall appears on (nearly) every day with almost identical size - that pattern points to a measurement artefact (timing/tolerance), not to bad data.",
    "VENUE_OVERLAP": "Few days exist in both venues; cross-venue results need overlapping days.",
}


@dataclass
class Issue:
    venue: str
    day: str
    severity: str
    category: str
    code: str
    message: str
    evidence: str
    action: str


def mk(venue, day, sev, cat, code, msg, evidence=""):
    return Issue(venue, day, sev, cat, code, msg, evidence, ACTIONS.get(code, ""))


# ------------------------------------------------------------------------------------------------------ logging
def setup_log(path: Path, quiet=False):
    log = logging.getLogger("audit")
    log.handlers.clear(); log.setLevel(logging.DEBUG); log.propagate = False
    fh = logging.FileHandler(path, mode="w", encoding="utf-8"); fh.setLevel(logging.DEBUG); fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    ch = logging.StreamHandler(sys.stdout); ch.setLevel(logging.WARNING if quiet else logging.INFO); ch.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh); log.addHandler(ch)
    return log


# ------------------------------------------------------------------------------------------------------ streaming scan: order book
def _num(col, dtype):
    return pc.cast(col, dtype).fill_null(-1 if pa.types.is_integer(dtype) else 0).to_numpy(zero_copy_only=False)


def _lower(col):
    return pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(col, pa.string())))


def scan_book(path: Path, chain_mode: str, day_start: int, day_ms: int, batch_rows: int = 1_000_000) -> dict:
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    want = [c for c in ("event_time", "event_type", "first_update_id", "final_update_id", "prev_final_update_id", "last_update_id", "side", "price", "quantity", "received_time") if c in names]
    i64, f64 = pa.int64(), pa.float64()
    ev, snaps = Counter(), {}
    mf, mpu, mfu, mt = [], [], [], []
    carry, off = None, 0
    neg = zero_upd = nonpos = n_upd = 0
    offs, hours_msg = [], np.zeros(24, np.int64)
    for batch in pf.iter_batches(batch_size=batch_rows, columns=want):
        n = batch.num_rows
        evc = _lower(batch["event_type"])
        for k, v in zip(*[x.to_pylist() for x in pc.value_counts(evc).flatten()]):
            ev[k] += v
        is_snap = pc.equal(evc, "snapshot").to_numpy(zero_copy_only=False)
        et = _num(batch["event_time"], i64) if "event_time" in names else np.zeros(n, np.int64)
        price = _num(batch["price"], f64) if "price" in names else np.ones(n)
        qty = _num(batch["quantity"], f64) if "quantity" in names else np.ones(n)
        neg += int((qty < 0).sum()); nonpos += int((price <= 0).sum())
        if is_snap.any():
            lid = _num(batch["last_update_id"], i64)[is_snap] if "last_update_id" in names else np.zeros(int(is_snap.sum()), np.int64)
            sp, se = price[is_snap], et[is_snap]
            sb = pc.equal(_lower(batch["side"]), "bid").to_numpy(zero_copy_only=False)[is_snap] if "side" in names else np.ones(len(sp), bool)
            pos = np.nonzero(is_snap)[0]
            for u in np.unique(lid):
                m = lid == u
                d = snaps.setdefault(int(u), dict(id=int(u), rows=0, t=int(se[m][0]), first_row=int(off + pos[m][0]), minpx=np.inf, maxpx=-np.inf, bid_rows=0, ask_rows=0))
                d["rows"] += int(m.sum()); d["minpx"] = min(d["minpx"], float(sp[m].min())); d["maxpx"] = max(d["maxpx"], float(sp[m].max()))
                d["bid_rows"] += int(sb[m].sum()); d["ask_rows"] += int((~sb[m]).sum())
        ns = ~is_snap
        if ns.any():
            fid = _num(batch["final_update_id"], i64)[ns]
            start = np.ones(len(fid), bool); start[1:] = fid[1:] != fid[:-1]
            if carry is not None and fid[0] == carry:
                start[0] = False
            carry = int(fid[-1]); si = np.nonzero(start)[0]
            mf.append(fid[si]); mt.append(et[ns][si])
            mpu.append(_num(batch["prev_final_update_id"], i64)[ns][si] if "prev_final_update_id" in names else np.full(len(si), -1, np.int64))
            mfu.append(_num(batch["first_update_id"], i64)[ns][si] if "first_update_id" in names else np.full(len(si), -1, np.int64))
            n_upd += int(ns.sum()); zero_upd += int((qty[ns] == 0).sum())
            hours_msg += np.bincount(((et[ns][si] // 3_600_000) % 24).astype(np.int64), minlength=24)
            if "received_time" in names:
                offs.append(_num(batch["received_time"], i64)[ns][::997].astype(np.float64) / 1e6 - et[ns][::997])
        off += n
    mf = np.concatenate(mf) if mf else np.zeros(0, np.int64); mpu = np.concatenate(mpu) if mpu else mf.copy(); mfu = np.concatenate(mfu) if mfu else mf.copy(); mt = np.concatenate(mt) if mt else mf.copy()
    sl = sorted(snaps.values(), key=lambda d: d["id"])
    s_id = np.array([d["id"] for d in sl], np.int64); s_time = np.array([d["t"] for d in sl], np.int64)
    res = dict(rows=pf.metadata.num_rows, row_groups=pf.metadata.num_row_groups, columns={f.name: str(f.type) for f in pf.schema_arrow}, event_types=dict(ev),
               snapshots=sl, n_snapshots=len(sl), n_update_rows=n_upd, n_messages=len(mf), neg_qty=neg, nonpos_price=nonpos, zero_qty_updates=zero_upd, hours_msg=hours_msg.tolist())
    if len(sl):
        res["first_snapshot_row"] = min(d["first_row"] for d in sl)
        sp_ = np.diff(np.sort(s_time)) / 1000.0
        res.update(snap_spacing_median_s=float(np.median(sp_)) if len(sp_) else None, snap_spacing_max_s=float(sp_.max()) if len(sp_) else None,
                   snap_rows_first=sl[0]["rows"], snap_rows_median=int(np.median([d["rows"] for d in sl])), snap_rows_min=min(d["rows"] for d in sl))
    # ordering / duplicates / silence / coverage / offsets
    res["fid_decreases"] = int((np.diff(mf) < 0).sum()) if len(mf) > 1 else 0
    res["dup_messages"] = int(len(mf) - len(np.unique(mf))) if len(mf) else 0
    res["time_decreases"] = int((np.diff(mt) < 0).sum()) if len(mt) > 1 else 0
    if len(mt):
        ts = np.sort(mt); d = np.diff(ts)
        top = np.argsort(-d)[:5]
        res["silences"] = [dict(start_ms=int(ts[i]), seconds=float(d[i] / 1000.0)) for i in top if d[i] > 0]
        res["first_msg_ms"], res["last_msg_ms"] = int(ts[0]), int(ts[-1])
    if offs:
        o = np.concatenate(offs); res.update(offset_p5=float(np.percentile(o, 5)), offset_p50=float(np.percentile(o, 50)), offset_p95=float(np.percentile(o, 95)))
    # ---- update-id chain under BOTH rules, gaps under the configured rule
    s0 = int(s_id[0]) if len(s_id) else None
    keep = mf > s0 if s0 is not None else np.ones(len(mf), bool)
    mf2, mpu2, mfu2, mt2 = mf[keep], mpu[keep], mfu[keep], mt[keep]
    gaps = []
    if len(mf2) > 1:
        prev_f = np.concatenate([[-1], mf2[:-1]]); prev_t = np.concatenate([[-1], mt2[:-1]])
        bad_f = (mpu2 != prev_f) & (mpu2 >= 0); bad_s = (mfu2 != prev_f + 1) & (mfu2 >= 0)
        bad_f[0] = bad_s[0] = False
        res["breaks_futures_rule"] = float(bad_f.mean()); res["breaks_spot_rule"] = float(bad_s.mean())
        bad = bad_f if chain_mode == "futures" else bad_s
        need = mpu2 if chain_mode == "futures" else mfu2 - 1
        missing = (mpu2 - prev_f) if chain_mode == "futures" else (mfu2 - prev_f - 1)
        gi = np.nonzero(bad)[0]
        j = np.searchsorted(s_id, need[gi], side="left") if len(s_id) else np.zeros(len(gi), int)
        for g, jj in zip(gi, j):
            rep = int(s_time[jj]) if jj < len(s_id) else None
            repair_delay_s = None if rep is None else max(0, rep - int(mt2[g])) / 1000.0
            gaps.append(dict(repair_delay_s=repair_delay_s, prev_t=int(prev_t[g]), t=int(mt2[g]), missing_ids=int(missing[g]), repair_t=rep, invalid_s=(((rep if rep else day_start + day_ms) - int(prev_t[g])) / 1000.0)))
    res["gaps"] = gaps
    # ---- invalid intervals -> predicted valid fraction and invalid seconds per hour
    day_end = day_start + day_ms
    iv = [(max(g["prev_t"], day_start), min(g["repair_t"] if g["repair_t"] else day_end, day_end)) for g in gaps]
    for i in np.flatnonzero(np.diff(mt2) > 60_000):
        iv.append((max(day_start, int(mt2[i]) + 60_000), min(day_end, int(mt2[i+1]))))
    if len(s_id) == 0:
        iv = [(day_start, day_end)]
    elif s_time[0] > day_start:
        iv.append((day_start, min(int(s_time[0]), day_end)))
    iv = sorted((a, b) for a, b in iv if b > a)
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    inv_hour = np.zeros(24)
    for a, b in merged:
        for h in range(24):
            h0 = day_start + h * 3_600_000
            inv_hour[h] += max(0, min(b, h0 + 3_600_000) - max(a, h0)) / 1000.0
    inv_total = sum(b - a for a, b in merged)
    res["predicted_valid_frac"] = float(1 - inv_total / day_ms); res["invalid_hour_s"] = inv_hour.tolist(); res["invalid_intervals"] = len(merged)
    res["longest_invalid_s"] = float(max([(b - a) / 1000.0 for a, b in merged], default=0.0))
    return res


# ------------------------------------------------------------------------------------------------------ streaming scan: trades
def scan_trades(path: Path, day_start: int, day_ms: int) -> dict:
    tf = pq.ParquetFile(path)
    names = tf.schema_arrow.names
    t = pq.read_table(path, columns=[c for c in ("trade_time", "trade_id", "price", "quantity", "is_buyer_maker", "received_time") if c in names])
    out = dict(rows=t.num_rows, columns={f.name: str(f.type) for f in t.schema})
    if "trade_id" in names:
        tid = _num(t["trade_id"], pa.int64())
        out["id_gaps"] = int((np.diff(tid) != 1).sum()); out["id_gap_share"] = float((np.diff(tid) != 1).mean()) if len(tid) > 1 else 0.0
        out["dup_ids"] = int(len(tid) - len(np.unique(tid)))
    tt = _num(t["trade_time"], pa.int64())
    out["time_decreases"] = int((np.diff(tt) < 0).sum()); out["first_ms"], out["last_ms"] = int(tt.min()), int(tt.max())
    pcol = pc.cast(t["price"], pa.float64())
    px, q = pcol.fill_null(0).to_numpy(zero_copy_only=False), _num(t["quantity"], pa.float64())
    null_px = int(pcol.null_count); badmask = (px <= 0)
    zero_size = pc.and_(pc.equal(pcol, 0), pc.equal(pc.cast(t["quantity"], pa.float64()), 0))
    executed = ~pc.fill_null(zero_size, False).to_numpy(zero_copy_only=False)
    out["zero_price_zero_qty"] = int((~executed).sum())
    out.update(price_min=float(px[~badmask].min()) if (~badmask).any() else None, price_max=float(px.max()), null_price=null_px, nonpos_price=int(badmask.sum()) - null_px,
               zero_qty=int((q == 0).sum()), neg_qty=int((q < 0).sum()), qty_median=float(np.median(q)))
    ibm = t["is_buyer_maker"]
    ibm = (pc.equal(_lower(ibm), "true") if not pa.types.is_boolean(ibm.type) else ibm).to_numpy(zero_copy_only=False)
    out["seller_aggressor_share"] = float(ibm[executed].mean()) if executed.any() else float("nan")
    out["trades_per_hour"] = np.bincount(((tt[executed] // 3_600_000) % 24).astype(np.int64), minlength=24).tolist()
    if "received_time" in names:
        o = _num(t["received_time"], pa.int64()).astype(np.float64) / 1e6 - tt
        out.update(offset_p5=float(np.percentile(o, 5)), offset_p50=float(np.percentile(o, 50)), offset_p95=float(np.percentile(o, 95)))
    return out


# ------------------------------------------------------------------------------------------------------ trades vs rebuilt book (needs the panel)
TOLS = (0, 1, 2, 5, 10)
MARGINS = (0.0, 1.0, 5.0)


def trade_timing(venue: str, day: str, tick: float, day_start: int, grid_ms: int) -> dict | None:
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    pp = C.work_dir(venue, "panel") / f"{day}.parquet"
    tp = C.raw_path(venue, "trades", day)
    if not pp.exists() or not tp.exists():
        return None
    P = U.load_panel(pp)
    bb, ba, valid = P["bid_tick"].astype(np.int64), P["ask_tick"].astype(np.int64), P["valid"]
    n = len(bb)
    tr = U.normalize_trades(pl.read_parquet(tp, columns=[c for c in ("trade_time", "price", "quantity", "is_buyer_maker") if c in pq.ParquetFile(tp).schema_arrow.names]))
    k = ((tr["trade_time"].to_numpy() - day_start + grid_ms - 1) // grid_ms).astype(np.int64)
    ok = (k >= 0) & (k < n) & (tr["price"].to_numpy() > 0)
    k = k[ok]; pt = np.rint(tr["price"].to_numpy()[ok] / tick).astype(np.int64)
    qty = tr["quantity"].to_numpy()[ok]; sell = tr["is_buyer_maker"].to_numpy()[ok]
    BIG = 1 << 40
    lo = np.where(valid, bb, BIG); hi = np.where(valid, ba, -BIG)
    res = dict(n_trades=int(len(k)), matrix=[], breakdown={})
    keep_f = {}
    for tol in TOLS:
        lo_f = minimum_filter1d(lo, size=2 * tol + 1, mode="nearest"); hi_f = maximum_filter1d(hi, size=2 * tol + 1, mode="nearest")
        has = lo_f[k] < BIG
        for mg in MARGINS:
            m = int(round(mg / tick))
            inside = (pt >= lo_f[k] - m) & (pt <= hi_f[k] + m)
            res["matrix"].append(dict(tol_ms=tol * grid_ms, margin_usd=mg, inside=float(inside[has].mean()) if has.any() else None, n=int(has.sum())))
            keep_f[(tol, mg)] = (lo_f, hi_f, has, inside)
    lo_f, hi_f, has, inside = keep_f[(2, 1.0)]
    out_m = has & ~inside
    res["share_with_valid_book"] = float(has.mean())
    if out_m.any():
        above = pt[out_m] > hi_f[k][out_m]
        dist_bps = np.where(above, pt[out_m] - hi_f[k][out_m], lo_f[k][out_m] - pt[out_m]) * tick / (pt[out_m] * tick) * 1e4
        res["breakdown"].update(outside_n=int(out_m.sum()), above_ask_share=float(above.mean()), median_distance_bps=float(np.median(dist_bps)), p95_distance_bps=float(np.percentile(dist_bps, 95)))
        hour = ((P["grid_ms"][k] // 3_600_000) % 24).astype(int)
        res["breakdown"]["outside_by_hour"] = [float(out_m[(hour == h) & has].mean()) if ((hour == h) & has).any() else None for h in range(24)]
        res["breakdown"]["outside_rate_seller_aggr"] = float(out_m[has & sell].mean()) if (has & sell).any() else None
        res["breakdown"]["outside_rate_buyer_aggr"] = float(out_m[has & ~sell].mean()) if (has & ~sell).any() else None
        big = qty >= np.quantile(qty, 0.99)
        res["breakdown"]["outside_rate_top1pct_size"] = float(out_m[has & big].mean()) if (has & big).any() else None
    # outside rate by time since the book last became valid (re-anchor effect)
    idx = np.arange(n); start = valid & ~np.r_[False, valid[:-1]]
    last_start = np.maximum.accumulate(np.where(start, idx, 0)); age_s = (idx - last_start)[k] * grid_ms / 1000.0
    buckets = [(0, 5), (5, 30), (30, 300), (300, 1e18)]
    res["breakdown"]["outside_by_age"] = {f"{int(a)}-{int(b) if b < 1e17 else 'inf'}s": (float(out_m[has & (age_s >= a) & (age_s < b)].mean()) if (has & (age_s >= a) & (age_s < b)).any() else None,
                                                                                     int((has & (age_s >= a) & (age_s < b)).sum())) for a, b in buckets}
    return res


# ------------------------------------------------------------------------------------------------------ per-day job (runs in worker processes)
def audit_day(args) -> dict:
    venue, day, level, chain_mode, tick, ob, tr, day_ms = args
    t0 = time.time()
    day_start = U.day_start_ms(day)
    out = dict(venue=venue, day=day, error=None)
    try:
        if level >= 2:
            out["book"] = scan_book(Path(ob), chain_mode, day_start, day_ms)
            out["trades"] = scan_trades(Path(tr), day_start, day_ms)
        if level >= 3:
            out["timing"] = trade_timing(venue, day, tick, day_start, C.PROTO.grid_ms)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------------ turn measurements into issues
def day_issues(venue, day, r, manifest, ins, day_ms) -> list[Issue]:
    I: list[Issue] = []
    G = C.GATES
    if r.get("error"):
        return [mk(venue, day, "ERROR", "file", "ENVIRONMENT", f"audit of this day failed: {r['error']}", r["error"])]
    b, t, tm = r.get("book"), r.get("trades"), r.get("timing")
    day_start = U.day_start_ms(day)
    if b:
        ns = b["n_snapshots"]
        if ns == 0:
            I.append(mk(venue, day, "ERROR", "snapshots", "NO_SNAPSHOT", "the order-book file has no snapshot rows: the book cannot be reconstructed", f"event types present: {b['event_types']}"))
        else:
            first_t = b["snapshots"][0]["t"]
            late_s = (first_t - day_start) / 1000.0
            if late_s > min(600.0, 0.05 * day_ms / 1000.0):
                I.append(mk(venue, day, "WARN", "snapshots", "LATE_FIRST_SNAPSHOT", f"first snapshot at {_hm(first_t)} UTC: the book is unknown for the first {late_s / 3600:.1f} h of the day",
                            f"first snapshot at row {b['first_snapshot_row']:,} of {b['rows']:,} ({b['first_snapshot_row'] / max(b['rows'], 1):.0%} into the file); {b['n_snapshots']} snapshot(s) in total"))
            elif b["first_snapshot_row"] > 0:
                I.append(mk(venue, day, "INFO", "snapshots", "SNAPSHOT_NOT_FIRST", f"first snapshot appears at row {b['first_snapshot_row']:,} (not at the top)", f"{b['first_snapshot_row']:,} of {b['rows']:,} rows"))
            if ns > 1 and b["snap_rows_min"] < 0.5 * b["snap_rows_first"]:
                I.append(mk(venue, day, "INFO", "snapshots", "SNAPSHOT_DEPTH_LIMITED", f"later snapshots are much smaller than the first ({b['snap_rows_min']:,} vs {b['snap_rows_first']:,} rows)", f"median {b['snap_rows_median']:,}"))
            if ns > 1 and b["snap_spacing_max_s"] and b["snap_spacing_max_s"] > 1800:
                I.append(mk(venue, day, "WARN", "snapshots", "SNAPSHOT_SPARSE", f"{ns} snapshots, longest stretch between two is {b['snap_spacing_max_s'] / 60:.0f} min (median {b['snap_spacing_median_s'] / 60:.1f} min)", f"{ns} snapshots in the file"))
            if ns == 1:
                I.append(mk(venue, day, "WARN", "snapshots", "SNAPSHOT_SPARSE", "one snapshot in the file: subsequent gaps require another snapshot for recovery", "n_snapshots = 1"))
        gaps = b["gaps"]
        if gaps:
            unrep = [g for g in gaps if g["repair_t"] is None]
            miss = sum(max(g["missing_ids"], 0) for g in gaps)
            code = "MANY_GAPS" if len(gaps) > G["gaps_warn"] else "GAPS"
            I.append(mk(venue, day, "WARN" if code == "MANY_GAPS" else "INFO", "chain", code, f"{len(gaps)} update-ID gaps ({miss:,} ids missing in total); {b['invalid_intervals']} separate invalid stretches, longest {b['longest_invalid_s']:.0f} s",
                        f"first gap at {_hm(gaps[0]['prev_t'])} UTC, last at {_hm(gaps[-1]['prev_t'])} UTC"))
            if unrep:
                I.append(mk(venue, day, "ERROR", "chain", "UNREPAIRED_GAP", f"{len(unrep)} gap(s) never repaired by a later snapshot; first unrepaired gap at {_hm(unrep[0]['prev_t'])} UTC -> the rest of the day is unusable",
                            f"{sum(g['invalid_s'] for g in unrep) / 3600:.1f} h affected"))
            if len(gaps) >= 10:
                hrs = np.bincount([((g["prev_t"] - day_start) // 3_600_000) % 24 for g in gaps], minlength=24); mins = np.bincount([((g["prev_t"] // 60_000) % 60) // 5 for g in gaps], minlength=12)
                if hrs.max() / len(gaps) > 0.3:
                    I.append(mk(venue, day, "WARN", "chain", "GAPS_CLUSTERED", f"{hrs.max() / len(gaps):.0%} of the gaps fall in hour {int(hrs.argmax()):02d} UTC", f"gaps per hour: {hrs.tolist()}"))
                if mins.max() / len(gaps) > 0.4:
                    I.append(mk(venue, day, "WARN", "chain", "GAPS_CLUSTERED", f"{mins.max() / len(gaps):.0%} of the gaps fall in minutes {int(mins.argmax()) * 5:02d}-{int(mins.argmax()) * 5 + 4:02d} of the hour", f"gaps per 5-min slot of the hour: {mins.tolist()}"))
            delays = [g["repair_delay_s"] for g in gaps if g["repair_t"] is not None]
            if len(delays) >= 3 and np.median(delays) > 300:
                I.append(mk(venue, day, "WARN", "chain", "SLOW_REPAIR", f"median wait for a repairing snapshot after updates resume is {np.median(delays) / 60:.1f} min (p90 {np.percentile(delays, 90) / 60:.1f} min)", f"snapshot spacing median {b.get('snap_spacing_median_s', 0) / 60:.1f} min"))
        pv = b["predicted_valid_frac"]
        if pv < G["valid_frac_fail"]:
            start_h = max(0.0, (b["snapshots"][0]["t"] - day_start) / 3.6e6) if b["snapshots"] else day_ms / 3.6e6
            lost_h = (1 - pv) * day_ms / 3.6e6
            I.append(mk(venue, day, "ERROR", "chain", "LOW_VALID", f"predicted usable share of the day is only {pv:.1%} ({lost_h:.1f} h lost: {min(start_h, lost_h):.1f} h before the first snapshot, {max(lost_h - start_h, 0):.1f} h from update-id gaps)",
                        f"invalid hours: {[round(x / 3600, 2) for x in b['invalid_hour_s']]}"))
        elif pv < G["valid_frac_warn"]:
            I.append(mk(venue, day, "WARN", "chain", "LOW_VALID", f"predicted usable share of the day is {pv:.1%}", f"longest invalid stretch {b['longest_invalid_s'] / 60:.0f} min"))
        bf, bs = b.get("breaks_futures_rule"), b.get("breaks_spot_rule")
        if bf is not None:
            cfg_rate, other = (bf, bs) if ins.chain_mode == "futures" else (bs, bf)
            if cfg_rate > 0.05 and other < 0.01:
                I.append(mk(venue, day, "ERROR", "chain", "WRONG_CHAIN_RULE", f"configured rule '{ins.chain_mode}' breaks on {cfg_rate:.1%} of messages but the other rule on only {other:.2%}", f"futures-rule {bf:.4f}, spot-rule {bs:.4f}"))
            elif cfg_rate > 0.2 and other > 0.2:
                I.append(mk(venue, day, "WARN", "chain", "CHAIN_UNRELIABLE", f"both chain rules break often (futures {bf:.1%}, spot {bs:.1%})", ""))
        if b["fid_decreases"]:
            sev = "ERROR" if b["fid_decreases"] > 0.001 * max(b["n_messages"], 1) else "WARN"
            I.append(mk(venue, day, sev, "order", "ORDER_VIOLATION", f"update ids decrease {b['fid_decreases']:,} times in file order", ""))
        if b["dup_messages"]:
            I.append(mk(venue, day, "WARN", "order", "DUPLICATE_MESSAGES", f"{b['dup_messages']:,} duplicated update ids", ""))
        if b["time_decreases"] > 0.001 * max(b["n_messages"], 1):
            I.append(mk(venue, day, "WARN", "order", "TIME_DISORDER", f"event time goes backwards {b['time_decreases']:,} times", ""))
        for s in b.get("silences", [])[:1]:
            if s["seconds"] > 60:
                I.append(mk(venue, day, "WARN", "feed", "FEED_SILENCE", f"no update for {s['seconds']:.0f} s starting {_hm(s['start_ms'])} UTC", "top silences: " + ", ".join(f"{_hm(x['start_ms'])} ({x['seconds']:.0f}s)" for x in b["silences"][:4])))
        if "first_msg_ms" in b and (b["first_msg_ms"] > day_start + 600_000 or b["last_msg_ms"] < day_start + day_ms - 600_000):
            I.append(mk(venue, day, "WARN", "feed", "INCOMPLETE_DAY", f"messages span {_hm(b['first_msg_ms'])} .. {_hm(b['last_msg_ms'])} UTC, not the full day", ""))
        if b["neg_qty"]:
            I.append(mk(venue, day, "ERROR", "values", "NEGATIVE_QTY", f"{b['neg_qty']:,} negative quantities", ""))
        if b["nonpos_price"]:
            I.append(mk(venue, day, "ERROR", "values", "BAD_PRICE", f"{b['nonpos_price']:,} non-positive prices", ""))
        if b["n_update_rows"] > 1000 and b["zero_qty_updates"] == 0:
            I.append(mk(venue, day, "WARN", "values", "NO_ZERO_QTY", "no zero-quantity updates", ""))
        if "offset_p50" in b and (abs(b["offset_p50"]) > 2000 or (b["offset_p95"] - b["offset_p5"]) > 1000):
            I.append(mk(venue, day, "WARN", "clock", "CLOCK_OFFSET", f"receive-minus-event offset median {b['offset_p50']:.0f} ms, p5..p95 {b['offset_p5']:.0f}..{b['offset_p95']:.0f} ms", ""))
        if manifest and manifest.get("valid_frac") is not None and abs(manifest["valid_frac"] - pv) > 0.01 and ns > 0:
            I.append(mk(venue, day, "WARN", "panel", "MANIFEST_MISMATCH", f"pipeline valid fraction {manifest['valid_frac']:.2f} vs predicted from the files {pv:.2f}", ""))
    if t:
        if t.get("id_gap_share", 0) > 0.001:
            I.append(mk(venue, day, "WARN", "trades", "TRADE_ID_GAPS", f"{t['id_gaps']:,} breaks in the trade-id sequence ({t['id_gap_share']:.2%} of trades)", ""))
        if t.get("dup_ids"):
            I.append(mk(venue, day, "WARN", "trades", "TRADE_DUPLICATES", f"{t['dup_ids']:,} duplicated trade ids", ""))
        if t["time_decreases"] > 0.001 * max(t["rows"], 1):
            I.append(mk(venue, day, "INFO", "trades", "TRADE_DISORDER", f"trade time decreases {t['time_decreases']:,} times", ""))
        if np.isfinite(t["seller_aggressor_share"]) and not 0.2 < t["seller_aggressor_share"] < 0.8:
            I.append(mk(venue, day, "WARN", "trades", "AGGRESSOR_SKEW", f"seller-aggressor share {t['seller_aggressor_share']:.2f}", ""))
        nbad = t.get("null_price", 0) + t.get("nonpos_price", 0)
        empty = t.get("zero_price_zero_qty", 0)
        if empty:
            I.append(mk(venue, day, "INFO", "trades", "ZERO_SIZE_RECORD", f"{empty:,} records have both zero price and zero quantity", "Retained in the raw ID sequence and excluded from panel trade counts, volume and pricing."))
        if nbad > empty:
            I.append(mk(venue, day, "WARN", "trades", "BAD_TRADE_PRICE", f"{nbad-empty:,} other records have missing or non-positive prices", "Inspect affected trade IDs against the source."))
        if t["neg_qty"]:
            I.append(mk(venue, day, "ERROR", "trades", "NEGATIVE_QTY", f"{t['neg_qty']:,} negative trade quantities", ""))
    if tm:
        mx = {(m["tol_ms"], m["margin_usd"]): m["inside"] for m in tm["matrix"]}
        strict, tol = mx.get((0, 0.0)), mx.get((200, 1.0))
        if tol is not None:
            ev_ = f"inside the book: strict same-step {strict:.1%} | +-200 ms & $1 {tol:.1%} | +-1 s & $5 {mx.get((1000, 5.0), float('nan')):.1%}"
            bd = tm["breakdown"]
            if tol < G["trade_in_book_fail"]:
                I.append(mk(venue, day, "ERROR", "trades_vs_book", "TRADES_OUTSIDE_BOOK", f"only {tol:.1%} of trades are inside the rebuilt book even with timing tolerance", ev_ + f"; outside trades are a median {bd.get('median_distance_bps', float('nan')):.1f} bps away"))
            elif tol < G["trade_in_book_warn"]:
                I.append(mk(venue, day, "WARN", "trades_vs_book", "TRADES_OUTSIDE_BOOK", f"{tol:.1%} of trades are inside the rebuilt book with tolerance", ev_))
            elif strict is not None and strict < G["trade_in_book_warn"]:
                I.append(mk(venue, day, "INFO", "trades_vs_book", "TRADES_TIMING_SKEW", f"strict same-step comparison gives {strict:.1%} but {tol:.1%} with +-200 ms tolerance: the two streams are not time-aligned at 100 ms, the data is fine", ev_))
            age = bd.get("outside_by_age", {})
            early, late = age.get("0-5s", (None, 0))[0], age.get("300-infs", age.get("300-inf s", (None, 0)))[0]
            vals = [v[0] for v in age.values() if v[0] is not None]
            if early is not None and vals and early > 0.2 and early > 3 * (np.median(vals[1:]) if len(vals) > 1 else 1):
                I.append(mk(venue, day, "WARN", "trades_vs_book", "TRADES_STALE_AFTER_REPAIR", f"{early:.0%} of trades in the first 5 s after a re-anchor are outside the book (later: {np.median(vals[1:]) if len(vals) > 1 else float('nan'):.1%})", str({k: (None if v[0] is None else round(v[0], 3), v[1]) for k, v in age.items()})))
    return I


def _hm(ms):
    return time.strftime("%H:%M:%S", time.gmtime(ms / 1000.0))


# ------------------------------------------------------------------------------------------------------ main
def select_days(venue, rd, args, manifest):
    days = sorted(d for d, v in rd.items() if v["ob"] and v["tr"] and not d.startswith("BADNAME"))
    if args.days:
        return [d for d in days if d in set(args.days)]
    if args.all or len(days) <= args.sample:
        return days
    pick = {days[i] for i in np.unique(np.linspace(0, len(days) - 1, args.sample).round().astype(int))}
    worst = sorted(((m.get("valid_frac") if m.get("valid_frac") is not None else 1.0, d) for d, m in manifest.items() if d in days))[:4]       # the days the pipeline already found bad
    return sorted(pick | {d for _, d in worst})


def main():
    ap = argparse.ArgumentParser(description="Audit the data: snapshots, update-ID chain, time, trades, trades-vs-book, calendar.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--venues", nargs="*"); ap.add_argument("--days", nargs="*"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--sample", type=int, default=8, help="days per venue when not --all (spread across the range)")
    ap.add_argument("--level", type=int, default=3, choices=[1, 2, 3]); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--day-ms", type=int, default=DAY_MS, help="tests only")
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out) if a.out else Path(C.REPORTS) / "data_audit" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = setup_log(out / "audit.log", a.quiet)
    venues = a.venues or [k for k in C.INSTRUMENTS if health.raw_days(k)]
    issues: list[Issue] = []
    log.info("=" * 100); log.info(f"DATA AUDIT   venues={venues}   level={a.level}   output: {out}"); log.info("=" * 100)

    # ---- 1. environment, config, inventory (health.py)
    log.info("\n[1] ENVIRONMENT / CONFIGURATION / FILE INVENTORY")
    rows = health.preflight(venues)
    for r in rows:
        mark = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[r["status"]]
        log.info(f"{mark} {r['check']:<62} {r['value']}")
        if r["note"]:
            log.debug(f"        -> {r['note']}")
        if r["status"] != "OK":
            code = "CALENDAR_HOLE" if "missing calendar" in r["check"] else "OUTSIDE_WINDOW" if "outside config" in r["check"] else "NO_SNAPSHOT" if "NO snapshot" in r["check"] else "ENVIRONMENT"
            v = next((x for x in venues if f"[{x}]" in r["check"]), "all")
            issues.append(Issue(v, "-", "ERROR" if r["status"] == "FAIL" else "WARN", "environment" if code == "ENVIRONMENT" else "inventory", code, f"{r['check']}: {r['value']}", r["note"], ACTIONS.get(code, "") if code != "ENVIRONMENT" else r["note"]))
    pl.DataFrame(rows).write_csv(out / "preflight.csv")

    all_days, all_gaps, all_snaps, all_timing = {}, {}, {}, {}
    for venue in venues:
        ins = C.INSTRUMENTS[venue]
        rd = health.raw_days(venue)
        manifest = U.latest_manifest(C.work_dir(venue, "panel") / "manifest.jsonl")
        log.info(f"\n[2] SCHEMA / TICK / CHAIN-RULE PROBE: {venue}")
        prows, rec = health.probe_instrument(venue)
        for r in prows:
            mark = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[r["status"]]
            log.info(f"{mark} {r['check']:<62} {r['value']}")
            if r["note"]:
                log.debug(f"        -> {r['note']}")
            if r["status"] == "FAIL":
                issues.append(Issue(venue, "-", "ERROR", "probe", "ENVIRONMENT", f"{r['check']}: {r['value']}", r["note"], r["note"] or "see check"))
        if a.level < 2:
            continue
        days = select_days(venue, rd, a, manifest)
        log.info(f"\n[3] STREAMING AUDIT: {venue}   {len(days)} day(s): {days[0] if days else ''} .. {days[-1] if days else ''}   (workers={a.workers})")
        jobs = [(venue, d, a.level, ins.chain_mode, ins.tick, str(rd[d]["ob"]), str(rd[d]["tr"]), a.day_ms) for d in days]
        results = []
        if a.workers > 1 and len(jobs) > 1:
            with U.pool(a.workers) as ex:
                for r in ex.map(audit_day, jobs):
                    results.append(r); log.info(f"   {venue} {r['day']}: done in {r['seconds']}s" + (f"  ERROR {r['error']}" if r["error"] else ""))
        else:
            for j in jobs:
                r = audit_day(j); results.append(r)
                log.info(f"   {venue} {r['day']}: done in {r['seconds']}s" + (f"  ERROR {r['error']}" if r["error"] else ""))
        drows, grows, srows, trows = [], [], [], []
        for r in results:
            d = r["day"]
            di = day_issues(venue, d, r, manifest.get(d), ins, a.day_ms)
            issues.extend(di)
            b, t, tm = r.get("book"), r.get("trades"), r.get("timing")
            log.info(f"\n--- {venue} {d} ---")
            if b:
                log.info(f"  rows {b['rows']:,}  messages {b['n_messages']:,}  snapshots {b['n_snapshots']}  gaps {len(b['gaps'])}  predicted usable {b['predicted_valid_frac']:.1%}  invalid stretches {b['invalid_intervals']} (longest {b['longest_invalid_s'] / 60:.1f} min)")
                if b["snapshots"]:
                    log.info(f"  snapshots: rows {b['snap_rows_min']:,}..{b['snap_rows_first']:,}, spacing median {((b.get('snap_spacing_median_s') or 0) / 60):.1f} min, max {((b.get('snap_spacing_max_s') or 0) / 60):.1f} min")
                log.debug(f"  event types {b['event_types']}  chain breaks futures-rule {b.get('breaks_futures_rule')}  spot-rule {b.get('breaks_spot_rule')}")
                for g in b["gaps"][:40]:
                    log.debug(f"    gap at {_hm(g['prev_t'])}..{_hm(g['t'])} UTC  missing ids {g['missing_ids']:,}  repaired {('at ' + _hm(g['repair_t'])) if g['repair_t'] else 'NEVER'}  invalid {g['invalid_s']:.0f}s")
                if len(b["gaps"]) > 40:
                    log.debug(f"    ... {len(b['gaps']) - 40} more gaps (see gaps_{venue}.csv)")
                grows += [dict(venue=venue, day=d, **g) for g in b["gaps"]]
                srows += [dict(venue=venue, day=d, **s) for s in b["snapshots"]]
            if t:
                log.info(f"  trades {t['rows']:,}  id gaps {t.get('id_gaps')}  seller-aggressor share {t['seller_aggressor_share']:.2f}")
            if tm:
                for m_ in tm["matrix"]:
                    if m_["margin_usd"] in (0.0, 1.0):
                        log.debug(f"    trades inside book: tol +-{m_['tol_ms']:>4} ms, margin ${m_['margin_usd']:.0f}: {m_['inside'] if m_['inside'] is None else round(m_['inside'], 4)} (n={m_['n']:,})")
                for k_, v_ in tm["breakdown"].items():
                    log.debug(f"    {k_}: {v_}")
                trows += [dict(venue=venue, day=d, **m_) for m_ in tm["matrix"]]
            for i in di:
                log.log(logging.WARNING if i.severity != "INFO" else logging.INFO, f"  [{i.severity}] {i.code}: {i.message}")
                if i.evidence:
                    log.debug(f"        evidence: {i.evidence}")
                log.debug(f"        action  : {i.action}")
            mx = {(m_["tol_ms"], m_["margin_usd"]): m_["inside"] for m_ in (tm["matrix"] if tm else [])}
            drows.append(dict(venue=venue, day=d, split=C.split_of(d), rows=b and b["rows"], messages=b and b["n_messages"], snapshots=b and b["n_snapshots"], gaps=b and len(b["gaps"]),
                              predicted_valid=b and round(b["predicted_valid_frac"], 4), manifest_valid=(manifest.get(d) or {}).get("valid_frac"), longest_invalid_min=b and round(b["longest_invalid_s"] / 60, 2),
                              snap_spacing_median_min=b and b.get("snap_spacing_median_s") and round(b["snap_spacing_median_s"] / 60, 2), trade_records=t and t["rows"], zero_size_records=t and t["zero_price_zero_qty"], trades=t and t["rows"] - t["zero_price_zero_qty"],
                              inside_strict=mx.get((0, 0.0)), inside_tol200_m1=mx.get((200, 1.0)), errors=sum(i.severity == "ERROR" for i in di), warns=sum(i.severity == "WARN" for i in di), seconds=r["seconds"],
                              hours_invalid=b and b["invalid_hour_s"], hours_msgs=b and b["hours_msg"]))
        if drows:
            df = pl.DataFrame(drows, infer_schema_length=None)
            df.drop([c for c in ("hours_invalid", "hours_msgs") if c in df.columns]).write_csv(out / f"days_{venue}.csv")
            all_days[venue] = drows
        if grows: pl.DataFrame(grows, infer_schema_length=None).write_csv(out / f"gaps_{venue}.csv"); all_gaps[venue] = grows
        if srows: pl.DataFrame(srows, infer_schema_length=None).write_csv(out / f"snapshots_{venue}.csv"); all_snaps[venue] = srows
        if trows: pl.DataFrame(trows, infer_schema_length=None).write_csv(out / f"timing_{venue}.csv"); all_timing[venue] = trows
        # ---- patterns across days
        dv = [r for r in drows if r.get("inside_tol200_m1") is not None]
        if len(dv) >= 4:
            s_, t_ = np.array([r["inside_strict"] for r in dv], float), np.array([r["inside_tol200_m1"] for r in dv], float)
            if np.nanmean(s_) < C.GATES["trade_in_book_warn"] and np.nanstd(s_) < 0.02:
                issues.append(mk(venue, "ALL", "INFO", "pattern", "UNIFORM_ARTEFACT", f"strict trades-in-book is {np.nanmean(s_):.1%} +- {np.nanstd(s_):.1%} on every audited day (tolerant: {np.nanmean(t_):.1%})", "uniform across days"))
        miss_valid = [r["day"] for r in drows if r["predicted_valid"] is not None and r["predicted_valid"] < C.GATES["valid_frac_warn"]]
        if miss_valid:
            log.warning(f"\n[{venue}] {len(miss_valid)} of {len(drows)} audited days are predicted below {C.GATES['valid_frac_warn']:.0%} usable: {', '.join(miss_valid[:12])}")

    # ---- cross-venue
    if len(venues) >= 2:
        sets = [{d for d, v in health.raw_days(i).items() if v["ob"] and v["tr"]} for i in venues]
        common = sorted(set.intersection(*sets))
        log.info(f"\n[4] CROSS-VENUE: {len(common)} day(s) exist in all venues")
        if len(common) < 10:
            issues.append(mk("all", "-", "WARN", "cross", "VENUE_OVERLAP", f"only {len(common)} overlapping days", ""))
        for venue in venues:
            offs = [(r["venue"], r["day"]) for r in []]
    # ---- summary
    iss = pl.DataFrame([asdict(i) for i in issues], infer_schema_length=None) if issues else pl.DataFrame({"venue": [], "day": [], "severity": [], "category": [], "code": [], "message": [], "evidence": [], "action": []})
    iss.write_csv(out / "issues.csv")
    log.info("\n" + "=" * 100 + "\nSUMMARY\n" + "=" * 100)
    cnt = Counter(i.severity for i in issues)
    log.info(f"issues: {cnt.get('ERROR', 0)} ERROR, {cnt.get('WARN', 0)} WARN, {cnt.get('INFO', 0)} INFO")
    by_code: dict = {}
    for i in issues:
        by_code.setdefault((i.code, i.venue), []).append(i)
    ranked = sorted(by_code.items(), key=lambda kv: (-max(SEV_RANK[i.severity] for i in kv[1]), -len(kv[1])))
    for (code, v), lst in ranked:
        sev = max((i.severity for i in lst), key=lambda s: SEV_RANK[s])
        days = sorted({i.day for i in lst if i.day not in ("-", "ALL")})
        log.info(f"  [{sev:5s}] {code:<26} venue {v:<5} {len(lst):>3} issue(s)" + (f"  days: {', '.join(days[:6])}{' ...' if len(days) > 6 else ''}" if days else ""))
    log.info("\nACTION CHECKLIST (most serious first)")
    seen = set()
    for (code, v), lst in ranked:
        if code in seen:
            continue
        seen.add(code)
        log.info(f"  * {code}: {ACTIONS.get(code, '')}")
    # ---- charts + html + md
    if not a.no_html:
        try:
            write_html(out, issues, ranked, all_days, all_gaps, all_snaps, all_timing, venues, a)
        except Exception as e:
            log.warning(f"html report skipped: {type(e).__name__}: {e}")
    md = ["# Data audit", "", f"run: {out}", f"issues: {cnt.get('ERROR', 0)} ERROR / {cnt.get('WARN', 0)} WARN / {cnt.get('INFO', 0)} INFO", "", "## Checklist", ""]
    md += [f"- **{code}** - {ACTIONS.get(code, '')}" for code in dict.fromkeys(c for (c, _), _ in ranked)]
    (out / "audit.md").write_text("\n".join(md), encoding="utf-8")
    log.info(f"\nfiles: {out}\n  audit.log (full detail)   issues.csv   audit.html   audit.md   days_*.csv   gaps_*.csv   snapshots_*.csv   timing_*.csv   ({(time.time() - t_start) / 60:.1f} min)")
    return 1 if cnt.get("ERROR", 0) else 0


# ------------------------------------------------------------------------------------------------------ html + charts
def _b64fig(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _table(df: pl.DataFrame, maxrows=400):
    h = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr></thead><tbody>"]
    for row in df.head(maxrows).iter_rows():
        h.append("<tr>" + "".join(f"<td>{'' if v is None else (f'{v:.4g}' if isinstance(v, float) else v)}</td>" for v in row) + "</tr>")
    return "".join(h) + "</tbody></table>"


def write_html(out, issues, ranked, all_days, all_gaps, all_snaps, all_timing, venues, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = []
    cnt = Counter(i.severity for i in issues)
    parts.append(f"<h1>Data audit</h1><p>{cnt.get('ERROR', 0)} ERROR, {cnt.get('WARN', 0)} WARN, {cnt.get('INFO', 0)} INFO. Generated {time.strftime('%Y-%m-%d %H:%M')}.</p>")
    summ = [dict(severity=max((i.severity for i in l), key=lambda s: SEV_RANK[s]), code=c, venue=v, n=len(l), days=", ".join(sorted({i.day for i in l if i.day not in ("-", 'ALL')})[:6]), action=ACTIONS.get(c, "")) for (c, v), l in ranked]
    parts.append("<h2>Issues by type</h2>" + (_table(pl.DataFrame(summ)) if summ else "<p>none</p>"))
    for venue in venues:
        drows = all_days.get(venue)
        if not drows:
            continue
        days = [r["day"] for r in drows]
        parts.append(f"<h2>{venue}</h2>")
        inv = np.array([r["hours_invalid"] for r in drows if r["hours_invalid"] is not None], float) / 3600.0
        msgs = np.array([r["hours_msgs"] for r in drows if r["hours_msgs"] is not None], float)
        if len(inv):
            fig, ax = plt.subplots(1, 2, figsize=(15, max(3, 0.32 * len(days) + 1.5)))
            im = ax[0].imshow(inv, aspect="auto", cmap="Reds", vmin=0, vmax=1); ax[0].set_yticks(range(len(days))); ax[0].set_yticklabels(days, fontsize=7); ax[0].set_xlabel("UTC hour")
            ax[0].set_title("Share of each hour with an INVALID book (red = unusable)"); fig.colorbar(im, ax=ax[0], fraction=0.03)
            im2 = ax[1].imshow(np.log10(msgs + 1), aspect="auto", cmap="viridis"); ax[1].set_yticks(range(len(days))); ax[1].set_yticklabels(days, fontsize=7); ax[1].set_xlabel("UTC hour")
            ax[1].set_title("Update messages per hour (log10; dark = quiet / outage)"); fig.colorbar(im2, ax=ax[1], fraction=0.03)
            parts.append(f"<img src='data:image/png;base64,{_b64fig(fig)}'/><p class='c'>Left: WHEN the data is unusable. Vertical stripes = the same clock hour every day (a scheduled cause). Right: dark cells = the feed was quiet.</p>")
        g = all_gaps.get(venue)
        if g:
            fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
            ax[0].bar(range(24), np.bincount([(((x["prev_t"] // 3_600_000) % 24)) for x in g], minlength=24), color="#d62728"); ax[0].set_title("Gaps by UTC hour"); ax[0].set_xlabel("hour")
            ax[1].bar(range(12), np.bincount([(((x["prev_t"] // 60_000) % 60) // 5) for x in g], minlength=12), color="#ff7f0e"); ax[1].set_title("Gaps by 5-minute slot of the hour"); ax[1].set_xlabel("slot (x5 min)")
            dl = [x["repair_delay_s"] / 60 for x in g if x["repair_t"] is not None]
            if dl: ax[2].hist(np.clip(dl, 0, np.percentile(dl, 99) + 1), bins=40, color="#1f77b4"); ax[2].set_title("Snapshot wait after updates resume"); ax[2].set_xlabel("minutes")
            parts.append(f"<img src='data:image/png;base64,{_b64fig(fig)}'/><p class='c'>Peaks = gaps tied to a time of day or to the top of the hour. Long repair delays = snapshots too sparse.</p>")
        tr = all_timing.get(venue)
        if tr:
            fig, ax = plt.subplots(figsize=(8, 4))
            tdf = pl.DataFrame(tr)
            for mg, col in ((0.0, "#d62728"), (1.0, "#2ca02c"), (5.0, "#1f77b4")):
                s = tdf.filter(pl.col("margin_usd") == mg).group_by("tol_ms").agg(pl.col("inside").mean()).sort("tol_ms")
                ax.plot(s["tol_ms"], s["inside"], "o-", color=col, label=f"price margin ${mg:.0f}")
            ax.set_xlabel("time tolerance (ms)"); ax.set_ylabel("share of trades inside the rebuilt book"); ax.legend(); ax.set_title("Trades vs book: strict -> tolerant")
            parts.append(f"<img src='data:image/png;base64,{_b64fig(fig)}'/><p class='c'>If the curve rises to ~100% with a few hundred ms of tolerance, the shortfall is timing skew between streams, not bad data.</p>")
        parts.append("<h3>Per day</h3>" + _table(pl.DataFrame(drows).drop([c for c in ("hours_invalid", "hours_msgs") if c in pl.DataFrame(drows).columns])))
    parts.append("<h2>All issues</h2>" + _table(pl.DataFrame([asdict(i) for i in issues])) if issues else "")
    css = "body{font-family:Segoe UI,Arial,sans-serif;max-width:1250px;margin:24px auto}table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #ddd;padding:3px 8px;text-align:left}th{background:#f4f7fb}img{max-width:100%}.c{background:#f4f7fb;border-left:4px solid #1f77b4;padding:6px 10px}"
    (out / "audit.html").write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}</body></html>", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
