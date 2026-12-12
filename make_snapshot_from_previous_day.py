"""
make_snapshot_from_previous_day.py - give a day whose snapshot is MISSING or ARRIVES LATE a valid starting book.

A snapshot cannot be invented: it is the full state of the order book at one moment.  But the book at the START of day D is the
book at the END of day D-1, provided the two files are one continuous update-ID stream.  This tool
  1. replays day D-1 (which must contain a snapshot, or have been repaired by this tool already) to its last message,
  2. checks that day D really continues that stream (no missing update IDs in between),
  3. writes the end-of-day book as 'snapshot' rows at the top of day D's file (original kept in _original_no_snapshot/).

    python make_snapshot_from_previous_day.py --venue fut --auto --dry-run            # find every day that needs it, check continuity, write nothing
    python make_snapshot_from_previous_day.py --venue fut --auto                      # repair them all (each day is independent; failures are skipped)
    python make_snapshot_from_previous_day.py --venue fut --day 2026-10-15 --dry-run   # check only
    python make_snapshot_from_previous_day.py --venue fut --day 2026-10-15
    python make_snapshot_from_previous_day.py --venue fut --from-day 2026-10-12 --to-day 2026-10-20   # repair a run of days, in order
A day needs the repair when it has NO snapshot, or its first snapshot is more than --late-minutes (default 10) after the start of the day:
the book is unknown until that snapshot even though updates are present.  The original late snapshot stays in the file and later
re-anchors the replay, which also gives an independent check that the carried-over book was right (snap_mismatch in the panel manifest).
If the check finds a gap, nothing is written: the only remedy is to re-download.  Do NOT start a book from an empty state
("warm start"): unseen resting orders look like missing depth, which is exactly what the vacuum signature measures.
"""
from __future__ import annotations
import argparse, datetime as dt, shutil, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import config as C
import common as U
import process_day as PD


def end_state(prev_path: Path, cfg: PD.Cfg):
    """(levels, last_id, last_time_ms, info) of the book at the end of prev_path; levels = list of (side, price, qty)."""
    b = PD.load_book(prev_path, cfg)
    if b["invalid"] and max(e for _, e in b["invalid"]) >= (1 << 62):
        raise ValueError("the previous day ends inside an unrepaired update-ID gap (no snapshot after the last gap): its final book is unreliable")
    bid, ask, last_id, last_t = PD.final_state(b["nt"], b["s_bid"], b["s_tick"], b["s_qty"], b["s_off"], b["s_id"],
                                               b["u_time"], b["u_fid"], b["u_bid"], b["u_tick"], b["u_qty"], b["reset_at"])
    dec = max(0, int(round(-np.log10(cfg.tick))))
    lv = []
    for side, arr in (("bid", bid), ("ask", ask)):
        for t in np.nonzero(arr > 0)[0]:
            lv.append((side, round(float((t + b["lo_tick"]) * cfg.tick), dec), float(arr[t])))
    bb = max((p for s_, p, _ in lv if s_ == "bid"), default=np.nan)
    ba = min((p for s_, p, _ in lv if s_ == "ask"), default=np.nan)
    info = dict(levels=len(lv), best_bid=bb, best_ask=ba, band_lo_tick=b["lo_tick"], n_snapshots_prev=b["n_snapshots"], n_gaps_prev=b["n_gaps"])
    return lv, int(last_id), int(last_t), info, dec


def continuity(target: Path, last_id: int, chain_mode: str, batch_rows=300_000):
    """Does `target` continue the stream that ended at last_id?  Looks at the first update message with final id > last_id."""
    pf = pq.ParquetFile(target)
    names = pf.schema_arrow.names
    cols = [c for c in ("final_update_id", "first_update_id", "prev_final_update_id") if c in names]
    for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
        f = pc.cast(batch["final_update_id"], pa.int64()).fill_null(-1).to_numpy(zero_copy_only=False)
        m = f > last_id
        if not m.any():
            continue
        i = int(np.nonzero(m)[0][0])
        if chain_mode == "futures":
            if "prev_final_update_id" not in names:
                return None, "target has no prev_final_update_id column; cannot verify"
            pu = int(pc.cast(batch["prev_final_update_id"], pa.int64()).fill_null(-1).to_numpy(zero_copy_only=False)[i])
            return (0 <= pu <= last_id), f"first message after the end state: final id {int(f[i])}, prev_final_update_id {pu}, previous day ended at {last_id}" + ("" if pu <= last_id else f"  -> {pu - last_id} update ids are MISSING")
        fu = int(pc.cast(batch["first_update_id"], pa.int64()).fill_null(-1).to_numpy(zero_copy_only=False)[i])
        return (0 <= fu <= last_id + 1), f"first message after the end state: first id {fu}, previous day ended at {last_id}" + ("" if fu <= last_id + 1 else f"  -> {fu - last_id - 1} update ids are MISSING")
    return False, "no update message with an id above the previous day's last id was found in the target file"


def _cell(v, typ, name, dec):
    if v is None:
        return None
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        if name == "price":
            return f"{v:.{dec}f}"
        if isinstance(v, float):
            return f"{v:.8f}".rstrip("0").rstrip(".")
        return str(v)
    if pa.types.is_integer(typ):
        return int(v)
    if pa.types.is_floating(typ):
        return float(v)
    return v


def snapshot_table(schema: pa.Schema, levels, last_id, last_t, symbol, dec) -> pa.Table:
    n = len(levels)
    vals = {"received_time": [last_t * 1_000_000] * n, "event_time": [last_t] * n, "symbol": [symbol] * n, "event_type": ["snapshot"] * n,
            "final_update_id": [last_id] * n, "last_update_id": [last_id] * n, "side": [l[0] for l in levels], "price": [l[1] for l in levels], "quantity": [l[2] for l in levels]}
    cols = []
    for f in schema:
        v = vals.get(f.name)
        cols.append(pa.array([_cell(x, f.type, f.name, dec) for x in v], type=f.type) if v is not None else pa.nulls(n, type=f.type))
    return pa.Table.from_arrays(cols, schema=schema)


def needs_repair(path: Path, day_start: int, late_minutes: float):
    """(needs, reason): no snapshot at all, or the first snapshot is late."""
    t = U.first_snapshot_time_ms(path)
    if t is None:
        return True, "no snapshot rows"
    late = (t - day_start) / 60_000.0
    return (late > late_minutes), f"first snapshot {late:.0f} min after the start of the day"


def repair_day(venue: str, day: str, dry_run=False, force=False, verbose=True, late_minutes=10.0, backup=True, day_start_ms=None):
    ins = C.INSTRUMENTS[venue]
    cfg = PD.Cfg(tick=ins.tick, chain_mode=ins.chain_mode)
    target = C.raw_path(venue, "orderbook", day)
    prev_day = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
    prev = C.raw_path(venue, "orderbook", prev_day)
    say = print if verbose else (lambda *a, **k: None)
    if not target.exists():
        raise SystemExit(f"{target} does not exist")
    ds = day_start_ms if day_start_ms is not None else U.day_start_ms(day)
    need, why = needs_repair(target, ds, late_minutes)
    if not need:
        say(f"[{venue}] {day}: {why} - nothing to do"); return "ok_already"
    say(f"[{venue}] {day}: needs repair ({why})")
    if not prev.exists():
        raise SystemExit(f"previous day {prev_day} is not downloaded for {venue}: cannot build the starting book")
    if U.first_snapshot_row_group(prev) is None:
        raise SystemExit(f"previous day {prev_day} has no snapshot either: repair the days in chronological order (use --from-day/--to-day) or re-download")
    say(f"[{venue}] {day}: replaying {prev_day} to its end ...", flush=True)
    t0 = time.time()
    levels, last_id, last_t, info, dec = end_state(prev, cfg)
    say(f"   end of {prev_day}: {info['levels']:,} price levels, best bid {info['best_bid']} / best ask {info['best_ask']}, last update id {last_id}  ({time.time() - t0:.0f}s)")
    if not (info["best_bid"] < info["best_ask"]):
        raise SystemExit("the reconstructed end-of-day book is crossed: not usable")
    ok, msg = continuity(target, last_id, cfg.chain_mode)
    say(f"   continuity: {'OK' if ok else 'FAILED'} - {msg}")
    if not ok and not force:
        say(f"   -> NOT written. The two days are not one continuous stream; re-download {day}.")
        return "gap"
    if dry_run:
        say("   dry run: nothing written"); return "ok_dry"
    pf = pq.ParquetFile(target)
    first = next(pf.iter_batches(batch_size=1, columns=["symbol"]), None)
    symbol = first["symbol"][0].as_py() if first is not None and "symbol" in pf.schema_arrow.names else "BTCUSDT"
    snap = snapshot_table(pf.schema_arrow, levels, last_id, last_t, symbol, dec)
    tmp = target.with_suffix(".repair.tmp")
    with pq.ParquetWriter(tmp, pf.schema_arrow, compression="zstd") as w:
        w.write_table(snap)
        for i in range(pf.metadata.num_row_groups):
            w.write_table(pf.read_row_group(i))
    new_rows = pq.ParquetFile(tmp).metadata.num_rows
    assert new_rows == pf.metadata.num_rows + snap.num_rows, "row count mismatch after rewrite"
    pf.close()
    if backup:
        keep = target.parent.parent / "_original_no_snapshot" / "orderbook"; keep.mkdir(parents=True, exist_ok=True)
        if (keep / target.name).exists():
            raise FileExistsError(keep / target.name)
        shutil.copy2(target, keep / target.name)
        tmp.replace(target)
        say(f"   wrote {snap.num_rows:,} snapshot rows at the top of {target.name}; original kept in {keep}")
    else:
        tmp.replace(target)                                   # new file = snapshot rows + ALL original rows (row count verified above)
        say(f"   wrote {snap.num_rows:,} snapshot rows at the top of {target.name}; original replaced (no backup)")
    assert U.first_snapshot_row_group(target) == 0
    return "repaired"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", required=True); ap.add_argument("--day"); ap.add_argument("--from-day"); ap.add_argument("--to-day")
    ap.add_argument("--auto", action="store_true", help="find every day of the venue that needs the repair")
    ap.add_argument("--late-minutes", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--force", action="store_true", help="write even if continuity could not be verified (not recommended)")
    ap.add_argument("--no-backup", action="store_true", help="replace the original file instead of keeping a copy (saves ~one day of disk per repaired day)")
    a = ap.parse_args()
    if a.day:
        days = [a.day]
    elif a.from_day and a.to_day:
        d0, d1 = dt.date.fromisoformat(a.from_day), dt.date.fromisoformat(a.to_day)
        days = [(d0 + dt.timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]
    elif a.auto:
        import health
        days = sorted(d for d, v in health.raw_days(a.venue).items() if v["ob"] and not d.startswith("BADNAME"))
    else:
        raise SystemExit("give --day, --from-day/--to-day, or --auto")
    results = {}
    t0 = time.time()
    for n, d in enumerate(days, 1):
        try:
            if a.auto:                                                           # cheap pre-check, skip quietly if fine
                ob = C.raw_path(a.venue, "orderbook", d)
                if not ob.exists() or not needs_repair(ob, U.day_start_ms(d), a.late_minutes)[0]:
                    results[d] = "ok_already"; continue
            print(f"\n[{n}/{len(days)}] ({(time.time() - t0) / 60:.0f} min elapsed)")
            r = repair_day(a.venue, d, a.dry_run, a.force, True, a.late_minutes, not a.no_backup)
        except SystemExit as e:
            print(f"[{a.venue}] {d}: {e}"); r = "error"
        results[d] = r                      # each day depends only on the previous day's FILE, so one failure does not block the others
    cnt = {}
    for r in results.values():
        cnt[r] = cnt.get(r, 0) + 1
    print("\nSUMMARY:", cnt)
    for label, key in (("could NOT be repaired (id gap between days)", "gap"), ("errors", "error")):
        bad = [d for d, r in results.items() if r == key]
        if bad:
            print(f"  {label}: {', '.join(bad)}")
    if a.dry_run:
        print("  dry run: nothing was written")


if __name__ == "__main__":
    main()
