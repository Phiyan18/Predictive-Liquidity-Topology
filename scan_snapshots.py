"""
scan_snapshots.py - which downloaded days can actually be rebuilt?  (reads only the event_type / last_update_id columns)

    python scan_snapshots.py                       # every venue in config.INSTRUMENTS, a spread sample of days
    python scan_snapshots.py --venues fut --all    # every day of one venue
    python scan_snapshots.py --day 2026-10-14      # one specific day (all venues)
    python scan_snapshots.py --move-bad            # move days WITHOUT any snapshot into <venue folder>/_no_snapshot/ (reversible)

Verdicts per day
  OK                            snapshot rows at the start of the file
  OK, snapshot is not the first row   snapshot rows exist further down (handled automatically by the pipeline)
  NO SNAPSHOT                   the file has only update rows: a book cannot be reconstructed -> re-download or ignore the day
A table is written to reports/snapshot_scan_<venue>.csv
"""
from __future__ import annotations
import argparse, shutil, time
from pathlib import Path
import numpy as np
import polars as pl
import config as C
import common as U
import health


def scan_venue(inst: str, all_days: bool, only_day: str | None, sample: int):
    rd = {d: v for d, v in health.raw_days(inst).items() if v["ob"] and not d.startswith("BADNAME")}
    days = sorted(rd)
    if only_day:
        days = [d for d in days if d == only_day]
    elif not all_days and len(days) > sample:
        pick = np.unique(np.linspace(0, len(days) - 1, sample).round().astype(int))      # spread across the whole range
        days = [days[i] for i in pick]
    rows = []
    for d in days:
        t0 = time.time()
        r = U.snapshot_scan(rd[d]["ob"])
        r.update(day=d, seconds=round(time.time() - t0, 1), size_mb=round(rd[d]["ob"].stat().st_size / 1e6))
        rows.append(r)
        print(f"  [{inst}] {d}: {r['verdict']:<55} snapshot rows {r['snapshot_rows']:>9,}  distinct snapshots {r['n_snapshots']:>4}  "
              f"first at row {r['first_snapshot_row']}  ({r['rows']:,} rows, stats={'yes' if r['stats'] else 'NO'}, {r['seconds']}s)", flush=True)
    return rows, rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venues", nargs="*"); ap.add_argument("--all", action="store_true"); ap.add_argument("--day")
    ap.add_argument("--sample", type=int, default=12); ap.add_argument("--move-bad", action="store_true")
    a = ap.parse_args()
    for inst in (a.venues or list(C.INSTRUMENTS)):
        print(f"\n=== {inst}: {C.INSTRUMENTS[inst].folder} ===")
        rows, rd = scan_venue(inst, a.all or a.move_bad, a.day, a.sample)
        if not rows:
            print("  no order-book files found"); continue
        df = pl.DataFrame(rows).select(["day", "verdict", "snapshot_rows", "n_snapshots", "first_snapshot_row", "rows", "row_groups", "stats", "size_mb", "seconds"])
        out = Path(C.REPORTS) / f"snapshot_scan_{inst}.csv"; out.parent.mkdir(parents=True, exist_ok=True); df.write_csv(out)
        bad = df.filter(pl.col("verdict").str.starts_with("NO"))["day"].to_list()
        ok = df.height - len(bad)
        print(f"\n  {ok} of {df.height} scanned day(s) can be rebuilt; {len(bad)} cannot.   table: {out}")
        if bad:
            print("  days WITHOUT snapshot rows: " + ", ".join(bad))
            if a.move_bad:
                for d in bad:
                    for kind, key in (("orderbook", "ob"), ("trades", "tr")):
                        p = rd[d][key]
                        if p is not None:
                            dest = p.parent.parent / "_no_snapshot" / kind; dest.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(p), str(dest / p.name))
                print(f"  moved {len(bad)} day(s) to {C.DATA_ROOT / C.INSTRUMENTS[inst].folder / '_no_snapshot'}  (move them back to undo)")
            else:
                print("  (nothing moved)  Options: re-download those days; or, if the PREVIOUS calendar day has snapshots and the two days are one\n"
                      "   continuous stream, rebuild the starting book:   python make_snapshot_from_previous_day.py --venue " + inst + " --day <day> --dry-run\n"
                      "   (--from-day/--to-day repairs a run of days in order);  or --move-bad here to set the days aside)")
        elif not a.all and not a.day:
            print("  (sample only; add --all to scan every day)")


if __name__ == "__main__":
    main()
