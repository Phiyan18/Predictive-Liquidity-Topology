"""
One entry point.  Everything is incremental + resumable: only missing outputs are (re)built.

  python run_pipeline.py oneday --day 2026-10-14        # ALL phases on one day, results stored in reports/runs/<run>/
  python run_pipeline.py report                         # roll-up of every day + run into reports/summary.md
  python run_pipeline.py splits                         # which downloaded day is dev / val / locked test
  python run_pipeline.py viz --day 2026-10-14           # charts + one-page HTML dashboard (reports/dashboard_<day>.html)
  python run_pipeline.py paper                          # research-paper tables + figures (csv / LaTeX / HTML) in reports/paper/
  python run_pipeline.py status                         # what exists for each day
  python run_pipeline.py inspect --day 2026-10-14       # Phase 1: verify schema assumptions
  python run_pipeline.py all --workers 4                # panel -> features -> targets -> tda for every ready day
  python run_pipeline.py all --workers 4 --watch        # keep going while the downloader adds days
  python run_pipeline.py eval --horizon 10              # Phase 8 ablation (dev+val days only)
  python run_pipeline.py mechanism                      # Phase 7
  python run_pipeline.py sim                            # Phase 10
  python run_pipeline.py eval --final                   # ONE-TIME locked test run (also mechanism/sim --final)
"""
from __future__ import annotations
import argparse, time
import json
from pathlib import Path
import polars as pl
import pyarrow.parquet as pq
import config as C
import common as U
import process_day as PD
import features as FE
import targets as TG
import tda_features as TD


def status(inst: str):
    rows = []
    raw_ob = {U.date_of(p): p for p in (C.DATA_ROOT / C.INSTRUMENTS[inst].folder / "orderbook").glob("*.parquet")}
    raw_tr = {U.date_of(p): p for p in (C.DATA_ROOT / C.INSTRUMENTS[inst].folder / "trades").glob("*.parquet")}
    days = sorted(set(raw_ob) | set(raw_tr) | {p.stem for p in C.work_dir(inst, "panel").glob("*.parquet")})
    for d in days:
        rows.append(dict(day=d, split=C.split_of(d),
                         raw=("ob+tr" if d in raw_ob and d in raw_tr else "partial"),
                         panel=(C.work_dir(inst, "panel") / f"{d}.parquet").exists(),
                         features=(C.work_dir(inst, "features") / f"{d}.parquet").exists(),
                         targets=(C.work_dir(inst, "targets") / f"{d}.parquet").exists(),
                         tda=(C.work_dir(inst, "tda") / f"{d}.parquet").exists()))
    pl.Config.set_tbl_rows(200)
    print(pl.DataFrame(rows) if rows else "no raw days found under " + str(C.DATA_ROOT / C.INSTRUMENTS[inst].folder))
    print(f"\nwindow: {C.all_days()[0]} .. {C.all_days()[-1]}  ({C.N_DAYS} days);  found {len(days)}")
    mf = C.work_dir(inst, "panel") / "manifest.jsonl"
    errs = [m for m in U.read_manifest(mf) if m.get("status") == "error"]
    if errs:
        print("\nPANEL ERRORS (all runs, newest last):"); [print(" ", e) for e in errs[-5:]]
    last = U.latest_manifest(mf)
    legacy = [d for d, m in last.items() if "invalid_sec" not in m or "snaps_bad" not in m]
    if legacy:
        print(f"\nLEGACY manifest entries from an older version of the code for: {legacy}\n"
              f"  -> rebuild with:  python run_pipeline.py panel --days {' '.join(legacy)} --force")
    bad = []
    for d, m in sorted(last.items()):
        if d in legacy:
            continue
        tib = m.get("trade_in_book_tol") if m.get("trade_in_book_tol") is not None else m.get("trade_in_book")
        if (m.get("crossed") or 0) / (86_400_000 / C.PROTO.grid_ms) > C.GATES["crossed_frac_fail"] or m.get("snaps_bad") or (tib is not None and tib < C.GATES["trade_in_book_warn"]) or (m.get("valid_frac") or 0) < C.GATES["valid_frac_warn"]:
            bad.append(m)
    if bad:
        print("\nDAYS NEEDING A LOOK (crossed books / snapshot mismatches / trades outside book / low valid fraction):")
        for m in bad:
            print(" ", {k: m.get(k) for k in ("date", "n_gaps", "invalid_sec", "crossed", "snaps_bad", "snap_mismatch_median", "trade_in_book", "valid_frac")})
    elif last and not legacy:
        print("\nall processed days pass the data-quality gates.")


def process_all(inst: str, workers: int, settle: float, day_ms=None, panel_workers: int = 1, force: bool = False):
    over = {"day_ms": day_ms} if day_ms else None
    n = PD.run(inst, panel_workers, settle_s=settle, cfg_over=over, force=force)      # raw days are huge: ONE at a time
    n += FE.run(inst, workers)
    n += TG.run(inst, workers)
    n += TD.run(inst, workers)
    return n


GATES = [("snap_mismatch_median", lambda v: v is None or v <= 0.001, "<= 0.001 (replayed book == snapshots)"),
         ("snaps_bad", lambda v: v is not None and v <= 2, "<= 2"),
         ("crossed", lambda v: v is not None and v / (86_400_000 / C.PROTO.grid_ms) <= C.GATES["crossed_frac_fail"], f"<= {C.GATES['crossed_frac_fail']:.1%} of steps"),
         ("trade_in_book_tol", lambda v: v is not None and v >= C.GATES["trade_in_book_fail"], f">= {C.GATES['trade_in_book_fail']} (trades inside the book, +-200 ms)"),
         ("valid_frac", lambda v: v is not None and v >= C.GATES["valid_frac_warn"], f">= {C.GATES['valid_frac_warn']} of the day usable")]


def check_gates(inst: str, day: str):
    m = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl").get(day)
    if m is None:
        return None, False
    ok_all = True
    rows = []
    for k, fn, desc in GATES:
        val = m.get(k) if (k != "trade_in_book_tol" or m.get(k) is not None) else m.get("trade_in_book")
        ok = bool(fn(val))
        ok_all &= ok
        rows.append(dict(check=k, value=val, need=desc, result="PASS" if ok else "FAIL"))
    return pl.DataFrame(rows), ok_all


def truncate_panel(inst: str, tag: str, day: str, hours: float):
    """Copy the first `hours` of a day's panel into a separate namespace (fast end-to-end smoke test)."""
    n = int(hours * 3_600_000 / C.PROTO.grid_ms)
    t = pq.read_table(C.work_dir(inst, "panel") / f"{day}.parquet").slice(0, n)
    pq.write_table(t, C.work_dir(tag, "panel") / f"{day}.parquet", compression="zstd")
    return n


def oneday(inst, day, hours=None, workers=2, force=False, ignore_gates=False, day_ms=None, seeds=3, horizon=10, as_dev=False):
    """Every phase on ONE day.  Stages: panel -> gates -> features -> targets -> tda -> eval -> mechanism -> sim.
    Results of each stage are stored under reports/runs/<timestamp>_oneday_<day>/ ."""
    import evaluate, mechanism, sim
    from results_store import RunStore
    if C.split_of(day) == "test":
        if not as_dev:
            print(f"{day} is in the LOCKED TEST range of config.py ({C.split_of(day)}).\n"
                  f"  Options:\n"
                  f"   1) run `python run_pipeline.py splits` and fix LAST_DAY / N_DAYS in config.py so the window matches the 100 days you are downloading;\n"
                  f"   2) for a pure PIPELINE smoke test add --as-dev  (this day is then treated as dev in this run, and you must not use it as final test evidence).")
            return
        C.SPLIT_OVERRIDE[day] = "dev"
        print(f"NOTE: {day} treated as DEV for this smoke test (--as-dev).")
    rs = RunStore(f"oneday_{day}")
    if as_dev:
        rs.note(f"--as-dev: {day} was in the locked test range but was used as dev for this smoke test; do not count it as untouched test data")
    over = {"day_ms": day_ms} if day_ms else None
    with rs.stage("1_panel") as st:
        PD.run(inst, 1, [day], 0.0 if day_ms else 30.0, over, force)
    gates, ok = check_gates(inst, day)
    with rs.stage("2_gates") as st:
        if gates is None:
            print("no panel manifest entry for this day (panel stage failed or was skipped without a record)."); ok = False
        else:
            print(gates)
        print("GATES:", "ALL PASS" if ok else "FAILED")
    if not ok and not ignore_gates:
        rs.note("stopped at gates: the replayed book is not trustworthy for this day - send the manifest line / inspect output")
        rs.write_summary(f"One-day run {day}: STOPPED at data gates")
        return
    tag = inst
    if hours:
        tag = f"{inst}_1d"
        with rs.stage("2b_truncate") as st:
            print("first %.1f h only -> %d grid steps" % (hours, truncate_panel(inst, tag, day, hours)))
        rs.note(f"smoke test on the first {hours} h only (namespace '{tag}')")
    with rs.stage("3_features"):
        FE.run(tag, workers)
    with rs.stage("4_targets"):
        TG.run(tag, workers)
    with rs.stage("5_tda"):
        TD.run(tag, workers)                                  # one day + workers>1  => split over time chunks
    with rs.stage("6_eval"):
        evaluate.run(tag, horizon, "big", 3, False, 1, rs.dir, seeds=seeds, drop_groups=True)
    with rs.stage("7_mechanism"):
        mechanism.run(tag, horizon, False, rs.dir)
    with rs.stage("8_sim"):
        sim.run(tag, horizon, False, out_dir=rs.dir)
    rs.note("ONE-DAY RESULTS ARE A PIPELINE TEST, NOT RESEARCH EVIDENCE (single day, single regime, ~10 sweeps). "
            "Use them only to check that every stage runs and the numbers are sane.")
    rs.write_summary(f"One-day run {day}", extra="## Data gates\n\n" + (str(gates) if gates is not None else "n/a"))


def splits(inst: str):
    """Show the 100-day window, the three ranges, and where every downloaded day falls."""
    days = C.all_days()
    n_dev = int(round(C.SPLIT_FRACTIONS[0] * C.N_DAYS)); n_val = int(round(C.SPLIT_FRACTIONS[1] * C.N_DAYS))
    rng = {"dev": (days[0], days[n_dev - 1]), "val": (days[n_dev], days[n_dev + n_val - 1]), "test": (days[n_dev + n_val], days[-1])}
    print(f"config.py window: LAST_DAY={C.LAST_DAY}  N_DAYS={C.N_DAYS}  ->  {days[0]} .. {days[-1]}")
    for k, (a, b) in rng.items():
        print(f"   {k:5s}: {a} .. {b}")
    raw = sorted(U.date_of(p) for p in (C.DATA_ROOT / C.INSTRUMENTS[inst].folder / "orderbook").glob("*.parquet"))
    print(f"\nyour downloaded days ({len(raw)}):")
    for d in raw:
        print(f"   {d}  ->  {C.split_of(d)}" + ("   (manual override)" if d in C.SPLIT_OVERRIDE else ""))
    if raw and all(C.split_of(d) == "test" for d in raw):
        print("\n!! ALL your downloaded days fall in the locked TEST range - your LAST_DAY is probably set to your last DOWNLOADED day.")
        print("   LAST_DAY must be the last day of the 100-day window you PLAN to download (e.g. yesterday), not the last day you have so far.")
        print("   Fix: edit LAST_DAY in config.py (then `splits` again). If you really downloaded the most recent days first, use --as-dev for smoke tests only.")


def report(inst: str):
    """Roll-up of everything stored so far -> reports/summary.md"""
    lines = [f"# Research status ({inst})", ""]
    last = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    lines += [f"- days with panels: {len(last)} / {C.N_DAYS}",
              f"- stage coverage: " + ", ".join(f"{s}: {len(list(C.work_dir(inst, s).glob('2*.parquet')))}" for s in ("panel", "features", "targets", "tda")),
              f"- usable time: {sum((m.get('valid_frac') or 0) for m in last.values()) * 24:.1f} valid hours over {len(last)} days"]
    if last:
        lines += ["", "## Per-day data quality", "", "| day | split | gaps | invalid s | valid | trade_in_book | snap mismatch | crossed |", "|---|---|---|---|---|---|---|---|"]
        for d in sorted(last):
            m = last[d]
            lines.append(f"| {d} | {C.split_of(d)} | {m.get('n_gaps')} | {m.get('invalid_sec', 'legacy')} | {m.get('valid_frac')} | {m.get('trade_in_book')} | {m.get('snap_mismatch_median')} | {m.get('crossed')} |")
    log = Path(C.REPORTS) / "trials.jsonl"
    n_tr = sum(1 for _ in open(log)) if log.exists() else 0
    lines += ["", f"## Multiple testing", "", f"- evaluation runs logged (trials): {n_tr}  -> Bonferroni alpha = {0.05 / max(n_tr, 1):.4f}"]
    runs = sorted((Path(C.REPORTS) / "runs").glob("*")) if (Path(C.REPORTS) / "runs").exists() else []
    lines += ["", "## Stored runs", ""] + [f"- `{r.name}`" for r in runs[-20:]]
    out = Path(C.REPORTS) / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"\nwritten: {out}")



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "inspect", "panel", "features", "targets", "tda", "all",
                                    "eval", "mechanism", "sim", "oneday", "report", "splits", "viz", "paper"])
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--day")
    ap.add_argument("--days", nargs="*")
    ap.add_argument("--workers", type=int, default=2, help="parallel days for features/targets/tda")
    ap.add_argument("--panel-workers", type=int, default=1, help="parallel days for the raw->panel stage (each needs ~5-10 GB RAM)")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--max-idle", type=int, default=30, help="watch: stop after this many empty polls")
    ap.add_argument("--settle", type=float, default=30.0, help="seconds a file must be unmodified to count as complete")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--target", default="big")
    ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="rebuild panels that already exist")
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--final", action="store_true", help="LOCKED TEST RUN: train/threshold on dev+val, score test days only")
    ap.add_argument("--day-ms", type=int, default=None, help="tests only")
    ap.add_argument("--hours", type=float, default=None, help="oneday: only use the first N hours of the day (fast smoke test)")
    ap.add_argument("--seeds", type=int, default=3, help="oneday/eval: estimation seeds")
    ap.add_argument("--ignore-gates", action="store_true")
    ap.add_argument("--as-dev", action="store_true", help="oneday: treat a test-range day as dev (pipeline smoke test only)")
    ap.add_argument("--start", help="viz: window start HH:MM (UTC)")
    ap.add_argument("--minutes", type=int, default=20, help="viz: window length")
    ap.add_argument("--results", action="store_true", help="viz: also chart the latest stored run")
    ap.add_argument("--drop-groups", action="store_true")
    ap.add_argument("--robustness", action="store_true", help="eval: M2 vs M4 at every horizon")
    ap.add_argument("--robust", action="store_true", help="paper: also run the horizon robustness sweep")
    a = ap.parse_args()

    if a.cmd == "status":
        status(a.inst)
    elif a.cmd == "inspect":
        import inspect_day; inspect_day.main(a.inst, a.day)
    elif a.cmd == "panel":
        PD.run(a.inst, a.panel_workers, a.days, a.settle, {"day_ms": a.day_ms} if a.day_ms else None, a.force)
    elif a.cmd == "features":
        FE.run(a.inst, a.workers)
    elif a.cmd == "targets":
        TG.run(a.inst, a.workers)
    elif a.cmd == "tda":
        TD.run(a.inst, a.workers)
    elif a.cmd == "all":
        idle = 0
        while True:
            n = process_all(a.inst, a.workers, a.settle, a.day_ms, a.panel_workers, a.force)
            print(f"[{time.strftime('%H:%M:%S')}] processed {n} stage-items")
            idle = 0 if n else idle + 1
            if not a.watch or idle >= a.max_idle:
                break
            time.sleep(a.interval)
    elif a.cmd in ("eval", "mechanism", "sim"):
        from results_store import RunStore
        import evaluate, mechanism, sim
        rs = RunStore(f"{a.cmd}_h{a.horizon}{'_FINAL' if a.final else ''}")
        with rs.stage(a.cmd):
            if a.cmd == "eval":
                if a.robustness:
                    evaluate.robustness_horizons(a.inst, a.splits, a.unlock_test, rs.dir)
                else:
                    evaluate.run(a.inst, a.horizon, a.target, a.splits, a.unlock_test, out_dir=rs.dir, final=a.final,
                                 seeds=a.seeds if a.seeds != 3 else 1, drop_groups=a.drop_groups)
            elif a.cmd == "mechanism":
                mechanism.run(a.inst, a.horizon, a.unlock_test, rs.dir, final=a.final)
            else:
                sim.run(a.inst, a.horizon, a.unlock_test, out_dir=rs.dir, final=a.final)
        rs.write_summary(f"{a.cmd} run (horizon {a.horizon} steps)")
    elif a.cmd == "paper":
        import paper_report; paper_report.run(a.inst, a.horizon, a.unlock_test, a.robust)
    elif a.cmd == "oneday":
        oneday(a.inst, a.day, a.hours, a.workers, a.force, a.ignore_gates, a.day_ms, a.seeds, a.horizon, a.as_dev)
    elif a.cmd == "report":
        report(a.inst)
    elif a.cmd == "splits":
        splits(a.inst)
    elif a.cmd == "viz":
        import viz; viz.run(a.inst, a.day, a.start, a.minutes, 3, a.horizon, a.results)
    elif a.cmd == "sim":
        import sim; sim.run(a.inst, a.horizon, a.unlock_test, final=a.final)
