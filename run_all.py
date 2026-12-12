#!/usr/bin/env python
"""
run_all.py - ONE script for the whole study.

    python run_all.py                       # everything, both venues in config.INSTRUMENTS that have data
    python run_all.py --venues fut spot --workers 3
    python run_all.py --stages health,probe # only some stages (names below)
    python run_all.py --days-limit 5        # quick dry run on the first 5 overlapping days
    python run_all.py --resume <run_name>   # continue an interrupted run (finished evaluation stages are not repeated)
    python run_all.py --final               # ALSO the one-time locked test evaluation (asks for confirmation)

Stages, in order
  health     machine, packages, RAM/disk, config window, file inventory               (blocks on FAIL)
  probe      opens one real day per venue: schema, tick, update-ID chain rule, trades (blocks on FAIL)
  panel      raw order book + trades -> 100 ms as-of panel, snapshot re-anchoring, gap handling
  audit      data audit (audit_data.py): snapshots, update-ID gaps, timing, trades vs book -> issues with evidence and actions
  quality    per-day gates PASS/WARN/FAIL; FAIL days are QUARANTINED (excluded everywhere)
  features   baselines + non-topological shape controls          targets: forward outcomes, markouts
  tda        cubical persistent homology (single venue)
  align      cross-venue lead-lag, price discovery, basis dynamics
  cross      cross-venue features/targets + 3D cubical topology (venue x time x price)
  eval       walk-forward ablation, seeds, drop-one-group, permutation null, horizon robustness, cross-venue ablation
  mechanism  sweep/refill event study, dose-response            sim: quote-pulling vs random control
  charts     dashboards (liquidity map, topology anatomy, ...)
  paper      research-paper tables (csv/LaTeX/HTML) and figures per venue and for the cross-venue study
  report     FULL_REPORT.html: executive summary, health, data quality, results, reproducibility
Everything is resumable: finished per-day outputs are never recomputed.  The locked test days are never touched
unless you pass --final.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import polars as pl

import config as C
import common as U

ALL_STAGES = ["health", "probe", "panel", "audit", "quality", "features", "targets", "tda", "align", "cross", "eval", "mechanism", "sim", "charts", "paper", "report"]
ONCE = {"eval", "mechanism", "sim"}          # evaluation stages log 'trials': do not repeat them silently on --resume


def parse():
    ap = argparse.ArgumentParser(description="Run the whole liquidity-topology study.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--venues", nargs="*", help="instrument keys from config.INSTRUMENTS (default: all that have data)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help="comma list; default = all")
    ap.add_argument("--horizon", type=int, default=10, choices=list(C.PROTO.horizons), help="forecast horizon in grid steps (10 = 1 s)")
    ap.add_argument("--splits", type=int, default=4, help="walk-forward folds")
    ap.add_argument("--seeds", type=int, default=3, help="estimation seeds (average predictions before scoring)")
    ap.add_argument("--null-runs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, min(3, (os.cpu_count() or 2) // 2)), help="parallel days for features/targets/tda")
    ap.add_argument("--panel-workers", type=int, default=1, help="parallel raw days (each needs ~5-10 GB RAM)")
    ap.add_argument("--days-limit", type=int, default=None, help="process only the first N overlapping days (dry run)")
    ap.add_argument("--settle", type=float, default=30.0, help="seconds a file must be unmodified to count as fully downloaded")
    ap.add_argument("--force-panel", action="store_true", help="rebuild existing panels")
    ap.add_argument("--auto-config", action="store_true", help="adopt the tick size / chain rule detected by the probe")
    ap.add_argument("--ignore-health", action="store_true", help="continue despite FAIL lines in health/probe (not recommended)")
    ap.add_argument("--primary-only", action="store_true", help="fit the shape, extrema and full models; skip auxiliary models, drop-group fits and horizon sweep")
    ap.add_argument("--model-threads", type=int, default=2, help="LightGBM threads per model")
    ap.add_argument("--no-robust", action="store_true", help="skip the horizon robustness sweep")
    ap.add_argument("--resume", default=None, help="name of an existing folder under reports/runs/")
    ap.add_argument("--final", action="store_true", help="also run the ONE-TIME locked test evaluation")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--probe-day", default=None)
    ap.add_argument("--day-ms", type=int, default=None, help="tests only")
    return ap.parse_args()


def hr(t):
    print("\n" + "#" * 100 + f"\n# {t}\n" + "#" * 100, flush=True)


def selected_days(venues, limit):
    import health
    if not limit:
        return None
    sets = [set(d for d, v in health.raw_days(i).items() if v["ob"] and v["tr"] and not d.startswith("BADNAME")) for i in venues]
    return sorted(set.intersection(*sets))[:limit]


def pick_days(inst):
    """two days worth charting: the one with the strongest vacuum signature and the most typical one"""
    rows = []
    q = U.load_quarantine(inst)
    for p in sorted(C.work_dir(inst, "tda").glob("*.parquet")):
        if p.stem in q or C.split_of(p.stem) not in ("dev", "val"):
            continue
        d = pl.read_parquet(p, columns=["lo_h0_maxp"])["lo_h0_maxp"].drop_nans().drop_nulls()
        if d.len():
            rows.append((p.stem, float(d.max()), float(d.mean())))
    if not rows:
        return []
    strong = max(rows, key=lambda r: r[1])[0]
    med = float(np.median([r[2] for r in rows]))
    typical = min(rows, key=lambda r: abs(r[2] - med))[0]
    return list(dict.fromkeys([strong, typical]))


# ------------------------------------------------------------------------------------------------ executive summary
def _csv(dirp: Path, pat):
    hit = sorted(Path(dirp).glob(pat)) if Path(dirp).exists() else []
    return pl.read_csv(hit[-1]) if hit else None


def exec_summary(rs, venues, pair):
    import health
    rows = []
    for inst in venues:
        d = rs.dir / inst
        dq = health.day_quality(inst)
        cnt = dict(dq["verdict"].value_counts().iter_rows()) if dq.height and "verdict" in dq.columns else {}
        ab, bt, nl = _csv(d, "ablation_*.csv"), _csv(d, "bootstrap_*.csv"), _csv(d, "null_*.csv")
        r = dict(study=f"{inst}: single venue", days_pass_warn_fail=f"{cnt.get('PASS', 0)}/{cnt.get('WARN', 0)}/{cnt.get('FAIL', 0)}")
        if ab is not None:
            g = lambda m: ab.filter(pl.col("model").str.starts_with(m))["auc"].to_list()
            r.update(AUC_without_topology=(g("M2") or [None])[0], AUC_with_topology=(g("M4") or [None])[0])
            if bt is not None:
                b = bt.filter((pl.col("added").str.starts_with("M4")) & (pl.col("base").str.starts_with("M2")))
                if b.height:
                    lo, hi = b["d_lo95"][0], b["d_hi95"][0]
                    r.update(gain_ci_lo=lo, gain_ci_hi=hi, ci_excludes_zero=("n/a (too few blocks)" if lo is None or not np.isfinite(lo) else bool(lo > 0 or hi < 0)))
            if nl is not None:
                r["permutation_null_AUC"] = nl[nl.columns[1]][0]
        rows.append(r)
    if pair:
        d = rs.dir / "cross"
        ab, bt, nl = _csv(d, "cross_ablation_*.csv"), _csv(d, "cross_bootstrap_*.csv"), _csv(d, "cross_null_*.csv")
        r = dict(study=f"{pair[0]}+{pair[1]}: cross-venue basis dislocation")
        if ab is not None:
            g = lambda m: ab.filter(pl.col("model").str.starts_with(m))["auc"].to_list()
            top = "C4" if g("C4") else "C3"
            r.update(AUC_without_topology=(g("C2") or [None])[0], AUC_with_topology=(g(top) or [None])[0])
            if bt is not None:
                b = bt.filter((pl.col("added").str.starts_with(top)) & (pl.col("base").str.starts_with("C2")))
                if b.height:
                    lo, hi = b["d_lo95"][0], b["d_hi95"][0]
                    r.update(gain_ci_lo=lo, gain_ci_hi=hi, ci_excludes_zero=("n/a (too few blocks)" if lo is None or not np.isfinite(lo) else bool(lo > 0 or hi < 0)))
            if nl is not None:
                r["permutation_null_AUC"] = nl["null_auc"][0]
        rows.append(r)
    return pl.DataFrame(rows, infer_schema_length=None)


# ------------------------------------------------------------------------------------------------ main
def main():
    a = parse()
    t_start = time.time()
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        if s not in ALL_STAGES:
            sys.exit(f"unknown stage '{s}'. valid: {', '.join(ALL_STAGES)}")
    import health, process_day as PD, features as FE, targets as TG, tda_features as TD, tda_cross as TC
    import cross_features as CF, cross_eval as CE, align_venues as AV, evaluate as E, mechanism as MC, sim as SM, viz, paper_report as PR
    if min(a.model_threads, a.seeds, a.null_runs, a.splits) < 1:
        sys.exit("model threads, seeds, null runs and splits must be positive")
    E.PARAMS["n_jobs"] = a.model_threads
    from results_store import RunStore

    venues = a.venues or [k for k in C.INSTRUMENTS if health.raw_days(k)]
    for v in venues:
        if v not in C.INSTRUMENTS:
            sys.exit(f"venue '{v}' is not in config.INSTRUMENTS ({list(C.INSTRUMENTS)})")
    if not venues:
        sys.exit("no venue with data found under " + str(C.DATA_ROOT))
    pair = (venues[0], venues[1]) if len(venues) >= 2 else None
    rs = RunStore("full", a.resume)
    hr(f"LIQUIDITY-TOPOLOGY STUDY   venues={venues}   horizon={a.horizon * C.PROTO.grid_ms / 1000:g}s   run folder: {rs.dir}")
    print(f"config window {C.all_days()[0]} .. {C.all_days()[-1]}   splits dev/val/test = {C.SPLIT_FRACTIONS}   workers={a.workers}  panel-workers={a.panel_workers}")
    print(f"stages: {', '.join(stages)}" + ("   (+ FINAL locked test)" if a.final else ""))
    print(f"to resume this run later:  python run_all.py --resume {rs.dir.name}")
    only_days = selected_days(venues, a.days_limit)
    if only_days is not None:
        print(f"dry run: only these {len(only_days)} days -> {only_days}")
    state = {"preflight": [], "probe": {}, "reports": {}}
    over = {"day_ms": a.day_ms} if a.day_ms else None

    def run_stage(name, fn, critical=False):
        if name not in stages:
            return True
        if rs.resumed and name in ONCE and rs.is_done(name):
            print(f"\n[skip] {name}: already finished in this run (resume)"); return True
        with rs.stage(name) as st:
            fn()
        if not st["ok"] and critical:
            rs.write_summary("Full run - STOPPED", extra=f"Stopped at critical stage **{name}**: {st['error']}")
            print(f"\n!!! STOPPED at stage '{name}': {st['error']}\n    see {rs.dir / (name + '.log')}")
            sys.exit(1)
        return st["ok"]

    # ---------------------------------------------------------------------------- stages
    def s_health():
        rows = health.preflight(venues)
        health.print_rows(rows, "PRE-FLIGHT"); state["preflight"] = rows
        pl.DataFrame(rows).write_csv(rs.dir / "preflight.csv")
        if health.summarize(rows) == "FAIL" and not a.ignore_health:
            raise SystemExit("pre-flight FAILED - fix the [FAIL] lines above (or pass --ignore-health at your own risk)")

    def s_probe():
        overrides = {}
        for inst in venues:
            rows, rec = health.probe_instrument(inst, a.probe_day)
            health.print_rows(rows, f"SCHEMA / DATA PROBE: {inst}")
            state["probe"][inst] = rows
            pl.DataFrame(rows).write_csv(rs.dir / f"probe_{inst}.csv")
            ins = C.INSTRUMENTS[inst]
            fails = [r for r in rows if r["status"] == "FAIL"]
            fix = {}
            if rec.get("chain_mode") and any("chain rule" in r["check"] and r["status"] == "FAIL" for r in rows):
                fix["chain_mode"] = rec["chain_mode"]
            if rec.get("tick") and any("configured tick grid" in r["check"] and r["status"] == "FAIL" for r in rows):
                fix["tick"] = rec["tick"]
            if fix and a.auto_config:
                overrides[inst] = {**{"tick": ins.tick, "chain_mode": ins.chain_mode}, **fix}
                C.INSTRUMENTS[inst] = C.Instrument(ins.name, ins.folder, float(overrides[inst]["tick"]), str(overrides[inst]["chain_mode"]))
                print(f"  --auto-config: {inst} now uses {fix}  (saved to {C.WORK / 'instrument_overrides.json'})")
                fails = [r for r in fails if not ("chain rule" in r["check"] or "configured tick grid" in r["check"])]
            elif fix:
                print(f"  SUGGESTED FIX for {inst}: {fix}  -> edit config.INSTRUMENTS or re-run with --auto-config")
            state.setdefault("fails", []).extend(fails)
        if overrides:
            p = C.WORK / "instrument_overrides.json"; p.parent.mkdir(parents=True, exist_ok=True)
            old = json.loads(p.read_text()) if p.exists() else {}
            old.update(overrides); p.write_text(json.dumps(old, indent=2))
        if state.get("fails") and not a.ignore_health:
            raise SystemExit("data probe FAILED: " + "; ".join(f"{r['check']}: {r['value']}" for r in state["fails"][:4]))

    def s_panel():
        for inst in venues:
            t0 = time.time()
            hr(f"PANEL {inst}")
            n = PD.run(inst, a.panel_workers, only_days, a.settle, over, a.force_panel)
            print(f"[{inst}] panel stage processed {n} day(s) in {(time.time() - t0) / 60:.1f} min")

    def s_audit():
        import subprocess
        out = rs.dir / "audit"
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "audit_data.py"), "--venues", *venues, "--sample", "6", "--level", "3", "--workers", str(max(1, min(a.workers, 2))), "--out", str(out)]
        if a.day_ms:
            cmd += ["--day-ms", str(a.day_ms)]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=False)
        print(f"data audit written to {out}  (audit.log has every issue with evidence and the recommended action)")

    def s_quality():
        usable_total = 0
        for inst in venues:
            dq = health.day_quality(inst)
            if dq.height == 0 or "verdict" not in dq.columns:
                raise SystemExit(f"no processed days for {inst}")
            bad = health.write_quarantine(inst, dq)
            dq.write_csv(rs.dir / f"quality_{inst}.csv")
            cnt = dict(dq["verdict"].value_counts().iter_rows())
            print(f"\n[{inst}] days: PASS {cnt.get('PASS', 0)}  WARN {cnt.get('WARN', 0)}  FAIL {cnt.get('FAIL', 0)}  PENDING {cnt.get('PENDING', 0)}   quarantined: {len(bad)}")
            for r in dq.filter(pl.col("verdict").is_in(["WARN", "FAIL"])).iter_rows(named=True):
                print(f"   {r['verdict']:4s} {r['day']}  {r.get('reason', '')}")
            usable_total += cnt.get("PASS", 0) + cnt.get("WARN", 0)
            if cnt.get("PASS", 0) + cnt.get("WARN", 0) == 0:
                raise SystemExit(f"[{inst}] no day passed the data-quality gates; nothing to analyse. For the detailed diagnosis run:  python audit_data.py --venues {inst} --sample 10   (see audit.log / issues.csv)")
        return usable_total

    def s_features():
        for inst in venues:
            hr(f"FEATURES {inst}"); FE.run(inst, a.workers)

    def s_targets():
        for inst in venues:
            hr(f"TARGETS {inst}"); TG.run(inst, a.workers)

    def s_tda():
        import tda_features as T
        K = C.PROTO.n_bins
        Z = np.log1p(np.random.default_rng(0).lognormal(0, .6, (C.PROTO.window, 2 * K)))
        t0 = time.perf_counter()
        for _ in range(20):
            T.window_features(Z, C.PROTO, None, K)
        ms = (time.perf_counter() - t0) / 20 * 1000
        for inst in venues:
            hr(f"TOPOLOGY {inst}")
            n = len(TD.pending(inst))
            per_day = 86_400_000 / C.PROTO.grid_ms / C.PROTO.stride
            print(f"[{inst}] {n} day(s) pending; ~{ms:.1f} ms/window -> about {n * per_day * ms / 60000 / max(1, a.workers):.0f} min with {a.workers} worker(s)", flush=True)
            TD.run(inst, a.workers)

    def s_align():
        if not pair:
            print("single venue: skipping"); return
        hr(f"ALIGNMENT {pair[0]} vs {pair[1]}")
        T, _ = AV.alignment_table(pair[0], pair[1])
        if T.height:
            print(T.select([c for c in ("day", "best_lag_ms", "peak_corr", "gg_weight_a", "basis_mean_bps", "basis_sd_bps", "basis_halflife_s") if c in T.columns]))
        else:
            print("no alignment rows (need >= 2000 valid steps on overlapping days)")

    def s_cross():
        if not pair:
            print("single venue: skipping"); return
        hr(f"CROSS-VENUE FEATURES {pair}")
        CF.run(pair[0], pair[1], a.workers); TC.run(list(pair), a.workers)

    def s_eval(final=False):
        base = rs.dir / ("final" if final else "")
        for inst in venues:
            d = base / inst; d.mkdir(parents=True, exist_ok=True)
            hr(f"EVALUATION {inst}{' (FINAL TEST)' if final else ''}")
            E.run(inst, a.horizon, "big", a.splits, False, null_runs=a.null_runs, out_dir=d, final=final, seeds=a.seeds, drop_groups=not final and not a.primary_only, primary_only=a.primary_only)
            if not final and not a.no_robust and not a.primary_only:
                try:
                    E.robustness_horizons(inst, a.splits, False, d, seeds=a.seeds)
                except Exception as e:
                    print(f"  robustness skipped: {type(e).__name__}: {e}")
        if pair:
            d = base / "cross"; d.mkdir(parents=True, exist_ok=True)
            hr(f"CROSS-VENUE EVALUATION {pair}{' (FINAL TEST)' if final else ''}")
            try:
                CE.run(pair[0], pair[1], a.horizon, a.splits, False, out_dir=d, final=final, seeds=a.seeds, null_runs=a.null_runs, primary_only=a.primary_only)
            except SystemExit as e:
                print(f"  cross-venue evaluation skipped: {e}")

    def s_mech(final=False):
        base = rs.dir / ("final" if final else "")
        for inst in venues:
            d = base / inst; d.mkdir(parents=True, exist_ok=True)
            hr(f"MECHANISM {inst}"); MC.run(inst, a.horizon, False, d, final=final)

    def s_sim(final=False):
        base = rs.dir / ("final" if final else "")
        for inst in venues:
            d = base / inst; d.mkdir(parents=True, exist_ok=True)
            hr(f"SIMULATION {inst}"); SM.run(inst, a.horizon, False, out_dir=d, final=final)

    def s_charts():
        for inst in venues:
            d = rs.dir / inst; d.mkdir(parents=True, exist_ok=True)
            for day in pick_days(inst):
                try:
                    viz.run(inst, day, None, 20, 3, a.horizon, True, run_dir=d, out_dir=rs.dir / "charts" / f"{inst}_{day}")
                except Exception as e:
                    print(f"  charts {inst} {day} skipped: {type(e).__name__}: {e}")

    def s_paper():
        for inst in venues:
            hr(f"PAPER TABLES {inst}")
            d = rs.dir / inst; d.mkdir(parents=True, exist_ok=True)
            R = PR.build(inst, a.horizon, False, False, out=rs.dir / "paper" / inst, run_dir=d, title=f"{inst}: {C.INSTRUMENTS[inst].folder}")
            print("  ->", R.write_html()); state["reports"][inst] = R
        if pair:
            hr(f"PAPER TABLES cross-venue {pair}")
            Rx = PR.Report(f"Cross-venue study: {pair[0]} vs {pair[1]}", out=rs.dir / "paper" / "cross", run_dir=rs.dir / "cross")
            Rx.safe("cross", PR.sec_cross, Rx, pair[0], pair[1], a.horizon, False)
            print("  ->", Rx.write_html()); state["reports"]["cross"] = Rx

    def s_report():
        hr("FULL REPORT")
        M = PR.Report("Liquidity topology and cross-venue dislocations: full research report", out=rs.dir / "report")
        M.heading("0. Executive summary")
        summ = exec_summary(rs, venues, pair)
        M.table("summary", "Headline results (walk-forward validation, seed-averaged predictions)", summ,
                "AUC_without_topology = model with every non-topological feature; AUC_with_topology adds the topology features. gain_ci = paired block-bootstrap 95% interval of the AUC gain. "
                "permutation_null_AUC = the full model with topology columns shuffled (should not beat the model without topology).")
        ntr = sum(1 for _ in open(Path(C.REPORTS) / "trials.jsonl")) if (Path(C.REPORTS) / "trials.jsonl").exists() else 0
        M.note("Exploratory revision after the December 6 analysis. The earlier cross-venue diagnostics and chart selection used test dates. "
               "The revised primary evaluation scores validation dates only. Each fold trains on earlier eligible rows after purging and embargo. "
               "The large-move cutoff comes from the first training fold. M1b is the original shape model; M2 adds normalized depth extrema and range. "
               "M4 adds the remaining topology features. The clipped H0 maxima duplicate the depth range.")
        M.note(f"Multiple testing: {ntr} evaluation runs logged in total; Bonferroni 5% threshold = {0.05 / max(ntr, 1):.4f}. "
               "A topology gain is only worth reporting if its interval excludes zero, the permutation null does not match it, it holds across subsamples and horizons, and the mechanism evidence agrees.")
        M.heading("1. Environment, configuration and data health")
        ai = rs.dir / "audit" / "issues.csv"
        if ai.exists():
            try:
                M.table("audit", "Data audit: every issue found (details and actions: audit/audit.log, audit/audit.html)", pl.read_csv(ai).select(["severity", "venue", "day", "code", "message", "action"]),
                        "ERROR = unusable/corrupting, WARN = usable but check, INFO = good to know.")
            except Exception as e:
                print("  audit table skipped:", e)
        if state["preflight"] or (rs.dir / "preflight.csv").exists():
            M.table("preflight", "Pre-flight checks", pl.read_csv(rs.dir / "preflight.csv") if (rs.dir / "preflight.csv").exists() else pl.DataFrame(state["preflight"]), "")
        cfgrows = [dict(item="venues analysed", value=", ".join(venues)), dict(item="window", value=f"{C.all_days()[0]} .. {C.all_days()[-1]} ({C.N_DAYS} days)"),
                   dict(item="split fractions dev/val/test", value=str(C.SPLIT_FRACTIONS)), dict(item="protocol", value=str(C.PROTO)),
                   dict(item="horizon", value=f"{a.horizon} steps = {a.horizon * C.PROTO.grid_ms / 1000:g} s"), dict(item="seeds / folds / null runs", value=f"{a.seeds} / {a.splits} / {a.null_runs}")]
        for inst in venues:
            ins = C.INSTRUMENTS[inst]
            cfgrows.append(dict(item=f"{inst}", value=f"{ins.folder}, tick {ins.tick}, chain rule '{ins.chain_mode}'"))
        M.table("config", "Configuration of this run", pl.DataFrame(cfgrows), "Frozen protocol values must match pre_registration.md.")
        for inst in venues:
            f = rs.dir / f"probe_{inst}.csv"
            if f.exists():
                M.table(f"probe_{inst}", f"Schema and data probe: {inst}", pl.read_csv(f), "One real day opened and checked against every assumption the replay makes.")
        for inst in venues:
            if inst in state["reports"]:
                M.heading(f"2. Single-venue study: {inst}"); M.extend(state["reports"][inst], f"[{inst}] ")
        if "cross" in state["reports"]:
            M.heading(f"3. Cross-venue study: {pair[0]} vs {pair[1]}"); M.extend(state["reports"]["cross"], "[cross] ")
        fin = rs.dir / "final"
        if fin.exists():
            M.heading("4. LOCKED TEST RESULTS (run once)")
            for inst in venues:
                t = _csv(fin / inst, "ablation_*_FINAL.csv")
                if t is not None:
                    M.table(f"final_{inst}", f"Locked-test ablation: {inst}", t, "Trained on dev+val only; scored on the designated test days.")
                b = _csv(fin / inst, "bootstrap_*_FINAL.csv")
                if b is not None:
                    M.table(f"final_boot_{inst}", f"Locked-test bootstrap: {inst}", b, "")
            if pair:
                t = _csv(fin / "cross", "cross_ablation_*_FINAL.csv")
                if t is not None:
                    M.table("final_cross", "Locked-test cross-venue ablation", t, "")
        M.heading("5. Reproducibility")
        stg = pl.DataFrame(rs.stages) if rs.stages else pl.DataFrame({"stage": []})
        if stg.height:
            M.table("timings", "Stage timings of this run", stg.select([c for c in ("stage", "ok", "seconds", "error") if c in stg.columns]), "")
        cj = json.loads((rs.dir / "config.json").read_text()) if (rs.dir / "config.json").exists() else {}
        M.table("versions", "Software versions", pl.DataFrame([dict(item=k, value=str(v)) for k, v in {**cj.get("packages", {}), "python": cj.get("python"), "platform": cj.get("platform"), "git commit": cj.get("git")}.items()]), "")
        M.table("command", "How to reproduce", pl.DataFrame([dict(item="command", value="python " + " ".join(sys.argv))]), "Same config.py, same data files, same seeds.")
        p = M.write_html("FULL_REPORT.html")
        import shutil
        shutil.copy(p, Path(C.REPORTS) / "FULL_REPORT.html")
        md = ["# Full report summary", "", f"run: `{rs.dir.name}`", "", "## Headline", "", summ.write_csv(separator="|") if summ.height else "n/a", "",
              f"Open `reports/FULL_REPORT.html`. Tables (CSV/LaTeX) per venue: `{rs.dir / 'paper'}`."]
        (Path(C.REPORTS) / "FULL_REPORT_summary.md").write_text("\n".join(md), encoding="utf-8")
        print(f"\nFULL REPORT: {Path(C.REPORTS) / 'FULL_REPORT.html'}")

    # ---------------------------------------------------------------------------- run
    run_stage("health", s_health, critical=True)
    run_stage("probe", s_probe, critical=True)
    run_stage("panel", s_panel, critical=True)
    run_stage("audit", s_audit)
    run_stage("quality", s_quality, critical=True)
    run_stage("features", s_features)
    run_stage("targets", s_targets)
    run_stage("tda", s_tda)
    run_stage("align", s_align)
    run_stage("cross", s_cross)
    run_stage("eval", s_eval)
    run_stage("mechanism", s_mech)
    run_stage("sim", s_sim)
    run_stage("charts", s_charts)
    run_stage("paper", s_paper)
    if a.final:
        marker = Path(C.REPORTS) / "final_test_done.json"
        ok = True
        if marker.exists():
            print(f"\nThe locked test was ALREADY run ({marker.read_text()[:80]}). Running it again is no longer a test. Skipping.")
            ok = False
        elif not a.yes:
            print("\nYou asked for the LOCKED TEST evaluation. It must be run ONCE, after the protocol is frozen and dev/val results are written down.")
            ok = input("type RUN FINAL to continue: ").strip() == "RUN FINAL"
        if ok:
            def s_final():
                s_eval(True); s_mech(True); s_sim(True)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), run=rs.dir.name)))
            with rs.stage("final") as st:
                s_final()
    run_stage("report", s_report)
    rs.write_summary("Full run", extra=f"Report: reports/FULL_REPORT.html  (total {(time.time() - t_start) / 60:.1f} min)")
    bad = [s for s in rs.stages if not s["ok"]]
    print(f"\n{'=' * 100}\nDONE in {(time.time() - t_start) / 60:.1f} min.  {len(bad)} stage(s) with errors: {[s['stage'] for s in bad]}\n"
          f"  full report : {Path(C.REPORTS) / 'FULL_REPORT.html'}\n  run folder  : {rs.dir}\n{'=' * 100}")


if __name__ == "__main__":          # required on Windows (worker processes re-import this file)
    main()
