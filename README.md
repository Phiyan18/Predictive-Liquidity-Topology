# START HERE: `python run_all.py`

One script does everything: health check -> real-data probe (per venue) -> panels -> per-day quality gates (bad days quarantined)
-> features/targets/topology -> cross-venue alignment + cross-venue topology -> walk-forward evaluation (single venue AND cross-venue)
-> mechanism -> quote-pulling simulation -> charts -> paper tables -> `reports/FULL_REPORT.html`.

    python run_all.py --days-limit 3          # dry run on 3 overlapping days first (recommended)
    python run_all.py                         # everything
    python run_all.py --resume <run_name>     # continue after an interruption
    python run_all.py --final                 # ALSO the one-time locked test (asks for confirmation; refuses to repeat)

# Topological liquidity research - code map

Install: `pip install -r requirements.txt`  |  Layout: `Data/binance_futures/BTCUSDT/{orderbook,trades}/YYYY-MM-DD.parquet`
All derived output goes to `work/<inst>/<stage>/`, reports to `reports/`.

| Phase | What | File |
|---|---|---|
| 0 | hypotheses, frozen protocol, locked test | `pre_registration.md`, `config.py` |
| 1 | verify raw schema / assumptions on ONE day | `inspect_day.py` |
| 1-2 | raw -> 100 ms as-of panel, ID-chain gaps, multi-level OFI, trades | `process_day.py` |
| 3 | forward targets, passive-fill markouts, regimes | `targets.py` |
| 4 | baselines + non-TDA shape controls | `features.py` |
| 5 | planted-vacuum synthetic data + tests | `synthetic.py`, `test_tda.py`, `test_replay.py` |
| 6 | cubical persistence (2D single venue) | `tda_features.py` |
| 6 cross | 3D cubical (venue x time x price) | `tda_cross.py` |
| 2 cross / 7c | basis, lead-lag, Gonzalo-Granger | `align_venues.py` |
| 7 | sweep event study, dose-response, localisation | `mechanism.py` |
| 8 | purged walk-forward ablation, bootstrap CI, permutation null, trial log | `evaluate.py` |
| 10 | quote-pulling simulation vs random control, latency budget | `sim.py` |
| 11 | speed benchmarks | `speed_bench.py` |
| all | orchestration, incremental / watch mode, one-day full test (`oneday`), roll-up (`report`) | `run_pipeline.py` |
| paper | research-paper tables (csv + LaTeX + HTML) and figures: sample description, descriptive stats, ADF, correlations, return distribution, ACF, seasonality, regressions (Newey-West), quintile sorts, event study, ROC/PR/calibration/gains, subsample + horizon robustness, economics, compute cost | `paper_report.py` |
| viz | charts + HTML dashboard (liquidity map, topology anatomy, quality, ablation, mechanism, sim) | `viz.py` |
| health | `scan_snapshots.py` shows which days contain snapshot rows (and where); pre-flight, schema probe, per-day quality gates, quarantine | `health.py` |
| cross | basis, cross targets, 3D topology, cross-venue ablation, lead-lag / price discovery | `cross_features.py`, `cross_eval.py`, `tda_cross.py`, `align_venues.py` |
| all | stored runs: config, per-stage logs, timings, result CSVs, summary.md | `results_store.py` -> `reports/runs/` |

Not included (do later, only if results hold): Phase 12 C++/Rust hot path + streaming + paper trading, Phase 13 write-up, vineyards/zigzag,
distilled network, DeepLOB baseline, SPA/Reality-check (use the trial log + Bonferroni until then).


No snapshot in a day's file?  `python scan_snapshots.py` shows which days; `python make_snapshot_from_previous_day.py --venue fut --day D --dry-run` rebuilds the starting book from the previous day's end state when the two days form one continuous update-ID stream (otherwise re-download). Never start from an empty book.


DATA AUDIT: `python audit_data.py` checks snapshots, update-ID gaps (when, how big, how long until repaired), timing, trades vs the rebuilt book, calendar and files, and writes audit.log (every issue with evidence and the recommended action), issues.csv, charts and audit.html. `run_all.py` runs it automatically as stage `audit`. Gate thresholds live in `config.GATES`.


LATE / MISSING SNAPSHOT: `python make_snapshot_from_previous_day.py --venue fut --auto --dry-run` finds every day whose snapshot is missing or arrives late (book unknown before it), checks that the day continues the previous day's update-id stream, and (without --dry-run) writes the carried-over book at the top of the file. Then rebuild those panels: `python run_pipeline.py panel --days <days> --force`.
