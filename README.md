# BTCUSDT liquidity topology

**Does the shape of an order book help predict a large price move one second ahead?**

This repository studies Binance BTCUSDT spot and USDT-margined perpetual futures. It reconstructs both order books from Level 2 updates, measures how liquidity varies across time and price, and tests whether persistent homology improves forecasts beyond conventional depth and order-flow features.

**Spot showed the most consistent improvement.** Adding persistence features increased mean daily AUC by **0.002122**, with gains on **11 of 12** validation days. The futures result depended heavily on August 15. For the spot–futures basis, the inference changed with the choice of confidence interval.

[Findings](#research-findings) · [Architecture](#architecture) · [Study design](#study-design) · [Run the study](#run-the-study) · [Outputs](#outputs-and-reproducibility)

## Research findings

The classifiers rank the risk of an unusually large **absolute** move. An event occurs when the one-second move exceeds the 95th percentile of absolute moves in the first training fold. The threshold stays fixed throughout validation.

| Forecast target | Scored observations | Control AUC | Full AUC | Mean daily gain | 95% day-bootstrap interval | Positive days |
|:--|--:|--:|--:|--:|:--|--:|
| Spot midpoint | 1,036,194 | 0.782656 | 0.784778 | **+0.002122** | [0.001021, 0.003695] | 11/12 |
| Perpetual midpoint | 1,035,252 | 0.757071 | 0.757837 | +0.000765 | [−0.000061, 0.002090] | 7/12 |
| Futures basis | 1,034,935 | 0.769819 | 0.770640 | +0.000821 | [0.000147, 0.001758] | 9/12 |

Each AUC compares events and non-events **within the same UTC day**. The table averages those AUCs across dates. The full model adds persistence features to the control model at identical forecast origins. Gains use unrounded scores.

### How much does one day matter?

On August 15, only **291 futures events** occurred. The daily AUC gain of 0.007529 accounted for **82.0%** of the signed sum of futures gains. Spot recorded 344 events that day, accounting for 38.4% of its summed gains.

```text
Mean within-day AUC gain                       Each █ ≈ 0.0001 AUC

Spot       All dates      █████████████████████  +0.002122
           Omit Aug 15    ██████████████         +0.001426

Futures    All dates      ███████▋               +0.000765
           Omit Aug 15    █▌                     +0.000151

Basis      All dates      ████████▎              +0.000821
           Omit Aug 15    ████▎                  +0.000431
```

| Target | Range across 12 single-day omissions | Event-weighted gain | 95% daily t interval |
|:--|:--|--:|:--|
| Spot | [0.001426, 0.002346] | +0.001244 | [0.000474, 0.003770] |
| Perpetual | [0.000151, 0.000886] | +0.000008 | [−0.000625, 0.002156] |
| Basis | [0.000431, 0.000917] | +0.000154 | [−0.000146, 0.001789] |

The event-weighted estimate gives each date a weight proportional to its event count. Only spot retained a positive lower bound under both interval methods. The basis estimate illustrates how sensitive inference can be with 12 dates.

### What the order books revealed

- **Depth range tracked event risk.** From the lowest to highest depth-range quintile, large-move frequency rose from 3.91% to 7.14% on spot and from 3.00% to 6.99% on futures. These descriptive comparisons span 48 development and validation days.
- **High-range episodes lasted longer in the spot tail.** Both markets had a median duration of 7 seconds. The 90th percentile was 51 seconds for spot and 36 seconds for futures. An episode comprises consecutive observations at or above the venue’s 90th percentile of normalized depth range.
- **Futures led at the observed grid resolution.** Return correlation peaked at the first positive lag on all 48 analysis dates. The 100 ms grid limits the precision of the lead estimate. The perpetual traded an average of 4.20 basis points below spot.
- **Recent volatility dominated the fitted trees.** Trailing 30-second realized volatility had the largest split gain in all three full models. The incremental value of persistence comes from comparing forecasts with and without those features.

> **Scope of the evidence**  
> These are exploratory walk-forward validation results. The extrema benchmark was introduced after initial analysis, and two rounds of three market evaluations used the same validation period. Earlier diagnostics and chart selection touched the reserved dates. Independent confirmation requires a fresh period and a frozen specification. The study evaluates move magnitude. Directional accuracy, execution costs and realized trading profit remain open questions.

## Architecture

[`run_all.py`](run_all.py) coordinates the stages. Daily Parquet artifacts in `work/` support incremental processing. Each evaluation stores its own configuration, predictions, logs and reports under `reports/runs/`.

```mermaid
flowchart TD
    A["Spot and perpetual futures<br/>Daily L2 updates, snapshots and trades"] --> B["Health checks and schema probe"]
    B --> C["Order-book replay<br/>100 ms grid and validity mask"]
    C --> D{"Daily quality gates"}
    C --> E["Audit evidence<br/>Gaps, timing and snapshot checks"]
    D -->|Fail| Q["Quarantine venue-day"]
    D -->|Pass or warn| P["Eligible observations"]
    P --> F["Market and shape controls"]
    P --> G["2D cubical persistence"]
    P --> H["Forward returns and volatility"]
    P --> I["Venue alignment and basis"]
    I --> J["Cross-venue features and targets<br/>3D cubical persistence"]
    F --> K["Single-venue models"]
    G --> K
    H --> K
    F --> L["Cross-venue models"]
    G --> L
    J --> L
    K --> M["Walk-forward validation"]
    L --> M
    M --> N["Predictions, metrics and figures"]
    E --> R["HTML research report"]
    N --> R
    classDef inputs fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef analysis fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef outputs fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef excluded fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class A,C,P inputs
    class G,J,K,L,M analysis
    class N,R outputs
    class Q excluded
```

### From depth to persistence

Each venue contributes 20 bid bins and 20 ask bins, each 2.5 basis points wide. A five-second window contains 50 observations at 100 ms intervals. For displayed quantity $D_{ij}$, the normalized surface is

$$
Z_{ij}=\ln\left(1+\frac{D_{ij}}{\mathrm{median}(D)}\right).
$$

The implementation skips windows with a nonfinite median or a median below $10^{-6}$. Joint surfaces use a separate normalization for each venue.

```mermaid
flowchart LR
    A["Spot<br/>50 × 40"] --> B["Single-venue surface<br/>Time × price"]
    C["Perpetual<br/>50 × 40"] --> B
    A --> D["Joint surface<br/>2 venues × 10 times × 40 bins"]
    C --> D
    B --> E["Low-depth components and holes<br/>High-depth components"]
    D --> F["Joint components and holes<br/>500 ms between slices"]
    E --> G["Persistence lengths, entropy,<br/>Betti counts and diagram changes"]
    F --> H["Joint persistence summaries"]
```

As the filtration threshold rises, connected components appear and merge ($H_0$), while holes form and fill ($H_1$). A feature born at $b_i$ and disappearing at $d_i$ has persistence $d_i-b_i$.

**Why the benchmark includes depth extrema.** Clipping the essential $H_0$ interval at the observed extreme makes its maximum persistence equal to $\max(Z)-\min(Z)$. This identity lets a simple range statistic reproduce the proposed liquidity-vacuum signature. The benchmark therefore includes the minimum, maximum and range before testing whether other persistence measures improve prediction.

| Model comparison | Controls | With persistence |
|:--|:--|:--|
| Single venue | 46 features covering price, flow, shape and extrema | 68 features including 22 persistence descriptors |
| Cross-venue | 111 features covering basis dynamics, venue controls and joint shape | 168 features including venue and joint persistence |

## Study design

| Chronological split | Dates in 2026, inclusive | Days | Role |
|:--|:--|--:|:--|
| Development | July 7 – August 11 | 36 | Initial training and event thresholds |
| Validation | August 12–23 | 12 | Four expanding-window folds |
| Reserved | August 24 – September 4 | 12 | Excluded from reported classification scores |

```text
                         Validation blocks in chronological order
                    Development    V1       V2       V3       V4     Reserved
Fold 1                Train       Score      ·        ·        ·         —
Fold 2                Train       Train    Score      ·        ·         —
Fold 3                Train       Train    Train    Score      ·         —
Fold 4                Train       Train    Train    Train    Score       —
```

The diagram is schematic. Folds split validation rows chronologically. Each training cutoff applies a 120-step embargo plus the 10-step forecast horizon. LightGBM predictions are averaged over three estimation seeds before scoring.

| Parameter | Reported specification |
|:--|:--|
| Forecast stride and horizon | 1 second each |
| Spot and perpetual targets | Absolute one-second log midpoint return above 0.78160 and 0.96898 bps, respectively |
| Basis target | Absolute one-second change above 0.6495 bps, with basis defined as $10^4(m_f-m_s)/m_s$ |
| Lookbacks | Trade counts over 1 and 5 s, realized volatility over 1, 5 and 30 s, backward basis changes over 1 and 4 s |
| Primary inference | 20,000 paired resamples of 12 daily AUC differences, nominal 95% percentile interval |
| Sensitivity checks | Daily t interval with 11 degrees of freedom, event weighting and single-day omissions |

All 120 venue-days passed the configured quality gates. Minimum valid coverage was 97.869% for futures and 99.512% for spot. Independent snapshot comparisons were possible on only four futures dates and two spot dates in the 48-day analysis period. The replay mask excludes invalid intervals even on days that pass.

## Run the study

### 1. Install dependencies

Use Python **3.10 or newer** from the repository root. The following commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all_tests.py
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`. The self-test runner exercises replay, persistence, venue alignment and audit logic. Additional regression checks are available with `python -m pytest test_feature_morphology.py test_research_validation.py` after installing `pytest`.

### 2. Prepare the data

Supply daily order-book and trade Parquet files under [the configured data root](config.py). The study window uses 240 files across two venues, two data types and 60 dates.

```text
Data/
├── binance_futures/BTCUSDT/
│   ├── orderbook/YYYY-MM-DD.parquet
│   └── trades/YYYY-MM-DD.parquet
└── binance_spot/BTCUSDT/
    ├── orderbook/YYYY-MM-DD.parquet
    └── trades/YYYY-MM-DD.parquet
```

The optional [downloader](download_btcusdt.py) requires `cryptohftdata`, `tqdm` and a `CHD_API_KEY` environment variable. Its current defaults request **two spot days ending August 22, 2026**. Set the exchange, end date, `CHD_DAYS` and `CHD_OUT` for each venue before downloading. Match the capitalization of `Data/` on case-sensitive systems.

### 3. Check inputs and run the primary analysis

```powershell
python run_all.py --venues fut spot --stages health,probe
```

Once the checks pass, run the preparation and one-second evaluation stages together.

```powershell
python run_all.py --venues fut spot --stages health,probe,panel,audit,quality,features,targets,tda,align,cross,eval,paper,report --horizon 10 --primary-only --splits 4 --seeds 3 --null-runs 3 --model-threads 6
```

- `--workers` controls parallel days for features, targets and topology. `--panel-workers` controls memory-intensive raw replay separately.
- To resume, append `--resume <run_name>` to the same command, using the directory name printed at startup. Completed evaluation stages are skipped on resume.
- To rerun evaluation from prepared inputs, shorten the stage list to `--stages eval,paper,report`. A new evaluation creates another logged trial.

The full default workflow also includes mechanism analysis, quote-withdrawal simulation and dashboards. The reported forecasts address H1 and H2 in the [research protocol](pre_registration.md). Sweep recovery and the net benefit of quote withdrawal remain untested hypotheses in this analysis.

## Outputs and reproducibility

| Generated path | Contents |
|:--|:--|
| `work/<venue>/<stage>/` | Daily panels, features, targets and persistence measures |
| `reports/runs/<run_name>/` | Configuration, stage logs, timings, quality checks and run summary |
| `reports/runs/<run_name>/{spot,fut,cross}/` | Model comparisons, permutation diagnostics and out-of-fold predictions |
| `reports/runs/<run_name>/paper/` | Tables and figures for each market comparison |
| `reports/FULL_REPORT.html` | Consolidated report from the latest report stage |
| `reports/trials.jsonl` | Evaluation history |

The findings above come from the integrated research paper, based on evaluation run `20261206_100947_full`. The pipeline summary reports **pooled AUC**, which also compares observations from different dates. The paper computes **mean within-day AUC** and sensitivity estimates from the saved predictions. The raw data and archived run are external to this source checkout.

<details>
<summary>Recalculate the daily results from a completed run</summary>

Run the following Python code from the repository root after setting `run` to the evaluation directory. It uses the saved seed-averaged predictions and reproduces the paper’s resampling order.

```python
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import t
from sklearn.metrics import roc_auc_score

run = Path("reports/runs/20261206_100947_full")
rng = np.random.default_rng(314)

for venue in ("spot", "fut", "cross"):
    cross = venue == "cross"
    filename = "cross_oos_predictions_fut+spot_10.parquet" if cross else "oos_predictions_big_10.parquet"
    control, full = (
        ("p_C2_+shape(non-TDA)", "p_C4_+TDA_cross")
        if cross else ("p_M2_+shape(non-TDA)", "p_M4_+TDA_all")
    )
    scored = pl.read_parquet(run / venue / filename).filter(
        (pl.col("fold") >= 0) & pl.col("y").is_finite()
    )
    gains, events = [], []
    for day in sorted(scored["day"].unique()):
        rows = scored.filter(pl.col("day") == day)
        y = rows["y"].to_numpy()
        gains.append(roc_auc_score(y, rows[full]) - roc_auc_score(y, rows[control]))
        events.append(y.sum())

    gains = np.asarray(gains)
    n = len(gains)
    draws = rng.choice(gains, size=(20_000, n)).mean(axis=1)
    half_width = t.ppf(0.975, n - 1) * gains.std(ddof=1) / np.sqrt(n)
    omitted = (gains.sum() - gains) / (n - 1)
    print(venue, {
        "daily_gain": gains.mean(),
        "bootstrap_95": np.quantile(draws, [0.025, 0.975]),
        "t_95": (gains.mean() - half_width, gains.mean() + half_width),
        "event_weighted": np.average(gains, weights=events),
        "leave_one_out_range": (omitted.min(), omitted.max()),
    })
```

</details>

<details>
<summary>Inspect coverage and snapshot issues</summary>

Run `python audit_data.py` for a standalone audit or `python scan_snapshots.py --venues fut spot` to inspect snapshot locations. For a missing or late futures anchor, `python make_snapshot_from_previous_day.py --venue fut --auto --dry-run` checks whether the previous day’s book can be carried forward through a continuous update-ID chain. The dry run leaves the source files intact.

</details>

## Code map

| Responsibility | Modules |
|:--|:--|
| Protocol, orchestration and run storage | [config.py](config.py) · [run_all.py](run_all.py) · [results_store.py](results_store.py) |
| Replay, audit and quality gates | [process_day.py](process_day.py) · [audit_data.py](audit_data.py) · [health.py](health.py) |
| Controls, labels and persistence | [features.py](features.py) · [targets.py](targets.py) · [tda_features.py](tda_features.py) |
| Alignment and joint surfaces | [align_venues.py](align_venues.py) · [cross_features.py](cross_features.py) · [tda_cross.py](tda_cross.py) |
| Walk-forward evaluation | [evaluate.py](evaluate.py) · [cross_eval.py](cross_eval.py) |
| Mechanism and execution experiments | [mechanism.py](mechanism.py) · [sim.py](sim.py) |
| Figures and reporting | [viz.py](viz.py) · [paper_report.py](paper_report.py) |

**Research by Paresh Parmar** · *Order-Book Liquidity and One-Second BTCUSDT Price Moves: Evidence from Spot and Perpetual Futures*
