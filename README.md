# START HERE: `python run_all.py`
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
