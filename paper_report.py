"""
paper_report.py - the tables, statistics and figures a quantitative-finance paper normally contains.

    python run_pipeline.py paper                       # uses dev+val days and the newest stored eval/sim/mechanism artifacts
    python run_pipeline.py paper --horizon 10 --robust # also M2-vs-M4 at every horizon

Output  reports/paper/
    tables/tableNN_*.csv | .tex (booktabs) | .html      figures/figNN_*.png      paper_report.html (everything on one page)
Every section is wrapped: if one fails (e.g. too little data) the others still run and the reason is printed in the report.
"""
from __future__ import annotations
import argparse, base64, io, time, traceback, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

import config as C
import common as U
import evaluate as E
import viz  # noqa: F401  (sets the plotting style)

BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
OUT = Path(C.REPORTS) / "paper"


# ----------------------------------------------------------------------------------------------------- formatting helpers
def _fmt(v, digits=4):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "-"
        a = abs(v)
        if a != 0 and (a < 10 ** -(digits - 1) or a >= 1e6):
            return f"{v:.3e}"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".") if a < 1000 else f"{v:,.1f}"
    return str(v)


def _tex_escape(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
             .replace("#", "\\#").replace("$", "\\$").replace("|", "$|$").replace("≥", "$\\geq$").replace("≤", "$\\leq$")
             .replace("Δ", "$\\Delta$").replace("σ", "$\\sigma$").replace("→", "$\\rightarrow$"))


def _to_tex(df: pl.DataFrame, caption: str, label: str, notes: str = "") -> str:
    cols = df.columns
    align = "l" + "r" * (len(cols) - 1)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{_tex_escape(caption)}}}", f"\\label{{{label}}}", "\\small",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(_tex_escape(c) for c in cols) + " \\\\", "\\midrule"]
    for row in df.iter_rows():
        lines.append(" & ".join(_tex_escape(_fmt(v)) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\\\[2pt]\\parbox{{0.95\\linewidth}}{{\\footnotesize {_tex_escape(notes)}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _to_html(df: pl.DataFrame) -> str:
    h = ["<table class='t'><thead><tr>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr></thead><tbody>"]
    for row in df.iter_rows():
        h.append("<tr>" + "".join(f"<td>{_fmt(v)}</td>" for v in row) + "</tr>")
    h.append("</tbody></table>")
    return "".join(h)


class Report:
    def __init__(self, title, out: Path | None = None, run_dir: Path | None = None):
        self.title = title
        self.out = Path(out) if out else OUT
        self.run_dir = run_dir
        self.items = []          # ("table"|"figure"|"note"|"heading", id, title, payload, notes)
        self.nt = self.nf = 0
        (self.out / "tables").mkdir(parents=True, exist_ok=True)
        (self.out / "figures").mkdir(parents=True, exist_ok=True)

    def find(self, pattern):
        """newest artifact matching pattern; restricted to this report's run folder when one is set."""
        if self.run_dir is not None:
            hit = sorted(Path(self.run_dir).glob(pattern))
            return hit[-1] if hit else None
        return _find(pattern)

    def heading(self, text):
        self.items.append(("heading", "", text, "", ""))

    def extend(self, other, prefix=""):
        for kind, ident, title, payload, notes in other.items:
            self.items.append((kind, f"{prefix}{ident}" if ident else "", title, payload, notes))

    def table(self, name, title, df: pl.DataFrame, notes=""):
        self.nt += 1
        tid = f"table{self.nt:02d}_{name}"
        df.write_csv(self.out / "tables" / f"{tid}.csv")
        (self.out / "tables" / f"{tid}.tex").write_text(_to_tex(df, title, f"tab:{name}", notes), encoding="utf-8")
        self.items.append(("table", f"Table {self.nt}", title, df, notes))

    def figure(self, name, title, fig, caption=""):
        self.nf += 1
        fid = f"fig{self.nf:02d}_{name}"
        p = self.out / "figures" / f"{fid}.png"
        fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
        self.items.append(("figure", f"Figure {self.nf}", title, p, caption))

    def note(self, text):
        self.items.append(("note", "", "", text, ""))

    def safe(self, name, fn, *a, **k):
        try:
            fn(*a, **k)
        except Exception as e:                                   # one failing section must not kill the report
            msg = f"section '{name}' skipped: {type(e).__name__}: {e}"
            print("  !!", msg); self.note(msg)
            if "--debug" in __import__("sys").argv:
                traceback.print_exc()

    def write_html(self, name=None):
        css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#222;line-height:1.45}"
               "h1{margin-bottom:2px}h2{margin-top:36px;border-bottom:2px solid #1f77b4;padding-bottom:3px}"
               "table.t{border-collapse:collapse;margin:8px 0;font-size:13px}table.t th{border-top:2px solid #222;border-bottom:1px solid #222;padding:4px 10px;text-align:right}"
               "table.t td{padding:3px 10px;text-align:right;border-bottom:1px solid #eee}table.t th:first-child,table.t td:first-child{text-align:left}"
               ".n{color:#555;font-size:12px;margin:2px 0 22px}img{max-width:100%;border:1px solid #ddd}.warn{background:#fff4e5;border-left:4px solid #ff7f0e;padding:6px 10px;margin:8px 0}")
        h = [f"<html><head><meta charset='utf-8'><title>{self.title}</title><style>{css}</style></head><body><h1>{self.title}</h1>",
             f"<p>Generated {time.strftime('%Y-%m-%d %H:%M')}. All statistics are computed on the development/validation days unless stated; "
             "The December 6 report included test dates in cross-venue diagnostics. The revised extrema-controlled comparison is exploratory. Independent confirmation requires fresh dates. The clipped H0 vacuum and ridge maxima both measure the window depth range.</p><h2>Contents</h2><ul>"]
        for kind, ident, title, payload, notes in self.items:
            if kind == "heading":
                h.append(f"</ul><h3>{title}</h3><ul>")
            elif kind != "note":
                h.append(f"<li>{ident}: {title}</li>")
        h.append("</ul>")
        for kind, ident, title, payload, notes in self.items:
            if kind == "heading":
                h.append(f"<h1 style='margin-top:60px;border-top:4px solid #1f77b4;padding-top:16px'>{title}</h1>")
            elif kind == "note":
                h.append(f"<div class='warn'>{payload}</div>")
            elif kind == "table":
                h.append(f"<h2>{ident}. {title}</h2>{_to_html(payload)}<div class='n'>{notes}</div>")
            else:
                b64 = base64.b64encode(Path(payload).read_bytes()).decode()
                h.append(f"<h2>{ident}. {title}</h2><img src='data:image/png;base64,{b64}'/><div class='n'>{notes}</div>")
        h.append("</body></html>")
        p = self.out / (name or "paper_report.html")
        p.write_text("\n".join(h), encoding="utf-8")
        (self.out / "tables_all.tex").write_text("\n\n".join((self.out / "tables" / f"{Path(x).stem}.tex").read_text(encoding="utf-8")
                                                             for x in sorted((self.out / "tables").glob("*.csv"))), encoding="utf-8")
        return p


# ----------------------------------------------------------------------------------------------------- statistics helpers
def acf(x, nlags):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; x = x - x.mean()
    d = (x * x).sum()
    return np.array([(x[:-k] * x[k:]).sum() / d if k else 1.0 for k in range(nlags + 1)]) if d > 0 else np.full(nlags + 1, np.nan)


def hac_ols(y, X, maxlags=60):
    import statsmodels.api as sm
    return sm.OLS(y, sm.add_constant(X, has_constant="add")).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def independent_columns(X, names):
    """Greedy: keep a column only if it adds rank (drops exactly collinear regressors that make HAC OLS singular)."""
    G = X.T @ X / len(X)
    keep = []
    for j in range(X.shape[1]):
        if np.linalg.matrix_rank(G[np.ix_(keep + [j], keep + [j])], tol=1e-9) == len(keep) + 1:
            keep.append(j)
    return [names[j] for j in keep]


def _stars(t):
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def _contig_segments(ds: pl.DataFrame):
    """yield (start, end) row ranges of the (time-sorted) dataset that are contiguous at the sampling stride."""
    g = ds["grid_ms"].to_numpy(); step = C.PROTO.stride * C.PROTO.grid_ms
    cut = np.nonzero(np.diff(g) != step)[0] + 1
    edges = np.concatenate([[0], cut, [len(g)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


# ----------------------------------------------------------------------------------------------------- sections
def sec_sample(R: Report, inst: str, ds: pl.DataFrame):
    mf = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    days = sorted(ds["day"].unique().to_list())
    msum = lambda k: sum((mf[d].get(k) or 0) for d in days if d in mf)
    sp = dict(ds["split"].value_counts().iter_rows())
    rows = [("Instrument / venue", C.INSTRUMENTS[inst].folder), ("Sample window", f"{days[0]} to {days[-1]}"),
            ("Trading days in analysis", len(days)), ("  of which dev / val / test", f"{sp.get('dev', 0):,} / {sp.get('val', 0):,} / {sp.get('test', 0):,} samples"),
            ("Time grid (as-of sampling)", f"{C.PROTO.grid_ms} ms"), ("TDA window / sampling stride", f"{C.PROTO.window} steps ({C.PROTO.window * C.PROTO.grid_ms / 1000:.0f} s) / {C.PROTO.stride} steps ({C.PROTO.stride * C.PROTO.grid_ms / 1000:.0f} s)"),
            ("Price bins", f"{C.PROTO.n_bins} per side x {C.PROTO.bin_bps} bps (+-{C.PROTO.n_bins * C.PROTO.bin_bps:.0f} bps)"),
            ("Observations (1-second samples)", ds.height),
            ("Usable hours (book valid)", round(sum((mf[d].get('valid_frac') or 0) for d in days if d in mf) * 24, 1)),
            ("Raw order-book rows", msum("n_rows")), ("Update messages", msum("n_msgs")), ("Trades", msum("n_trades")),
            ("Mid-day snapshots", msum("n_snapshots")), ("Update-ID gaps detected", msum("n_gaps")),
            ("Seconds with invalid book", round(msum("invalid_sec"), 0)),
            ("Mean quoted spread (bps)", round(float(ds["spread_bps"].mean()), 4)),
            ("Mean 1-s forward |return| (bps)", round(float(np.nanmean(np.abs(ds["ret_10"].to_numpy()))), 4))]
    R.table("sample", "Sample description", pl.DataFrame({"item": [r[0] for r in rows], "value": [_fmt(r[1]) if isinstance(r[1], (int, float)) else str(r[1]) for r in rows]}),
            "Source: exchange L2 updates and trades, rebuilt event by event, snapshot re-anchored; observations are non-overlapping 1-second samples.")


def sec_descriptive(R: Report, ds: pl.DataFrame, h: int):
    from statsmodels.tsa.stattools import adfuller
    names = [("spread_bps", "spread (bps)"), ("imb_l1", "level-1 imbalance"), ("log_depth_near", "log near-touch depth"), ("tfi_s10", "trade-flow imbalance (1 s)"),
             ("ofi1_s10", "order-flow imbalance L1 (1 s)"), ("rv_s50", "realised vol, past 5 s (bps)"), ("shape_gap_run", "longest empty run (bins)"),
             ("shape_cc_n", "thresholded components (count)"), ("lo_h0_maxp", "Depth range (clipped H0 maximum)"), ("lo_h0_betti@0.25", "TDA: low-depth components @0.25"),
             ("lo_h0_total", "TDA: total H0 persistence"), ("lo_h1_total", "TDA: total H1 persistence"), ("hi_h0_maxp", "Depth range (superlevel H0 maximum)"),
             (f"ret_{h}", f"forward return {h * C.PROTO.grid_ms / 1000:g}s (bps)"), (f"rv_{h}", f"forward realised vol {h * C.PROTO.grid_ms / 1000:g}s (bps)")]
    rows = []
    for c, lab in names:
        if c not in ds.columns:
            continue
        x = ds[c].to_numpy().astype(float); x = x[np.isfinite(x)]
        if len(x) < 50:
            continue
        q = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])
        ar1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if x.std() > 0 else np.nan
        try:
            adf = float(adfuller(x[:20000], maxlag=5, autolag=None)[1]) if x.std() > 0 else np.nan
        except Exception:
            adf = np.nan
        rows.append(dict(variable=lab, N=len(x), mean=x.mean(), sd=x.std(), min=x.min(), p1=q[0], p25=q[1], median=q[2], p75=q[3], p99=q[4], max=x.max(),
                         skew=float(sps.skew(x)), ex_kurtosis=float(sps.kurtosis(x)), AR1=ar1, ADF_p=adf))
    R.table("descriptive", "Descriptive statistics of the main variables", pl.DataFrame(rows),
            "AR1 = first-order autocorrelation of consecutive 1-second samples. ADF_p = augmented Dickey-Fuller p-value (H0: unit root; small = stationary); computed on the first 20,000 consecutive samples. ex_kurtosis > 0 = fat tails.")


def sec_corr(R: Report, ds: pl.DataFrame, h: int):
    cols = [c for c in ["spread_bps", "log_depth_near", "imb_l1", "tfi_s10", "ofi1_s10", "rv_s50", "shape_gap_run", "shape_cc_n", "shape_lowfrac2d", "lo_h0_maxp",
                        "lo_h0_betti@0.25", "lo_h0_total", "hi_h0_maxp", f"rv_{h}"] if c in ds.columns]
    X = ds.select(cols).to_numpy().astype(float)
    X = X[np.isfinite(X).all(1)]
    rho = sps.spearmanr(X).statistic
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right"); ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(rho[i, j]) > 0.6 else "black")
    ax.grid(False); fig.colorbar(im, fraction=0.04); ax.set_title("Spearman rank correlations")
    R.figure("corr", "Correlation matrix of features and the forward-volatility target", fig,
             "Pairwise rank correlations summarize dependence among depth, flow, shape and realized volatility.")


def sec_returns(R: Report, ds: pl.DataFrame, h: int):
    r = ds[f"ret_{h}"].to_numpy().astype(float); r = r[np.isfinite(r)]
    lo, hi = np.quantile(r, [0.0005, 0.9995]); rc = np.clip(r, lo, hi)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(rc, bins=120, density=True, color=BLUE, alpha=0.8, label="data")
    xs = np.linspace(rc.min(), rc.max(), 400); ax[0].plot(xs, sps.norm.pdf(xs, r.mean(), r.std()), color=RED, label="normal, same sd")
    ax[0].set_yscale("log"); ax[0].set_xlabel("forward return (bps)"); ax[0].set_title(f"A. Distribution (excess kurtosis {sps.kurtosis(r):.1f})"); ax[0].legend()
    sps.probplot(rc, dist="norm", plot=ax[1]); ax[1].set_title("B. Normal Q-Q plot (tails far off the line = fat tails)")
    ar = np.abs(r); ar = ar[ar > 0]
    ax[2].hist(np.log10(ar), bins=80, color=GREEN, alpha=0.85); ax[2].set_xlabel("log10 |return| (bps), non-zero moves"); ax[2].set_title("C. Magnitude of moves")
    R.figure("returns", f"Forward {h * C.PROTO.grid_ms / 1000:g}-second return distribution", fig,
             "Fat tails mean a few large moves dominate any loss or gain; evaluation metrics must be robust to that (rank metrics such as AUC and IC are used).")


def continuous_acf(values, grid, nlags):
    """Pearson correlations for pairs in the same uninterrupted one-second segment."""
    from scipy.signal import correlate
    x = np.asarray(values, float)
    keep = np.isfinite(x)
    x, times = x[keep], np.asarray(grid)[keep]
    edges = np.r_[0, np.flatnonzero(np.diff(times) != 1000) + 1, len(x)]
    moments = np.zeros((6, nlags + 1))
    for start, stop in zip(edges[:-1], edges[1:]):
        seg = x[start:stop]
        n = len(seg)
        if not n:
            continue
        k = np.arange(min(n, nlags + 1))
        sums = np.r_[0., np.cumsum(seg)]
        squares = np.r_[0., np.cumsum(seg**2)]
        xy = correlate(seg, seg, mode="full", method="fft")[n-1:n-1+len(k)]
        moments[:, :len(k)] += np.array([n-k, sums[n-k], sums[n]-sums[k], squares[n-k], squares[n]-squares[k], xy])
    n, a, b, aa, bb, ab = moments
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ab - a*b/n) / np.sqrt((aa-a*a/n)*(bb-b*b/n))


def sec_acf(R: Report, ds: pl.DataFrame, h: int):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (x, title, nl) in zip(ax, ((ds[f"ret_{h}"].to_numpy(), "A. Returns", 60), (np.abs(ds[f"ret_{h}"].to_numpy()), "B. |Returns| (volatility clustering)", 120),
                                    (ds["lo_h0_maxp"].to_numpy(), "C. Vacuum signature (persistence of the signal)", 120))):
        a_ = continuous_acf(x, ds["grid_ms"].to_numpy(), nl); n = np.isfinite(x).sum()
        a.plot(range(1, nl + 1), a_[1:], ".-", markersize=3, linewidth=1, color=BLUE); a.axhline(0, color="k", lw=0.8)
        a.axhline(1.96 / np.sqrt(n), color=RED, ls=":"); a.axhline(-1.96 / np.sqrt(n), color=RED, ls=":")
        a.set_xlabel("lag (seconds)"); a.set_title(title)
        if "signature" in title:
            hl = next((k for k, v in enumerate(a_) if v < 0.5 and k > 0), None)
            a.text(0.55, 0.85, f"ACF half-life ~ {hl} s" if hl else "ACF > 0.5 for all shown lags", transform=a.transAxes)
    R.figure("acf", "Autocorrelation functions (1-second sampling)", fig,
             "Dotted lines = 95% bounds under independence. Strong persistence of |returns| is the usual volatility clustering. The depth-range autocorrelation measures serial dependence.")


def sec_seasonality(R: Report, ds: pl.DataFrame, h: int):
    g = (ds.group_by("hour_utc").agg(pl.col("spread_bps").mean().alias("spread"), pl.col("rv_s50").mean().alias("vol"), pl.col("lo_h0_maxp").mean().alias("sig"),
                                     pl.col(f"ret_{h}").fill_nan(None).abs().mean().alias("absret"), pl.len().alias("n")).sort("hour_utc"))
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a, (c, t, col) in zip(ax, (("spread", "mean spread (bps)", GREEN), ("vol", "mean past-5s realised vol", ORANGE), ("sig", "mean vacuum signature", RED), ("absret", f"mean |fwd return| {h * 0.1:g}s", BLUE))):
        a.bar(g["hour_utc"].to_numpy(), g[c].to_numpy(), color=col); a.set_xlabel("UTC hour"); a.set_title(t)
    R.figure("seasonality", "Intraday seasonality", fig, f"Hours with very few samples (min {int(g['n'].min())}, max {int(g['n'].max())} per hour here) are noisy. Means are calculated separately for each variable using finite observations.")


def sec_episodes(R: Report, ds: pl.DataFrame):
    thr = float(ds["lo_h0_maxp"].drop_nans().quantile(0.9))
    sig = ds["lo_h0_maxp"].to_numpy(); durs = []
    for a, b in _contig_segments(ds):
        on = (sig[a:b] >= thr).astype(int); d = np.diff(np.concatenate([[0], on, [0]]))
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        durs += list((en - st) * C.PROTO.stride * C.PROTO.grid_ms / 1000)
    durs = np.array(durs)
    if len(durs) == 0:
        raise ValueError("no episodes")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    duration, freq = np.unique(durs, return_counts=True)
    ax[0].step(duration, np.cumsum(freq[::-1])[::-1] / len(durs), where="post", color=RED); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Episode length (seconds)"); ax[0].set_ylabel("Fraction lasting at least this long")
    ax[0].set_title(f"A. Duration of 'signature on' episodes (n={len(durs)})")
    ax[1].axis("off")
    ax[1].text(0, 0.9, "\n".join([f"threshold (top 10%): {thr:.3f}", f"episodes: {len(durs):,}", f"mean duration: {durs.mean():.1f} s", f"median: {np.median(durs):.1f} s",
                                  f"p90: {np.quantile(durs, 0.9):.1f} s", f"share of time on: {np.mean(ds['lo_h0_maxp'].to_numpy() >= thr):.1%}"]), va="top", fontsize=12)
    R.figure("episodes", "How long does the vacuum signature stay on?", fig, "Short episodes (about 1 s) mean the signal flickers and may be noise; long episodes mean a persistent liquidity condition.")


def sec_regressions(R: Report, ds: pl.DataFrame, h: int):
    ctrl = [c for c in ["spread_bps", "log_depth_near", "imb_l1", "rv_s50", "tfi_s10", "ofi1_s10"] if c in ds.columns]
    shape = [c for c in ["shape_gap_run", "shape_lowfrac2d", "shape_cc_n", "shape_cc_maxarea", "z_min", "z_max", "depth_range"] if c in ds.columns]
    tda = [c for c in ["lo_h0_betti@0.25", "hi_h0_total", "lo_h0_total"] if c in ds.columns]
    for dep, label in ((f"ret_{h}", f"|forward return {h * C.PROTO.grid_ms / 1000:g}s| (bps)"), (f"rv_{h}", f"forward realised vol {h * C.PROTO.grid_ms / 1000:g}s (bps)")):
        allc = list(dict.fromkeys(ctrl + shape + tda))
        sub = ds.select([dep] + allc).to_numpy().astype(float)
        sub = sub[np.isfinite(sub).all(1)]
        y = np.abs(sub[:, 0]); y = np.clip(y, None, np.quantile(y, 0.999))
        Xall = (sub[:, 1:] - sub[:, 1:].mean(0)) / (sub[:, 1:].std(0) + 1e-12)
        idx = {c: i for i, c in enumerate(allc)}
        specs = [("(1) controls", ctrl), ("(2) + shape (non-TDA)", ctrl + shape), ("(3) + topology", ctrl + tda), ("(4) + shape + topology", ctrl + shape + tda)]
        fits = []
        for _, cs in specs:
            cs0 = [c for c in cs if Xall[:, idx[c]].std() > 0]
            keep = independent_columns(Xall[:, [idx[c] for c in cs0]], cs0)
            fits.append((hac_ols(y, Xall[:, [idx[c] for c in keep]]), keep))
        rows = []
        for v in allc:
            r1, r2 = {"variable": v}, {"variable": ""}
            for k, (m, keep) in enumerate(fits):
                col = specs[k][0]
                if v in keep:
                    j = keep.index(v) + 1
                    r1[col] = f"{m.params[j]:.4f}{_stars(m.tvalues[j])}"; r2[col] = f"({m.tvalues[j]:.2f})"
                else:
                    r1[col] = ""; r2[col] = ""
            rows += [r1, r2]
        base_r2 = fits[0][0].rsquared
        rows.append({"variable": "Observations", **{s[0]: f"{int(f[0].nobs):,}" for s, f in zip(specs, fits)}})
        rows.append({"variable": "R-squared", **{s[0]: f"{f[0].rsquared:.4f}" for s, f in zip(specs, fits)}})
        rows.append({"variable": "Adj. R-squared", **{s[0]: f"{f[0].rsquared_adj:.4f}" for s, f in zip(specs, fits)}})
        rows.append({"variable": "Delta R-sq vs (1)", **{s[0]: f"{f[0].rsquared - base_r2:+.4f}" for s, f in zip(specs, fits)}})
        R.table(f"regress_{dep.split('_')[0]}", f"Predictive regressions: {label}", pl.DataFrame(rows),
                "OLS of the forward outcome on features at time t (all standardised to mean 0, sd 1; coefficient = effect of a one-sd move). Newey-West (HAC, 60 lags) t-statistics in parentheses; "
                "*, **, *** = 10%, 5%, 1%. Outcome winsorised at the 99.9th percentile. A blank row = that variable was dropped because it is collinear with the others in that specification. In-sample association, not out-of-sample forecasting (see the walk-forward tables).")


def sec_quintiles(R: Report, ds: pl.DataFrame, h: int):
    sig = ds["lo_h0_maxp"].to_numpy().astype(float); ar = np.abs(ds[f"ret_{h}"].to_numpy().astype(float)); rv = ds[f"rv_{h}"].to_numpy().astype(float)
    ok = np.isfinite(sig) & np.isfinite(ar) & np.isfinite(rv)
    sig, ar, rv = sig[ok], ar[ok], rv[ok]
    edges = np.quantile(sig, [0.2, 0.4, 0.6, 0.8]); q = np.digitize(sig, edges)
    folds = E.validation_folds(ds, 4, (C.PROTO.embargo_steps + h) * C.PROTO.grid_ms)
    if not folds:
        raise ValueError("No training fold available for the large-move threshold")
    threshold = np.nanquantile(np.abs(ds[f"ret_{h}"].to_numpy()[folds[0][0]]), C.PROTO.big_move_q)
    big = (ar > threshold).astype(float)
    rows = []
    for k in range(5):
        m = q == k
        rows.append({"quintile": f"Q{k + 1}" + (" (low)" if k == 0 else " (high)" if k == 4 else ""), "N": int(m.sum()), "signature (mean)": sig[m].mean(),
                     "|fwd return| bps": ar[m].mean(), "fwd vol bps": rv[m].mean(), "P(big move) %": 100 * big[m].mean()})
    out = {"quintile": "Q5 - Q1", "N": int(((q == 0) | (q == 4)).sum()), "signature (mean)": sig[q == 4].mean() - sig[q == 0].mean()}
    tcells = {"quintile": "  t-stat (HAC)", "N": None, "signature (mean)": None}
    for lab, v in (("|fwd return| bps", ar), ("fwd vol bps", rv), ("P(big move) %", 100 * big)):
        m = (q == 0) | (q == 4)
        d = (q[m] == 4).astype(float)
        fit = hac_ols(v[m], d[:, None], 60)
        out[lab] = fit.params[1]; tcells[lab] = float(fit.tvalues[1])
    rows += [out, tcells]
    R.table("quintiles", "Sorts on the vacuum signature: forward outcomes by quintile", pl.DataFrame(rows),
            f"Event cutoff = {threshold:.5f} bps from the first training fold. Quintile breakpoints from the pooled sample. Q5 - Q1 difference with Newey-West t-statistic (60 lags) in the line below. A monotone pattern across Q1..Q5 supports a dose-response relation.")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, (lab, col) in zip(ax, (("|fwd return| bps", BLUE), ("fwd vol bps", ORANGE), ("P(big move) %", RED))):
        a.bar(range(1, 6), [r[lab] for r in rows[:5]], color=col); a.set_xlabel("signature quintile"); a.set_title(lab)
    R.figure("quintiles", "Outcomes by signature quintile", fig, "Bars should rise from Q1 to Q5 if a stronger vacuum precedes larger moves.")


def sec_event_study(R: Report, ds: pl.DataFrame, pre=30, post=30, quiet=20):
    thr = float(ds["lo_h0_maxp"].drop_nans().quantile(0.9))
    cols = {"|1s mid change| (bps)": None, "spread (bps)": "spread_bps", "log near depth": "log_depth_near", "traded volume (1 s window)": "vol_s10"}
    ev_idx, series = [], {}
    segs = _contig_segments(ds)
    sig, mid = ds["lo_h0_maxp"].to_numpy(), ds["mid"].to_numpy()
    arrs = {k: (ds[c].to_numpy() if c else None) for k, c in cols.items()}
    absr = np.zeros(ds.height); absr[1:] = np.abs(np.diff(np.log(mid))) * 1e4
    arrs["|1s mid change| (bps)"] = absr
    onset = []
    for a, b in segs:
        for i in range(a + quiet, b - post):
            if i - pre >= a and sig[i] >= thr and np.all(sig[i - quiet:i] < thr):
                onset.append(i)
    if len(onset) < 5:
        raise ValueError(f"only {len(onset)} onset events (need >=5) - more data needed")
    rng = np.random.default_rng(0)
    valid_idx = [i for a, b in segs for i in range(a + pre, b - post)]
    placebo = rng.choice(valid_idx, size=len(onset), replace=False if len(valid_idx) >= len(onset) else True)
    tt = np.arange(-pre, post + 1)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    for a_, (name, arr) in zip(ax, arrs.items()):
        M = np.array([arr[i + tt] for i in onset]); P = np.array([arr[i + tt] for i in placebo])
        for X, col, lab in ((M, RED, f"after onset (n={len(onset)})"), (P, GREY, "random times (placebo)")):
            m, se = np.nanmean(X, 0), np.nanstd(X, 0) / np.sqrt(len(X))
            a_.plot(tt, m, color=col, label=lab); a_.fill_between(tt, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.2)
        a_.axvline(0, color="k", lw=0.8); a_.set_xlabel("seconds from onset"); a_.set_title(name)
    ax[0].legend(fontsize=8)
    R.figure("event_study", "Event study around signature onsets", fig,
             f"Onset = signature first crosses its top-10% level after {quiet} quiet seconds. Lines = mean with 95% bands across events; grey = same number of random times. "
             "A real vacuum should show depth falling and spread/volatility rising around t=0 relative to the placebo.")


def _find(pattern):
    runs = sorted((Path(C.REPORTS) / "runs").glob("*"), reverse=True) if (Path(C.REPORTS) / "runs").exists() else []
    for d in runs + [Path(C.REPORTS)]:
        hit = sorted(d.glob(pattern))
        if hit:
            return hit[-1]
    return None


MODEL_NAMES = {"M1b_shape_only":"Shape controls", "M2_+shape(non-TDA)":"Depth controls", "M4_+TDA_all":"Depth and persistence", "C2_+shape(non-TDA)":"Cross-venue controls", "C4_+TDA_cross":"Joint persistence"}


def sec_oos(R: Report, oos_path: Path):
    d = pl.read_parquet(oos_path).filter(pl.col("fold") >= 0)
    y = d["y"].to_numpy()
    models = [c for c in d.columns if c.startswith("p_")]
    lab = lambda c: MODEL_NAMES.get(c[2:], c[2:])
    ok = np.isfinite(y)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    colors = {"p_M0_core": GREY, "p_M1_+ofi": "#bbbbbb", "p_M2_+shape(non-TDA)": BLUE, "p_M3_+TDA_levels": ORANGE, "p_M4_+TDA_all": RED, "p_T0_TDA_only": PURPLE}
    rows = []
    for m in models:
        p = d[m].to_numpy(); k = ok & np.isfinite(p)
        if k.sum() < 50 or len(np.unique(y[k])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y[k], p[k]); a = roc_auc_score(y[k], p[k])
        ax[0].plot(fpr, tpr, color=colors.get(m, "k"), label=f"{lab(m)} ({a:.3f})")
        pr, rc, _ = precision_recall_curve(y[k], p[k]); ax[1].plot(rc, pr, color=colors.get(m, "k"), label=lab(m))
        rows.append(dict(model=lab(m), AUC=a, PR_AUC=average_precision_score(y[k], p[k]), base_rate=float(y[k].mean()), N=int(k.sum())))
    ax[0].plot([0, 1], [0, 1], color="k", ls=":"); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("true-positive rate"); ax[0].set_title("A. ROC (out-of-sample)"); ax[0].legend(fontsize=7)
    br = float(y[ok].mean()); ax[1].axhline(br, color="k", ls=":"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title(f"B. Precision-recall (base rate {br:.3f})")
    for m, col in (("p_M2_+shape(non-TDA)", BLUE), ("p_M4_+TDA_all", RED)):
        if m in d.columns:
            p = d[m].to_numpy(); k = ok & np.isfinite(p)
            qs = np.quantile(p[k], np.linspace(0, 1, 11)); b = np.clip(np.digitize(p[k], qs[1:-1]), 0, 9)
            bins = np.unique(b)
            ax[2].plot([p[k][b == j].mean() for j in bins], [y[k][b == j].mean() for j in bins], "o-", color=col, label=lab(m))
            o = np.argsort(-p[k]); cum = np.cumsum(y[k][o]) / max(y[k].sum(), 1)
            ax[3].plot(np.arange(1, len(cum) + 1) / len(cum), cum, color=col, label=lab(m))
    mx = max(ax[2].get_xlim()[1], ax[2].get_ylim()[1]); ax[2].plot([0, mx], [0, mx], "k:"); ax[2].set_xlabel("mean predicted probability (decile)"); ax[2].set_ylabel("observed frequency"); ax[2].set_title("C. Calibration"); ax[2].legend(fontsize=8)
    ax[3].plot([0, 1], [0, 1], "k:"); ax[3].set_xlabel("share of samples (highest score first)"); ax[3].set_ylabel("share of big moves captured"); ax[3].set_title("D. Cumulative gains"); ax[3].legend(fontsize=8)
    R.figure("oos", "Out-of-sample classification quality of each model (walk-forward)", fig,
             "Predicting a 'big move' (|forward return| above the 95th percentile of the training period). All curves use only predictions made on data the model never saw. The primary comparison adds persistence to depth controls.")
    R.table("oos_metrics", "Out-of-sample classification metrics", pl.DataFrame(rows), "AUC = area under ROC; PR_AUC = average precision (base rate is the chance level). Walk-forward, purged and embargoed.")

    # per day / regime
    p2, p4 = "p_M2_+shape(non-TDA)", "p_M4_+TDA_all"
    if p2 in d.columns and p4 in d.columns:
        rows = []
        def row(name, m):
            k = m & ok & np.isfinite(d[p2].to_numpy()) & np.isfinite(d[p4].to_numpy())
            if k.sum() < 50 or len(np.unique(y[k])) < 2:
                return
            a2, a4 = roc_auc_score(y[k], d[p2].to_numpy()[k]), roc_auc_score(y[k], d[p4].to_numpy()[k])
            rows.append(dict(subsample=name, N=int(k.sum()), base_rate=float(y[k].mean()), AUC_M2=a2, AUC_M4=a4, delta=a4 - a2))
        row("all", np.ones(len(d), bool))
        for day in sorted(d["day"].unique().to_list()):
            row(f"day {day}", (d["day"] == day).to_numpy())
        rv = d["rv_s50"].to_numpy()
        positive = rv[np.isfinite(rv) & (rv > 0) & ok]
        row("Zero volatility", rv == 0)
        if positive.size:
            cut = np.median(positive)
            row(f"Positive, up to {cut:.4g} bps", (rv > 0) & (rv <= cut))
            row(f"Above {cut:.4g} bps", rv > cut)
        hr = d["hour_utc"].to_numpy()
        for nm, mk in (("UTC 00-08", hr < 8), ("UTC 08-16", (hr >= 8) & (hr < 16)), ("UTC 16-24", hr >= 16)):
            row(nm, mk)
        t = pl.DataFrame(rows)
        R.table("subsamples", "Does the topology gain hold across days, volatility regimes and sessions?", t, "delta = AUC gain over depth controls on the same out-of-sample rows. A gain that is positive in most rows is more convincing than a large average driven by one subsample.")
        fig, ax = plt.subplots(figsize=(11, max(3, 0.34 * len(rows))))
        ax.barh([r["subsample"] for r in rows][::-1], [r["delta"] for r in rows][::-1], color=[GREEN if r["delta"] > 0 else RED for r in rows][::-1])
        ax.axvline(0, color="k"); ax.set_xlabel("AUC gain over depth controls"); ax.set_title("Topology gain by subsample (out-of-sample)")
        R.figure("subsamples", "Topology gain by day, regime and session", fig, "Green = topology helps in that subsample; red = hurts.")


def sec_results_tables(R: Report):
    ab = R.find("ablation_*.csv"); bt = R.find("bootstrap_*.csv"); nl = R.find("null_*.csv"); im = R.find("importance_M4_*.csv"); rb = R.find("robustness_horizons.csv"); dg = R.find("drop_groups_*.csv")
    if ab:
        a = pl.read_csv(ab)
        R.table("ablation", "Walk-forward ablation (out-of-sample)", a, "AUC of the seed-averaged predictions, standard deviation of individual seed AUCs (auc_sd), PR-AUC and Spearman IC. The depth-control model includes extrema. The full model adds persistence features.")
    if bt:
        b = pl.read_csv(bt)
        R.table("bootstrap", "Paired block-bootstrap of AUC differences", b, "Blocks of 300 consecutive samples (5 minutes). d_lo95/d_hi95 = 95% interval of the AUC gain from adding the group in 'added'. An interval entirely above 0 is the evidence we need. A dash means too few blocks (< 20 five-minute blocks) for a meaningful bootstrap - more days are needed.")
    if nl:
        R.table("null", "Permutation null: topology columns block-shuffled", pl.read_csv(nl), "If shuffling the topology features leaves performance equal to the real model, the topology features carry no information.")
    if dg:
        R.table("dropgroups", "Drop-one-group ablation", pl.read_csv(dg), "Change in AUC when a feature group is removed from M4 (negative = group matters).")
    if im:
        d = pl.read_csv(im).head(20)
        fig, ax = plt.subplots(figsize=(9, 6.2))
        colmap = {"core": GREY, "ofi": "#bbbbbb", "shape": BLUE, "tda_level": RED, "tda_all": ORANGE, "other": "k"}
        ax.barh(d["feature"].to_list()[::-1], d["gain"].to_numpy()[::-1], color=[colmap.get(g, "k") for g in d["group"].to_list()[::-1]])
        ax.set_xlabel("LightGBM gain importance (last walk-forward fold)"); ax.set_title("Top features of the persistence model (red/orange = topology)")
        R.figure("importance", "Feature importance", fig, "Gain importance is model-specific and biased toward high-cardinality features; use together with the drop-group table and permutation null.")
    if rb:
        r = pl.read_csv(rb)
        R.table("robust_horizon", "Robustness across forecast horizons", r, "Delta = AUC gain over depth controls with block-bootstrap 95% interval. Consistent sign across horizons is evidence against a horizon-specific fluke.")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        y = np.arange(r.height)
        ax.errorbar(r["delta"], y, xerr=[np.nan_to_num(np.clip((r["delta"] - r["d_lo95"]).to_numpy(), 0, None)), np.nan_to_num(np.clip((r["d_hi95"] - r["delta"]).to_numpy(), 0, None))], fmt="o", color=RED, capsize=4)
        ax.axvline(0, color="k"); ax.set_yticks(y); ax.set_yticklabels([f"{s:g} s" for s in r["horizon_s"]]); ax.set_xlabel("AUC gain from topology (95% CI)"); ax.set_title("Forest plot by horizon")
        R.figure("forest", "Robustness: topology gain by horizon", fig, "Intervals crossing 0 mean the gain is not statistically distinguishable from zero at that horizon.")
    trials = Path(C.REPORTS) / "trials.jsonl"
    if trials.exists():
        n = sum(1 for _ in open(trials))
        R.note(f"Multiple testing: {n} evaluation runs have been logged. Bonferroni-adjusted 5% threshold = {0.05 / max(n, 1):.4f}. Report this number next to every headline result.")


def sec_economics(R: Report):
    sp, sf = R.find("sim_policies.csv"), R.find("sim_fills.parquet")
    if not sp:
        return
    R.table("economics", "Quote-pulling simulation: policies compared", pl.read_csv(sp),
            "always = never pull; signal = pull both quotes when the signature fires; random = pull with the same frequency at random (the control that matters). Markouts in bps per fill vs the mid after the holding horizon. Optimistic fill model (queue position only as a fill probability).")
    if sf:
        f = pl.read_parquet(sf)
        fig, ax = plt.subplots(1, 2, figsize=(14, 4))
        colmap = {"always": GREY, "signal": RED, "random": BLUE}
        stats = []
        for pol in ("always", "signal", "random"):
            g = f.filter(pl.col("policy") == pol).sort("grid_ms")
            if g.height == 0:
                continue
            ax[0].plot((g["grid_ms"].to_numpy() - g["grid_ms"].min()) / 3.6e6, np.cumsum(g["markout_bps"].to_numpy()), color=colmap[pol], label=f"{pol} (n={g.height})")
            ax[1].hist(g["markout_bps"].to_numpy(), bins=80, histtype="step", color=colmap[pol], density=True, label=pol)
            x = g["markout_bps"].to_numpy()
            stats.append(dict(policy=pol, fills=len(x), mean_bps=x.mean(), se_bps=x.std() / np.sqrt(len(x)), t_vs_0=x.mean() / (x.std() / np.sqrt(len(x)) + 1e-12),
                              pct_negative=100 * np.mean(x < 0), p5=np.quantile(x, 0.05), p95=np.quantile(x, 0.95)))
        ax[0].set_xlabel("hours into the out-of-sample period"); ax[0].set_ylabel("cumulative markout (bps)"); ax[0].set_title("A. Cumulative markout of filled quotes"); ax[0].legend()
        ax[1].set_xlabel("markout per fill (bps)"); ax[1].set_title("B. Distribution of per-fill markouts"); ax[1].legend(); ax[1].set_yscale("log")
        R.figure("sim_curves", "Simulation: cumulative markout and distribution", fig,
                 "Pulling quotes removes some fills; it helps only if the REMOVED fills were worse than average. Compare 'signal' with 'random', not with 'always'.")
        R.table("sim_fillstats", "Per-fill markout statistics", pl.DataFrame(stats), "t_vs_0 uses an ordinary standard error (fills are not independent); treat as indicative only.")
        # block bootstrap of signal - random total markout
        def blocksum(g):
            b_ = (g["grid_ms"] // 300_000).to_numpy(); m_ = g["markout_bps"].to_numpy()
            return {k: float(m_[b_ == k].sum()) for k in np.unique(b_)}
        gs, gr = f.filter(pl.col("policy") == "signal"), f.filter(pl.col("policy") == "random")
        if gs.height and gr.height:
            ss, sr = blocksum(gs), blocksum(gr)
            allb = sorted(set(ss) | set(sr))
            dif = np.array([ss.get(k, 0.0) - sr.get(k, 0.0) for k in allb])
            rng = np.random.default_rng(0)
            bs = np.array([rng.choice(dif, len(dif)).sum() for _ in range(2000)])
            R.note(f"Signal minus random pulling, total markout: {dif.sum():+.2f} bps over {len(allb)} five-minute blocks; block-bootstrap 95% interval "
                   f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] bps. Positive and excluding 0 would mean the signal removes more adverse fills than random pulling.")


def sec_mechanism(R: Report):
    mp = R.find("mechanism_dose_response.csv")
    if mp:
        R.table("dose_response", "Dose-response by signature decile", pl.read_csv(mp), "From the mechanism study: forward move size by signature decile.")
    ms = R.find("mechanism_sweeps.csv")
    if ms:
        E_ = pl.read_csv(ms)
        g = E_.group_by("sig_on").agg(pl.len().alias("n"), pl.col("refill").median().alias("median_refill_steps"), (pl.col("refill") <= 10).mean().alias("refilled_1s"),
                                      (pl.col("refill") <= 50).mean().alias("refilled_5s"), pl.col("move10").mean().alias("signed_move_1s_bps"), pl.col("move50").mean().alias("signed_move_5s_bps")).sort("sig_on")
        R.table("sweeps", "Sweep event study: depth refill and repricing", g, "sig_on = a vacuum signature was present before the sweep. Slower refill and a larger continued move when sig_on is true support the mechanism.")


def sec_compute(R: Report, inst: str):
    import time as _t
    import tda_features as T, tda_cross as X
    rng = np.random.default_rng(0); K = C.PROTO.n_bins
    Z = np.log1p(rng.lognormal(0, .6, (C.PROTO.window, 2 * K))); Z3 = np.log1p(rng.lognormal(0, .6, (3, X.WC, 2 * K)))
    def bench(fn, n=60):
        fn(); t0 = _t.perf_counter()
        for _ in range(n):
            fn()
        return (_t.perf_counter() - t0) / n * 1000
    t2 = bench(lambda: T.window_features(Z, C.PROTO, None, K)); t3 = bench(lambda: X.cross_features(Z3, C.PROTO))
    per_day = 86_400_000 / C.PROTO.grid_ms / C.PROTO.stride
    mf = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    sec = [m["seconds"] for m in mf.values() if m.get("seconds")]
    rows = [("Cubical persistence, 2D window (3 filtrations), ms", round(t2, 2)), ("Cubical persistence, 3D cross-venue, ms", round(t3, 2)),
            ("Windows per day", int(per_day)), ("TDA core-minutes per day (single core)", round(per_day * t2 / 60000, 1)),
            (f"TDA core-hours for {C.N_DAYS} days", round(per_day * t2 / 3.6e6 * C.N_DAYS, 1)),
            ("Raw-to-panel seconds per day (mean over processed days)", round(float(np.mean(sec)), 1) if sec else "n/a")]
    R.table("compute", "Computational cost", pl.DataFrame({"item": [r[0] for r in rows], "value": [str(r[1]) for r in rows]}),
            "Measured on this machine, pure Python/GUDHI. These timings cover feature computation only.")


# ----------------------------------------------------------------------------------------------------- quality + cross sections
def sec_quality(R: Report, inst: str):
    import health
    dq = health.day_quality(inst)
    if dq.height == 0 or "verdict" not in dq.columns:
        raise ValueError("no processed days")
    manifests = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    dq = dq.with_columns(pl.Series("adjacent_grid", [manifests.get(day, {}).get("trade_in_book") for day in dq["day"]]))
    cols = [c for c in ["day", "split", "verdict", "valid_frac", "n_gaps", "invalid_sec", "trade_in_book", "adjacent_grid", "snap_mismatch", "snaps_bad", "snaps_checked", "crossed", "n_trades", "reason"] if c in dq.columns]
    cnt = dict(dq["verdict"].value_counts().iter_rows())
    R.table("quality", f"Per-day data quality gates ({inst})", dq.select(cols),
            f"PASS {cnt.get('PASS', 0)}, WARN {cnt.get('WARN', 0)}, FAIL {cnt.get('FAIL', 0)}, PENDING {cnt.get('PENDING', 0)}. FAIL days are quarantined (excluded from every analysis). "
            "valid_frac = share of the day with a trustworthy book; trade_in_book = agreement within ±200 ms and $1; adjacent_grid = agreement across adjacent grid points with the same $1 margin; snap_mismatch = disagreement between the replayed book and exchange snapshots.")
    p = dq.filter(pl.col("verdict").is_in(["PASS", "WARN", "FAIL"]))
    if p.height:
        fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
        col = [GREEN if v == "PASS" else ORANGE if v == "WARN" else RED for v in p["verdict"].to_list()]
        x = np.arange(p.height)
        for a_, (c, t) in zip(ax, (("valid_frac", "usable fraction of each day"), ("trade_in_book", "Trade agreement (±200 ms and $1)"), ("n_gaps", "update-ID gaps"))):
            a_.bar(x, np.nan_to_num(p[c].to_numpy().astype(float)), color=col); a_.set_title(t); a_.set_xlabel("day index (chronological)")
        ax[1].clear()
        ax[1].plot(x,p["trade_in_book"].to_numpy(),label="Within ±200 ms",color=BLUE)
        ax[1].plot(x,p["adjacent_grid"].to_numpy(),label="Adjacent grid",color=ORANGE)
        ax[1].set_title("Trade agreement (both allow $1)"); ax[1].set_xlabel("Day index"); ax[1].legend()
        ax[0].axhline(0.8, color="k", ls=":"); ax[1].axhline(0.99, color="k", ls=":")
        R.figure("quality", f"Data quality across days ({inst})", fig, "Green = pass, orange = warn, red = fail (quarantined). Dotted lines are the gate thresholds.")
    bad = dq.filter(pl.col("verdict") == "FAIL")
    if bad.height:
        R.note(f"{bad.height} day(s) of {inst} FAILED the gates and were excluded: " + ", ".join(bad["day"].to_list()[:12]))


def sec_cross(R: Report, a: str, b: str, horizon: int, unlock_test: bool = False):
    from cross_features import tag
    t = tag(a, b)
    al = C.work_dir(t, "alignment") / "alignment_dev_val_v2.csv"
    if al.exists() and pl.read_csv(al).height:
        T = pl.read_csv(al)
        R.table("alignment", f"Venue alignment by day: {a} vs {b}", T,
                "best_lag_ms > 0 means the first venue leads. At a 100 ms grid the lag resolution is 100 ms; a peak at 0 only says the venues are no more than ~100 ms apart. gg_weight = Gonzalo-Granger permanent-component weight "
                "(estimated on the longest continuous one-second segment; missing entries indicate unavailable estimates). basis_halflife_s = AR(1)-implied half-life of the basis at 1 s sampling.")
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.9)); x = np.arange(T.height)
        lagv = T["best_lag_ms"].to_numpy().astype(float); lim = max(np.nanmax(np.abs(lagv)) if len(lagv) else 0, C.PROTO.grid_ms) * 2
        ax[0].scatter(x, lagv, color=BLUE, s=55); ax[0].axhline(0, color="k", lw=0.8); ax[0].set_ylim(-lim, lim)
        ax[0].set_title("A. Lead-lag peak (ms)"); ax[0].set_xlabel("day index"); ax[0].text(0.03, 0.04, f"grid resolution = {C.PROTO.grid_ms} ms;\n>0: {a} leads", transform=ax[0].transAxes, fontsize=8)
        ggw = T["gg_weight_a"].to_numpy().astype(float)
        ax[1].bar(x, ggw, color=ORANGE); ax[1].axhline(0.5, color="k", ls=":"); ax[1].set_title(f"B. Price-discovery weight of {a}")
        if not np.isfinite(ggw).any():
            ax[1].text(0.5, 0.5, "Estimate unavailable", transform=ax[1].transAxes, ha="center", va="center")
        ax[2].errorbar(x, T["basis_mean_bps"].to_numpy(), yerr=T["basis_sd_bps"].to_numpy(), fmt="o", color=GREEN, capsize=3); ax[2].axhline(0, color="k", lw=0.8); ax[2].set_title("C. Basis mean ± sd (bps)")
        cv = C.work_dir(t, "alignment") / "leadlag_dev_val_v2.parquet"
        if cv.exists():
            c = pl.read_parquet(cv).group_by("lag_steps").agg(pl.col("corr").mean().alias("m"), pl.col("corr").std().alias("s")).sort("lag_steps")
            ax[3].plot(c["lag_steps"] * C.PROTO.grid_ms, c["m"], color=RED); ax[3].fill_between(c["lag_steps"] * C.PROTO.grid_ms, c["m"] - c["s"].fill_null(0), c["m"] + c["s"].fill_null(0), color=RED, alpha=0.2)
            ax[3].axvline(0, color="k", lw=0.8); ax[3].set_xlabel("lag (ms); >0: first venue leads"); ax[3].set_title("D. Mean cross-correlation of returns")
        R.figure("alignment", f"Cross-venue alignment: {a} vs {b}", fig, "Clock alignment is the first thing a referee checks: a lead of an implausible size usually means clock skew, not price discovery.")
    else:
        R.note("No alignment table: run the cross-venue stage (needs both venues processed).")
    import cross_eval as CE
    ds = CE.load_cross_dataset(a, b, unlock_test)
    from statsmodels.tsa.stattools import adfuller
    x = ds["basis_bps"].to_numpy().astype(float); ac = continuous_acf(x, ds["grid_ms"].to_numpy(), 120); x = x[np.isfinite(x)]
    phi = float(ac[1]); hl = float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan
    q = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])
    R.table("basis", f"Descriptive statistics of the {a}-{b} basis (bps)", pl.DataFrame([dict(N=len(x), mean=x.mean(), sd=x.std(), p1=q[0], p25=q[1], median=q[2], p75=q[3], p99=q[4], skew=float(sps.skew(x)),
                                                                                         ex_kurtosis=float(sps.kurtosis(x)), AR1_1s=phi, halflife_s=hl, ADF_p=float(adfuller(x[:20000], maxlag=5, autolag=None)[1]))]),
            "A stationary basis with a short half-life is what makes dislocations tradable; a unit-root basis would indicate the venues are not tied together.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].hist(np.clip(x, *np.quantile(x, [0.001, 0.999])), bins=100, color=GREEN); ax[0].set_title("A. Basis distribution (bps)")
    ax[1].vlines(range(1, 121), 0, ac[1:], color=BLUE); ax[1].set_title("B. Basis autocorrelation (seconds)"); ax[1].set_xlabel("lag (s)")
    R.figure("basis", "The basis", fig, "Fast decay of the autocorrelation = quick mean reversion.")
    ab = R.find("cross_ablation_*.csv"); bt = R.find("cross_bootstrap_*.csv"); nl = R.find("cross_null_*.csv"); im = R.find("cross_importance_*.csv"); oo = R.find("cross_oos_predictions_*.parquet")
    if ab:
        R.table("cross_ablation", "Cross-venue dislocation prediction: walk-forward ablation", pl.read_csv(ab),
                "Target: a big move of the basis (|d basis| above the training-period 95th percentile) within the horizon. C0 = basis and cross-venue flow differences; C1 adds each venue's own features; C2 adds non-topological shape; "
                "C3 adds per-venue topology; C4 adds cross-venue (3D) topology. KEY COMPARISON: C3/C4 vs C2.")
    if bt:
        R.table("cross_bootstrap", "Cross-venue: paired block-bootstrap of AUC differences", pl.read_csv(bt), "A dash means fewer than 20 five-minute blocks: not enough data for a bootstrap interval.")
    if nl:
        R.table("cross_null", "Cross-venue: permutation null (all topology columns shuffled)", pl.read_csv(nl), "The shuffled model must not beat C2.")
    if oo:
        d = pl.read_parquet(oo).filter(pl.col("fold") >= 0); y = d["y"].to_numpy(); ok = np.isfinite(y)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); rows = []
        for m in [c for c in d.columns if c.startswith("p_")]:
            pr_ = d[m].to_numpy(); k = ok & np.isfinite(pr_)
            if k.sum() < 50 or len(np.unique(y[k])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y[k], pr_[k]); a_ = roc_auc_score(y[k], pr_[k]); ax[0].plot(fpr, tpr, label=f"{MODEL_NAMES.get(m[2:], m[2:])} ({a_:.3f})")
            pp, rr, _ = precision_recall_curve(y[k], pr_[k]); ax[1].plot(rr, pp, label=MODEL_NAMES.get(m[2:], m[2:]))
            rows.append(dict(model=m[2:], AUC=a_, PR_AUC=average_precision_score(y[k], pr_[k]), base_rate=float(y[k].mean()), N=int(k.sum())))
        ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("A. ROC (out-of-sample)"); ax[0].legend(fontsize=7); ax[1].axhline(float(y[ok].mean()), color="k", ls=":"); ax[1].set_title("B. Precision-recall")
        R.figure("cross_oos", "Cross-venue models, out-of-sample", fig, "Predicting a big dislocation of the basis.")
        R.table("cross_oos_metrics", "Cross-venue out-of-sample metrics", pl.DataFrame(rows), "")
    if im:
        d = pl.read_csv(im).head(20)
        fig, ax = plt.subplots(figsize=(10, 6.2)); cm = {"simple": GREY, "venue_core": "#bbbbbb", "venue_shape": BLUE, "venue_tda": RED, "venue_tda_change": ORANGE, "cross_tda": PURPLE, "other": "k"}
        ax.barh(d["feature"].to_list()[::-1], d["gain"].to_numpy()[::-1], color=[cm.get(g, "k") for g in d["group"].to_list()[::-1]]); ax.set_title("Top-20 features (red/orange/purple = topology)")
        R.figure("cross_importance", "Cross-venue feature importance", fig, "")
    # HAC regressions of |d basis| on nested specs
    dep = f"dbasis_{horizon}"
    sa, sb = f"__{a}", f"__{b}"
    simple = [c for c in ["basis_bps", "basis_chg_10", "basis_chg_40", "past_ret_gap_10", "d_ofi1_s10", "d_imb_l1", "d_log_depth_near", "d_spread_bps", "d_rv_s50"] if c in ds.columns]
    shape = [c for c in [f"shape_gap_run{sa}", f"shape_gap_run{sb}", f"shape_cc_n{sa}", f"shape_cc_n{sb}"] if c in ds.columns]
    shape += [c for c in [f"{name}{suffix}" for suffix in (sa, sb) for name in ("z_min", "z_max", "depth_range")] + ["sig_max", "sig_diff", "x_z_min", "x_h0_maxp", "x_nv_low", "x_low_frac"] if c in ds.columns]
    vtda = [c for c in [f"lo_h0_total{sa}", f"lo_h0_total{sb}"] if c in ds.columns]
    xtda = [c for c in ["x_h0_total", "x_h1_total"] if c in ds.columns]
    allc = list(dict.fromkeys(simple + shape + vtda + xtda))
    sub = ds.select([dep] + allc).to_numpy().astype(float); sub = sub[np.isfinite(sub).all(1)]
    if len(sub) > 200:
        y = np.abs(sub[:, 0]); y = np.clip(y, None, np.quantile(y, 0.999))
        X = (sub[:, 1:] - sub[:, 1:].mean(0)) / (sub[:, 1:].std(0) + 1e-12); idx = {c: i for i, c in enumerate(allc)}
        specs = [("(1) basis + flow", simple), ("(2) + shape", simple + shape), ("(3) + venue topology", simple + shape + vtda), ("(4) + cross-venue topology", simple + shape + vtda + xtda)]
        fits = []
        for _, cs in specs:
            cs0 = [c for c in cs if X[:, idx[c]].std() > 0]; keep = independent_columns(X[:, [idx[c] for c in cs0]], cs0)
            fits.append((hac_ols(y, X[:, [idx[c] for c in keep]]), keep))
        rows = []
        for v in allc:
            r1, r2 = {"variable": v}, {"variable": ""}
            for k, (m, keep) in enumerate(fits):
                col = specs[k][0]
                if v in keep:
                    j = keep.index(v) + 1; r1[col] = f"{m.params[j]:.4f}{_stars(m.tvalues[j])}"; r2[col] = f"({m.tvalues[j]:.2f})"
                else:
                    r1[col] = ""; r2[col] = ""
            rows += [r1, r2]
        b0 = fits[0][0].rsquared
        rows += [{"variable": "Observations", **{s[0]: f"{int(f[0].nobs):,}" for s, f in zip(specs, fits)}}, {"variable": "R-squared", **{s[0]: f"{f[0].rsquared:.4f}" for s, f in zip(specs, fits)}},
                 {"variable": "Delta R-sq vs (1)", **{s[0]: f"{f[0].rsquared - b0:+.4f}" for s, f in zip(specs, fits)}}]
        R.table("cross_regress", f"Predictive regressions: |basis change over {horizon * C.PROTO.grid_ms / 1000:g}s| (bps)", pl.DataFrame(rows),
                "Standardised regressors, Newey-West (60 lags) t-statistics in parentheses; blank = dropped as collinear. In-sample association; see the walk-forward tables for forecasting evidence.")


# ----------------------------------------------------------------------------------------------------- driver
SECTIONS = (("sample", sec_sample, "inst_ds"), ("descriptive", sec_descriptive, "ds_h"), ("correlation", sec_corr, "ds_h"), ("returns", sec_returns, "ds_h"),
            ("acf", sec_acf, "ds_h"), ("seasonality", sec_seasonality, "ds_h"), ("episodes", sec_episodes, "ds"), ("regressions", sec_regressions, "ds_h"),
            ("quintiles", sec_quintiles, "ds_h"), ("event_study", sec_event_study, "ds"))


def build(inst="fut", horizon=10, unlock_test=False, robust=False, out: Path | None = None, run_dir: Path | None = None, title: str | None = None, quality=True) -> Report:
    ds = E.load_dataset(inst, unlock_test)
    ds = ds.filter(pl.col("lo_h0_maxp").is_finite())
    R = Report(title or f"Liquidity-topology study: {C.INSTRUMENTS[inst].folder}", out, run_dir)
    print(f"[{inst}] dataset rows {ds.height:,}, days {ds['day'].n_unique()}")
    if quality:
        R.safe("quality", sec_quality, R, inst)
    for name, fn, kind in SECTIONS:
        args = {"inst_ds": (inst, ds), "ds_h": (ds, horizon), "ds": (ds,)}[kind]
        print(f"  {name}...", flush=True); R.safe(name, fn, R, *args)
    oos = R.find(f"oos_predictions_big_{horizon}.parquet") or R.find("oos_predictions_big_*.parquet")
    if oos:
        R.safe("oos", sec_oos, R, oos)
    else:
        R.note("No out-of-sample predictions found: run the evaluation stage first to get ROC/PR/calibration/subsample tables.")
    if robust:
        R.safe("robustness", lambda: E.robustness_horizons(inst, 4, unlock_test, run_dir or C.REPORTS))
    R.safe("results_tables", sec_results_tables, R)
    R.safe("economics", sec_economics, R)
    R.safe("mechanism", sec_mechanism, R)
    R.safe("compute", sec_compute, R, inst)
    return R


def run(inst="fut", horizon=10, unlock_test=False, robust=False):
    t0 = time.time()
    R = build(inst, horizon, unlock_test, robust)
    p = R.write_html()
    print(f"\nreport: {p}\ntables (csv + LaTeX): {R.out / 'tables'}\nfigures: {R.out / 'figures'}\nall LaTeX tables in one file: {R.out / 'tables_all.tex'}   ({time.time() - t0:.0f}s)")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY); ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--unlock-test", action="store_true"); ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    run(a.inst, a.horizon, a.unlock_test, a.robust)
