"""
viz.py - charts that explain the data, the topology features and the results.

    python run_pipeline.py viz --day 2026-10-14                       # auto-picks the most interesting 20 minutes
    python run_pipeline.py viz --day 2026-10-14 --start 13:05 --minutes 30
    python run_pipeline.py viz --results                              # charts for the latest stored run (ablation, mechanism, sim)

Writes PNGs to reports/figs/<day>/ and ONE self-contained page reports/dashboard_<day>.html (open it in a browser).
Every figure carries a plain-language 'how to read this' line.
"""
from __future__ import annotations
import argparse, base64, io, time
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import gudhi

import config as C
import common as U
import tda_features as T

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, RED, GREEN, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f"


def _clock(ms_from_midnight_min):
    return FuncFormatter(lambda m, _: f"{int(m // 60) % 24:02d}:{int(m % 60):02d}")


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _minutes(P, steps):
    return ((P["grid_ms"][steps] % 86_400_000) / 60_000.0)


def load_day(inst: str, day: str):
    P = U.load_panel(C.work_dir(inst, "panel") / f"{day}.parquet")
    rd = lambda s: (pl.read_parquet(C.work_dir(inst, s) / f"{day}.parquet") if (C.work_dir(inst, s) / f"{day}.parquet").exists() else None)
    return P, rd("tda"), rd("targets"), rd("features")


def _mid_bps(P):
    mid = 0.5 * (P["bid_tick"].astype(np.float64) + P["ask_tick"]) * float(P["meta"]["tick"])
    return mid


def pick_window(P, tda, minutes: int, start: str | None):
    n = len(P["grid_ms"]); w = minutes * 600
    if start:
        h, m = (int(x) for x in start.split(":"))
        s = int(((h * 60 + m) * 60_000 - (P["grid_ms"][0] % 86_400_000)) / C.PROTO.grid_ms)
    elif tda is not None and tda.height:
        sig = tda["lo_h0_maxp"].to_numpy()
        j = int(np.nanargmax(sig))
        t = (tda["grid_ms"].to_numpy()[j] - P["grid_ms"][0]) // C.PROTO.grid_ms
        s = int(t - w // 2)
    else:
        s = int(np.argmax(np.convolve(P["n_msg"].astype(float), np.ones(w), "valid")))
    s = max(0, min(s, n - w))
    return s, min(w, n - s)


# --------------------------------------------------------------------------------------------- figure 1
def fig_liquidity_map(P, tda, s, w, out: Path):
    K = P["depth"].shape[1] // 2
    bw = C.PROTO.bin_bps
    Dp = U.profile_order(P["depth"][s:s + w]).astype(np.float64)
    med = np.median(Dp[Dp > 0]) if (Dp > 0).any() else 1.0
    Z = np.log1p(Dp / med)
    f = max(1, w // 1400)
    m = (w // f) * f
    Zp = Z[:m].reshape(m // f, f, -1).mean(1)
    t0, t1 = _minutes(P, np.array([s]))[0], _minutes(P, np.array([s + w - 1]))[0]
    fig, ax = plt.subplots(3, 1, figsize=(13, 9.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.2, 1.4], "hspace": 0.3})
    im = ax[0].imshow(Zp.T, aspect="auto", origin="lower", extent=[t0, t1, -K * bw, K * bw], cmap="viridis", interpolation="nearest")
    ax[0].axhline(0, color="white", lw=0.6, alpha=0.7)
    bv, sv = P["buy_vol"][s:s + w].astype(float), P["sell_vol"][s:s + w].astype(float)
    big = max(np.quantile(np.maximum(bv, sv), 0.9995), 1e-9)
    tt = t0 + np.arange(w) * (C.PROTO.grid_ms / 60000.0)
    mb, ms_ = bv >= big, sv >= big
    ax[0].scatter(tt[mb], np.full(mb.sum(), 0.0), marker="^", s=55, c=ORANGE, edgecolor="white", lw=0.8, label="large aggressive BUY (lifts asks)", zorder=5)
    ax[0].scatter(tt[ms_], np.full(ms_.sum(), 0.0), marker="v", s=55, c="#e377c2", edgecolor="white", lw=0.8, label="large aggressive SELL (hits bids)", zorder=5)
    ax[0].legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax[0].set_ylabel("price distance from mid (bps)\nASKS above  |  BIDS below")
    ax[0].set_title("① Liquidity map: how much resting depth sits at each price level, over time")
    cb = fig.colorbar(im, ax=ax[0], pad=0.01, fraction=0.025); cb.set_label("depth (log scale)\nDARK = thin / vacuum")
    mid = _mid_bps(P)[s:s + w]
    ax[1].plot(tt, (mid / mid[0] - 1) * 1e4, color=BLUE, lw=1.1)
    inval = ~P["valid"][s:s + w]
    if inval.any():
        ax[1].fill_between(tt, *ax[1].get_ylim(), where=inval, color=GREY, alpha=0.35, label="book invalid (data gap)")
        ax[1].legend(fontsize=8)
    ax[1].set_ylabel("mid price\n(bps vs start)"); ax[1].set_title("② Mid price", loc="left", fontsize=10)
    if tda is not None and tda.height:
        g = tda.filter((pl.col("grid_ms") >= P["grid_ms"][s]) & (pl.col("grid_ms") <= P["grid_ms"][s + w - 1]))
        tm = (g["grid_ms"].to_numpy() % 86_400_000) / 60_000.0
        ax[2].plot(tm, g["lo_h0_maxp"].to_numpy(), color=RED, lw=1.2, label="vacuum signature  (lo_h0_maxp)")
        thr = float(tda["lo_h0_maxp"].drop_nans().quantile(0.9))
        ax[2].axhline(thr, color=RED, ls=":", lw=1, label="top-10% level of this day")
        ax[2].legend(fontsize=8, loc="upper left")
    ax[2].set_ylabel("topology\nsignature"); ax[2].set_title("③ Topological vacuum signature (high = a thin region, deeper than its surroundings)", loc="left", fontsize=10)
    ax[2].set_xlabel("time of day (UTC)"); ax[2].xaxis.set_major_formatter(_clock(None))
    ax[0].set_xlim(t0, t1)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------- figure 2
def fig_window_anatomy(P, t, label, out: Path, caption_feats=True):
    K = P["depth"].shape[1] // 2
    W = C.PROTO.window
    Dfull = U.profile_order(P["depth"])
    Z = T.surface(Dfull, int(t), W)
    if Z is None:
        return None
    f, _ = T.window_features(Z, C.PROTO, None, K)
    zmax, zmin = float(Z.max()), float(Z.min())
    cc = gudhi.CubicalComplex(top_dimensional_cells=Z); cc.compute_persistence()
    iv0 = T._clipped(cc.persistence_intervals_in_dimension(0), zmax)
    iv1 = T._clipped(cc.persistence_intervals_in_dimension(1), zmax)
    fig = plt.figure(figsize=(15, 4.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1.15, 1.05], wspace=0.5)
    a0 = fig.add_subplot(gs[0]); bw = C.PROTO.bin_bps
    im = a0.imshow(Z, aspect="auto", origin="lower", extent=[-K * bw, K * bw, -W * 0.1, 0], cmap="viridis")
    a0.scatter([f["lo_min_loc_dist_bps"]], [-f["lo_min_loc_age"] * 0.1], marker="*", s=220, c="white", edgecolor="red", lw=1.5, zorder=5, label="deepest basin")
    a0.axvline(0, color="white", lw=0.6, alpha=0.6)
    a0.set_xlabel("price distance from mid (bps)   ◄ bids | asks ►"); a0.set_ylabel("seconds before now")
    a0.set_title("A. The window the model sees\n(5 s of depth, dark = thin)"); a0.legend(loc="upper right", fontsize=8); a0.grid(False)
    fig.colorbar(im, ax=a0, fraction=0.05, pad=0.04).set_label("depth (log)")
    a1 = fig.add_subplot(gs[1])
    lim = [min(zmin, 0) - 0.03, zmax + 0.03]
    a1.plot(lim, lim, color=GREY, lw=1)
    if len(iv0): a1.scatter(iv0[:, 0], iv0[:, 1], s=26, c=BLUE, alpha=0.8, label=f"H0  basins ({len(iv0)})")
    if len(iv1): a1.scatter(iv1[:, 0], iv1[:, 1], s=26, marker="^", c=ORANGE, alpha=0.8, label=f"H1  rings ({len(iv1)})")
    a1.set_xlim(lim); a1.set_ylim(lim); a1.set_xlabel("birth level  (when the feature appears)"); a1.set_ylabel("death level  (when it merges)")
    a1.set_title("B. Persistence diagram\nfar above the diagonal = significant"); a1.legend(fontsize=8, loc="lower right")
    a2 = fig.add_subplot(gs[2])
    bars = sorted([(b, d, 0) for b, d in iv0] + [(b, d, 1) for b, d in iv1], key=lambda x: -(x[1] - x[0]))[:22]
    for i, (b, d, k) in enumerate(bars):
        a2.hlines(i, b, d, color=BLUE if k == 0 else ORANGE, lw=3.2)
    a2.invert_yaxis(); a2.set_yticks([]); a2.set_xlabel("filtration level")
    a2.set_title("C. Barcode: 22 longest bars\n(long bar = persistent structure)")
    a3 = fig.add_subplot(gs[3]); a3.axis("off")
    txt = [f"{label}", "", f"time  {time.strftime('%H:%M:%S', time.gmtime(P['grid_ms'][t] / 1000))} UTC", "",
           f"vacuum signature   {f['lo_h0_maxp']:.3f}", f"low-depth components @0.25   {f['lo_h0_betti@0.25']}",
           f"total persistence (H0)   {f['lo_h0_total']:.2f}", f"rings (H1) with persistence>0.1   {f['lo_h1_n_bars']}",
           f"deepest basin at   {f['lo_min_loc_dist_bps']:+.1f} bps", "",
           "How to read: the long blue bar is the", "deepest thin region (a 'vacuum'). If", "it sits far above the diagonal and",
           "there is ONE low-depth component,", "the book has a contiguous hole;", "scattered noise gives many short bars."]
    a3.text(0, 1, "\n".join(txt), va="top", fontsize=9.4, family="DejaVu Sans")
    return _save(fig, out)


# --------------------------------------------------------------------------------------------- figure 3
def fig_signature_vs_move(tda, tg, horizon, out: Path):
    J = tda.join(tg, on="grid_ms")
    ret = J[f"ret_{horizon}"].to_numpy(); sig = J["lo_h0_maxp"].to_numpy()
    ok = np.isfinite(ret) & np.isfinite(sig)
    sig, ar = sig[ok], np.abs(ret[ok])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].hist(sig, bins=60, color=RED, alpha=0.8)
    q = np.quantile(sig, 0.9); ax[0].axvline(q, color="k", ls=":", label=f"top 10% ≥ {q:.2f}"); ax[0].legend()
    ax[0].set_xlabel("vacuum signature"); ax[0].set_ylabel("number of 1-second samples"); ax[0].set_title("A. How often is the signature large?")
    edges = np.quantile(sig, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(sig, edges[1:-1]), 0, 9)
    mean = np.array([ar[idx == d].mean() if (idx == d).any() else np.nan for d in range(10)])
    sem = np.array([ar[idx == d].std() / np.sqrt(max((idx == d).sum(), 1)) if (idx == d).any() else np.nan for d in range(10)])
    ax[1].bar(range(10), mean, yerr=sem, color=BLUE, capsize=3)
    ax[1].set_xticks(range(10)); ax[1].set_xticklabels([str(i + 1) for i in range(10)])
    ax[1].set_xlabel("signature decile (1 = smallest, 10 = largest)"); ax[1].set_ylabel(f"mean |forward return| over {horizon/10:.1f}s (bps)")
    ax[1].set_title("B. Dose-response: bigger signature → bigger move?")
    top = sig >= q
    cats = ["all samples", "top-10% signature"]; vals = [ar.mean(), ar[top].mean()]
    ax[2].bar(cats, vals, color=[GREY, RED])
    for i, v in enumerate(vals): ax[2].text(i, v, f"{v:.4f}", ha="center", va="bottom")
    ax[2].set_ylabel("mean |forward return| (bps)"); ax[2].set_title("C. Moves after a strong signature vs normal")
    fig.suptitle("Does the vacuum signature precede larger price moves?  (descriptive - the real test is the walk-forward ablation)", y=1.02, fontsize=11)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------- figure 4
def fig_day_overview(P, tda, day, out: Path):
    n = len(P["grid_ms"]); f = max(1, n // 3000); m = (n // f) * f
    tm = ((P["grid_ms"][:m:f] % 86_400_000) / 60_000.0)
    mid = _mid_bps(P)
    fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True, gridspec_kw={"hspace": 0.12})
    ax[0].plot(tm, mid[:m:f], color=BLUE, lw=0.9); ax[0].set_ylabel("mid price")
    inval = ~P["valid"][:m:f]
    for a in ax:
        a.fill_between(tm, 0, 1, where=inval, transform=a.get_xaxis_transform(), color=GREY, alpha=0.3, lw=0)
    ax[0].set_title(f"{day} - whole-day overview (grey = book invalid because of a data gap, until the next snapshot)")
    spread = ((P["ask_tick"] - P["bid_tick"]).astype(float) * float(P["meta"]["tick"]) / mid * 1e4)
    ax[1].plot(tm, spread[:m:f], color=GREEN, lw=0.7); ax[1].set_ylabel("spread (bps)"); ax[1].set_ylim(0, max(np.nanpercentile(spread, 99.5), 0.2))
    rate = (P["n_msg"][:m].reshape(-1, f).sum(1) / (f * C.PROTO.grid_ms / 1000.0))
    ax[2].plot(tm, rate, color=ORANGE, lw=0.7); ax[2].set_ylabel("book updates / s")
    if tda is not None and tda.height:
        tt = (tda["grid_ms"].to_numpy() % 86_400_000) / 60_000.0
        ax[3].plot(tt, tda["lo_h0_maxp"].to_numpy(), color=RED, lw=0.7)
        ax[3].axhline(float(tda["lo_h0_maxp"].drop_nans().quantile(0.9)), color=RED, ls=":", lw=1)
    ax[3].set_ylabel("vacuum signature"); ax[3].set_xlabel("time of day (UTC)"); ax[3].xaxis.set_major_formatter(_clock(None))
    return _save(fig, out)


# --------------------------------------------------------------------------------------------- figure 5
def fig_data_quality(inst, out: Path):
    last = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    if not last:
        return None
    days = sorted(last)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    x = np.arange(len(days)); lab = [d[5:] for d in days]
    def bar(a, key, title, thr=None, good_high=True, fmt="{:.3f}"):
        v = np.array([last[d].get(key) if last[d].get(key) is not None else np.nan for d in days], float)
        col = [(GREEN if (thr is None or (v_ >= thr if good_high else v_ <= thr)) else RED) for v_ in v]
        a.bar(x, v, color=col); a.set_xticks(x); a.set_xticklabels(lab, rotation=45, ha="right"); a.set_title(title)
        if thr is not None: a.axhline(thr, color="k", ls=":", lw=1)
        for i, vv in enumerate(v): a.text(i, vv, fmt.format(vv), ha="center", va="bottom", fontsize=8)
    bar(ax[0], "valid_frac", "usable fraction of the day", 0.80)
    bar(ax[1], "trade_in_book", "trades priced inside the book", 0.99)
    bar(ax[2], "n_gaps", "update-ID gaps (count)", None, fmt="{:.0f}")
    bar(ax[3], "invalid_sec", "seconds the book was invalid", None, fmt="{:.0f}")
    fig.suptitle("Data quality per day (green = passes the gate, red = look at it)", y=1.04)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------- figure 6 (stored results)
def _latest_run(inst_hint=None):
    runs = sorted((Path(C.REPORTS) / "runs").glob("*"))
    return runs[-1] if runs else None


def fig_results(run_dir: Path, out_dir: Path):
    outs = {}
    ab = next(iter(sorted(run_dir.glob("ablation_*.csv"))), None)
    if ab:
        d = pl.read_csv(ab)
        fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
        key = "auc" if d["auc"].drop_nans().len() else "ic"
        err = d["auc_sd"].fill_nan(0).to_numpy() if "auc_sd" in d.columns and key == "auc" else None
        cols = [GREY, GREY, BLUE, RED, RED, ORANGE][:d.height]
        axs[0].barh(d["model"].to_list()[::-1], d[key].to_numpy()[::-1], xerr=None if err is None else err[::-1], color=cols[::-1], capsize=3)
        lo = np.nanmin(d[key].to_numpy()); axs[0].set_xlim(max(0.45 if key == "auc" else -0.1, lo - 0.05), np.nanmax(d[key].to_numpy()) + 0.03)
        if key == "auc": axs[0].axvline(0.5, color="k", ls=":", lw=1)
        axs[0].set_xlabel(("AUC" if key == "auc" else "IC") + "  (out-of-sample, walk-forward)"); axs[0].set_title("Ablation ladder: does each added feature group help?\nKEY COMPARISON: M3/M4 (with topology) vs M2 (without)")
        dg = next(iter(sorted(run_dir.glob("drop_groups_*.csv"))), None)
        if dg:
            g = pl.read_csv(dg); k2 = "delta_vs_M4"
            colr = [RED if v < 0 else GREEN for v in g[k2].to_numpy()]
            axs[1].barh(g["dropped_group"].to_list()[::-1], g[k2].to_numpy()[::-1], color=colr[::-1])
            axs[1].axvline(0, color="k", lw=1); axs[1].set_xlabel("change in AUC when the group is REMOVED"); axs[1].set_title("Which feature group matters?\n(negative = losing it hurts)")
        outs["ablation"] = _save(fig, out_dir / "results_ablation.png")
    mech = run_dir / "mechanism_dose_response.csv"
    sp = run_dir / "mechanism_sweeps.csv"
    sm = run_dir / "sim_policies.csv"
    if sp.exists():
        E = pl.read_csv(sp)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        for flag, col, nm in ((True, RED, "vacuum signature present"), (False, BLUE, "no signature")):
            r = np.sort(E.filter(pl.col("sig_on") == flag)["refill"].to_numpy())
            if len(r):
                ax[0].step(r * 0.1, np.arange(1, len(r) + 1) / len(r), where="post", color=col, label=f"{nm} (n={len(r)})")
        ax[0].set_xlabel("seconds until the swept side's depth is back to 80%"); ax[0].set_ylabel("fraction refilled"); ax[0].legend()
        ax[0].set_title("Mechanism: does depth refill SLOWER after a sweep when a vacuum was already forming?")
        bp = ax[1].boxplot([E.filter(pl.col("sig_on") == f)["move10"].to_numpy() for f in (True, False)])
        ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(["signature", "none"])        # works on every matplotlib version
        ax[1].axhline(0, color="k", lw=0.8); ax[1].set_ylabel("price move in sweep direction after 1 s (bps)"); ax[1].set_title("Does price keep moving?")
        outs["mechanism"] = _save(fig, out_dir / "results_mechanism.png")
    if sm.exists():
        s = pl.read_csv(sm)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        cl = [GREY, RED, BLUE]
        ax[0].bar(s["policy"], s["total_net_bps"], yerr=s["sd_total"], color=cl[:s.height], capsize=4); ax[0].set_title("Total markout earned (bps)\n(higher = less adverse selection)")
        ax[1].bar(s["policy"], s["mean_markout_bps"], color=cl[:s.height]); ax[1].set_title("Average markout per fill (bps)\nsignal must beat RANDOM pulling")
        fig.suptitle("Quote-pulling simulation (optimistic upper bound: queue position is a simple fill probability)", y=1.04, fontsize=10)
        outs["sim"] = _save(fig, out_dir / "results_sim.png")
    return outs


# --------------------------------------------------------------------------------------------- dashboard
CAPTIONS = {
    "quality": "Did the book reconstruction work? Green bars pass the gate. If a bar is red, charts from that day are not trustworthy.",
    "overview": "The whole day at a glance: price, spread, how busy the feed is, and the topology signature. Grey bands = book invalid (data gap).",
    "map": "THE key picture. Each column is a moment, each row a price level; bright = lots of resting orders, dark = thin. A dark band that appears and persists is a liquidity vacuum. Triangles are very large aggressive trades.",
    "move": "Descriptive check of the idea: are moves larger after a strong signature? This is not proof - the walk-forward ablation is.",
    "ablation": "The decisive comparison. If the topology bars (M3/M4) are not clearly above M2, topology adds nothing beyond simple shape features.",
    "mechanism": "If the vacuum story is true, depth should refill more slowly after a sweep when a vacuum was already present.",
    "sim": "Pulling quotes on the signal vs pulling the same number of quotes at random. The signal must beat the random control.",
}


def _b64(p: Path):
    return base64.b64encode(p.read_bytes()).decode()


def dashboard(items: list, title: str, out: Path):
    h = [f"<html><head><meta charset='utf-8'><title>{title}</title><style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1280px;margin:24px auto;color:#222}}"
         "img{max-width:100%;border:1px solid #ddd}.cap{background:#f4f7fb;border-left:4px solid #1f77b4;padding:8px 12px;margin:6px 0 26px}"
         "h1{margin-bottom:4px}h2{margin-top:34px}</style></head><body>"
         f"<h1>{title}</h1><p>Generated {time.strftime('%Y-%m-%d %H:%M')}.  Charts explain the data and the model; they are not trading advice.</p>"]
    for head, key, p in items:
        if p is None or not Path(p).exists():
            continue
        h.append(f"<h2>{head}</h2><img src='data:image/png;base64,{_b64(Path(p))}'/><div class='cap'>{CAPTIONS.get(key, '')}</div>")
    h.append("</body></html>")
    out.write_text("\n".join(h), encoding="utf-8")
    return out


def run(inst="fut", day=None, start=None, minutes=20, top=3, horizon=10, results=False, run_dir=None, out_dir=None):
    figs = Path(out_dir) if out_dir else Path(C.REPORTS) / "figs" / f"{inst}_{day or 'results'}"
    items = []
    if day:
        P, tda, tg, _ = load_day(inst, day)
        items.append(("0. Data quality (all processed days)", "quality", fig_data_quality(inst, figs / "data_quality.png")))
        items.append((f"1. {day} overview", "overview", fig_day_overview(P, tda, day, figs / "day_overview.png")))
        s, w = pick_window(P, tda, minutes, start)
        items.append((f"2. Liquidity map - {minutes} min window", "map", fig_liquidity_map(P, tda, s, w, figs / "liquidity_map.png")))
        if tda is not None and tda.height:
            sig = tda["lo_h0_maxp"].to_numpy(); gm = tda["grid_ms"].to_numpy()
            picks, used = [], []
            for j in np.argsort(-np.nan_to_num(sig, nan=-1)):
                if all(abs(gm[j] - u) > 5 * 60_000 for u in used):
                    picks.append(j); used.append(gm[j])
                if len(picks) >= top:
                    break
            med = int(np.nanargmin(np.abs(sig - np.nanmedian(sig))))
            for r, j in enumerate(picks):
                t = int((gm[j] - P["grid_ms"][0]) // C.PROTO.grid_ms)
                items.append((f"3.{r + 1} Anatomy of a STRONG-signature window", "map", fig_window_anatomy(P, t, f"STRONG signature #{r + 1}", figs / f"anatomy_strong_{r + 1}.png")))
            t = int((gm[med] - P["grid_ms"][0]) // C.PROTO.grid_ms)
            items.append(("3.0 Anatomy of a NORMAL window (for contrast)", "map", fig_window_anatomy(P, t, "NORMAL window (median signature)", figs / "anatomy_normal.png")))
            if tg is not None:
                items.append(("4. Signature vs forward moves", "move", fig_signature_vs_move(tda, tg, horizon, figs / "signature_vs_move.png")))
        # replace placeholder captions for anatomy
        items = [(h_, ("anatomy" if h_.startswith("3.") else k), p) for h_, k, p in items]
    if results or day:
        rd = Path(run_dir) if run_dir else _latest_run()
        if rd:
            o = fig_results(rd, figs)
            for k, h_ in (("ablation", "5. Ablation (latest stored run)"), ("mechanism", "6. Mechanism"), ("sim", "7. Quote-pulling simulation")):
                if k in o:
                    items.append((h_, k, o[k]))
    CAPTIONS["anatomy"] = ("Left: the 5-second depth surface the model analyses (star = deepest thin region). Middle: persistence diagram - dots far above the diagonal are significant. "
                           "Right: the same as a barcode. Compare STRONG windows with the NORMAL one: a strong window has one long bar and a single contiguous dark hole.")
    out = (Path(out_dir) if out_dir else Path(C.REPORTS)) / f"dashboard_{inst}_{day or 'results'}.html"
    dashboard(items, f"Liquidity topology - {day or 'stored results'}", out)
    print(f"charts: {figs}\ndashboard: {out}   <- open this file in your browser")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY); ap.add_argument("--day"); ap.add_argument("--start"); ap.add_argument("--minutes", type=int, default=20)
    ap.add_argument("--results", action="store_true"); ap.add_argument("--horizon", type=int, default=10)
    a = ap.parse_args()
    run(a.inst, a.day, a.start, a.minutes, 3, a.horizon, a.results)
