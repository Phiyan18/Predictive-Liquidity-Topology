"""
Stage B - cross-venue dislocation prediction (the original research question).
Target: a BIG move of the basis (|d basis| above the 95th percentile of the training period) within h steps.
Ablation ladder (same purged walk-forward harness as evaluate.py):
  C0  basis + cross-venue flow/imbalance/depth differences + past-return gap     (the 'obvious' cross-venue baseline)
  C1  + each venue's own core + order-flow features
  C2  + each venue's non-topological shape features
  C3  + each venue's topology (per-venue vacuum signatures)
  C4  + CROSS-venue topology (3D cubical complex: venue x time x price)         <- the claim of the original idea
  X0  topology only
KEY COMPARISON: C3/C4 vs C2.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import polars as pl
import config as C
import common as U
import evaluate as E
from cross_features import tag, common_days
from sklearn.metrics import roc_auc_score


def load_cross_dataset(a: str, b: str, unlock_test: bool = False) -> pl.DataFrame:
    t = tag(a, b)
    q = U.load_quarantine(a) | U.load_quarantine(b)
    frames = []
    for d in common_days(a, b):
        sp = C.split_of(d)
        if d in q or sp not in (("dev","val","test") if unlock_test else ("dev","val")):
            continue
        need = [C.work_dir(a, "features") / f"{d}.parquet", C.work_dir(a, "tda") / f"{d}.parquet", C.work_dir(b, "features") / f"{d}.parquet",
                C.work_dir(b, "tda") / f"{d}.parquet", C.work_dir(t, "cross") / f"{d}.parquet"]
        if not all(p.exists() for p in need):
            continue
        def ren(df, s):
            return E.add_depth_range(df).rename({c: f"{c}__{s}" for c in df.columns if c != "grid_ms"})
        fa = ren(pl.read_parquet(need[0]).join(pl.read_parquet(need[1]), on="grid_ms"), a)
        fb = ren(pl.read_parquet(need[2]).join(pl.read_parquet(need[3]), on="grid_ms"), b)
        df = fa.join(fb, on="grid_ms").join(pl.read_parquet(need[4]), on="grid_ms")
        xp = C.work_dir(t, "tda_cross") / f"{d}.parquet"
        if xp.exists():
            xd = pl.read_parquet(xp)
            if xd.height:
                df = df.join(xd, on="grid_ms")
        if df.height:
            frames.append(df.with_columns(pl.lit(d).alias("day"), pl.lit(sp).alias("split")))
    if not frames:
        raise SystemExit("no days with features + tda + cross files for both venues (run the pipeline for both venues first)")
    ds = pl.concat(frames, how="diagonal_relaxed").sort("grid_ms")
    sa, sb = f"__{a}", f"__{b}"
    g = lambda c: pl.col(f"{c}{sa}") - pl.col(f"{c}{sb}")
    add = [g("ofi1_s10").alias("d_ofi1_s10"), g("ofiML_s10").alias("d_ofiML_s10"), g("imb_l1").alias("d_imb_l1"), g("imb_b4").alias("d_imb_b4"),
           g("log_depth_near").alias("d_log_depth_near"), g("spread_bps").alias("d_spread_bps"), g("tfi_s10").alias("d_tfi_s10"), g("rv_s50").alias("d_rv_s50"),
           pl.max_horizontal(f"lo_h0_maxp{sa}", f"lo_h0_maxp{sb}").alias("sig_max"), g("lo_h0_maxp").alias("sig_diff")]
    return ds.with_columns(add)


def cross_groups(cols: list[str], a: str, b: str) -> dict:
    sa, sb = f"__{a}", f"__{b}"
    base_a = [c[:-len(sa)] for c in cols if c.endswith(sa)]
    g = E.feature_groups(base_a)
    suf = lambda lst, s: [f"{c}{s}" for c in lst]
    simple = [c for c in ["basis_bps", "basis_chg_10", "basis_chg_40", "past_ret_gap_10", "past_ret_a_10", "past_ret_b_10", "d_ofi1_s10", "d_ofiML_s10", "d_imb_l1",
                          "d_imb_b4", "d_log_depth_near", "d_spread_bps", "d_tfi_s10", "d_rv_s50"] if c in cols]
    out = {"simple": simple,
           "venue_core": suf(g["core"] + g["ofi"], sa) + suf(g["core"] + g["ofi"], sb),
           "venue_shape": suf(g["shape"] + g["extrema"], sa) + suf(g["shape"] + g["extrema"], sb) + [c for c in ("sig_max", "sig_diff", "x_z_min", "x_h0_maxp", "x_low_frac", "x_nv_low", "x_min_venue") if c in cols],
           "venue_tda": suf(g["tda_level"], sa) + suf(g["tda_level"], sb),
           "venue_tda_change": suf([c for c in g["tda_all"] if c not in g["tda_level"]], sa) + suf([c for c in g["tda_all"] if c not in g["tda_level"]], sb),
           "cross_tda": [c for c in cols if c.startswith(("x_h0_", "x_h1_")) and c != "x_h0_maxp"]}
    return {k: [c for c in v if c in cols] for k, v in out.items()}


def model_sets(gr: dict) -> dict:
    s = {"C0_basis+flow": gr["simple"],
         "C1_+venue_core": gr["simple"] + gr["venue_core"],
         "C2_+shape(non-TDA)": gr["simple"] + gr["venue_core"] + gr["venue_shape"],
         "C3_+TDA_venues": gr["simple"] + gr["venue_core"] + gr["venue_shape"] + gr["venue_tda"] + gr["venue_tda_change"]}
    if gr["cross_tda"]:
        s["C4_+TDA_cross"] = s["C3_+TDA_venues"] + gr["cross_tda"]
    s["X0_TDA_only"] = gr["venue_tda"] + gr["venue_tda_change"] + gr["cross_tda"]
    return {k: v for k, v in s.items() if v}


def run(a="fut", b="spot", horizon=10, n_splits=4, unlock_test=False, out_dir=C.REPORTS, final=False, seeds=1, null_runs=1, primary_only=False):
    t0 = time.time()
    df = load_cross_dataset(a, b, unlock_test or final)
    ts = df["grid_ms"].to_numpy()
    emb = (C.PROTO.embargo_steps + horizon) * C.PROTO.grid_ms
    if final:
        is_test = (df["split"] == "test").to_numpy()
        if not is_test.any():
            raise SystemExit("--final needs processed TEST days in both venues")
        tr = np.nonzero((~is_test) & (ts < ts[is_test].min() - emb))[0]
        folds = [(tr, np.nonzero(is_test)[0])]
    else:
        folds = E.validation_folds(df, n_splits, emb)
    if not folds:
        raise SystemExit("not enough overlapping rows for walk-forward; process more days in both venues")
    db = df[f"dbasis_{horizon}"].to_numpy()
    thr = float(np.nanquantile(np.abs(db[folds[0][0]]), C.PROTO.big_move_q))
    y = np.where(np.isfinite(db), (np.abs(db) > thr).astype(float), np.nan)
    gr = cross_groups(df.columns, a, b)
    sets = model_sets(gr)
    print(f"[cross {a}+{b}] rows={len(df):,} days={df['day'].n_unique()} folds={len(folds)} target |d basis|@{horizon} > {thr:.4f} bps; "
          f"features per model: { {k: len(v) for k, v in sets.items()} }")
    preds, rows, imp = {}, [], {}
    topk = "C4_+TDA_cross" if "C4_+TDA_cross" in sets else "C3_+TDA_venues"
    if primary_only:
        sets = {k: sets[k] for k in ("C2_+shape(non-TDA)", topk)}
    for name, cols in sets.items():
        per = []
        for sd in range(seeds):
            p = E.oof_predict(df, cols, y, folds, "big", model_seed=sd, importance_out=imp if (name == topk and sd == 0) else None)
            per.append(E.score(y, p, "big"))
            if sd == 0:
                preds[name] = p
            else:
                preds[name] += p
        preds[name] /= seeds
        s = E.score(y, preds[name], "big")
        s.update(auc_sd=float(np.nanstd([x["auc"] for x in per])) if seeds > 1 else np.nan, n=per[0]["n"], model=name, n_features=len(cols))
        rows.append(s)
    res = pl.DataFrame(rows).select(["model", "n_features", "n", "auc", "auc_sd", "pr_auc", "ic"])
    print(res)
    auc = roc_auc_score
    pairs = [("C0_basis+flow", "C1_+venue_core"), ("C1_+venue_core", "C2_+shape(non-TDA)"), ("C2_+shape(non-TDA)", "C3_+TDA_venues")]
    if "C4_+TDA_cross" in sets:
        pairs += [("C2_+shape(non-TDA)", "C4_+TDA_cross"), ("C3_+TDA_venues", "C4_+TDA_cross")]
    boot = []
    for p1, p2 in pairs:
        if p1 not in preds or p2 not in preds:
            continue
        lo, hi, pos = E.block_bootstrap_delta(y, preds[p1], preds[p2], auc)
        boot.append(dict(base=p1, added=p2, d_lo95=lo, d_hi95=hi, frac_positive=pos))
    print(pl.DataFrame(boot))
    nulls = []
    topcols = gr["venue_tda"] + gr["venue_tda_change"] + gr["cross_tda"]
    for r in range(null_runs):
        pn = E.ensemble_predict(df, sets[topk], y, folds, "big", seeds, shuffle_cols=topcols, seed=r)
        nulls.append(E.score(y, pn, "big")["auc"])
    base_auc = E.score(y, preds["C2_+shape(non-TDA)"], "big")["auc"]
    print(f"PERMUTATION NULL (all topology columns shuffled): {topk} AUC {np.mean(nulls):.4f} vs C2 {base_auc:.4f} (null should not beat C2)")
    sfx = f"{tag(a, b)}_{horizon}{'_FINAL' if final else ''}"
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res.write_csv(out / f"cross_ablation_{sfx}.csv"); pl.DataFrame(boot).write_csv(out / f"cross_bootstrap_{sfx}.csv")
    pl.DataFrame([dict(model=topk, null_auc=float(np.mean(nulls)), runs=null_runs, c2_auc=base_auc, full_auc=E.score(y, preds[topk], "big")["auc"])]).write_csv(out / f"cross_null_{sfx}.csv")
    fold_id = np.full(len(df), -1, np.int32)
    for i, (_, te) in enumerate(folds):
        fold_id[te] = i
    pl.DataFrame({"grid_ms": ts, "day": df["day"], "split": df["split"], "fold": fold_id, "y": y, **{f"p_{k}": v for k, v in preds.items()}}).write_parquet(out / f"cross_oos_predictions_{sfx}.parquet")
    if imp:
        gmap = {c: k for k, v in gr.items() for c in v}
        pl.DataFrame({"feature": list(imp), "gain": list(imp.values()), "group": [gmap.get(c, "other") for c in imp]}).sort("gain", descending=True).write_csv(out / f"cross_importance_{sfx}.csv")
    trials = Path(C.REPORTS) / "trials.jsonl"
    trials.parent.mkdir(parents=True, exist_ok=True)
    with open(trials, "a") as f:
        f.write(json.dumps(dict(ts=time.time(), inst=tag(a, b), horizon=horizon, target="cross_big_dbasis", splits=n_splits, final=final, proto=str(C.PROTO))) + "\n")
    print(f"done in {time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="fut"); ap.add_argument("--b", default="spot")
    ap.add_argument("--horizon", type=int, default=10); ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--unlock-test", action="store_true"); ap.add_argument("--final", action="store_true")
    x = ap.parse_args()
    run(x.a, x.b, x.horizon, x.splits, x.unlock_test, final=x.final, seeds=x.seeds)
