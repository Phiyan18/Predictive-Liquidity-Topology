"""
Phase 8 - predictive evaluation with strict protocol.
 * time-ordered, expanding-window, PURGED + EMBARGOED walk-forward (works on 1 day or 100 days)
 * ablation ladder  M0 core  ->  M1 +OFI  ->  M2 +non-TDA shape  ->  M3 +TDA levels  ->  M4 +TDA all
   (+ T0 = TDA only).  The comparison that matters is M3/M4 vs M2: does topology beat other shape features?
 * paired block-bootstrap CI on delta-AUC;   permutation null (shuffled TDA);   trial log for multiple-testing
 * test days are EXCLUDED unless --unlock-test (pre-registration: touch once, at the end)
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

import config as C
import common as U


# ----------------------------------------------------------------------------- data
def load_dataset(inst: str, unlock_test: bool = False) -> pl.DataFrame:
    fd, td, gd = (C.work_dir(inst, s) for s in ("features", "tda", "targets"))
    frames = []
    quarantined = U.load_quarantine(inst)
    for p in sorted(fd.glob("*.parquet")):
        d = p.stem
        if d in quarantined:
            continue
        sp = C.split_of(d)
        if sp not in (("dev", "val", "test") if unlock_test else ("dev", "val")):
            continue
        if not (td / p.name).exists() or not (gd / p.name).exists():
            continue
        f, t, g = pl.read_parquet(p), pl.read_parquet(td / p.name), pl.read_parquet(gd / p.name)
        if f.height == 0 or t.height == 0:
            continue
        df = f.join(t, on="grid_ms").join(g, on="grid_ms").with_columns(
            pl.lit(d).alias("day"), pl.lit(sp).alias("split"))
        frames.append(df)
    if not frames:
        raise SystemExit("no days with features + tda + targets (and not locked). Run the pipeline first.")
    return add_depth_range(pl.concat(frames, how="diagonal_relaxed").sort("grid_ms"))


def add_depth_range(df):
    return df.with_columns((pl.col("z_max") - pl.col("z_min")).alias("depth_range"))


def feature_groups(cols: list[str]) -> dict[str, list[str]]:
    tda_cols = [c for c in cols if c.startswith(("lo_h", "hi_h")) and c not in ("lo_h0_maxp", "hi_h0_maxp")]
    core_names = ("spread_bps", "imb_", "log_depth", "tfi_", "vol_s", "ntr_", "nmsg_", "rv_s", "mom_s")
    core = [c for c in cols if c.startswith(core_names)]
    ofi = [c for c in cols if c.startswith("ofi")]
    shape = [c for c in cols if c.startswith("shape_")]
    lev = [c for c in tda_cols if "bneck" not in c and "min_loc" not in c]
    return {"extrema": [c for c in ("z_min", "z_max", "depth_range") if c in cols], "core": core, "ofi": ofi, "shape": shape, "tda_level": lev, "tda_all": tda_cols}


def model_sets(g: dict) -> dict[str, list[str]]:
    return {
        "M0_core": g["core"],
        "M1_+ofi": g["core"] + g["ofi"],
        "M1b_shape_only": g["core"] + g["ofi"] + g["shape"],
        "M2_+shape(non-TDA)": g["core"] + g["ofi"] + g["shape"] + g["extrema"],
        "M3_+TDA_levels": g["core"] + g["ofi"] + g["shape"] + g["extrema"] + g["tda_level"],
        "M4_+TDA_all": g["core"] + g["ofi"] + g["shape"] + g["extrema"] + g["tda_all"],
        "T0_TDA_only": g["tda_all"],
    }


# ----------------------------------------------------------------------------- CV
def make_folds(n: int, ts: np.ndarray, n_splits: int, embargo_ms: int):
    edges = np.linspace(0, n, n_splits + 2).astype(int)         # first chunk = initial train only
    for i in range(1, n_splits + 1):
        te = np.arange(edges[i], edges[i + 1])
        t0 = ts[te[0]]
        tr = np.nonzero(ts < t0 - embargo_ms)[0]                 # purge + embargo before the test block
        if len(tr) > 200 and len(te) > 50:
            yield tr, te


def validation_folds(df, n_splits, embargo_ms):
    """Expanding training history, scoring only chronological validation blocks."""
    ts = df["grid_ms"].to_numpy()
    split = df["split"].to_numpy()
    eligible = (split == "dev") | (split == "val")
    folds = []
    for te in np.array_split(np.flatnonzero(split == "val"), n_splits):
        if len(te):
            tr = np.flatnonzero(eligible & (ts < ts[te[0]] - embargo_ms))
            if len(tr) > 200 and len(te) > 50:
                folds.append((tr, te))
    return folds


def ensemble_predict(df, cols, y, folds, kind, seeds, **kwargs):
    if seeds < 1:
        raise ValueError("seeds must be positive")
    total = None
    for seed in range(seeds):
        p = oof_predict(df, cols, y, folds, kind, model_seed=seed, **kwargs)
        if total is None:
            total = p
        else:
            total += p
    return total / seeds


PARAMS = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              verbose=-1, n_jobs=2, random_state=7)


def oof_predict(df: pl.DataFrame, cols: list[str], y: np.ndarray, folds, kind: str, shuffle_cols=None, seed=0, model_seed=0,
                importance_out: dict | None = None):
    X = df.select(cols).cast(pl.Float32).to_numpy()
    params = {**PARAMS, "random_state": PARAMS["random_state"] + model_seed}
    pred = np.full(len(df), np.nan)
    rng = np.random.default_rng(seed)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if shuffle_cols is not None:                              # permutation null: block-shuffle TDA columns
            ci = [cols.index(c) for c in shuffle_cols if c in cols]
            for A in (Xtr, Xte):
                bs = int(min(300, max(10, len(A) // 10)))
                blocks = np.array_split(np.arange(len(A)), max(2, len(A) // bs))
                order = rng.permutation(len(blocks))
                perm = np.concatenate([blocks[i] for i in order])[: len(A)]
                if len(perm) == len(A):
                    A[:, ci] = A[np.ix_(perm, ci)]
        ytr = y[tr]
        m = np.isfinite(ytr)
        if not m.all():
            Xtr, ytr = Xtr[m], ytr[m]
        if kind == "big":
            mdl = lgb.LGBMClassifier(**params).fit(Xtr, ytr.astype(int))
            pred[te] = mdl.predict_proba(Xte)[:, 1]
        else:
            mdl = lgb.LGBMRegressor(**params).fit(Xtr, ytr)
            pred[te] = mdl.predict(Xte)
        if importance_out is not None:                            # gain importance of the LAST fold's model (largest training set)
            importance_out.clear()
            importance_out.update(dict(zip(cols, mdl.booster_.feature_importance(importance_type="gain"))))
    return pred


@njit(cache=True)
def _weighted_auc(scores, positives, blocks, weights):
    """Weighted Mann-Whitney AUC on sorted scores, with half credit for ties."""
    neg = pos = pairs = 0.0
    i = 0
    while i < len(scores):
        start = i
        group_pos = group_neg = 0.0
        while i < len(scores) and scores[i] == scores[start]:
            if positives[i]:
                group_pos += weights[blocks[i]]
            else:
                group_neg += weights[blocks[i]]
            i += 1
        pairs += group_pos * (neg + 0.5 * group_neg)
        neg += group_neg
        pos += group_pos
    return pairs / (pos * neg) if pos and neg else np.nan


def block_bootstrap_delta(y, pa, pb, metric, block=300, n=300, seed=0):
    rng = np.random.default_rng(seed)
    m = np.isfinite(pa) & np.isfinite(pb) & np.isfinite(y)
    y, pa, pb = y[m], pa[m], pb[m]
    nb = (len(y) + block - 1) // block
    if nb < 20:                                    # a block bootstrap on a handful of blocks is not meaningful
        return (np.nan, np.nan, np.nan)
    starts = np.arange(nb) * block
    out = []
    if metric is roc_auc_score:
        # Resampling a block k times gives each of its rows weight k.
        # Sorting once per model avoids hundreds of identical sorts.
        sorted_inputs = []
        for prediction in (pa, pb):
            order = np.argsort(prediction)
            sorted_inputs.append((prediction[order], y[order], order // block))
    for _ in range(n):
        pick = rng.integers(0, nb, nb)
        if metric is roc_auc_score:
            weights = np.bincount(pick, minlength=nb)
            left, right = [_weighted_auc(*args, weights) for args in sorted_inputs]
            if np.isfinite(left) and np.isfinite(right):
                out.append(right - left)
            continue
        ii = np.concatenate([np.arange(starts[k], min(starts[k] + block, len(y))) for k in pick])
        try:
            out.append(metric(y[ii], pb[ii]) - metric(y[ii], pa[ii]))
        except ValueError:
            continue
    out = np.array(out)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float((out > 0).mean())) if len(out) else (np.nan,) * 3


def score(y, p, kind):
    m = np.isfinite(p) & np.isfinite(y)
    if m.sum() < 50:
        return dict(n=int(m.sum()), auc=np.nan, pr_auc=np.nan, ic=np.nan)
    if kind == "big":
        if len(np.unique(y[m])) < 2:
            return dict(n=int(m.sum()), auc=np.nan, pr_auc=np.nan, ic=np.nan)
        return dict(n=int(m.sum()), auc=roc_auc_score(y[m], p[m]), pr_auc=average_precision_score(y[m], p[m]),
                    ic=float(spearmanr(y[m], p[m])[0]))
    return dict(n=int(m.sum()), auc=np.nan, pr_auc=np.nan, ic=float(spearmanr(y[m], p[m])[0]))


# ----------------------------------------------------------------------------- main
def run(inst="fut", horizon=10, target="big", n_splits=4, unlock_test=False, null_runs=1, out_dir=C.REPORTS, final=False,
        seeds=1, drop_groups=False, primary_only=False):
    t0 = time.time()
    df = load_dataset(inst, unlock_test or final)
    ts = df["grid_ms"].to_numpy()
    ret = df[f"ret_{horizon}"].to_numpy()
    rv = df[f"rv_{horizon}"].to_numpy()
    embargo_ms = C.PROTO.embargo_steps * C.PROTO.grid_ms + horizon * C.PROTO.grid_ms
    if final:                                                   # ONE fold: train = dev+val, test = locked TEST days only
        is_test = (df["split"] == "test").to_numpy()
        if not is_test.any():
            raise SystemExit("--final needs processed TEST days (see `status`).")
        t_test0 = ts[is_test].min()
        tr = np.nonzero((~is_test) & (ts < t_test0 - embargo_ms))[0]
        folds = [(tr, np.nonzero(is_test)[0])]
        print(f"FINAL MODE: train rows {len(tr)} (dev+val) -> score rows {int(is_test.sum())} (test). Run this ONCE.")
    else:
        folds = validation_folds(df, n_splits, embargo_ms)
    if not folds:
        raise SystemExit("not enough rows for walk-forward; download/process more days")
    # label threshold from TRAIN rows of the first fold only (no peeking at later data)
    tr0 = folds[0][0]
    if target == "big":
        thr = float(np.nanquantile(np.abs(ret[tr0]), C.PROTO.big_move_q))
        y = np.where(np.isfinite(ret), (np.abs(ret) > thr).astype(float), np.nan)
        kind = "big"
    elif target == "rv":
        y, kind, thr = rv, "reg", None
    else:
        y, kind, thr = ret, "reg", None
    groups = feature_groups(df.columns)
    sets = model_sets(groups)
    if primary_only:
        names = ("M1b_shape_only", "M2_+shape(non-TDA)", "M4_+TDA_all")
        sets = {name: sets[name] for name in names}
    print(f"rows={len(df)} days={df['day'].n_unique()} (split: {dict(df['split'].value_counts().iter_rows())}) "
          f"folds={len(folds)} target={target}@{horizon} thr={thr}")
    print({k: len(v) for k, v in groups.items()})

    preds, rows = {}, []
    imp = {}
    for name, cols in sets.items():
        if not cols:
            continue
        per_seed = []
        for sd in range(seeds):                                   # paper-style: average over estimation seeds, report sd
            p = oof_predict(df, cols, y, folds, kind, model_seed=sd, importance_out=imp if (name == "M4_+TDA_all" and sd == 0) else None)
            per_seed.append(score(y, p, kind))
            if sd == 0:
                preds[name] = p
            else:
                preds[name] += p
        preds[name] /= seeds
        s = score(y, preds[name], kind)
        s["auc_sd"] = float(np.nanstd([x["auc"] for x in per_seed])) if seeds > 1 else np.nan
        s["n"] = per_seed[0]["n"]; s["model"] = name; s["n_features"] = len(cols); rows.append(s)
    res = pl.DataFrame(rows).select(["model", "n_features", "n", "auc", "auc_sd", "pr_auc", "ic"])
    print(res)

    metric = roc_auc_score if kind == "big" else (lambda yy, pp: float(spearmanr(yy, pp)[0]))
    pairs = [("M0_core", "M1_+ofi"), ("M1b_shape_only", "M2_+shape(non-TDA)"),
             ("M2_+shape(non-TDA)", "M3_+TDA_levels"), ("M2_+shape(non-TDA)", "M4_+TDA_all")]
    boot = []
    for a, b in pairs:
        if a in preds and b in preds:
            lo, hi, pos = block_bootstrap_delta(y, preds[a], preds[b], metric)
            boot.append(dict(base=a, added=b, d_lo95=lo, d_hi95=hi, frac_positive=pos))
    print(pl.DataFrame(boot))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sfx = f"{target}_{horizon}{'_FINAL' if final else ''}"
    if boot:
        pl.DataFrame(boot).write_csv(Path(out_dir) / f"bootstrap_{sfx}.csv")
    fold_id = np.full(len(df), -1, np.int32)
    for i, (_, te) in enumerate(folds):
        fold_id[te] = i
    pl.DataFrame({"grid_ms": ts, "day": df["day"], "split": df["split"], "fold": fold_id, "hour_utc": df["hour_utc"],
                  "rv_s50": df["rv_s50"], "y": y, **{f"p_{k}": v for k, v in preds.items()}}).write_parquet(
        Path(out_dir) / f"oos_predictions_{sfx}.parquet")
    if imp:
        gmap = {c: g for g, cs in groups.items() for c in cs}
        pl.DataFrame({"feature": list(imp), "gain": list(imp.values()),
                      "group": [gmap.get(c, "other") for c in imp]}).sort("gain", descending=True).write_csv(Path(out_dir) / f"importance_M4_{sfx}.csv")

    nulls = []
    if "M4_+TDA_all" in sets and groups["tda_all"]:
        for r in range(null_runs):
            pn = ensemble_predict(df, sets["M4_+TDA_all"], y, folds, kind, seeds, shuffle_cols=groups["tda_all"], seed=r)
            nulls.append(score(y, pn, kind))
        base = score(y, preds["M2_+shape(non-TDA)"], kind)
        key = "auc" if kind == "big" else "ic"
        print(f"PERMUTATION NULL (TDA columns block-shuffled): M4 {key} = "
              f"{np.mean([n[key] for n in nulls]):.4f}  vs M2 {base[key]:.4f}   (null should NOT beat M2)")
        pl.DataFrame([dict(metric=key, null_m4_mean=float(np.mean([n[key] for n in nulls])), null_runs=len(nulls),
                           m2=base[key], m4=score(y, preds["M4_+TDA_all"], kind)[key])]).write_csv(Path(out_dir) / f"null_{sfx}.csv")

    if drop_groups and "M4_+TDA_all" in sets:
        full = sets["M4_+TDA_all"]
        gmap = {"core": groups["core"], "ofi": groups["ofi"], "shape(non-TDA)": groups["shape"],
                "tda_levels": groups["tda_level"], "tda_change": [c for c in groups["tda_all"] if c not in groups["tda_level"]]}
        base = score(y, preds["M4_+TDA_all"], kind)
        key = "auc" if kind == "big" else "ic"
        rows = []
        for g, gc in gmap.items():
            cols = [c for c in full if c not in gc]
            if not cols:
                continue
            s = score(y, ensemble_predict(df, cols, y, folds, kind, seeds), kind)
            rows.append(dict(dropped_group=g, **{key: s[key], f"delta_vs_M4": s[key] - base[key]}))
        print("\nDROP-ONE-GROUP ablation (paper Table 3 style; bigger negative delta = more important group):")
        print(pl.DataFrame(rows))
        pl.DataFrame(rows).write_csv(Path(out_dir) / f"drop_groups_{inst}_{target}_{horizon}.csv")

    # regime breakdown for M2 vs M4
    if kind == "big" and "M4_+TDA_all" in preds:
        q = np.nanquantile(df["rv_s50"].to_numpy(), [1 / 3, 2 / 3])
        reg = np.digitize(df["rv_s50"].to_numpy(), q)
        out = []
        for k, nm in enumerate(("low_vol", "mid_vol", "high_vol")):
            mk = reg == k
            for mdl in ("M2_+shape(non-TDA)", "M4_+TDA_all"):
                s = score(y[mk], preds[mdl][mk], kind); out.append(dict(regime=nm, model=mdl, auc=s["auc"]))
        for k, nm in ((1, "near_funding"), (0, "not_funding")):
            mk = df["near_funding"].to_numpy() == k
            for mdl in ("M2_+shape(non-TDA)", "M4_+TDA_all"):
                s = score(y[mk], preds[mdl][mk], kind); out.append(dict(regime=nm, model=mdl, auc=s["auc"]))
        print(pl.DataFrame(out))

    # trial log (multiple-testing bookkeeping)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log = Path(C.REPORTS) / "trials.jsonl"      # global, never per-run
    with open(log, "a") as f:
        f.write(json.dumps(dict(ts=time.time(), inst=inst, horizon=horizon, target=target, splits=n_splits,
                                unlock_test=unlock_test, final=final, proto=str(C.PROTO))) + "\n")
    n_trials = sum(1 for _ in open(log))
    print(f"trials logged so far: {n_trials}  -> Bonferroni alpha = {0.05 / n_trials:.4f}. "
          f"Every changed horizon/target/protocol value counts as a trial.")
    res.write_csv(Path(out_dir) / f"ablation_{inst}_{target}_{horizon}{'_FINAL' if final else ''}.csv")
    print(f"done in {time.time() - t0:.0f}s")
    return res


def robustness_horizons(inst="fut", n_splits=4, unlock_test=False, out_dir=C.REPORTS, horizons=None, seeds=1):
    """M2 (no topology) vs M4 (with topology) at every horizon: delta-AUC with block-bootstrap CI -> forest plot / table."""
    df = load_dataset(inst, unlock_test)
    ts = df["grid_ms"].to_numpy()
    groups = feature_groups(df.columns); sets = model_sets(groups)
    rows = []
    for h in (horizons or C.PROTO.horizons):
        embargo_ms = (C.PROTO.embargo_steps + h) * C.PROTO.grid_ms
        folds = validation_folds(df, n_splits, embargo_ms)
        if not folds:
            continue
        ret = df[f"ret_{h}"].to_numpy()
        thr = float(np.nanquantile(np.abs(ret[folds[0][0]]), C.PROTO.big_move_q))
        y = np.where(np.isfinite(ret), (np.abs(ret) > thr).astype(float), np.nan)
        p2 = ensemble_predict(df, sets["M2_+shape(non-TDA)"], y, folds, "big", seeds)
        p4 = ensemble_predict(df, sets["M4_+TDA_all"], y, folds, "big", seeds)
        a2, a4 = score(y, p2, "big")["auc"], score(y, p4, "big")["auc"]
        lo, hi, pos = block_bootstrap_delta(y, p2, p4, roc_auc_score)
        rows.append(dict(horizon_steps=h, horizon_s=h * C.PROTO.grid_ms / 1000, auc_M2=a2, auc_M4=a4, delta=a4 - a2,
                         d_lo95=lo, d_hi95=hi, frac_positive=pos, n=int((np.isfinite(y) & np.isfinite(p2) & np.isfinite(p4)).sum())))
        print(rows[-1])
    out = pl.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out.write_csv(Path(out_dir) / "robustness_horizons.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--horizon", type=int, default=10, choices=list(C.PROTO.horizons))
    ap.add_argument("--target", default="big", choices=["big", "rv", "ret"])
    ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--null-runs", type=int, default=1)
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--final", action="store_true", help="train on dev+val, score on test days only (run once)")
    ap.add_argument("--seeds", type=int, default=1, help="estimation seeds; reports mean and sd of AUC")
    ap.add_argument("--drop-groups", action="store_true", help="drop-one-feature-group ablation")
    ap.add_argument("--robustness", action="store_true", help="M2 vs M4 at every horizon")
    a = ap.parse_args()
    if a.robustness:
        robustness_horizons(a.inst, a.splits, a.unlock_test)
        raise SystemExit
    run(a.inst, a.horizon, a.target, a.splits, a.unlock_test, a.null_runs, final=a.final, seeds=a.seeds, drop_groups=a.drop_groups)
