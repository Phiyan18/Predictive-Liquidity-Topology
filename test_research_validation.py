import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

import align_venues as alignment
import evaluate as evaluation


def test_validation_folds_and_depth_controls():
    times = np.arange(1200) * 1000
    df = pl.DataFrame({"grid_ms": times, "split": ["dev"]*600 + ["val"]*400 + ["test"]*200})
    folds = evaluation.validation_folds(df, 2, 13000)
    np.testing.assert_array_equal(np.concatenate([te for _, te in folds]), np.arange(600, 1000))
    for tr, te in folds:
        assert times[tr].max() < times[te].min() - 13000
    groups = evaluation.feature_groups(["z_min", "z_max", "depth_range", "lo_h0_maxp", "hi_h0_maxp", "lo_h0_total"])
    models = evaluation.model_sets(groups)
    assert set(models["M2_+shape(non-TDA)"]) == {"z_min", "z_max", "depth_range"}
    assert set(models["M4_+TDA_all"]) - set(models["M2_+shape(non-TDA)"]) == {"lo_h0_total"}


def test_fast_auc_interval_matches_resampling_with_ties_and_partial_block():
    rng = np.random.default_rng(21)
    y, left, right = rng.integers(2, size=1013), rng.integers(4, size=1013), rng.random(1013)
    args = dict(block=40, n=25)
    actual = evaluation.block_bootstrap_delta(y, left, right, roc_auc_score, **args)
    expected = evaluation.block_bootstrap_delta(y, left, right, lambda a, b: roc_auc_score(a, b), **args)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_alignment_excludes_pairs_across_a_gap():
    rng = np.random.default_rng(19)
    t = np.r_[np.arange(300)*100, 60000 + np.arange(300)*100]
    logs = rng.normal(0, .01, (600, 2)).cumsum(0)
    logs[300:] += 5
    basis = rng.normal(size=600)
    df = pl.DataFrame({"grid_ms": t, "mid_a": np.exp(logs[:, 0]), "mid_b": np.exp(logs[:, 1]), "basis_bps": basis})
    curve, _, phi, vecm = alignment.contiguous_stats(df, "a", "b", 3)
    returns = [np.diff(segment, axis=0) for segment in np.split(logs, [300])]
    left = np.concatenate([segment[:-3, 0] for segment in returns])
    right = np.concatenate([segment[3:, 1] for segment in returns])
    np.testing.assert_allclose(curve.filter(pl.col("lag_steps") == 3)["corr"][0], np.corrcoef(left, right)[0, 1])
    seconds = np.split(basis[::10], [30])
    np.testing.assert_allclose(phi, np.corrcoef(np.concatenate([s[:-1] for s in seconds]), np.concatenate([s[1:] for s in seconds]))[0, 1])
    assert len(vecm) == 30
