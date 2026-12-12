import numpy as np
from scipy.ndimage import label

from features import _morphology
from tda_features import surface


def test_batched_morphology_matches_surface_and_label():
    rng = np.random.default_rng(27)
    depth = rng.exponential(size=(300, 40)).astype(np.float32)
    depth[:50] = 0
    depth[120, 0] = np.nan
    depth[-50:] = 1
    idx = np.arange(49, len(depth))
    expected = []
    for t in idx:
        z = surface(depth, t, 50)
        if z is None:
            expected.append([np.nan] * 3)
            continue
        mask = z < 0.25
        labels, n = label(mask)
        largest = np.bincount(labels.ravel())[1:].max() if n else 0
        expected.append([n, largest / z.size, mask.mean()])
    np.testing.assert_array_equal(_morphology(depth, idx, 50).T, expected)
