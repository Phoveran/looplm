"""Compare cluster summaries with direct paired resampling of the same records."""

import numpy as np

from progen_loop.bootstrap import paired_cluster_bootstrap


def test_uneven_clusters_and_sequence_lengths():
    clusters = np.array(["a", "d", "a", "b", "d"])
    counts = np.array([2, 37, 11, 4, 9])
    first = np.array([3., 49., 12., 6., 7.])
    second = np.array([4., 47., 12., 4., 8.])
    result = paired_cluster_bootstrap(clusters, counts, first, second, repeats=200, seed=17)
    groups = [np.flatnonzero(clusters == label) for label in np.unique(clusters)]
    draws = np.random.default_rng(17).integers(len(groups), size=(200, len(groups)))
    sampled = []
    for row in draws:
        records = np.concatenate([groups[i] for i in row])
        sampled.append((first[records].sum() - second[records].sum()) / counts[records].sum())
    np.testing.assert_allclose(result["ci95"], np.quantile(sampled, [0.025, 0.975]))
    np.testing.assert_allclose(result["delta_nll"], (first.sum() - second.sum()) / counts.sum())
