"""Residue-weighted paired NLL differences with homology-cluster resampling."""

import numpy as np


def paired_cluster_bootstrap(cluster_ids, residue_counts, candidate_sums, reference_sums,
                             *, repeats=2000, seed=42):
    """Inputs describe the same ordered sequences in both evaluations."""
    clusters = np.asarray(cluster_ids)
    counts = np.asarray(residue_counts)
    candidate = np.asarray(candidate_sums, dtype=np.float64)
    reference = np.asarray(reference_sums, dtype=np.float64)
    if clusters.ndim != 1 or not len(clusters) or any(
        a.shape != clusters.shape for a in (counts, candidate, reference)
    ):
        raise ValueError("Provide one cluster, residue count and paired loss sums per sequence")
    if counts.dtype.kind not in "iu" or (counts <= 0).any():
        raise ValueError("Residue counts must be positive integers")
    if not (np.isfinite(candidate).all() and np.isfinite(reference).all()):
        raise ValueError("Non-finite NLL sum")
    if repeats < 2:
        raise ValueError("At least two bootstrap draws are required")

    unique, index = np.unique(clusters, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("At least two homology clusters are required")
    delta = np.bincount(index, weights=candidate - reference)
    tokens = np.bincount(index, weights=counts)
    values = np.empty(repeats)
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(repeats, 262144 // len(unique)))
    for start in range(0, repeats, batch_size):
        n = min(batch_size, repeats - start)
        draw = rng.integers(len(unique), size=(n, len(unique)))
        values[start:start + n] = delta[draw].sum(axis=1) / tokens[draw].sum(axis=1)

    return {
        "delta_nll": float(delta.sum() / tokens.sum()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "clusters": len(unique), "residues": int(counts.sum()),
        "repeats": repeats, "seed": seed,
    }
