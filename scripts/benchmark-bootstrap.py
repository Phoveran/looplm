"""Time direct paired resampling versus pre-aggregating the same synthetic records."""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progen_loop.bootstrap import paired_cluster_bootstrap


def direct(clusters, counts, first, second, repeats, seed):
    groups = [np.flatnonzero(clusters == label) for label in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        draw = rng.integers(len(groups), size=len(groups))
        records = np.concatenate([groups[i] for i in draw])
        values.append((first[records] - second[records]).sum() / counts[records].sum())
    return np.quantile(values, [0.025, 0.975])


def main():
    rng = np.random.default_rng(8)
    clusters = np.repeat(np.arange(700), rng.integers(1, 9, 700))
    counts = rng.integers(50, 513, len(clusters))
    first = counts * rng.uniform(1, 4, len(clusters))
    second = counts * rng.uniform(1, 4, len(clusters))
    timings = {"direct": [], "grouped": []}
    for i in range(5):
        for method in (("direct", "grouped") if i % 2 == 0 else ("grouped", "direct")):
            start = time.perf_counter()
            if method == "direct":
                expected = direct(clusters, counts, first, second, 2000, 42)
            else:
                actual = paired_cluster_bootstrap(clusters, counts, first, second)
            timings[method].append(time.perf_counter() - start)
        np.testing.assert_allclose(actual["ci95"], expected, rtol=1e-12, atol=1e-12)
    medians = {name: statistics.median(times) for name, times in timings.items()}
    print(json.dumps({"synthetic_sequences": len(counts), "clusters": 700, "draws": 2000,
                      "runs": 5, "seconds_median": medians,
                      "speedup": medians["direct"] / medians["grouped"],
                      "paired_intervals_match": True}))


if __name__ == "__main__":
    main()
