"""CPU-only independent reanalysis of saved v04 historical validation scores."""
from collections import defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "runs/improve-v04/fixed-validation"
DEPTHS = (1, 2, 4, 8)
SEEDS = (42, 43, 44)
MEMBERSHIP = "7df5949228123c1f5434459989ee8da4c643418431457dc78c7a1573ca77adc9"
SELECTION = "d80b834596b2062a2eb51e96f6889be5afc23a590ff64aec4fb3aa00e69f1606"
N = 2000
TOL = 1e-10


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def percentile(sample, fraction):
    """Linearly interpolate two ordered observations without calling np.quantile."""
    position = (len(sample) - 1) * fraction
    index = math.floor(position)
    return sample[index] + (position - index) * (sample[index + 1] - sample[index])


def main():
    names = ["small", "medium"] + [f"k{k}-s{s}" for k in DEPTHS for s in SEEDS]
    raw_report = (OUT / "results.json").read_bytes()
    report = json.loads(raw_report)
    require(report["identity"]["membership_sha256"] == MEMBERSHIP, "Unknown validation split")
    require(set(report["scores"]) == set(names), "Wrong score inventory")
    require(report["bootstrap"] == {"seed": 42, "replicates": N, "fixed_seeds": list(SEEDS),
                                    "percentiles": [.025, .975], "unit": "paired homology cluster"},
            "Bootstrap contract differs")
    membership, metrics, costs, losses, raw_sha, checks = None, {}, {}, {}, {}, {}
    adapter_pins = defaultdict(set)
    group_sizes = defaultdict(int)

    def check(label, value, published):
        value, published = float(value), float(published)
        delta = value - published
        require(math.isfinite(delta) and abs(delta) <= TOL, f"{label} difference {delta} exceeds {TOL}")
        checks[label] = {"recomputed": value, "published": published, "difference": delta}

    for name in names:
        raw = (OUT / "scores" / f"{name}.json.gz").read_bytes()
        raw_sha[name] = sha(raw)
        require(report["scores"][name]["file_sha256"] == raw_sha[name], f"{name} corrupt archive")
        data = json.loads(gzip.decompress(raw))
        receipt = data["receipt"]
        require(receipt["identity"] == report["identity"] and receipt["v03_lock_sha256"] == SELECTION,
                f"{name} identity mismatch")
        job = receipt["job"]
        require(job["name"] == name, "Wrong score label")
        if name.startswith("k"):
            k, seed = map(int, name[1:].split("-s"))
            require((k, seed) == (job["k"], job["seed"]), f"{name} wrong seed or depth")
            require(job["epoch"] == {42: 10, 43: 9, 44: 10}[seed], f"{name} wrong validation snapshot")
            require(job["group"] == "expanded-kd-wide-fixed2", "Unexpected v03 fixed-weight student")
            adapter_pins[seed].add(receipt["adapter_sha256"])
        rows = data["sequences"]
        ids = {r["accession"]: (r["cluster_id"], r["residues"]) for r in rows}
        require(len(rows) == len(ids) == report["sequence_count"] == 2479, f"{name} incomplete inventory")
        if membership is None:
            membership = ids
            for cluster, length in ids.values():
                require(type(length) is int and length > 0, "Invalid residue count")
                group_sizes[cluster] += length
        require(ids == membership, f"{name} unpaired sequences")
        groups = defaultdict(list)
        for row in rows:
            require(math.isfinite(row["loss_sum"]) and row["loss_sum"] >= 0, f"{name} invalid loss")
            groups[row["cluster_id"]].append(row["loss_sum"])
        losses[name] = {c: math.fsum(values) for c, values in groups.items()}
        require(data["metrics"]["residue_tokens"] == sum(group_sizes.values()), f"{name} token mismatch")
        point = math.fsum(row["loss_sum"] for row in rows) / sum(group_sizes.values())
        check(name + "/receipt", point, receipt["nll"])
        check(name + "/score", point, report["scores"][name]["nll"])
        check(name + "/raw_metric", point, data["metrics"]["residue_nll"])
        costs[name] = receipt["execution"]["gpu_seconds"]
    require(all(len(adapter_pins[s]) == 1 and None not in adapter_pins[s] for s in SEEDS),
            "Weights changed across inference depths")
    require(len(set.union(*adapter_pins.values())) == 3, "Expected independent weights for each seed")
    require(len(group_sizes) == report["clusters"] == 2045 and sum(group_sizes.values()) == report["residues"] == 619581,
            "Validation group counts changed")
    check("resources/successful_seconds", math.fsum(costs.values()), report["successful_gpu_seconds"])

    # Generate one shared count vector per paired bootstrap replicate. A cluster
    # sampled twice contributes twice its entire loss and residue count.
    order = sorted(group_sizes)
    counts = np.empty((N + 1, len(order)), dtype=np.float64)
    counts[0] = 1.0
    rng = np.random.Generator(np.random.PCG64(42))
    for rep in range(1, N + 1):
        sampled = rng.integers(len(order), size=len(order))
        counts[rep] = np.bincount(sampled, minlength=len(order))
    require(np.all(counts.sum(axis=1) == len(order)), "Wrong number of clusters resampled")
    totals = counts @ np.asarray([group_sizes[c] for c in order], dtype=np.float64)
    table = np.array([[losses[name][c] for name in names] for c in order], dtype=np.float64)
    weighted = (counts @ table) / totals[:, None]
    series = {name: weighted[:, i] for i, name in enumerate(names)}
    for k in DEPTHS:
        series[f"k{k}"] = sum(series[f"k{k}-s{s}"] for s in SEEDS) / len(SEEDS)
    gap = series["small"] - series["medium"]
    require(min(gap) > 0, "Gap denominator is not positive")

    def verify_interval(label, values, published):
        sample = sorted(float(x) for x in values[1:])
        record = {"estimate": float(values[0]), "ci95_low": percentile(sample, .025),
                  "ci95_high": percentile(sample, .975)}
        for field, value in record.items():
            check(label + "/" + field, value, published[field])
        return record

    require(set(series) == set(report["metrics"]), "Unexpected model summaries")
    for name, v in series.items():
        published = report["metrics"][name]
        check(name + "/ppl", math.exp(v[0]), published["ppl"])
        metrics[name] = {
            "nll": verify_interval(name + "/nll", v, published["nll"]),
            "gap_recovered": verify_interval(name + "/gap_recovered", (series["small"] - v) / gap,
                                             published["gap_recovered"])}
    pairs = set()
    for suffix in [""] + [f"-s{s}" for s in SEEDS]:
        arms = ["small", "medium"] + [f"k{k}{suffix}" for k in DEPTHS]
        pairs.update((b, a) for a, b in itertools.combinations(arms, 2))
    require({f"{a} minus {b}" for a, b in pairs} == set(report["effects"]), "Missing paired contrasts")
    for a, b in sorted(pairs):
        label = f"{a} minus {b}"
        verify_interval(label, series[a] - series[b], report["effects"][label])
    output = dict(passed=True, scope="Historical validation scores only. No model, FASTA, test or blind inputs.",
                  method="CPU cluster multiplicity matrix, residue-weighted NLL, paired resampling, hand-interpolated percentiles",
                  python=platform.python_version(), numpy=np.__version__, script_sha256=sha(Path(__file__).read_bytes()),
                  results_sha256=sha(raw_report), input_sha256=raw_sha, membership_sha256=MEMBERSHIP,
                  sequence_count=len(membership), clusters=len(order), residues=sum(group_sizes.values()),
                  raw_score_files=len(names), model_summaries=len(metrics), paired_contrasts=len(pairs),
                  bootstrap_seed=42, draws=N, seed_average=list(SEEDS), min_resampled_denominator=float(min(gap[1:])),
                  tolerance=TOL, check_count=len(checks), max_abs_error=max(abs(v["difference"]) for v in checks.values()),
                  checks=checks)
    path = OUT / "local-reproduction.json"
    temp = path.with_suffix(".json.pending")
    temp.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)
    print(json.dumps({k: output[k] for k in ("passed", "check_count", "paired_contrasts", "max_abs_error")}))
    print("local-reproduction.json", sha(path.read_bytes()))


if __name__ == "__main__":
    main()
