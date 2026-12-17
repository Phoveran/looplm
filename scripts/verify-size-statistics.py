"""Replay both evaluation matrices from the raw JSONs with a second cluster-bootstrap calculation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "runs/eval-size-v02/statistics"


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(split):
    directory = STATS / split
    audit = json.loads((directory/"audit.json").read_bytes())
    for filename, expected in audit["output_sha256"].items():
        if digest(directory/filename) != expected:
            raise ValueError(f"Digest mismatch in {directory/filename}")
    models = table(directory/"models.tsv")
    reference = None
    names = []
    score_sums = []
    for model in models:
        path = ROOT / model["raw_file"]
        if digest(path) != model["raw_sha256"]:
            raise ValueError(f"Unexpected score digest {path}")
        report = json.loads(path.read_bytes())
        rows = sorted(report["sequences"], key=lambda r: r["accession"])
        keys = [(r["accession"],r["cluster_id"],r["residues"]) for r in rows]
        if reference is None:
            reference = keys
        if reference != keys or report["manifest_sha256"] != audit["manifest_sha256"]:
            raise ValueError(f"Score membership mismatch {path}")
        n = sum(r["residues"] for r in rows)
        score = [r["loss_sum"] for r in rows]
        nll = math.fsum(score)/n
        per_seq = math.fsum(math.exp(r["loss_sum"]/r["residues"]) for r in rows)/len(rows)
        for field, actual in (("residue_nll", nll), ("residue_ppl", math.exp(nll)), ("mean_sequence_ppl",per_seq)):
            if abs(actual - float(model[field])) > 1e-11:
                raise ValueError(f"Metric mismatch {path} {field}")
        names.append(model["model"])
        score_sums.append(score)
    labels, ix = np.unique([v[1] for v in reference], return_inverse=True)
    counts = np.bincount(ix, weights=[v[2] for v in reference])
    sums = np.stack([np.bincount(ix, weights=row) for row in score_sums], axis=1)
    points = sums.sum(axis=0) / counts.sum()
    rng = np.random.default_rng(audit["bootstrap_seed"])
    all_draws = []
    for start in range(0, audit["repeats"], 40):
        draw = rng.integers(len(labels), size=(min(40, audit["repeats"]-start), len(labels)))
        # Multiplicity of each homology cluster in every draw. All model columns share these weights.
        weights = np.stack([np.bincount(ids, minlength=len(labels)) for ids in draw]).astype(np.float64)
        all_draws.append((weights @ sums) / (weights @ counts)[:,None])
    draws = np.vstack(all_draws)
    def indices(name):
        if name in names:
            return [names.index(name)]
        schedule, depth = name.split("-k")
        return [names.index(f"{schedule}-{seed}-e10-k{depth}") for seed in (42,43,44)]
    observed = table(directory/"paired.tsv")
    errors = []
    for r in observed:
        left, right = indices(r["candidate"]), indices(r["reference"])
        if max(len(left),len(right)) > 1 and r["training_seed"] != "mean":
            raise ValueError(f"Unexpected aggregation {r}")
        point = float(np.mean(points[left] - points[right]))
        differences = np.mean(draws[:,left] - draws[:,right], axis=1)
        low, high = np.quantile(differences, [0.025,0.975])
        errors.extend(abs(x - float(r[y])) for x,y in ((point,"delta_nll"),(low,"ci95_low"),(high,"ci95_high")))
    error = float(max(errors))
    if error > 1e-11 or len(models) != 20 or len(observed) != 85:
        raise ValueError(f"Independent comparison failed {split}: {len(models)}, {len(observed)}, {error}")
    return dict(sequences=len(reference), clusters=len(labels), residues=int(counts.sum()), models=len(models),
                endpoint_ppl_aggregations_checked=2, paired_rows=len(observed), estimates_compared=len(errors),
                max_abs_delta_or_ci_difference=error, input_audit_sha256=digest(directory/"audit.json"))


def main():
    record = dict(python=platform.python_version(), numpy=np.__version__, system=platform.system(),
                  machine=platform.machine(), method="Common cluster draw multiplicities times matrix of per-model cluster sums.",
                  absolute_tolerance=1e-11,
                  splits={s: verify(s) for s in ("historical","confirmation")})
    with NamedTemporaryFile(mode="w", dir=STATS, delete=False) as temp:
        json.dump(record,temp,indent=2)
        temp.write("\n")
    Path(temp.name).replace(STATS/"independent-replay.json")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
