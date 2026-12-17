"""Aggregate the nine-run validation curves and pre-specified paired test comparisons."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progen_loop.bootstrap import paired_cluster_bootstrap


def tasks():
    for split in ("validation", "test"):
        yield split, "baseline", None, None, 1
        for schedule, seed in itertools.product(("fixed1", "fixed2", "curriculum"), (42, 43, 44)):
            epochs = range(1, 11) if split == "validation" else ((2, 10) if schedule == "curriculum" else (10,))
            for epoch, k in itertools.product(epochs, (1, 2)):
                yield split, schedule, seed, epoch, k


def filename(schedule, seed, epoch, k):
    return "baseline-k1.json" if seed is None else f"{schedule}-{seed}-e{epoch:02d}-k{k}.json"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            checksum.update(block)
    return checksum.hexdigest()


def epoch_costs(runs):
    costs = {}
    for schedule, seed in itertools.product(("fixed1", "fixed2", "curriculum"), (42, 43, 44)):
        log = runs / schedule / str(seed) / "steps.jsonl"
        if not log.is_file():
            continue
        seconds = residues = steps = 0
        with log.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                steps += 1
                if steps != row["global_step"] or row["step_seconds"] < 0 or not math.isfinite(row["step_seconds"]):
                    raise ValueError(f"Invalid timing or step number in {log}")
                seconds += row["step_seconds"]
                residues += row["residue_tokens"]
                if steps % 620 == 0:
                    epoch = steps // 620
                    if row["epoch"] != epoch or residues != epoch * 5013240:
                        raise ValueError(f"Unexpected formal epoch size in {log}")
                    costs[schedule, seed, epoch] = (seconds / 3600, residues)
    return costs


def checked_report(path, task, manifest_sha, expected, checkpoint_sha):
    split, schedule, seed, epoch, k = task
    report = json.loads(path.read_text())
    if (report["split"], report["manifest_sha256"], report["k"]) != (split, manifest_sha, k):
        raise ValueError(f"Split, manifest, or depth mismatch in {path}")
    adapter = report["adapter"]
    if seed is None:
        if adapter is not None:
            raise ValueError(f"Baseline with adapter in {path}")
    elif not adapter or Path(adapter).parts[-4:] != (schedule, str(seed), "checkpoints", f"epoch-{epoch:02d}.pt"):
        raise ValueError(f"Wrong adapter in {path}")
    recorded = report["execution"]["checkpoint_sha256"]
    if recorded != checkpoint_sha:
        raise ValueError(f"Checkpoint hash mismatch in {path}")
    losses = {}
    for row in report["sequences"]:
        acc = row["accession"]
        if acc in losses or expected.get(acc) != (row["cluster_id"], row["residues"]):
            raise ValueError(f"Duplicate or unmatched sequence {acc} in {path}")
        loss = row["loss_sum"]
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid sequence NLL in {path}")
        losses[acc] = loss
    if losses.keys() != expected.keys():
        raise ValueError(f"Incomplete split in {path}")
    metrics = report["metrics"]
    total = sum(length for _, length in expected.values())
    if (metrics["residue_tokens"] != total or metrics["eos_tokens"] != len(expected)
            or not math.isclose(sum(losses.values()) / total, metrics["residue_nll"], rel_tol=1e-8, abs_tol=1e-10)):
        raise ValueError(f"Aggregate NLL or token count mismatch in {path}")
    scores = {name: metrics[name] for name in ("residue_nll", "ppl", "top1_accuracy", "eos_nll")}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"Invalid evaluation metric in {path}")
    return scores, [losses[acc] for acc in expected]


def summarize(results, manifest, runs, repeats, seed, require_complete):
    manifest_sha = digest(manifest)
    plan = json.loads((runs / "formal-matrix-v01/plan.json").read_text())
    pins = plan["inputs_sha256"]
    if pins["runs/data-audit/trial-5m-seed42/splits/manifest.tsv"] != manifest_sha:
        raise ValueError("Manifest does not match the training plan")
    splits = {"validation": {}, "test": {}}
    with manifest.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["split"] in splits:
                mapping = splits[row["split"]]
                if row["accession"] in mapping:
                    raise ValueError(f"Duplicate manifest ID {row['accession']}")
                mapping[row["accession"]] = row["cluster_id"], int(row["length"])
    costs, fingerprints = epoch_costs(runs), {}
    test_losses, validation, test_metrics, missing = {}, [], [], []
    for task in tasks():
        split, schedule, job_seed, epoch, k = task
        name = filename(schedule, job_seed, epoch, k)
        file = results / split / name
        if not file.exists():
            missing.append(f"{split}/{name}")
            continue
        identity = (schedule, job_seed, epoch)
        if identity not in fingerprints:
            if job_seed is None:
                key = "vendor/progen/progen2/checkpoints/progen2-small/pytorch_model.bin"
                fingerprints[identity] = pins[key]
            else:
                checkpoint = runs / schedule / str(job_seed) / "checkpoints" / f"epoch-{epoch:02d}.pt"
                fingerprints[identity] = digest(checkpoint)
        scores, losses = checked_report(file, task, manifest_sha, splits[split], fingerprints[identity])
        gpu_hours, residues = costs.get(identity, (None, None))
        row = dict(schedule=schedule, seed=job_seed, epoch=epoch, k_eval=k,
                   checkpoint_sha256=fingerprints[identity], cumulative_training_gpu_hours=gpu_hours,
                   cumulative_training_residues=residues, **scores)
        if split == "validation":
            validation.append(row)
        else:
            test_metrics.append(row)
            test_losses[identity + (k,)] = losses
    if require_complete and (missing or len(costs) != 90):
        raise ValueError(f"Missing {len(missing)} evaluations; {len(costs)} of 90 epoch timings available")
    curves = defaultdict(list)
    for row in validation:
        if row["seed"] is not None:
            curves[row["schedule"], row["seed"], row["k_eval"]].append(row)
    best = [min(rows, key=lambda r: (r["residue_nll"], r["epoch"])) for rows in curves.values() if len(rows) == 10]
    clusters, lengths = zip(*splits["test"].values())
    for row in test_metrics:
        identity = row["schedule"], row["seed"], row["epoch"]
        if row["seed"] is None:
            continue
        current = test_losses[identity + (row["k_eval"],)]
        references = {"vs_original": ("baseline", None, None, 1), "vs_same_checkpoint_k1": identity + (1,)}
        matched_schedule = {"fixed2": "fixed1", "curriculum": "fixed2"}.get(row["schedule"])
        if row["epoch"] == 10 and matched_schedule:
            references["vs_" + matched_schedule] = (matched_schedule, row["seed"], 10, row["k_eval"])
        for field, ref in references.items():
            if ref in test_losses:
                row[field] = paired_cluster_bootstrap(clusters, lengths, current, test_losses[ref],
                                                       repeats=repeats, seed=seed)
    return {"manifest_sha256": manifest_sha, "expected_evaluations": 206,
            "evaluations_summarized": len(validation) + len(test_metrics), "missing": missing,
            "validation_curve": validation, "best_validation_by_run_and_depth": best,
            "test_comparisons": test_metrics, "bootstrap_seed": seed, "bootstrap_repeats": repeats,
            "delta_direction": "candidate residue NLL minus reference residue NLL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/formal-eval-v01/results"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/data-audit/trial-5m-seed42/splits/manifest.tsv"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/formal-eval-v01/summary.json"))
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = summarize(args.results, args.manifest, args.runs, args.repeats, args.bootstrap_seed, args.require_complete)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, args.out)
    print(f"{report['evaluations_summarized']} of 206 evaluations summarized in {args.out}")


if __name__ == "__main__":
    main()
