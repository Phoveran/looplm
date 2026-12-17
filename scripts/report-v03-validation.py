"""Audit all finished v03 validation trajectories and their matched historical controls."""
import csv
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v03"
HISTORY = ROOT / "runs/eval-size-v02/statistics/training/validation-best.tsv"
OLD_SCORES = ROOT / "runs/formal-eval-v01/results/validation"


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    with HISTORY.open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            schedule, seed, k = record["schedule"], record["seed"], record["k"]
            if schedule not in ("fixed1", "fixed2") or k != schedule[-1]:
                continue
            yield (
                "original-ce-core-" + schedule, seed, ROOT / "runs" / schedule / seed,
                [OLD_SCORES / f"{schedule}-{seed}-e{epoch:02d}-k{k}.json" for epoch in range(1, 11)],
                int(record["best_epoch"]), record["best_checkpoint_sha256"],
            )
    for path in sorted((OUT / "validation").glob("*/*/chosen.json")):
        record = read(path)
        family, seed = path.parent.parent.name, path.parent.name
        if family.startswith("original-ce-core-"):
            continue
        group, schedule = family.rsplit("-", 1)
        yield (
            family, seed, OUT / "students" / group / schedule / seed,
            [path.parent / f"segment-{index:02d}.json" for index in range(1, 11)],
            record["epoch"], record["adapter_sha256"],
        )


def summarize(family, seed, directory, panels, chosen, adapter_hash):
    metrics = [read(path)["metrics"] for path in panels]
    best = min(range(1, 11), key=lambda epoch: (metrics[epoch-1]["residue_nll"], epoch))
    if best != chosen:
        raise ValueError(f"Best-of-ten mismatch in {family} {seed}")
    sequences = targets = residues = steps = 0
    total_loss = 0.0
    with (directory / "steps.jsonl").open() as stream:
        for steps, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["global_step"] != steps:
                raise ValueError(f"Nonconsecutive training steps in {directory}")
            sequences += row["sequences"]
            targets += row["target_tokens"]
            residues += row["residue_tokens"]
            total_loss += row["loss_sum"]
    if steps != 6200 or targets != sequences + residues or sequences != 198300:
        raise ValueError(f"Incorrect number of examples, updates or EOS targets in {directory}")
    if family.startswith("expanded-"):
        expected = 2 * read(OUT / "data/expanded/freeze.json")["counts"]["residue_tokens"]
        if abs(expected - 50132400) > 0.005 * 50132400:
            raise ValueError("Expanded training exceeds the registered exposure tolerance")
    else:
        expected = 50132400
    if residues != expected:
        raise ValueError(f"Observed {residues} training residues, expected {expected}")
    nll = metrics[best - 1]["residue_nll"]
    return dict(family=family, seed=seed, training_depth=family[-1],
                selected_step=620*best, best_validation_residue_nll=nll, best_validation_ppl=math.exp(nll),
                final_validation_residue_nll=metrics[-1]["residue_nll"],
                best_checkpoint_validation_ce_with_eos=metrics[best-1]["training_nll"],
                final_checkpoint_validation_ce_with_eos=metrics[-1]["training_nll"],
                online_training_ce_with_eos=total_loss/targets,
                optimization_steps=steps, sequence_exposures=sequences,
                residue_exposures=residues, target_exposures_with_eos=targets,
                selected_adapter_sha256=adapter_hash)


def main():
    rows = [summarize(*args) for args in inputs()]
    target = OUT / "validation-summary.tsv"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.pending")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    print(f"{len(rows)} complete trajectories, each with 10 checkpoints and 6200 logged optimizer steps.")


if __name__ == "__main__":
    main()
