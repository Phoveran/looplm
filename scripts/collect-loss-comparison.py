"""Join full-split scores and the nine epoch-10 optimization logs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "model-size-loss"
SCORES = OUT / "scores"
OLD_VAL = RUNS / "formal-eval-v01/results/validation"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def final_log(schedule, seed, counts):
    path = RUNS / schedule / str(seed) / "steps.jsonl"
    with path.open() as handle:
        steps = [item for line in handle if (item := json.loads(line))["epoch"] == 10]
    expected_k = 1 if schedule == "fixed1" else 2
    if ([s["global_step"] for s in steps] != list(range(5581, 6201))
            or any(s["k_train"] != expected_k or not math.isfinite(s["loss_sum"]) for s in steps)
            or sum(s["sequences"] for s in steps) != counts["sequences"]
            or sum(s["residue_tokens"] for s in steps) != counts["residue_tokens"]):
        raise ValueError(f"Incomplete final epoch: {path}")
    targets = sum(s["target_tokens"] for s in steps)
    if targets != counts["residue_tokens"] + counts["sequences"]:
        raise ValueError(f"Unexpected target count: {path}")
    return math.fsum(s["loss_sum"] for s in steps) / targets


def metrics(report, split, counts, manifest, weight_sha, depth, adapter):
    m = report["metrics"]
    residues, seqs = counts["residue_tokens"], counts["sequences"]
    targets = residues + seqs
    loss = m["training_nll"]
    if (report["split"] != split or report["manifest_sha256"] != manifest
            or report["execution"]["checkpoint_sha256"] != weight_sha or report["k"] != depth
            or report["adapter"] != adapter or len(report["sequences"]) != seqs
            or (m["residue_tokens"], m["eos_tokens"], m["training_tokens"]) != (residues, seqs, targets)
            or not math.isfinite(loss) or loss < 0
            or not math.isclose(loss, (residues * m["residue_nll"] + seqs * m["eos_nll"]) / targets,
                                rel_tol=1e-12)):
        raise ValueError(f"Score identity or denominator mismatch on {split}")
    return {"loss": loss, "target_tokens": targets, "residue_nll": m["residue_nll"],
            "residue_tokens": residues, "eos_tokens": seqs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--larger-model", choices=("progen2-medium", "progen2-large"))
    parser.add_argument("--pending-model", help="Label when the additional checkpoint is pending")
    args = parser.parse_args()
    if args.larger_model and args.pending_model:
        parser.error("use either --larger-model or --pending-model")
    plan = read(RUNS / "formal-matrix-v01/plan.json")
    split_dir = RUNS / "data-audit/trial-5m-seed42/splits"
    manifest = sha(split_dir / "manifest.tsv")
    for name in ("manifest.tsv", "train.fasta", "validation.fasta"):
        p = split_dir / name
        if sha(p) != plan["inputs_sha256"][str(p.relative_to(ROOT))]:
            raise ValueError(f"Changed formal input: {p}")
    audit = read(split_dir.parent / "check/summary.json")
    if audit["split_manifest_sha256"] != manifest:
        raise ValueError("Split check uses a different manifest")
    counts = audit["split_counts"]
    base_sha = plan["inputs_sha256"]["vendor/progen/progen2/checkpoints/progen2-small/pytorch_model.bin"]
    rows = []

    def add(model, name, val_path, weight_sha, backbone_sha, *, schedule=None,
            seed=None, depth=1, adapter=None, log_loss=None):
        train = read(SCORES / "train" / f"{name}.json")
        validation = read(val_path)
        if (train["parameter_dtype"] != "torch.float32"
                or validation.get("parameter_dtype", "torch.float32") != "torch.float32"
                or validation.get("parameter_count", train["parameter_count"]) != train["parameter_count"]
                or train["execution"]["base_sha256"] != backbone_sha
                or validation["execution"].get("base_sha256", backbone_sha) != backbone_sha):
            raise ValueError(f"Different model precision or base for {name}")
        rows.append({"model": model, "parameters": train["parameter_count"], "seed": seed,
                     "schedule": schedule, "k_eval": depth, "checkpoint_sha256": weight_sha,
                     "base_sha256": backbone_sha, "training_log_loss": log_loss,
                     **{split: metrics(rep, split, counts[split], manifest, weight_sha, depth, adapter)
                        for split, rep in (("train", train), ("validation", validation))}})

    add("progen2-small", "progen2-small", OLD_VAL / "baseline-k1.json", base_sha, base_sha)
    for schedule in ("fixed1", "fixed2", "curriculum"):
        for seed in (42, 43, 44):
            adapter = Path("runs") / schedule / str(seed) / "checkpoints/epoch-10.pt"
            adapter_sha = sha(ROOT / adapter)
            log_loss = final_log(schedule, seed, counts["train"])
            for depth in (1, 2):
                name = f"{schedule}-{seed}-e10-k{depth}"
                add("ProGen-Loop", name, OLD_VAL / f"{name}.json", adapter_sha, base_sha,
                    schedule=schedule, seed=seed, depth=depth, adapter=str(adapter), log_loss=log_loss)
    model = args.larger_model
    source = None
    if model:
        directory = ROOT / "assets/checkpoints" / model
        source = read(directory / "official-checkpoint.json")
        weight_sha = sha(directory / "pytorch_model.bin")
        if (source["model"] != model or source["files_sha256"]["pytorch_model.bin"] != weight_sha
                or source["files_sha256"]["config.json"] != sha(directory / "config.json")):
            raise ValueError(f"Installed checkpoint differs from the verified source: {directory}")
        add(model, model, SCORES / "validation" / f"{model}.json", weight_sha, weight_sha)
    result = {"manifest_sha256": manifest, "rows": rows, "pending_model": args.pending_model,
              "official_larger_checkpoint": source,
              "definition": "Full-split total negative log likelihood per residue or EOS target, FP32, natural log"}
    path = OUT / "measurements.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"{path}: {len(rows)} matched train/validation rows")


if __name__ == "__main__":
    main()
