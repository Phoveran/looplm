"""Project entry points. Paths in a config are relative to the project root."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence

from .metrics import EvaluationTotals, causal_token_metrics
from .model import ProGenLoop

ROOT = Path(__file__).resolve().parents[1]
SCHEDULES = ("fixed1", "fixed2", "curriculum")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_split(directory, split, tokenizer):
    manifest = {}
    with (directory / "manifest.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["split"] == split:
                manifest[row["accession"]] = row
    records = []
    fasta = (directory / f"{split}.fasta").read_text()
    for block in fasta.split(">")[1:]:
        header, *lines = block.splitlines()
        name = header.split()[0]
        seq = "".join(lines)
        meta = manifest.pop(name)
        if hashlib.sha256(seq.encode()).hexdigest() != meta["sha256"] or len(seq) != int(meta["length"]):
            raise ValueError(f"FASTA/manifest mismatch for {name}")
        ids = tokenizer.encode("1" + seq + "2").ids
        if len(ids) != len(seq) + 2:
            raise ValueError(f"Unexpected token count for {name}")
        records.append((name, meta["cluster_id"], ids))
    if not records or manifest:
        raise ValueError(f"Incomplete {split} set")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("baseline", "prepare-data", "smoke", "train", "evaluate"):
        sub = subs.add_parser(command)
        sub.add_argument("--config", type=Path, default=ROOT / "configs/v01.yaml")
        if command == "prepare-data":
            sub.add_argument("--fasta", type=Path)
            sub.add_argument("--output", type=Path)
            sub.add_argument("--threads", type=int, default=4)
        elif command == "smoke":
            sub.add_argument("--fasta", type=Path)
            sub.add_argument("--output", type=Path)
        elif command == "train":
            sub.add_argument("--schedule", choices=SCHEDULES, required=True)
            sub.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
            sub.add_argument("--resume-from", type=Path)
            sub.add_argument("--stop-after-steps", type=int, help="Absolute optimizer step for checkpoint/replay checks")
            sub.add_argument("--tensorboard-logdir", type=Path, help="Override unified TensorBoard root directory")
            sub.add_argument("--tensorboard-run", type=str, help="Override TensorBoard run name")
        elif command == "evaluate":
            sub.add_argument("--split", choices=("train", "validation", "test"), default="validation")
            sub.add_argument("--checkpoint", type=Path,
                             help="Local frozen ProGen2 backbone to score with the project tokenizer.")
            sub.add_argument("--shard-count", type=int, default=1,
                             help="Number of workers scoring disjoint microbatches of the split")
            sub.add_argument("--shard-index", type=int, default=0)
            sub.add_argument("--adapter", type=Path)
            sub.add_argument("--k", type=int, choices=(1, 2), default=1)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--tensorboard-logdir", type=Path, help="Override unified TensorBoard root directory")
            sub.add_argument("--tensorboard-run", type=str, help="Override TensorBoard run name")
            sub.add_argument("--no-tensorboard", action="store_true", help="Disable validation TensorBoard logging")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.command == "prepare-data":
        subprocess.run([
            sys.executable, str(ROOT / "scripts/split-homology.py"),
            str(args.fasta or ROOT / cfg["filtered_fasta"]),
            str(args.output or ROOT / cfg["split_dir"]),
            "--mmseqs", str(ROOT / cfg["mmseqs"]), "--threads", str(args.threads),
        ], check=True)
        return
    if args.command == "smoke":
        subprocess.run([
            sys.executable, str(ROOT / "scripts/benchmark-training-budget.py"),
            "--fasta", str(args.fasta or ROOT / cfg["split_dir"] / "train.fasta"),
            "--output", str(args.output or ROOT / cfg["runs"] / "smoke/budget.json"),
        ], check=True)
        return
    sys.path.insert(0, str(ROOT / cfg["upstream"]))
    from models.progen.modeling_progen import ProGenForCausalLM

    checkpoint = ROOT / cfg["checkpoint"]
    if args.command == "evaluate" and args.checkpoint is not None:
        if args.adapter is not None:
            parser.error("--checkpoint is for frozen backbone comparisons; adapters use the configured base")
        checkpoint = ROOT / args.checkpoint
    def backbone():
        return ProGenForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    def loop_model():
        return ProGenLoop(backbone(), **cfg.get("lora", {}))

    device = torch.device(cfg["device"])
    tokenizer = Tokenizer.from_file(str(ROOT / cfg["tokenizer"]))
    eos = tokenizer.encode("2").ids[0]
    if args.command == "baseline":
        model = backbone().to(device).eval()
        ids = torch.tensor([tokenizer.encode("1ACDEFGHIKLMNPQRSTVWY2").ids], device=device)
        with torch.inference_mode():
            logits = model(ids, use_cache=False).logits.cpu()
        reference = torch.load(ROOT / cfg["runs"] / "baseline/reference.pt", weights_only=True)
        torch.testing.assert_close(ids.cpu(), reference["input_ids"])
        torch.testing.assert_close(logits, reference["logits"], atol=1e-4, rtol=1e-4)
        print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()),
                          "reference_match": True, "shape": list(logits.shape)}))
        return

    split_dir = ROOT / cfg["split_dir"]
    if args.command == "train":
        from .training import TrainingConfig, train
        records = read_split(split_dir, "train", tokenizer)
        key = "|".join(digest(path) for path in (
            checkpoint / "pytorch_model.bin", ROOT / cfg["tokenizer"],
            split_dir / "manifest.tsv", split_dir / "train.fasta",
        ))
        if cfg.get("lora"):
            key += "|" + json.dumps(cfg["lora"], sort_keys=True)
        kd = cfg.get("distillation") or {}
        teacher = None
        if kd:
            from .distillation import TeacherCache
            teacher = TeacherCache(ROOT / kd["cache"], records, {
                "tokenizer": digest(ROOT / cfg["tokenizer"]),
                "manifest": digest(split_dir / "manifest.tsv"),
                "train_fasta": digest(split_dir / "train.fasta"),
                "teacher": json.loads((ROOT / "runs/model-size-loss/official-checkpoint.json").read_text())
                                   ["files_sha256"]["pytorch_model.bin"],
            })
        train(loop_model, [torch.tensor(ids) for _, _, ids in records],
              config=TrainingConfig(schedule=args.schedule, seed=args.seed, **cfg["training"]),
              run_dir=ROOT / cfg["runs"] / args.schedule / str(args.seed), run_key=key,
              device=device, pad_id=0, resume_from=args.resume_from,
              stop_after_steps=args.stop_after_steps, teacher=teacher,
              temperature=kd.get("temperature",2.0), weight=kd.get("weight",0.5),
              tensorboard_logdir=args.tensorboard_logdir, tensorboard_run=args.tensorboard_run)
        return

    if args.adapter is None and args.k != 1:
        parser.error("--k 2 requires a trained --adapter")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")
    records = read_split(split_dir, args.split, tokenizer)
    batch_size = cfg["training"]["microbatch"]
    first_batch = args.shard_index * batch_size
    if first_batch >= len(records):
        parser.error("This shard has no microbatches")
    model = (loop_model() if args.adapter else backbone()).to(device).eval()
    kwargs = {}
    checkpoint_step = None
    if args.adapter:
        state = torch.load(args.adapter, weights_only=True, map_location="cpu")
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if trainable.keys() != state["adapter"].keys():
            raise ValueError("Adapter parameters differ from checkpoint")
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(state["adapter"][name])
        kwargs["k"] = args.k
        checkpoint_step = state.get("cursor", {}).get("global_step")

    totals = EvaluationTotals()
    sequences = []
    with torch.inference_mode():
        for start in range(first_batch, len(records), args.shard_count * batch_size):
            batch = records[start:start + batch_size]
            labels = pad_sequence([torch.tensor(row[2]) for row in batch], batch_first=True,
                                  padding_value=-100).to(device)
            mask = labels.ne(-100)
            logits = model(labels.masked_fill(~mask, 0), attention_mask=mask,
                           use_cache=False, **kwargs).logits
            scores = causal_token_metrics(logits, labels, eos_id=eos)
            totals.update(scores)
            for (name, cluster, ids), value in zip(batch, scores.residue_loss_sums.tolist()):
                sequences.append({"accession": name, "cluster_id": cluster,
                                  "residues": len(ids) - 2, "loss_sum": value})
    report = {"split": args.split, "manifest_sha256": digest(split_dir / "manifest.tsv"),
              "shard_index": args.shard_index, "shard_count": args.shard_count,
              "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
              "parameter_dtype": str(next(model.parameters()).dtype), "checkpoint": str(checkpoint),
              "adapter": str(args.adapter) if args.adapter else None, "k": args.k,
              "metrics": totals.summary(), "sequences": sequences}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if (args.split == "validation" and args.adapter is not None and args.shard_count == 1
            and checkpoint_step is not None and not args.no_tensorboard):
        adapter_path = args.adapter.resolve()
        run_dir = adapter_path.parent.parent if adapter_path.parent.name == "checkpoints" else adapter_path.parent
        try:
            from .loss_board import log_validation
            log_validation(
                run_dir,
                step=checkpoint_step,
                residue_nll=report["metrics"]["residue_nll"],
                residue_ppl=report["metrics"]["ppl"],
                loss_with_eos=report["metrics"]["training_nll"],
                logdir=args.tensorboard_logdir,
                run_name=args.tensorboard_run,
            )
        except ModuleNotFoundError:
            pass
    print(json.dumps({"output": str(args.output), "nll": report["metrics"]["residue_nll"]}))


if __name__ == "__main__":
    main()
