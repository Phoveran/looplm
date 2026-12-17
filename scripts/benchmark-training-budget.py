"""Estimate nine-run training cost from a bounded, explicitly identified FASTA pilot."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

sys.path.insert(0, str(ROOT))
from progen_loop.loss_board import log_step, open_writer
from progen_loop.model import ProGenLoop


def read_fasta(path):
    seqs = []
    current = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if current:
                seqs.append("".join(current))
            current = []
        elif line.strip():
            current.append(line.strip())
    if current:
        seqs.append("".join(current))
    if len(seqs) < 4 or len(seqs) != len(set(seqs)):
        raise ValueError("Pilot needs at least four unique sequences and no duplicates")
    if any(not 50 <= len(s) <= 512 or set(s) - set("ACDEFGHIKLMNPQRSTVWY") for s in seqs):
        raise ValueError("Pilot contains ineligible sequences")
    return seqs


def prepare_batches(seqs, steps):
    tokenizer = Tokenizer.from_file(str(UPSTREAM / "tokenizer.json"))
    inputs = [torch.tensor(tokenizer.encode("1" + s + "2").ids) for s in seqs]
    if any(len(ids) != len(seq) + 2 for seq, ids in zip(seqs, inputs)):
        raise ValueError("Unequal residue and token length")
    rng = random.Random(42)
    order = []
    while len(order) < steps * 32:
        epoch = list(range(len(seqs)))
        rng.shuffle(epoch)
        order.extend(epoch)
    result = []
    for start in range(0, steps * 32, 4):
        records = [inputs[i] for i in order[start:start + 4]]
        labels = pad_sequence(records, batch_first=True, padding_value=-100)
        mask = labels.ne(-100)
        count = sum(len(x) - 1 for x in records)
        result.append((labels.masked_fill(~mask, 0), labels, mask, count))
    return result


def measure(batches, k, *, tensorboard_logdir=None, run_prefix="smoke/budget"):
    torch.manual_seed(42)
    backbone = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints/progen2-small", local_files_only=True
    ).cuda()
    model = ProGenLoop(backbone).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
    times, residues = [], []
    run_name = f"{run_prefix}-k{k}"
    with open_writer(
        ROOT / "runs" / run_name,
        resume_step=0,
        logdir=tensorboard_logdir,
        run_name=run_name,
        flush_every=1,
    ) as writer:
        print(writer.banner(), flush=True)
        for step_index, start in enumerate(range(0, len(batches), 8), start=1):
            group = batches[start:start + 8]
            targets = sum(batch[3] for batch in group)
            torch.cuda.synchronize()
            if start == 8:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for ids, labels, mask, _ in group:
                ids, labels, mask = ids.cuda(), labels.cuda(), mask.cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, k=k, attention_mask=mask, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                                       labels[:, 1:].flatten(), reduction="sum")
                (loss / targets).backward()
                loss_sum += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            residues.append(targets - 32)
            log_step(writer, {
                "global_step": step_index,
                "loss_sum": loss_sum,
                "target_tokens": targets,
                "objective_mean": loss_sum / targets,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
        tb_run, tb_root = writer.run_name, str(writer.unified_root)
    return {"residues_per_s": sum(residues[1:]) / sum(times[1:]),
            "timed_residues": sum(residues[1:]),
            "timed_seconds": sum(times[1:]),
            "timed_step_seconds": times[1:],
            "timed_step_residues": residues[1:],
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "tensorboard_run": tb_run,
            "tensorboard_logdir": tb_root}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--planned-residues-per-epoch", type=int, default=5_000_000)
    parser.add_argument("--timed-steps", type=int, default=5)
    parser.add_argument("--tensorboard-logdir", type=Path, default=None)
    parser.add_argument("--run-prefix", type=str, default="smoke/budget")
    args = parser.parse_args()
    if args.timed_steps < 1 or args.planned_residues_per_epoch < 1:
        parser.error("Both --timed-steps and --planned-residues-per-epoch must be positive")
    seqs = read_fasta(args.fasta)
    batches = prepare_batches(seqs, steps=1 + args.timed_steps)
    measures = {
        k: measure(batches, k, tensorboard_logdir=args.tensorboard_logdir, run_prefix=args.run_prefix)
        for k in (1, 2)
    }
    t1, t2 = [args.planned_residues_per_epoch / measures[k]["residues_per_s"] / 3600 for k in (1, 2)]
    one_seed = {"fixed_1": 10 * t1, "fixed_2": 10 * t2, "curriculum": 2 * t1 + 8 * t2}
    report = {
        "fasta_sha256": hashlib.sha256(args.fasta.read_bytes()).hexdigest(),
        "pilot_sequences": len(seqs), "pilot_unique_sequence_residues": sum(map(len, seqs)),
        "gpu": torch.cuda.get_device_name(), "autocast": "BF16", "weights": "FP32",
        "microbatch": 4, "accumulation": 8, "warmup_steps": 1, "timed_steps": args.timed_steps,
        "timed_sequence_visits_per_depth": 32 * args.timed_steps,
        "measurements": measures, "assumed_train_residues_per_epoch": args.planned_residues_per_epoch,
        "estimated_gpu_hours_one_seed": one_seed, "estimated_gpu_hours_nine_runs": 3 * sum(one_seed.values()),
        "excludes": ["evaluation", "checkpoint I/O", "cold startup", "data preparation"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
