"""Measure single-GPU BF16 training on a fixed synthetic batch."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

sys.path.insert(0, str(ROOT))
from progen_loop.loss_board import log_step, open_writer
from progen_loop.model import ProGenLoop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensorboard-logdir", type=Path, default=None)
    parser.add_argument("--run-prefix", type=str, default="smoke/synthetic")
    args = parser.parse_args()
    torch.manual_seed(42)
    ids = torch.randint(5, 25, (4, 256), device="cuda")
    ids[:, 0] = 3
    ids[:, -1] = 4
    targets = ids.shape[0] * (ids.shape[1] - 1)
    for k in (1, 2):
        torch.manual_seed(42)
        backbone = ProGenForCausalLM.from_pretrained(
            UPSTREAM / "checkpoints/progen2-small", local_files_only=True
        ).cuda().bfloat16()
        model = ProGenLoop(backbone).train()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        losses = []
        times = []
        run_name = f"{args.run_prefix}-k{k}"
        with open_writer(
            ROOT / "runs" / run_name,
            resume_step=0,
            logdir=args.tensorboard_logdir,
            run_name=run_name,
            flush_every=1,
        ) as writer:
            print(writer.banner(), flush=True)
            for step in range(5):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if step == 1:
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, k=k, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten())
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite smoke loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
                loss_val = loss.item()
                losses.append(loss_val)
                log_step(writer, {
                    "global_step": step + 1,
                    "loss_sum": loss_val * targets,
                    "target_tokens": targets,
                    "objective_mean": loss_val,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                })
            tb_run, tb_root = writer.run_name, str(writer.unified_root)
        print(json.dumps({
            "k": k,
            "gpu": torch.cuda.get_device_name(),
            "shape": list(ids.shape),
            "losses": losses,
            "targets_per_second": 4 * ids.shape[0] * (ids.shape[1] - 1) / sum(times[1:]),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
            "tensorboard_run": tb_run,
            "tensorboard_logdir": tb_root,
        }), flush=True)
        del model, backbone, trainable, optimizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
