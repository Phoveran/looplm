"""Time fixed synthetic inputs on a single idle A800 and verify full-state restart."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/improve-v04/preflight"
DEPTHS = (1, 2, 4, 8)


def tensor_hash(named_tensors):
    digest = hashlib.sha256()
    for name, value in named_tensors:
        digest.update(name.encode() + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def benchmark(uuid, index, full):
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    import numpy as np
    import torch
    from export_reference import ProGenForCausalLM, UPSTREAM
    from progen_loop.model import ProGenLoop
    from progen_loop.resume import TrainingCursor, save_checkpoint, restore_checkpoint
    from progen_loop.training import TrainingConfig, _train_step

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    cfg = TrainingConfig(schedule="fixed2")
    regime = "full" if full else "frozen"
    path = OUT / f"{regime}-synthetic-timing.json"
    if path.is_file() and json.loads(path.read_text()).get("complete"):
        return
    elapsed_start = time.monotonic()
    report = dict(host=socket.gethostname(), gpu_uuid=uuid, index=index, gpu=torch.cuda.get_device_name(),
                  start_utc=datetime.now(timezone.utc).isoformat(), regime=regime, w=2, fixture="fixed synthetic token IDs",
                  lengths=[64, 128, 256, 384], microbatch=4, accumulation=8, torch=torch.__version__,
                  precision="BF16 with FP32 parameters", teacher="deterministic dummy full-vocabulary scores",
                  rows=[], complete=False)

    def publish():
        report["gpu_wall_hours"] = (time.monotonic() - elapsed_start) / 3600
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(path)

    def state():
        torch.manual_seed(42)
        base = ProGenForCausalLM.from_pretrained(UPSTREAM / "checkpoints/progen2-small", local_files_only=True)
        original = list(base.parameters())
        ids = {id(v) for v in original}
        model = ProGenLoop(base, layers=(4, 5, 6, 7), rank=4, alpha=8).to(device).train()
        groups = [dict(params=[v for v in model.parameters() if id(v) not in ids], lr=1e-4)]
        if full:
            for param in original:
                param.requires_grad_(True)
            groups.append(dict(params=original, lr=1e-5))
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step+1)/3))
        return model, optimizer, scheduler, torch.Generator().manual_seed(73)

    inputs = [torch.cat((torch.tensor([3]), (torch.arange(report["lengths"][i % 4])+i) % 20 + 5,
                         torch.tensor([4]))) for i in range(128)]
    for depth in DEPTHS:
        model, opt, sched, sampler = state()
        report["parameters"] = sum(p.numel() for p in model.parameters())
        report["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = 152462369 if full else 1313793
        if report["trainable_parameters"] != expected:
            raise ValueError("Unexpected trainable parameter count")
        key = f"v04-synthetic-{regime}-w2-k{depth}"
        vocab = model.model.config.vocab_size
        rng = np.random.default_rng(62)
        dummy = [rng.standard_normal((len(x)-2, vocab), dtype=np.float32) for x in inputs]
        order = torch.randperm(len(inputs), generator=sampler)
        backbone_sample = model.model.transformer.h[0].mlp.fc_in.weight
        initial = tensor_hash([("base-probe", backbone_sample)])
        def step(batch):
            return _train_step(model, opt, sched, inputs, batch.tolist(), cfg, depth, 0, device, teacher=dummy)

        step(order[:32])
        with tempfile.TemporaryDirectory(prefix="progen-v04-timing-") as tmp:
            ck = Path(tmp) / "state.pt"
            save_checkpoint(ck, model=model, optimizer=opt, scheduler=sched, sampler=sampler,
                            cursor=TrainingCursor(0, 1, 32, order), run_key=key)
            actual = [step(order[i:i+32]) for i in (32,)]
            exact = tensor_hash(model.named_parameters())
            for i in (64, 96):
                actual.append(step(order[i:i+32]))
            changed = tensor_hash([("base-probe", backbone_sample)]) != initial
            del model, opt, sched, sampler, backbone_sample
            gc.collect()
            torch.cuda.empty_cache()
            model, opt, sched, sampler = state()
            cursor = restore_checkpoint(ck, model=model, optimizer=opt, scheduler=sched, sampler=sampler, run_key=key)
            if cursor.next_sample != 32 or cursor.global_step != 1 or not torch.equal(cursor.order, order):
                raise ValueError("Restart cursor or input order differs")
            replay = step(cursor.order[cursor.next_sample:cursor.next_sample+32])
            restart = (tensor_hash(model.named_parameters()) == exact and
                       all(replay[k] == actual[0][k] for k in ("learning_rate", "loss_sum", "objective_mean")))
        secs = sum(r["step_seconds"] for r in actual)
        count = sum(r["residue_tokens"] for r in actual)
        report["rows"].append(dict(k=depth, timed_steps=len(actual), timed_residues=count, seconds=secs,
                                   gpu_hours_per_million=secs*1e6/count/3600,
                                   peak_allocated_mib=max(r["peak_allocated_bytes"] for r in actual)/2**20,
                                   checkpoint_restart_exact=restart, backbone_probe_changed=changed))
        publish()
        if not restart or changed != full:
            raise ValueError("Restart or backbone update check failed")
        del model, opt, sched, sampler, dummy
        gc.collect()
        torch.cuda.empty_cache()
    report["complete"] = True
    publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", choices=["full","frozen"])
    args = parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    with queue["claim"](OUT / f"{args.regime}-timing.lock") as task:
        if task is None:
            return
        for index, uuid in queue["idle_devices"]().items():
            with queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as held:
                if held is not None and queue["idle_devices"]().get(index) == uuid:
                    benchmark(uuid, index, args.regime == "full")
                    return
    raise SystemExit("No idle A800 available")


if __name__ == "__main__":
    main()
