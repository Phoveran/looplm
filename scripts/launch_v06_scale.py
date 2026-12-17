#!/usr/bin/env python3
"""Multi-GPU 4x A800 NVLink DDP launcher for v06 Stage-4 1.11B-token flagship models."""

import shlex
import subprocess
import sys

ROOT = "/workspace/wuy/loop_transformer"
TORCHRUN = f"{ROOT}/.envs/progen-loop-v01/bin/torchrun"
SCRIPT = f"{ROOT}/scripts/v06_loop_lab.py"
CORPUS = f"{ROOT}/runs/v06/corpus_4m/packed"

# Exact global batch size = 4 GPUs x 4 accum x 8192 = 131,072 tokens/step (matches s4-k1-1b 4x2x16384!)
# Safe ~40-50GB VRAM on 80GB A800 for 28L-36L unfrozen full-backbone loops.
COMMON_LOOP_DDP = [
    "--packed-dirs", CORPUS,
    "--amp-dtype", "fp16",
    "--teacher-fp16",
    "--tokens-per-microbatch", "8192",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "4",
    "--max-steps", "8700",
    "--eval-every", "1000",
    "--log-every", "100",
    "--save-checkpoints",
    "--save-resume-every", "2000",
    "--eval-same-k1",
]

JOBS = {
    # Flagship 1 (dgx8 4x A800 NVLink DDP): 28 eff layers (k=3), L2-SP anti-forgetting + strong loop regularization
    "final-loop-k3-28L-l2sp-1b": (
        "dgx8", "4,5,6,7", 29538,
        COMMON_LOOP_DDP + [
            "--core-lo", "4", "--core-hi", "11", "--k", "3",
            "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
            "--extra-only-lora", "--lora-rank", "128", "--lora-alpha", "128", "--lora-dropout", "0.10",
            "--ffn-adapter-dim", "2048",
            "--l2sp-weight", "15.0", "--weight-decay", "0.10",
            "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
            "--backbone-lr", "1.5e-5", "--new-lr", "2e-4", "--gate-lr-mult", "3.0",
        ],
    ),
    # Flagship 2 (dgx4 4x A800 NVLink DDP): 36 eff layers (k=4), exact matched recipe to s4-k1-1b (for direct 1.11B loop vs k=1 + WiSE-FT)
    "final-loop-k4-36L-1b": (
        "dgx4", "4,5,6,7", 29534,
        COMMON_LOOP_DDP + [
            "--core-lo", "4", "--core-hi", "11", "--k", "4",
            "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
            "--extra-only-lora", "--lora-rank", "128", "--lora-alpha", "128", "--lora-dropout", "0.05",
            "--ffn-adapter-dim", "2048",
            "--l2sp-weight", "0.0", "--weight-decay", "0.05",
            "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
            "--backbone-lr", "2e-5", "--new-lr", "2e-4", "--gate-lr-mult", "3.0",
        ],
    ),
}


def launch_ddp(name):
    host, gpus, port, args = JOBS[name]
    run_dir = f"{ROOT}/runs/v06/{name}"
    tb_run = f"v06/{name}"
    nproc = len(gpus.split(","))
    cmd = [
        TORCHRUN,
        f"--nproc_per_node={nproc}",
        f"--master_port={port}",
        SCRIPT,
        "--run-dir", run_dir,
        "--tb-run", tb_run,
    ] + args
    env_overrides = {
        "CUDA_VISIBLE_DEVICES": gpus,
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }
    remote_py = (
        "import os, pathlib, subprocess; "
        f"run_dir = pathlib.Path({run_dir!r}); "
        "run_dir.mkdir(parents=True, exist_ok=True); "
        f"env = os.environ.copy(); env.update({env_overrides!r}); "
        "log = (run_dir / 'train.log').open('w'); "
        f"p = subprocess.Popen({cmd!r}, cwd={ROOT!r}, env=env, "
        "stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, "
        "start_new_session=True, close_fds=True); "
        "log.close(); print(p.pid)"
    )
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"python3 -c {shlex.quote(remote_py)}"],
        text=True,
    ).strip()
    print(f"[LAUNCHED DDP {nproc}xGPU] {host}:gpu[{gpus}] {tb_run:34s} PID={out}", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or list(JOBS.keys())
    for t in targets:
        launch_ddp(t)
