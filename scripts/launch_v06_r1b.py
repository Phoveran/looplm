#!/usr/bin/env python3
"""True non-blocking parallel launcher for Round 1B (12 GPUs across dgx3, dgx4, dgx6)."""

import json
import shlex
import subprocess
import sys

ROOT = "/workspace/wuy/loop_transformer"
PY = f"{ROOT}/.envs/progen-loop-v01/bin/python"
SCRIPT = f"{ROOT}/scripts/v06_loop_lab.py"

COMMON_SMALL = [
    "--amp-dtype", "fp16",
    "--tokens-per-microbatch", "16384",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "2",
    "--max-steps", "2000",
    "--eval-every", "400",
    "--log-every", "100",
    "--save-checkpoints",
]

COMMON_MED = [
    "--amp-dtype", "fp16",
    "--tokens-per-microbatch", "8192",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "4",
    "--max-steps", "2000",
    "--eval-every", "400",
    "--log-every", "100",
    "--save-checkpoints",
]

JOBS = [
    # --- dgx3 GPUs 4, 5, 6, 7 ---
    ("dgx3", 4, "r1b-01-k1-lr1e5", COMMON_SMALL + [
        "--k", "1", "--lora-rank", "0",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "3e-4",
    ]),
    ("dgx3", 5, "r1b-02-k1-purekl-lr2e5", COMMON_SMALL + [
        "--k", "1", "--lora-rank", "0",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--backbone-lr", "2e-5", "--new-lr", "3e-4",
    ]),
    ("dgx3", 6, "r1b-03-reslora-4to11-k3-r32", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-rank", "32", "--lora-alpha", "64",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "3e-4", "--eval-same-k1",
    ]),
    ("dgx3", 7, "r1b-04-reslora-4to11-k3-r64-purekl", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--backbone-lr", "2e-5", "--new-lr", "5e-4", "--eval-same-k1",
    ]),

    # --- dgx4 GPUs 4, 5, 6, 7 ---
    ("dgx4", 4, "r1b-05-reslora-4to11-k3-r64-hid", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25", "--hidden-proj-warmup", "150",
        "--backbone-lr", "2e-5", "--new-lr", "5e-4", "--eval-same-k1",
    ]),
    ("dgx4", 5, "r1b-06-reslora-4to11-k4-r64-hid", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "4",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25", "--hidden-proj-warmup", "150",
        "--backbone-lr", "2e-5", "--new-lr", "5e-4", "--eval-same-k1",
    ]),
    ("dgx4", 6, "r1b-07-reslora-4to11-k3-r128-ffn1536", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-all-layers", "--lora-rank", "128", "--lora-alpha", "256",
        "--ffn-adapter-dim", "1536",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25", "--hidden-proj-warmup", "150",
        "--backbone-lr", "2e-5", "--new-lr", "5e-4", "--eval-same-k1",
    ]),
    ("dgx4", 7, "r1b-08-frozen-reslora-4to11-k3-r128-ffn1536", COMMON_SMALL + [
        "--freeze-backbone", "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--gate-mode", "reslora", "--alpha-init", "0.0",
        "--lora-all-layers", "--lora-rank", "128", "--lora-alpha", "256",
        "--ffn-adapter-dim", "1536",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25", "--hidden-proj-warmup", "150",
        "--backbone-lr", "0", "--new-lr", "5e-4", "--eval-same-k1",
    ]),

    # --- dgx6 GPUs 4, 5, 6, 7 (Top-Down SVD-RRT from ProGen2-medium) ---
    ("dgx6", 4, "r1b-09-svdrt-2-2x12-1-r32", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--core-lo", "3", "--core-hi", "4", "--k", "12",
        "--lora-rank", "32", "--lora-alpha", "32",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "1e-4", "--new-lr", "3e-4", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx6", 5, "r1b-10-svdrt-2-3x8-1-r32", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--core-lo", "3", "--core-hi", "5", "--k", "8",
        "--lora-rank", "32", "--lora-alpha", "32",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "1e-4", "--new-lr", "3e-4", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx6", 6, "r1b-11-svdrt-2-4x6-1-r48", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--core-lo", "3", "--core-hi", "6", "--k", "6",
        "--lora-rank", "48", "--lora-alpha", "48",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "1e-4", "--new-lr", "3e-4", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx6", 7, "r1b-12-svdrt-5-3x7-1-r48", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--core-lo", "6", "--core-hi", "8", "--k", "7",
        "--lora-rank", "48", "--lora-alpha", "48",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "1e-4", "--new-lr", "3e-4", "--eval-step0", "--eval-same-k1",
    ]),
]


def launch_one(host, gpu, name, args):
    run_dir = f"{ROOT}/runs/v06/{name}"
    tb_run = f"v06/{name}"
    cmd = [PY, "-Bu", SCRIPT, "--run-dir", run_dir, "--tb-run", tb_run] + args
    env_overrides = {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    remote_py = (
        "import json, os, pathlib, subprocess; "
        f"run_dir = pathlib.Path({run_dir!r}); "
        "run_dir.mkdir(parents=True, exist_ok=True); "
        f"env = os.environ.copy(); env.update({env_overrides!r}); "
        "log = (run_dir / 'train.log').open('w'); "
        f"p = subprocess.Popen({cmd!r}, cwd={ROOT!r}, env=env, "
        "stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, "
        "start_new_session=True, close_fds=True); "
        "log.close(); "
        "print(p.pid)"
    )
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"python3 -c {shlex.quote(remote_py)}"],
        text=True,
    ).strip()
    print(f"[LAUNCHED] {host}:gpu{gpu} {tb_run:44s} PID={out}", flush=True)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for host, gpu, name, args in JOBS:
        if only and name not in only:
            continue
        launch_one(host, gpu, name, args)
    print("Done launching.", flush=True)
