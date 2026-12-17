#!/usr/bin/env python3
"""True non-blocking parallel launcher for Round 2 (8 GPUs across dgx4 & dgx8 on 1.11B-token corpus_4m)."""

import shlex
import subprocess
import sys

ROOT = "/workspace/wuy/loop_transformer"
PY = f"{ROOT}/.envs/progen-loop-v01/bin/python"
SCRIPT = f"{ROOT}/scripts/v06_loop_lab.py"
CORPUS = f"{ROOT}/runs/v06/corpus_4m/packed"

COMMON_SMALL = [
    "--packed-dirs", CORPUS,
    "--amp-dtype", "fp16",
    "--teacher-fp16",
    "--tokens-per-microbatch", "16384",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "2",
    "--max-steps", "2000",
    "--eval-every", "400",
    "--log-every", "100",
    "--save-checkpoints",
    "--save-resume-every", "2000",
]

COMMON_MED = [
    "--packed-dirs", CORPUS,
    "--amp-dtype", "fp16",
    "--teacher-fp16",
    "--tokens-per-microbatch", "8192",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "4",
    "--max-steps", "2000",
    "--eval-every", "400",
    "--log-every", "100",
    "--save-checkpoints",
    "--save-resume-every", "2000",
]

JOBS = [
    # --- dgx4 GPUs 4, 5, 6, 7: Clean matched Bottom-Up small ablations on corpus_4m ---
    ("dgx4", 4, "r2-01-k1-corpus4m-lr1e5", COMMON_SMALL + [
        "--k", "1", "--lora-rank", "0",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "1e-4",
    ]),
    ("dgx4", 5, "r2-02-local2-k3-eo-r64-rslora", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "8.0",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "1e-4", "--gate-lr-mult", "1.0",
        "--eval-same-k1",
    ]),
    ("dgx4", 6, "r2-03-cycle-k3-eo-r64-rslora", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "cycle",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "8.0",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "1e-4", "--gate-lr-mult", "1.0",
        "--eval-same-k1",
    ]),
    ("dgx4", 7, "r2-04-local1-k3-eo-r64-ffn1024-hid", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "1",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "8.0",
        "--ffn-adapter-dim", "1024",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--hidden-weight", "0.15", "--hidden-proj-warmup", "150",
        "--backbone-lr", "1e-5", "--new-lr", "1e-4", "--gate-lr-mult", "1.0",
        "--eval-same-k1",
    ]),

    # --- dgx8 GPUs 4, 5, 6, 7: Higher-capacity bottom-up + Copy-Mid Top-Down SVD-RRT ---
    ("dgx8", 4, "r2-05-local2-k3-eo-r64-purekl-bb2e5", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "8.0",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--backbone-lr", "2e-5", "--new-lr", "1.5e-4", "--gate-lr-mult", "1.0",
        "--eval-same-k1",
    ]),
    ("dgx8", 5, "r2-06-local2-k4-eo-r96-ffn1536", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "4",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "96", "--lora-alpha", "9.8",
        "--ffn-adapter-dim", "1536",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "1e-4", "--gate-lr-mult", "1.0",
        "--eval-same-k1",
    ]),
    ("dgx8", 6, "r2-07-copyrrt-2-4x6-1-r64-hiLR", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--rrt-init", "copy_mid", "--loop-style", "cycle",
        "--core-lo", "3", "--core-hi", "6", "--k", "6",
        "--lora-rank", "64", "--lora-alpha", "64",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "3e-4", "--new-lr", "6e-4", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx8", 7, "r2-08-copyrrt-2-6x4-1-r128-hiLR", COMMON_MED + [
        "--init-mode", "svd_rrt_medium", "--rrt-init", "copy_mid", "--loop-style", "cycle",
        "--core-lo", "3", "--core-hi", "8", "--k", "4",
        "--lora-rank", "128", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0",
        "--hidden-weight", "0.25",
        "--backbone-lr", "3e-4", "--new-lr", "6e-4", "--eval-step0", "--eval-same-k1",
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
    print(f"[LAUNCHED] {host}:gpu{gpu} {tb_run:42s} PID={out}", flush=True)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for host, gpu, name, args in JOBS:
        if only and name not in only:
            continue
        launch_one(host, gpu, name, args)
    print("Done launching Round 2.", flush=True)
