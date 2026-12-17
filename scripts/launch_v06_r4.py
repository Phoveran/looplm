#!/usr/bin/env python3
"""Launch Round 4 Anti-Forgetting / Cross-Family Generalization (L2-SP + Regularized Loop + Soft-T KD) on dgx8:4-7."""

import shlex
import subprocess
import sys

ROOT = "/workspace/wuy/loop_transformer"
PY = f"{ROOT}/.envs/progen-loop-v01/bin/python"
SCRIPT = f"{ROOT}/scripts/v06_loop_lab.py"
CORPUS = f"{ROOT}/runs/v06/corpus_4m/packed"

COMMON = [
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

JOBS = [
    ("dgx8", 4, "r4-01-k1-l2sp-lr15e6", COMMON + [
        "--k", "1", "--lora-rank", "0",
        "--l2sp-weight", "5.0", "--weight-decay", "0.01",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1.5e-5", "--new-lr", "1e-4",
    ]),
    ("dgx8", 5, "r4-02-loop-k3-l2sp-reg", COMMON + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "32", "--lora-alpha", "64", "--lora-dropout", "0.10",
        "--l2sp-weight", "5.0", "--weight-decay", "0.10",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1.5e-5", "--new-lr", "2e-4", "--gate-lr-mult", "3.0", "--eval-same-k1",
    ]),
    ("dgx8", 6, "r4-03-loop-k3-shared-l2sp", COMMON + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--lora-shared", "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128", "--lora-dropout", "0.10",
        "--l2sp-weight", "5.0", "--weight-decay", "0.10",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1.5e-5", "--new-lr", "2e-4", "--gate-lr-mult", "3.0", "--eval-same-k1",
    ]),
    ("dgx8", 7, "r4-04-loop-k3-l2sp-T2-purekl", COMMON + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128", "--lora-dropout", "0.10",
        "--l2sp-weight", "5.0", "--weight-decay", "0.10",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "2.0",
        "--backbone-lr", "1.5e-5", "--new-lr", "2e-4", "--gate-lr-mult", "3.0", "--eval-same-k1",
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
    print(f"[LAUNCHED] {host}:gpu{gpu} {tb_run:36s} PID={out}", flush=True)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for host, gpu, name, args in JOBS:
        if only and name not in only:
            continue
        launch_one(host, gpu, name, args)
    print("Done launching Round 4.", flush=True)
