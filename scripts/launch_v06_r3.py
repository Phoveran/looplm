#!/usr/bin/env python3
"""True non-blocking parallel launcher for Round 3 fast 800-step scouts (10 GPUs, ~15 min)."""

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
    "--max-steps", "800",
    "--eval-every", "200",
    "--log-every", "100",
    "--save-checkpoints",
    "--save-resume-every", "800",
]

COMMON_MED = [
    "--packed-dirs", CORPUS,
    "--amp-dtype", "fp16",
    "--teacher-fp16",
    "--tokens-per-microbatch", "8192",
    "--max-seqs-per-microbatch", "256",
    "--grad-accum", "4",
    "--max-steps", "800",
    "--eval-every", "200",
    "--log-every", "100",
    "--save-checkpoints",
    "--save-resume-every", "800",
]

JOBS = [
    # --- Track A (dgx8:6-7, dgx6:4-5): Bottom-Up progen2-small with protected t=0 (extra_only_lora) + STRONG t>=1 ---
    ("dgx8", 6, "r3-01-small-eo-cycle-strong", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-same-k1",
    ]),
    ("dgx8", 7, "r3-02-small-eo-local2-strong", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--backbone-lr", "1e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-same-k1",
    ]),
    ("dgx6", 4, "r3-03-small-eo-r128-ffn2048", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "128", "--lora-alpha", "256",
        "--ffn-adapter-dim", "2048",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--hidden-weight", "0.15", "--hidden-proj-warmup", "100",
        "--backbone-lr", "1e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-same-k1",
    ]),
    ("dgx6", 5, "r3-04-small-eo-local2-lr5e4-hid", COMMON_SMALL + [
        "--core-lo", "4", "--core-hi", "11", "--k", "3",
        "--loop-style", "local", "--local-group-size", "2",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.1", "--kd-weight", "0.9", "--kd-temp", "1.0",
        "--hidden-weight", "0.20", "--hidden-proj-warmup", "100",
        "--backbone-lr", "1e-5", "--new-lr", "5e-4", "--gate-lr-mult", "10.0", "--eval-same-k1",
    ]),

    # --- Track B (dgx4:4-7 + dgx8:4-5): ShortGPT Intact-Frame + Looped Middle (pruned_medium, d=1536) ---
    ("dgx4", 4, "r3-05-pmed-10b-w2k6-r64", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,2,7,15,22,23,24,25,26",
        "--core-lo", "4", "--core-hi", "5", "--k", "6",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "5e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx4", 5, "r3-06-pmed-12b-w4k4-r64", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,2,4,9,14,19,22,23,24,25,26",
        "--core-lo", "4", "--core-hi", "7", "--k", "4",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "5e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx4", 6, "r3-07-pmed-8b-w2k6-r64", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,7,15,22,23,24,26",
        "--core-lo", "3", "--core-hi", "4", "--k", "6",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "5e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx4", 7, "r3-08-pmed-6b-w2k6-r64", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,8,16,23,26",
        "--core-lo", "3", "--core-hi", "4", "--k", "6",
        "--loop-style", "cycle", "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "1e-4", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-step0", "--eval-same-k1",
    ]),
    ("dgx8", 4, "r3-09-pmed-10b-k1-ctrl", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,2,7,15,22,23,24,25,26",
        "--core-lo", "4", "--core-hi", "5", "--k", "1", "--lora-rank", "0",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "5e-5", "--new-lr", "3e-4", "--eval-step0",
    ]),
    ("dgx8", 5, "r3-10-pmed-12b-local-w4k4", COMMON_MED + [
        "--init-mode", "pruned_medium", "--medium-layers", "0,1,2,4,9,14,19,22,23,24,25,26",
        "--core-lo", "4", "--core-hi", "7", "--k", "4",
        "--loop-style", "local", "--local-group-size", "1",
        "--gate-mode", "reslora", "--alpha-init", "0.0", "--no-beta",
        "--extra-only-lora", "--lora-rank", "64", "--lora-alpha", "128",
        "--ce-weight", "0.0", "--kd-weight", "1.0", "--kd-temp", "1.0", "--hidden-weight", "0.25",
        "--backbone-lr", "5e-5", "--new-lr", "3e-4", "--gate-lr-mult", "5.0", "--eval-step0", "--eval-same-k1",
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
    print("Done launching Round 3.", flush=True)
