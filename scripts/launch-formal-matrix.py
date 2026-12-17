"""Run the approved nine independent jobs, one per available A800."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from progen_loop.loss_board import canonical_run_name, default_logdir, format_entry
CONFIG = ROOT / "configs/formal-uniref90-v01.yaml"
CONTROL = ROOT / "runs/formal-matrix-v01"
SEEDS = (42, 43, 44)
JOBS = [(s, seed) for s in ("fixed2", "curriculum", "fixed1") for seed in SEEDS]


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def asset_checks(config):
    split = ROOT / config["split_dir"]
    evidence = json.loads((split.parent / "check/summary.json").read_text())
    expected = {split / "manifest.tsv": evidence["split_manifest_sha256"],
                split / "audit.json": evidence["split_audit_sha256"],
                ROOT / config["checkpoint"] / "pytorch_model.bin":
                    "8226a310edda873003b7ea50396d9be0195e34986b98392f79b5f782b67e3f05",
                ROOT / config["tokenizer"]: "e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc"}
    for name, checksum in evidence["split_fasta_sha256"].items():
        expected[split / f"{name}.fasta"] = checksum
    for path, checksum in expected.items():
        if digest(path) != checksum:
            raise ValueError(f"Input digest mismatch: {path}")
    budget = json.loads((split.parent / "budget.json").read_text())
    if (evidence["final_cross_searches"] != 6 or evidence["final_directed_cross_hits"] != 0
            or budget["fasta_sha256"] != expected[split / "train.fasta"]
            or budget["assumed_train_residues_per_epoch"] != evidence["split_counts"]["train"]["residue_tokens"]):
        raise ValueError("Approved split and budget disagree")
    return {str(p.relative_to(ROOT)): h for p, h in expected.items()}


def idle_devices():
    query = ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.free", "--format=csv,noheader,nounits"]
    rows = csv.reader(subprocess.check_output(query, text=True).splitlines(), skipinitialspace=True)
    occupied = set(subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                            "--format=csv,noheader"], text=True).splitlines())
    return [{"index": int(idx), "uuid": uid, "model": name} for idx, uid, name, utilization, free in rows
            if "A800" in name and uid not in occupied and int(utilization) == 0 and int(free) >= 4800]


def main():
    os.chdir(ROOT)
    config = yaml.safe_load(CONFIG.read_text())
    hashes = asset_checks(config)
    runs = ROOT / config["runs"]
    if any((runs / schedule / str(seed)).exists() for schedule, seed in JOBS):
        raise FileExistsError("Formal run directories already exist. Inspect them before resuming.")
    devices = idle_devices()
    if not devices:
        raise RuntimeError("No idle A800 currently available")
    # mkdir is the single-launch reservation. The plan and logs survive disconnection.
    CONTROL.mkdir()
    frozen = CONTROL / "config.yaml"
    frozen.write_bytes(CONFIG.read_bytes())
    frozen_path = str(frozen.relative_to(ROOT))
    plan = {"created_at": timestamp(), "pid": os.getpid(), "inputs_sha256": hashes,
            "config_sha256": digest(frozen), "code_sha256": {str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "progen_loop").glob("*.py"))}, "devices": devices,
            "jobs": [{"schedule": s, "seed": seed} for s, seed in JOBS]}
    (CONTROL / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    pending, live, available = deque(JOBS), {}, deque(devices)
    failures = []
    with (CONTROL / "events.jsonl").open("x", buffering=1) as log:
        def event(s, seed, gpu, status, **fields):
            print(json.dumps(dict(at=timestamp(), schedule=s, seed=seed, gpu=gpu["index"],
                                  status=status, **fields)), file=log)
        while pending or live:
            while pending and available:
                schedule, seed = pending.popleft()
                gpu = available.popleft()
                cmd = [sys.executable, "-u", "-B", "-m", "progen_loop", "train",
                       "--config", frozen_path, "--schedule", schedule, "--seed", str(seed)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], OMP_NUM_THREADS="2",
                           MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
                with (CONTROL / f"{schedule}-{seed}.log").open("x") as out:
                    proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
                live[proc] = (schedule, seed, gpu)
                tb_run = canonical_run_name(runs / schedule / str(seed))
                tb_logdir = str(default_logdir())
                print(f"started {schedule}/{seed} gpu={gpu['index']} {format_entry(tb_run, tb_logdir)}", flush=True)
                event(schedule, seed, gpu, "started", pid=proc.pid, command=cmd,
                      tensorboard_run=tb_run, tensorboard_logdir=tb_logdir)
            for proc, (schedule, seed, gpu) in list(live.items()):
                result = proc.poll()
                if result is None:
                    continue
                final = runs / schedule / str(seed) / "checkpoints" / f"epoch-{config['training']['epochs']:02d}.pt"
                complete = result == 0 and final.is_file()
                event(schedule, seed, gpu, "completed" if complete else "failed", exit_code=result)
                if not complete:
                    failures.append((schedule, seed))
                del live[proc]
                available.append(gpu)
            if live and not (pending and available):
                time.sleep(2)
    if failures:
        raise SystemExit(f"Failed jobs: {failures}")


if __name__ == "__main__":
    main()
