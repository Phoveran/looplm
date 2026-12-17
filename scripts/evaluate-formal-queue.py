"""Distribute the fixed held-out evaluation matrix across idle GPUs on a shared project."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("runs/formal-matrix-v01/config.yaml")
OUT = Path("runs/formal-eval-v01")
HOST = socket.gethostname()


@dataclass(frozen=True)
class Job:
    split: str
    name: str
    depth: int
    checkpoint: object = None

    @property
    def output(self):
        return OUT / "results" / self.split / (self.name + ".json")


def matrix():
    tasks = [Job(s, "baseline-k1", 1) for s in ("validation", "test")]
    # Prioritize final checkpoints and the pre-switch checkpoint.
    for epoch in (10, 2, 1, 3, 4, 5, 6, 7, 8, 9):
        for schedule in ("fixed1", "fixed2", "curriculum"):
            for seed in (42, 43, 44):
                ck = Path("runs") / schedule / str(seed) / "checkpoints" / f"epoch-{epoch:02d}.pt"
                splits = ("validation", "test") if epoch == 10 or (schedule == "curriculum" and epoch == 2) else ("validation",)
                for split in splits:
                    for k in (1, 2):
                        tasks.append(Job(split, f"{schedule}-{seed}-e{epoch:02d}-k{k}", k, ck))
    return tasks


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def nvidia_query(flag, fields):
    return subprocess.check_output(["nvidia-smi", flag + "=" + fields, "--format=csv,noheader,nounits"], text=True)


def idle_devices():
    rows = nvidia_query("--query-gpu", "index,uuid,name,utilization.gpu,memory.used")
    occupied = set(nvidia_query("--query-compute-apps", "gpu_uuid").splitlines())
    return {int(idx): uid for idx, uid, name, util, used in csv.reader(rows.splitlines(), skipinitialspace=True)
            if "A800" in name and uid not in occupied and util == "0" and int(used) <= 64}


@contextmanager
def claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield handle


def verify(report, job, evidence):
    counts = evidence["split_counts"][job.split]
    m = report["metrics"]
    if (report["split"] != job.split or report["k"] != job.depth
            or report["manifest_sha256"] != evidence["split_manifest_sha256"]
            or report["adapter"] != (str(job.checkpoint) if job.checkpoint else None)
            or len(report["sequences"]) != counts["sequences"]
            or m["residue_tokens"] != counts["residue_tokens"] or m["eos_tokens"] != counts["sequences"]
            or not math.isfinite(m["residue_nll"])):
        raise ValueError(f"Mismatch in {job.output}")


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{HOST}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def run_job(job, gpu, evidence, handles):
    path = job.output
    path.parent.mkdir(parents=True, exist_ok=True)
    key = f"{job.split}-{job.name}"
    part = path.with_name(f".{path.name}.{HOST}.{os.getpid()}.pending")
    log = OUT / "logs" / (key + ".log")
    cmd = [sys.executable, "-B", "-u", "-m", "progen_loop", "evaluate", "--config", str(CONFIG),
           "--split", job.split, "--k", str(job.depth), "--output", str(part)]
    sha = file_sha(job.checkpoint) if job.checkpoint else evidence["base_sha256"]
    if job.checkpoint:
        cmd.extend(["--adapter", str(job.checkpoint)])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false")
    print(f"start {key} {gpu}", flush=True)
    started = time.time()
    with log.open("a") as stream:
        subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       pass_fds=tuple(h.fileno() for h in handles))
    report = json.loads(part.read_bytes())
    verify(report, job, evidence)
    report["execution"] = {"host": HOST, "gpu_uuid": gpu, "started_unix": started,
                           "seconds": time.time() - started, "checkpoint_sha256": sha}
    atomic_json(path, report)
    part.unlink()
    print(f"complete {key} {report['metrics']['residue_nll']:.6f}", flush=True)


def worker(index, gpu, tasks, evidence, wait, retry):
    with claim(OUT / "locks" / f"device-{gpu}.lock") as device:
        if device is None:
            return
        pending = list(tasks)
        last_work = time.monotonic()
        while pending:
            waiting = []
            for job in pending:
                if job.output.is_file():
                    verify(json.loads(job.output.read_bytes()), job, evidence)
                    continue
                if job.checkpoint and not job.checkpoint.is_file():
                    waiting.append(job)
                    continue
                key = f"{job.split}-{job.name}"
                failure = OUT / "failures" / (key + ".json")
                if failure.exists() and not retry:
                    continue
                with claim(OUT / "locks" / (key + ".lock")) as task:
                    if task is None or job.output.exists():
                        continue
                    if idle_devices().get(index) != gpu:
                        # nvidia-smi utilization can still include the worker's previous evaluation.
                        time.sleep(2)
                        if idle_devices().get(index) != gpu:
                            print(f"device {index} unavailable; leaving remaining jobs for other workers", flush=True)
                            return
                    try:
                        run_job(job, gpu, evidence, (device, task))
                        failure.unlink(missing_ok=True)
                    except Exception as exc:
                        atomic_json(failure, {"job":key,"host":HOST,"gpu_uuid":gpu,"time":time.time(),"error":str(exc)})
                        raise
                    last_work = time.monotonic()
            pending = waiting
            if pending:
                if time.monotonic() - last_work >= wait:
                    print(f"device {index} finished available jobs; {len(pending)} awaiting checkpoints", flush=True)
                    return
                time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", help="Comma-separated permitted local device indices")
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative")
    os.chdir(ROOT)
    import yaml
    frozen = json.loads(Path("runs/formal-matrix-v01/plan.json").read_text())
    if file_sha(CONFIG) != frozen["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    config = yaml.safe_load(CONFIG.read_text())
    directory = Path(config["split_dir"])
    evidence = json.loads((directory.parent / "check/summary.json").read_text())
    if any(file_sha(Path(p)) != sha for p, sha in frozen["inputs_sha256"].items()):
        raise ValueError("Formal model, tokenizer or split differs from the launch plan")
    if evidence["split_manifest_sha256"] != frozen["inputs_sha256"][str(directory / "manifest.tsv")]:
        raise ValueError("Evaluation evidence differs from frozen manifest")
    evidence["base_sha256"] = frozen["inputs_sha256"][str(Path(config["checkpoint"]) / "pytorch_model.bin")]
    for folder in ("logs", "failures"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    devices = idle_devices()
    if args.gpus:
        allowed = {int(s) for s in args.gpus.split(",")}
        devices = {i:u for i,u in devices.items() if i in allowed}
    print(f"{HOST} idle devices {list(devices)}", flush=True)
    if devices:
        tasks = matrix()
        with ThreadPoolExecutor(len(devices)) as pool:
            futures = [pool.submit(worker, i, u, tasks, evidence, args.wait_seconds, args.retry_failed) for i,u in devices.items()]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
