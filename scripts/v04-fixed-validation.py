"""Fixed-weight FP32 scoring on the original validation data. No training or decoding."""
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v04/fixed-validation"
V03 = "runs/improve-v03"
SPLIT = Path("runs/data-audit/trial-5m-seed42/splits")
EXPANDED = Path(V03) / "data/expanded/splits"
PIN = "d80b834596b2062a2eb51e96f6889be5afc23a590ff64aec4fb3aa00e69f1606"
MEMBERS = "7df5949228123c1f5434459989ee8da4c643418431457dc78c7a1573ca77adc9"
GROUP = "expanded-kd-wide-fixed2"
HOST = socket.gethostname().split(".")[0]
SCRIPT = Path(__file__).resolve()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Fingerprint mismatch for {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def setup():
    os.chdir(ROOT)
    lock = read(check(f"{V03}/final/freeze.json", PIN))
    pins = lock["inputs"]
    for p in ("scripts/final-eval-v03.py", "scripts/evaluate-formal-queue.py",
              "scripts/export_reference.py", "progen_loop/model.py", "progen_loop/metrics.py",
              "progen_loop/__main__.py", "vendor/progen/progen2/tokenizer.json",
              f"{V03}/protocol.json", f"{V03}/data/expanded/freeze.json"):
        check(p, pins[p])
    runner = runpy.run_path("scripts/final-eval-v03.py")
    protocol = read(f"{V03}/protocol.json")
    inputs = protocol["original_input_sha256"]
    expanded = read(EXPANDED.parent / "freeze.json")
    fasta_sha = inputs[str(SPLIT / "validation.fasta")]
    if expanded["fasta_sha256_by_split"]["validation"] != fasta_sha:
        raise ValueError("Validation FASTA differs between split versions")
    manifests = [inputs[str(SPLIT / "manifest.tsv")], expanded["manifest_sha256"]]
    for folder, pin in zip((SPLIT, EXPANDED), manifests):
        check(folder / "validation.fasta", fasta_sha)
        expected = {}
        with check(folder / "manifest.tsv", pin).open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["split"] != "validation":
                    continue
                name = row["accession"]
                if name in expected:
                    raise ValueError("Duplicate validation accession")
                expected[name] = (row["cluster_id"], int(row["length"]), row["sha256"])
        canonical = json.dumps(sorted(expected.items()), separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != MEMBERS:
            raise ValueError("Changed accession, cluster, length or sequence")
    counts = len(expected), len({v[0] for v in expected.values()}), sum(v[1] for v in expected.values())
    if counts != (2479, 2045, 619581):
        raise ValueError(f"Validation set size mismatch {counts}")
    if lock["selection"]["candidate"] != GROUP:
        raise ValueError("The original winning family has changed")
    jobs = {}
    for row in lock["models"]:
        if row["name"] in ("small", "medium"):
            jobs[row["name"]] = dict(row, old_nll=protocol["validation_" + row["name"]])
        if row["group"] != GROUP:
            continue
        seed = row["seed"]
        source = f"{V03}/validation/{GROUP}/{seed}/chosen.json"
        chosen = read(check(source, pins[source]))
        choice = lock["selection"]["groups"][GROUP]["seeds"][str(seed)]
        if (chosen["k"] != 2 or chosen["adapter"] != row["adapter"]
                or chosen["validation_membership_sha256"] != MEMBERS
                or chosen["manifest_sha256"] != manifests[1]
                or any(chosen[k] != v for k, v in choice.items())
                or chosen["source_sha256"] != pins[chosen["source"]]):
            raise ValueError(f"v03 selection mismatch for seed {seed}")
        for k in (1, 2, 4, 8):
            name = f"k{k}-s{seed}"
            jobs[name] = dict(row, name=name, k=k, epoch=chosen["epoch"], selected_step=chosen["selected_step"],
                              old_nll=chosen["validation_residue_nll"] if k == 2 else None,
                              source=chosen["source"] if k == 2 else None)
    if len(jobs) != 14:
        raise ValueError("Expected 14 jobs")
    return runner, lock, jobs, expected, dict(fasta_sha256=fasta_sha, membership_sha256=MEMBERS,
                                             manifest_sha256=manifests[0], expanded_sha256=manifests[1])


def validate(score, expected, job):
    seq = score["sequences"]
    metrics = score["metrics"]
    if (len(seq) != 2479 or {r["accession"]: (r["cluster_id"], r["residues"]) for r in seq}
            != {n: pair[:2] for n, pair in expected.items()}
            or metrics["residue_tokens"] != 619581 or metrics["eos_tokens"] != 2479):
        raise ValueError("Unpaired scores or wrong residue count")
    nll = math.fsum(r["loss_sum"] for r in seq) / 619581
    if not math.isfinite(nll) or abs(metrics["residue_nll"]-nll) > 1e-9:
        raise ValueError("Residue NLL reconstruction failed")
    if job["old_nll"] is not None and abs(nll-job["old_nll"]) > 2e-6:
        raise ValueError(f"Historical NLL differs: {nll} vs {job['old_nll']}")
    return nll


def result_file(name):
    return OUT / "scores" / (name + ".json.gz")


def publish(setup_data, job, score, cost):
    runner, lock, _, expected, identity = setup_data
    pins = lock["inputs"]
    nll = validate(score, expected, job)
    receipt = dict(job=job, identity=identity, execution=cost, nll=nll,
                   source_sha256=pins.get(job.get("source")), v03_lock_sha256=PIN,
                   script_sha256=digest(SCRIPT), model_sha256=pins["progen_loop/model.py"],
                   scorer_sha256=pins["scripts/final-eval-v03.py"],
                   tokenizer_sha256=pins["vendor/progen/progen2/tokenizer.json"],
                   base_sha256=pins[job["base"] + "/pytorch_model.bin"],
                   adapter_sha256=pins.get(job["adapter"]), config_sha256=pins[job["config"]],
                   completed_utc=datetime.now(timezone.utc).isoformat())
    runner["write_json"](result_file(job["name"]), dict(receipt=receipt, metrics=score["metrics"],
                         sequences=score["sequences"]), compressed=True, once=True)
    print(job["name"], nll, cost["gpu_seconds"], flush=True)


def reuse(data):
    _, lock, jobs, _, identity = data
    pins = lock["inputs"]
    for job in jobs.values():
        if not job.get("source") or result_file(job["name"]).exists():
            continue
        for path in (job["adapter"], job["config"], job["base"]+"/config.json",
                     job["base"]+"/pytorch_model.bin", job["source"]):
            check(path, pins[path])
        old = read(job["source"])
        metadata = dict(epoch=job["epoch"], selected_step=job["selected_step"],
                        validation_residue_nll=job["old_nll"], adapter=job["adapter"],
                        adapter_sha256=pins[job["adapter"]], config=job["config"],
                        config_sha256=pins[job["config"]])
        if (old["split"] != "validation" or old["manifest_sha256"] != identity["expanded_sha256"]
                or old["k"] != 2 or old["adapter"] != job["adapter"] or old["v03"] != metadata
                or old["parameter_dtype"] != "torch.float32" or old["shard_count"] != 1
                or old["shard_index"] != 0 or old["parameter_count"] != 152462369):
            raise ValueError(f"Cannot reuse {job['name']}")
        publish(data, job, old, dict(kind="verified_v03_reuse", gpu_seconds=0.0))


def worker(name, index):
    data = setup()
    runner, lock, jobs, expected, _ = data
    job = jobs[name]
    if job.get("source"):
        raise ValueError("Use the pinned k=2 scores")
    queue = runpy.run_path("scripts/evaluate-formal-queue.py")
    uuid = queue["idle_devices"]().get(index)
    if not uuid:
        raise RuntimeError(f"{HOST}:{index} no longer idle")
    with queue["claim"](OUT / "locks" / (name + ".lock")) as task, \
            queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as held:
        if task is None or result_file(name).exists():
            return
        if held is None or queue["idle_devices"]().get(index) != uuid:
            raise RuntimeError("A800 busy or claimed")
        start = time.monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        print("start", name, HOST, index, uuid, stamp, flush=True)
        try:
            import torch
            from tokenizers import Tokenizer
            from progen_loop.__main__ import read_split
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            tok = Tokenizer.from_file(str(runner["VENDOR"] / "tokenizer.json"))
            records = read_split(SPLIT, "validation", tok)
            if len(records) != len(expected):
                raise ValueError("Incomplete validation FASTA")
            net = runner["load_model"](job, lock, torch)
            torch.cuda.synchronize()
            ready = time.monotonic()
            # The pure scoring helper operates only on the explicit validation records.
            score = runner["score_blind"](job, net, records, torch, tok.encode("2").ids[0])
            torch.cuda.synchronize()
            ended = time.monotonic()
            cost = dict(kind="new_forward_only", host=HOST, uuid=uuid, gpu=torch.cuda.get_device_name(),
                        device=index, started_utc=stamp, torch=str(torch.__version__), tf32=False,
                        scoring_seconds=ended-ready, gpu_seconds=ended-start,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            publish(data, job, score, cost)
        except BaseException as exc:
            runner["write_json"](OUT / "failures" / f"{name}-{HOST}-{os.getpid()}.json",
                                 dict(started_utc=stamp, job=name, host=HOST, uuid=uuid, error=str(exc),
                                      gpu_seconds=time.monotonic()-start), once=True)
            raise


def main():
    os.chdir(ROOT)
    action, *names = sys.argv[1:]
    if action == "worker":
        worker(names[0], int(names[1]))
    elif action == "reuse":
        reuse(setup())
    elif action == "launch":
        queue = runpy.run_path("scripts/evaluate-formal-queue.py")
        jobs = [n for n in names if not result_file(n).exists()]
        devices = list(queue["idle_devices"]())
        if len(jobs) > len(devices) or len(set(jobs)) != len(jobs):
            raise ValueError("Need distinct jobs and enough idle A800s")
        children = [subprocess.Popen([sys.executable, "-Bsu", str(SCRIPT), "worker", n, str(idx)])
                    for n, idx in zip(jobs, devices)]
        codes = [p.wait() for p in children]
        if any(codes):
            raise RuntimeError(f"Check unfinished tasks: {codes}")
    else:
        raise ValueError("Expected launch, worker or reuse")


if __name__ == "__main__":
    main()
