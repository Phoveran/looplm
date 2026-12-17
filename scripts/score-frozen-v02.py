"""Score frozen ProGen checkpoints on a pinned test FASTA, one unsharded job per idle GPU."""
import argparse
import csv
import json
import os
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OLD = runpy.run_path(str(ROOT / "scripts/score-size-comparison.py"))
HOST, sha, claim = OLD["HOST"], OLD["file_sha"], OLD["claim"]
OUT = Path("runs/eval-size-v02")
SMALL, MEDIUM = "progen2-small", "progen2-medium"
MODELS = Path("runs/model-size-loss/measurements.json")


def check_digest(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")


def prepare(mode):
    formal = OLD["CONFIG"]
    config_path = formal if mode == "test" else OUT / "confirmation/config.yaml"
    plan = json.loads((formal.parent / "plan.json").read_text())
    config = yaml.safe_load(config_path.read_text())
    directory = Path(config["split_dir"])
    manifest, fasta = directory / "manifest.tsv", directory / "test.fasta"
    if mode == "test":
        meta = dict(config_sha256=plan["config_sha256"], manifest_sha256=plan["inputs_sha256"][str(manifest)],
                    fasta_sha256=plan["inputs_sha256"][str(fasta)])
    else:
        freeze = OUT / "confirmation/freeze.json"
        registration = json.loads(freeze.read_text())
        meta = {key: registration[key] for key in ("config_sha256", "manifest_sha256", "fasta_sha256")}
        meta["freeze_sha256"] = sha(freeze)
    for path, key in ((manifest, "manifest_sha256"), (fasta, "fasta_sha256"), (config_path, "config_sha256")):
        check_digest(path, meta[key])
    tokenizer = Path(config["tokenizer"])
    meta["tokenizer_sha256"] = plan["inputs_sha256"][str(tokenizer)]
    check_digest(tokenizer, meta["tokenizer_sha256"])
    with manifest.open() as stream:
        expected = {r["accession"]: (r["cluster_id"], int(r["length"])) for r in csv.DictReader(stream, delimiter="\t")
                    if r["split"] == "test"}
    if not expected:
        raise ValueError("No frozen test members")
    measurements = json.loads(MODELS.read_text())
    order = sorted(measurements["rows"], key=lambda r: (r["model"] != MEDIUM, r["model"] != SMALL))
    selected = []
    adapters = {}
    meta["model_registry_sha256"] = sha(MODELS)
    meta["scorer_sha256"] = sha(Path("progen_loop/__main__.py"))
    meta["wrapper_sha256"] = sha(Path(__file__))
    bases = {SMALL: Path(config["checkpoint"]), MEDIUM: Path("assets/checkpoints") / MEDIUM}
    for model, path in bases.items():
        reg = next(r for r in order if r["model"] == model)
        check_digest(path / "pytorch_model.bin", reg["base_sha256"])
    for row in order:
        schedule, seed, k = row["schedule"], row["seed"], row["k_eval"]
        if mode == "test" and schedule:
            continue
        base_model = SMALL if schedule else row["model"]
        adapter = None
        name = base_model
        if schedule:
            name = f"{schedule}-{seed}-e10-k{k}"
            adapter = Path("runs") / schedule / str(seed) / "checkpoints/epoch-10.pt"
            if adapter not in adapters:
                adapters[adapter] = sha(adapter)
            if adapters[adapter] != row["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {adapter}")
        job = OLD["Job"]("test", name, k, adapter)
        evidence = dict(split_counts={"test": {"sequences": len(expected), "residue_tokens": sum(n for _, n in expected.values())}},
                        expected={"test": expected}, split_manifest_sha256=meta["manifest_sha256"],
                        model=base_model, base=bases[base_model].resolve(), base_sha256=row["base_sha256"],
                        adapter_sha=adapters, small_parameters=next(r["parameters"] for r in order if r["model"] == SMALL))
        selected.append((job, evidence, row["parameters"]))
    if len(selected) != (2 if mode == "test" else 20):
        raise ValueError("Incomplete frozen model registry")
    return config_path, meta, selected


def check(report, job, evidence, parameters, meta):
    OLD["verify"](report, job, evidence)
    if report["parameter_count"] != parameters or report["execution"]["inputs"] != meta:
        raise ValueError(f"Saved score provenance differs: {job.name}")


def worker(index, gpu, mode, config, meta, selected):
    target = OUT / ("test" if mode == "test" else "confirmation/scores")
    target.mkdir(parents=True, exist_ok=True)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with claim(OLD["queue"]["OUT"] / "locks" / f"device-{gpu}.lock") as device:
        if device is None:
            return
        for job, evidence, parameters in selected:
            output = target / (job.name + ".json")
            with claim(OUT / "locks" / f"{mode}-{job.name}.lock") as task:
                if task is None:
                    continue
                if output.is_file():
                    check(json.loads(output.read_text()), job, evidence, parameters, meta)
                    continue
                if OLD["idle_devices"]().get(index) != gpu:
                    time.sleep(2)
                    if OLD["idle_devices"]().get(index) != gpu:
                        return
                pending = output.with_suffix(f".{HOST}.{os.getpid()}.pending")
                cmd = [sys.executable, "-B", "-u", "-m", "progen_loop", "evaluate", "--config", str(config),
                       "--split", "test", "--k", str(job.depth), "--output", str(pending)]
                if job.checkpoint:
                    cmd.extend(["--adapter", str(job.checkpoint)])
                else:
                    cmd.extend(["--checkpoint", str(evidence["base"].relative_to(ROOT))])
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONNOUSERSITE="1",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
                gpu_name = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=name",
                                                    "--format=csv,noheader"], text=True).strip()
                print(f"start {mode} {job.name} {HOST} {index}", flush=True)
                with (logs / f"{mode}-{job.name}.log").open("a") as stream:
                    started, timer = time.time(), time.perf_counter()
                    subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   pass_fds=(device.fileno(), task.fileno()))
                    seconds = time.perf_counter() - timer
                report = json.loads(pending.read_text())
                report["execution"] = dict(host=HOST, gpu_uuid=gpu, gpu_model=gpu_name, gpu_index=index,
                    command=cmd, started_unix=started, seconds=seconds, gpu_seconds=seconds,
                    gpu_hours=seconds / 3600, shard_count=1, precision=report["parameter_dtype"],
                    timing_scope="Single exclusive GPU reservation during evaluate subprocess, includes startup, model and FASTA loading, scoring, JSON output. Excludes queue, hash preflight and post-check.",
                    model=evidence["model"], base_sha256=evidence["base_sha256"],
                    checkpoint_sha256=evidence["adapter_sha"].get(job.checkpoint, evidence["base_sha256"]), inputs=meta)
                check(report, job, evidence, parameters, meta)
                OLD["atomic_json"](output, report)
                pending.unlink()
                print(f"complete {mode} {job.name} {seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "confirmation"))
    parser.add_argument("--gpus", type=int, nargs="+", help="Restrict to these local indices")
    args = parser.parse_args()
    os.chdir(ROOT)
    config, meta, jobs = prepare(args.mode)
    devices = [(i, g) for i, g in OLD["idle_devices"]().items() if args.gpus is None or i in args.gpus]
    if args.mode == "test":
        devices = devices[:1]
    with ThreadPoolExecutor(max_workers=max(1, len(devices))) as pool:
        futures = [pool.submit(worker, i, g, args.mode, config, meta, jobs) for i, g in devices]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
