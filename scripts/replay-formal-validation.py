"""Repeat one complete validation score in a specified Python environment."""
import argparse
import importlib
import json
import math
import os
import platform
import runpy
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
scoring = runpy.run_path(str(ROOT / "scripts/score-size-comparison.py"))
queue = scoring["queue"]
TOLERANCE = 1e-6


def environment(prefix):
    if Path(sys.prefix).resolve() != prefix.resolve():
        raise ValueError(f"Wrong Python environment: {sys.prefix}")
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "yaml"):
        mod = importlib.import_module(name)
        path = Path(mod.__file__).resolve()
        if not path.is_relative_to(prefix.resolve()):
            raise ValueError(f"{name} loaded outside the expected environment: {path}")
        packages[name] = {"version": mod.__version__, "file": str(path)}
    return {"python": platform.python_version(), "executable": sys.executable,
            "prefix": sys.prefix, "packages": packages}


def compare(reference, measured):
    old, new = reference["sequences"], measured["sequences"]
    identity = ("accession", "cluster_id", "residues")
    if len(old) != len(new) or any(a[k] != b[k] for a, b in zip(old, new) for k in identity):
        raise ValueError("Sequence order, lengths or cluster membership changed")
    a, b = reference["metrics"], measured["metrics"]
    for name in ("training_tokens", "residue_tokens", "eos_tokens"):
        if a[name] != b[name]:
            raise ValueError(f"Token counts differ for {name}")
    metrics = {name: {"reference": a[name], "replay": b[name], "abs_diff": abs(a[name] - b[name])}
               for name in ("training_nll", "residue_nll", "eos_nll", "ppl", "top1_accuracy")}
    differences = [abs(x["loss_sum"] - y["loss_sum"]) for x, y in zip(old, new)]
    if not all(map(math.isfinite, differences)):
        raise ValueError("Nonfinite per-sequence differences")
    max_mean = max(d / row["residues"] for d, row in zip(differences, old))
    return {"passed": max_mean <= TOLERANCE and all(m["abs_diff"] <= TOLERANCE for m in metrics.values()),
            "tolerance_absolute": TOLERANCE, "metrics": metrics,
            "sequences": len(old), "sequence_order_and_lengths_match": True,
            "targets": b["training_tokens"], "residues": b["residue_tokens"], "eos_tokens": b["eos_tokens"],
            "exactly_equal_sequence_loss_sums": sum(d == 0 for d in differences),
            "max_sequence_loss_sum_abs_diff": max(differences), "max_sequence_mean_loss_abs_diff": max_mean}


def evaluate(options, target):
    for index, gpu in queue["idle_devices"]().items():
        with queue["claim"](queue["OUT"] / "locks" / f"device-{gpu}.lock") as device:
            if device is None or queue["idle_devices"]().get(index) != gpu:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
            env.pop("PYTHONPATH", None)
            cmd = [sys.executable, "-B", "-m", "progen_loop", "evaluate", "--config", str(queue["CONFIG"]),
                   "--split", "validation", *options, "--output", str(target)]
            started = time.monotonic()
            subprocess.run(cmd, check=True, env=env, pass_fds=(device.fileno(),))
            return gpu, time.monotonic() - started
    raise RuntimeError("No idle A800 with an available project lock")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["adapter", "medium"])
    parser.add_argument("--expected-prefix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    runtime = environment(args.expected_prefix)
    Job = scoring["Job"]
    base = None
    if args.case == "adapter":
        job = Job("validation", "fixed1-42-e10-k2", 2, Path("runs/fixed1/42/checkpoints/epoch-10.pt"))
        model = "progen2-small"
        source = queue["OUT"] / "results/validation/fixed1-42-e10-k2.json"
        options = ["--adapter", str(job.checkpoint), "--k", "2"]
    else:
        model = "progen2-medium"
        job = Job("validation", model)
        base = Path("assets/checkpoints") / model
        source = job.complete_output
        options = ["--checkpoint", str(base), "--k", "1"]
    reference = json.loads(source.read_bytes())
    ev = scoring["read_evidence"](model, base, [job])
    weight_sha = ev["adapter_sha"].get(job.checkpoint, ev["base_sha256"])
    if weight_sha != reference["execution"]["checkpoint_sha256"]:
        raise ValueError("Source scored a different checkpoint")
    if base:
        receipt = json.loads((base / "official-checkpoint.json").read_bytes())
        if (receipt["files_sha256"]["pytorch_model.bin"] != weight_sha
                or receipt["files_sha256"]["config.json"] != queue["file_sha"](base / "config.json")):
            raise ValueError("Model differs from the official verification receipt")
        scoring["verify"](reference, job, ev)
    else:
        queue["verify"](reference, job, ev)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"validation-{job.name}.json"
    with queue["claim"](output.with_suffix(".lock")) as task:
        if not task:
            raise RuntimeError(f"Concurrent replay of {job.name}")
        with tempfile.TemporaryDirectory(prefix=f".{job.name}-", dir=args.output_dir) as tmp:
            raw = Path(tmp) / "raw.json"
            gpu, seconds = evaluate(options, raw)
            measured = json.loads(raw.read_bytes())
            measured["execution"] = {"model": model, "checkpoint_sha256": weight_sha,
                                     "base_sha256": ev["base_sha256"]}
            scoring["verify"](measured, job, ev)
            result = compare(reference, measured)
        result.update(environment=runtime, at=datetime.now().astimezone().isoformat(), split="validation",
                      k_eval=job.depth, parameter_dtype=measured["parameter_dtype"],
                      parameters=measured["parameter_count"], source=str(source),
                      source_sha256=queue["file_sha"](source), source_hosts=reference["execution"]["host"],
                      source_gpu=reference["execution"]["gpu_uuid"], replay_host=queue["HOST"], gpu=gpu,
                      seconds=seconds, manifest_sha256=measured["manifest_sha256"], checkpoint_sha256=weight_sha,
                      base_sha256=ev["base_sha256"], config_sha256=queue["file_sha"](queue["CONFIG"]))
        queue["atomic_json"](output, result)
        print(f"{output}: passed={result['passed']}")
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
