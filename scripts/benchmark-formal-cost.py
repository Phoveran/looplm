"""Time the fixed synthetic-token benchmark for the formal checkpoints on one GPU."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import runpy
import socket
import subprocess
import sys
from functools import partial
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WARMUP, REPEATS = 10, 30
METRICS = {"prefill_tokens_per_s", "decode_ms_per_token_p50", "decode_ms_per_token_p95",
           "peak_allocated_mib"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def conditions():
    yield "original", None, None, None, 1
    for schedule in ("fixed1", "fixed2", "curriculum"):
        for seed in (42, 43, 44):
            for epoch in ((2, 10) if schedule == "curriculum" else (10,)):
                for depth in (1, 2):
                    yield f"{schedule}-{seed}-epoch{epoch:02d}-k{depth}", schedule, seed, epoch, depth


def verify_metrics(values):
    if set(values) != METRICS or not all(math.isfinite(v) and v > 0 for v in values.values()):
        raise ValueError("Invalid decode benchmark measurements")


def benchmark(output):
    import torch
    import yaml
    from tokenizers import Tokenizer
    from export_reference import UPSTREAM, ProGenForCausalLM

    sys.path.insert(0, str(ROOT))
    from progen_loop.model import ProGenLoop

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one BF16-capable device with CUDA_VISIBLE_DEVICES")
    ctl = ROOT / "runs/formal-matrix-v01"
    plan = json.loads((ctl / "plan.json").read_text())
    config = yaml.safe_load((ctl / "config.yaml").read_text())
    if digest(ctl / "config.yaml") != plan["config_sha256"] or ROOT / config["upstream"] != UPSTREAM:
        raise ValueError("Unexpected formal run configuration")
    weights = ROOT / config["checkpoint"]
    tokenizer_path = ROOT / config["tokenizer"]
    data = ROOT / config["split_dir"]
    inputs = [weights / "pytorch_model.bin", tokenizer_path, data / "manifest.tsv", data / "train.fasta"]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    if not all(plan["inputs_sha256"].get(p) == h for p, h in input_hashes.items()):
        raise ValueError("Base weights, tokenizer or split differ from training")
    run_prefix = "|".join(input_hashes.values())
    bench_path = Path(__file__).with_name("benchmark-decode.py")
    measure = runpy.run_path(str(bench_path))["measure"]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = tokenizer.encode("1" + "ACDEFGHIKLMNPQRSTVWY" * 8).ids
    if len(ids) < 144:
        raise ValueError("Fixed synthetic sequence has too few tokens")
    prefix = torch.tensor([ids[:128]], device="cuda")
    continuation = torch.tensor([ids[128:144]], device="cuda").split(1, dim=1)
    properties = torch.cuda.get_device_properties(0)
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                      "--format=csv,noheader,nounits"], text=True)
    devices = {uuid.strip() for line in active.splitlines() for pid, uuid in [line.split(",", 1)]
               if pid.strip() == str(os.getpid())}
    if len(devices) != 1:
        raise RuntimeError("Cannot confirm the benchmark process's physical GPU")
    gpu_uuid = devices.pop()
    driver = subprocess.check_output(["nvidia-smi", "-i", gpu_uuid, "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    protocol = {
        "hostname": socket.gethostname(), "gpu": properties.name, "gpu_uuid": gpu_uuid,
        "driver": driver, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "python": platform.python_version(), "weights": "FP32", "autocast": "BF16", "cache": True,
        "warmup": WARMUP, "repeats": REPEATS, "batch_size": 1, "prefix_length": 128,
        "continuation_length": 16, "token_ids_sha256": hashlib.sha256(bytes(ids[:144])).hexdigest(),
        "inputs_sha256": input_hashes, "base_config_sha256": digest(weights / "config.json"),
        "benchmark_sha256": digest(bench_path), "formal_config_sha256": plan["config_sha256"],
        "model_code_sha256": digest(ROOT / "progen_loop/model.py"), "script_sha256": digest(Path(__file__)),
    }
    if protocol["model_code_sha256"] != plan["code_sha256"]["progen_loop/model.py"]:
        raise ValueError("Model code differs from the formal run")
    report = json.loads(output.read_text()) if output.exists() else {"protocol": protocol, "results": {}}
    results = report["results"]
    if report["protocol"] != protocol or set(results) - {key for key, *_ in conditions()}:
        raise ValueError("Existing results differ in protocol, hardware or conditions")

    backbone = ProGenForCausalLM.from_pretrained(weights, local_files_only=True).float().cuda().eval()
    loop = None
    loaded_path = None
    for key, schedule, seed, epoch, depth in conditions():
        ckpt = (ROOT / config["runs"] / schedule / str(seed) / "checkpoints" /
                f"epoch-{epoch:02d}.pt") if schedule else None
        ckpt_sha = digest(ckpt) if ckpt else input_hashes[str(inputs[0].relative_to(ROOT))]
        if key in results:
            if results[key]["checkpoint_sha256"] != ckpt_sha:
                raise ValueError(f"Checkpoint changed since measurement: {key}")
            verify_metrics(results[key]["metrics"])
            continue
        if ckpt:
            if loop is None:
                loop = ProGenLoop(backbone).eval()
            if loaded_path != ckpt:
                run = json.loads((ckpt.parents[1] / "run.json").read_text())
                expected_key = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
                state = torch.load(ckpt, weights_only=True, map_location="cpu")
                if (run["training"]["seed"] != seed or run["training"]["schedule"] != schedule
                        or run["base_and_data"] != run_prefix or state["run_key"] != expected_key
                        or state["cursor"]["epoch"] != epoch - 1):
                    raise ValueError(f"Training identity differs from benchmark condition: {key}")
                params = {n: p for n, p in loop.named_parameters() if p.requires_grad}
                if params.keys() != state["adapter"].keys():
                    raise ValueError(f"Invalid adapter parameter names: {key}")
                with torch.no_grad():
                    for name, param in params.items():
                        saved = state["adapter"][name]
                        if saved.shape != param.shape or saved.dtype != param.dtype:
                            raise ValueError(f"Adapter shape or dtype mismatch: {name}")
                        param.copy_(saved)
                del state
                loaded_path = ckpt
            forward = partial(loop, k=depth)
        else:
            forward = backbone
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            values = measure(forward, prefix, continuation, WARMUP, REPEATS)
        verify_metrics(values)
        results[key] = {"checkpoint_sha256": ckpt_sha, "metrics": values}
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, output)
        print(f"{len(results)}/25 {key}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    dest = parser.parse_args().output
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(dest.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        benchmark(dest)
