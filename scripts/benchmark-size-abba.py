"""Measure frozen small/medium in ABBA order on the physical device used for the Loop timings."""
import gc
import hashlib
import json
import os
import runpy
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
old = json.loads(Path("runs/formal-matrix-v01/decode-cost.json").read_text())
uuid = old["protocol"]["gpu_uuid"]
assert socket.gethostname().split(".")[0] == old["protocol"]["hostname"]
available = {value: index for index, value in queue["idle_devices"]().items()}
if uuid not in available:
    raise RuntimeError("The historical benchmark device is busy")
with queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as lock:
    if lock is None or queue["idle_devices"]().get(available[uuid]) != uuid:
        raise RuntimeError("The benchmark device is in use")
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    from export_reference import ProGenForCausalLM, UPSTREAM
    from tokenizers import Tokenizer
    benchmark = ROOT / "scripts/benchmark-decode.py"
    digest = runpy.run_path(str(ROOT / "scripts/benchmark-formal-cost.py"))["digest"]
    measure = runpy.run_path(str(benchmark))["measure"]
    tokenizer = UPSTREAM / "tokenizer.json"
    ids = Tokenizer.from_file(str(tokenizer)).encode("1" + "ACDEFGHIKLMNPQRSTVWY" * 8).ids[:144]
    proto = old["protocol"]
    assert hashlib.sha256(bytes(ids)).hexdigest() == proto["token_ids_sha256"]
    assert digest(benchmark) == proto["benchmark_sha256"] and digest(tokenizer) == proto["inputs_sha256"][str(tokenizer.relative_to(ROOT))]
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == proto["gpu"]
    prefix = torch.tensor([ids[:128]], device="cuda")
    continuation = torch.tensor([ids[128:]], device="cuda").split(1, dim=1)
    registry = {r["model"]: r for r in json.loads(Path("runs/model-size-loss/measurements.json").read_text())["rows"] if r["schedule"] is None}
    target = Path("runs/eval-size-v02/cost-abba.json")
    report = {"protocol": {k: proto[k] for k in ("gpu","gpu_uuid","hostname","token_ids_sha256","warmup","repeats","batch_size","prefix_length","continuation_length","weights","autocast","cache","benchmark_sha256")},
              "driver": subprocess.check_output(["nvidia-smi","-i",uuid,"--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
              "torch": str(torch.__version__), "cuda": torch.version.cuda, "runner_sha256":digest(Path(__file__)),
              "tokenizer_sha256":digest(tokenizer),"blocks":[]}
    if target.exists():
        raise FileExistsError(target)
    for name in ("progen2-small", "progen2-medium", "progen2-medium", "progen2-small"):
        folder = (UPSTREAM if name == "progen2-small" else ROOT / "assets") / "checkpoints" / name
        weight_hash = digest(folder / "pytorch_model.bin")
        assert weight_hash == registry[name]["base_sha256"]
        model = ProGenForCausalLM.from_pretrained(folder,local_files_only=True).float().eval().cuda()
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
            values = measure(model,prefix,continuation,proto["warmup"],proto["repeats"])
        report["blocks"].append(dict(model=name,weight_sha256=weight_hash,config_sha256=digest(folder/"config.json"),metrics=values))
        target.with_suffix(".partial").write_text(json.dumps(report,indent=2)+"\n")
        print(name,values,flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    target.with_suffix(".partial").replace(target)
