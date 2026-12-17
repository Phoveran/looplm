"""Fixed-input held-out evaluation of the registered v04 panel."""
import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT = Path("runs/improve-v04/stage4")
REGISTER = OUT / "registration.json"
PIN = "3d49d38564b52e54fbc91caa0cb0ec10f68dd5859162970519e35ba62b355019"
HOST = socket.gethostname().split(".")[0]
TOKENIZER = "vendor/progen/progen2/tokenizer.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registration():
    if digest(REGISTER) != PIN:
        raise ValueError("Changed registration")
    return json.loads(REGISTER.read_bytes())


def checked(reg, name):
    if digest(name) != reg["inputs"][str(name)]:
        raise ValueError(f"Fingerprint mismatch for {name}")


def write(path, value, *, once=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, sort_keys=True, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    staged = Path(tmp.name)
    try:
        if once:
            os.link(staged, path)
        else:
            os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def read_parameters(reg, row, old, torch):
    if row["version"] != "v04":
        return old["load_model"](row, reg, torch).requires_grad_(False)
    from v04_runtime import ScreenLoop, ProGenForCausalLM
    base = Path(row["base"])
    for path in (base / "config.json", base / "pytorch_model.bin", row["config"], row["adapter"]):
        checked(reg, path)
    net = ScreenLoop(ProGenForCausalLM.from_pretrained(base, local_files_only=True),
                     **json.loads(Path(row["config"]).read_text())["lora"])
    net.width = row["w"]
    state = torch.load(row["adapter"], weights_only=True, map_location="cpu", mmap=True)
    if (state["run_key"], state["cursor"]["global_step"]) != (row["run_key"], row["step"]):
        raise ValueError("Checkpoint identity mismatch")
    expected = {n:p for n,p in net.named_parameters() if row["full"] or p.requires_grad}
    if expected.keys() != state["adapter"].keys():
        raise ValueError("Mismatched fixed parameter set")
    with torch.no_grad():
        for name, p in expected.items():
            value = state["adapter"][name]
            if value.shape != p.shape or value.dtype != p.dtype:
                raise ValueError(name)
            p.copy_(value)
    return net.float().requires_grad_(False).cuda().eval()


def measure_cost(reg, old, torch, tok):
    from functools import partial
    checked(reg, "scripts/benchmark-decode.py")
    checked(reg, "runs/formal-matrix-v01/decode-cost.json")
    measure = runpy.run_path("scripts/benchmark-decode.py")["measure"]
    ids = tok.encode("1" + "ACDEFGHIKLMNPQRSTVWY" * 8).ids[:144]
    fixture = json.loads(Path("runs/formal-matrix-v01/decode-cost.json").read_text())["protocol"]
    if hashlib.sha256(bytes(ids)).hexdigest() != fixture["token_ids_sha256"]:
        raise ValueError("Timing inputs differ from the original benchmark")
    prefix = torch.tensor([ids[:128]], device="cuda")
    continuation = torch.tensor([ids[128:]], device="cuda").split(1, dim=1)
    order = list(reg["models"])
    blocks = defaultdict(list)
    for key in order + order[::-1]:
        row = reg["models"][key]
        net = read_parameters(reg, row, old, torch)
        forward = partial(net, k=row["k"]) if row["adapter"] else net
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            blocks[key].append(measure(forward, prefix, continuation, 10, 30))
        del forward, net
        gc.collect()
        torch.cuda.empty_cache()
    return dict(order=order, blocks=blocks, fixture_sha256=fixture["token_ids_sha256"])


def compute(role):
    reg = registration()
    checked(reg, TOKENIZER)
    for source in ("scripts/final-eval-v03.py", "scripts/v04_runtime.py", "scripts/export_reference.py",
                   "progen_loop/metrics.py", "progen_loop/model.py", "progen_loop/__main__.py"):
        checked(reg, source)
    import torch
    from tokenizers import Tokenizer
    from progen_loop.__main__ import read_split
    old = runpy.run_path("scripts/final-eval-v03.py")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(TOKENIZER)
    if role == "cost":
        data = measure_cost(reg, old, torch, tok)
    else:
        row = reg["models"][role]
        split = OUT.parent / "blind/splits"
        for filename in ("manifest.tsv", "test.fasta"):
            checked(reg, split / filename)
        records = read_split(split, "test", tok)
        net = read_parameters(reg, row, old, torch)
        data = old["score_blind"](row, net, records, torch, tok.encode("2").ids[0])
        if (len(data["sequences"]), data["metrics"]["residue_tokens"]) != (
                reg["heldout"]["sequences"], reg["heldout"]["residue_tokens"]):
            raise ValueError("Incomplete held-out scores")
    data.update(registration=PIN, role=role, host=HOST, device=os.environ["CUDA_VISIBLE_DEVICES"],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    write(OUT / "results" / (role + ".json"), data, once=True)


def reserve(role, uuid, reg):
    with (OUT / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        attempts = list((OUT / "attempts").glob("*.json"))
        previous = [json.loads(path.read_bytes()) for path in attempts]
        if any(item["role"] == role and item["status"] == "running" for item in previous):
            raise RuntimeError("Unreconciled running lease for " + role)
        used = sum((i["end"] - i["start"]) if i["status"] != "running" else i["reserved"]
                   for i in previous)
        available = int(reg["stage4_gpu_hours_limit"] * 3600 - used) - 10
        seconds = min(7200 if role == "cost" else 2400, available)
        if seconds < 60:
            return None
        receipt = dict(role=role, host=HOST, pid=os.getpid(), device=uuid, registration=PIN,
                       start=time.time(), reserved=seconds, status="running")
        path = OUT / "attempts" / f"{role}-{time.time_ns()}.json"
        write(path, receipt, once=True)
        return path, receipt


def worker(index, allow_retry):
    reg = registration()
    queue = runpy.run_path("scripts/evaluate-formal-queue.py")
    devices = queue["idle_devices"]()
    if index not in devices:
        return
    uuid = devices[index]
    with queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as device:
        if device is None or queue["idle_devices"]().get(index) != uuid:
            return
        # A deterministic device-specific rotation reduces contention for the first score.
        roles = list(reg["models"])
        offset = int(hashlib.sha256(uuid.encode()).hexdigest(), 16) % len(roles)
        roles = ["cost"] + roles[offset:] + roles[:offset]
        for role in roles:
            output = OUT / "results" / (role + ".json")
            with queue["claim"](OUT / "locks" / (role + ".lock")) as lock:
                if lock is None or output.is_file():
                    continue
                past = list((OUT / "attempts").glob(role + "-*.json"))
                if past and not allow_retry:
                    continue
                allocation = reserve(role, uuid, reg)
                if allocation is None:
                    return
                path, receipt = allocation
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                           TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                try:
                    subprocess.run([sys.executable, "-Bu", __file__, "compute", role], env=env, check=True,
                                   timeout=receipt["reserved"]-10, pass_fds=(device.fileno(),lock.fileno()))
                    if not output.is_file():
                        raise RuntimeError("Missing result")
                    receipt.update(status="passed", output_sha256=digest(output))
                except BaseException as exc:
                    receipt.update(status="failed", error=repr(exc))
                    raise
                finally:
                    receipt["end"] = time.time()
                    write(path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "compute", "launch"))
    parser.add_argument("role", nargs="?")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.action == "compute":
        compute(args.role)
    elif args.action == "worker":
        worker(int(args.role), args.retry)
    else:
        registration()
        queue = runpy.run_path("scripts/evaluate-formal-queue.py")
        devices = queue["idle_devices"]()
        print(HOST, "available A800 indices", sorted(devices), flush=True)
        children = [subprocess.Popen([sys.executable, "-Bu", __file__, "worker", str(i)] +
                                     (["--retry"] if args.retry else [])) for i in devices]
        raise SystemExit(int(any([child.wait() != 0 for child in children])))

