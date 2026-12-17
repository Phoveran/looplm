"""Read only archived v03 model selections and their already-released test set."""
import csv
from datetime import datetime, timezone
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

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
OUT = ROOT / "runs/improve-v04/historical-v03-depth"
V03 = Path("runs/improve-v03")
SPLIT = V03 / "data/blind/splits"
PIN = "d80b834596b2062a2eb51e96f6889be5afc23a590ff64aec4fb3aa00e69f1606"
ARCHIVE = "ed214be81de26b872a5f1e2396b6804adf532bea83d00cd75a7fda003ca8e8bf"
GROUP = "expanded-kd-wide-fixed2"
HOST = socket.gethostname().split(".")[0]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Fingerprint mismatch for {path}")
    return Path(path)


def setup():
    os.chdir(ROOT)
    frozen = json.loads(checked(V03 / "final/freeze.json", PIN).read_bytes())
    old = json.loads(checked(V03 / "final/results.json", ARCHIVE).read_bytes())
    if old["pin"] != PIN or frozen["selection"]["candidate"] != GROUP:
        raise ValueError("Changed v03 results or selected family")
    pins = frozen["inputs"]
    for path in ("scripts/final-eval-v03.py", "scripts/evaluate-formal-queue.py",
                 "scripts/export_reference.py", "progen_loop/model.py", "progen_loop/metrics.py",
                 "progen_loop/__main__.py", "vendor/progen/progen2/tokenizer.json",
                 str(SPLIT / "manifest.tsv"), str(SPLIT / "test.fasta"), str(SPLIT.parent / "freeze.json")):
        checked(path, pins[path])
    runner = runpy.run_path("scripts/final-eval-v03.py")
    expected = {}
    with (SPLIT / "manifest.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] != "test" or r["accession"] in expected:
                raise ValueError("Unexpected split or duplicate accession")
            expected[r["accession"]] = (r["cluster_id"], int(r["length"]))
    if (len(expected), len({v[0] for v in expected.values()}), sum(v[1] for v in expected.values())) != (2046, 2000, 488481):
        raise ValueError("Wrong historical v03 input")
    tasks = {}
    for original in frozen["models"]:
        seed = original["seed"]
        if original["name"] in ("small", "medium"):
            tasks[original["name"]] = dict(original, archived=original["name"])
        elif original["group"] in (GROUP, GROUP+".k1"):
            k = original["k"]
            name = f"k{k}-s{seed}"
            tasks[name] = dict(original, name=name, archived=original["name"])
            if k == 2:
                for depth in (4, 8):
                    name = f"k{depth}-s{seed}"
                    tasks[name] = dict(original, name=name, k=depth, archived=None)
    if len(tasks) != 14 or sum(t["archived"] is None for t in tasks.values()) != 6:
        raise ValueError("Wrong v03 panel size")
    for seed in (42, 43, 44):
        selected = frozen["selection"]["groups"][GROUP]["seeds"][str(seed)]
        for k in (1, 2, 4, 8):
            task = tasks[f"k{k}-s{seed}"]
            if (selected["adapter"] != task["adapter"] or selected["config"] != task["config"]
                    or pins[task["adapter"]] != selected["adapter_sha256"]
                    or pins[task["config"]] != selected["config_sha256"]):
                raise ValueError("Different model weights at different depths")
    return runner, frozen, old, expected, tasks


def target(name):
    return OUT / "scores" / (name + ".json.gz")


def validate(score, expected):
    seq, m = score["sequences"], score["metrics"]
    if (len(seq) != 2046 or {r["accession"]: (r["cluster_id"], r["residues"]) for r in seq} != expected
            or (m["residue_tokens"], m["eos_tokens"]) != (488481, 2046)):
        raise ValueError("Sequence/cluster mismatch")
    nll = math.fsum(r["loss_sum"] for r in seq)/488481
    if not math.isfinite(nll) or abs(nll-m["residue_nll"]) > 1e-9:
        raise ValueError("Invalid NLL")
    return nll


def receipt(data, name):
    _, lock, published, _, tasks = data
    pins, row = lock["inputs"], tasks[name]
    relative = str(V03 / "final/scores" / (row["archived"] + ".json")) if row["archived"] else None
    return dict(job=row, v03_lock_sha256=PIN, archive_sha256=ARCHIVE, source=relative,
                source_sha256=published["raw_sha256"].get(relative), script_sha256=digest(SCRIPT),
                manifest_sha256=pins[str(SPLIT / "manifest.tsv")], fasta_sha256=pins[str(SPLIT / "test.fasta")],
                base_sha256=pins[row["base"]+"/pytorch_model.bin"], adapter_sha256=pins.get(row["adapter"]),
                config_sha256=pins[row["config"]], tokenizer_sha256=pins["vendor/progen/progen2/tokenizer.json"],
                model_sha256=pins["progen_loop/model.py"], scorer_sha256=pins["scripts/final-eval-v03.py"])


def publish(data, name, score, execution):
    nll = validate(score, data[3])
    obj = dict(receipt=receipt(data, name), execution=execution, nll=nll,
               metrics=score["metrics"], sequences=score["sequences"])
    data[0]["write_json"](target(name), obj, once=True, compressed=True)
    print(name, nll, execution["gpu_seconds"], flush=True)


def reuse():
    data = setup()
    verified = set()
    for name, row in data[4].items():
        if not row["archived"] or target(name).exists():
            continue
        for p in (row["base"]+"/pytorch_model.bin", row["base"]+"/config.json", row["adapter"], row["config"]):
            if p and p not in verified:
                checked(p, data[1]["inputs"][p])
                verified.add(p)
        meta = receipt(data, name)
        raw = json.loads(checked(meta["source"], meta["source_sha256"]).read_bytes())
        if (raw["pin"] != PIN or raw["model"] != row["archived"] or raw["precision"] != "FP32; TF32 off"
                or any(raw[key] != row[key] for key in ("base", "adapter", "k", "seed"))):
            raise ValueError("Archived model/depth/precision mismatch")
        publish(data, name, raw, dict(kind="verified_v03_reuse", gpu_seconds=0.0))


def worker(name, preferred):
    data = setup()
    runner, frozen, _, _, tasks = data
    row = tasks[name]
    if row["archived"] or row["k"] not in (4, 8):
        raise ValueError("Only the six previously unmeasured depths may run")
    queue = runpy.run_path("scripts/evaluate-formal-queue.py")
    with queue["claim"](OUT / "locks" / (name + ".lock")) as task:
        if task is None or target(name).exists():
            return
        idle = queue["idle_devices"]()
        for idx in sorted(idle, key=lambda x: (x-preferred) % 8):
            uid = idle[idx]
            with queue["claim"](queue["OUT"] / "locks" / f"device-{uid}.lock") as held:
                if held is None or queue["idle_devices"]().get(idx) != uid:
                    continue
                start = time.monotonic()
                stamp = datetime.now(timezone.utc).isoformat()
                print("start", name, HOST, idx, uid, stamp, flush=True)
                os.environ.update(CUDA_VISIBLE_DEVICES=uid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                                  TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                try:
                    import torch
                    from tokenizers import Tokenizer
                    from progen_loop.__main__ import read_split
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    tok = Tokenizer.from_file(str(runner["VENDOR"] / "tokenizer.json"))
                    records = read_split(SPLIT, "test", tok)
                    net = runner["load_model"](row, frozen, torch)
                    torch.cuda.synchronize()
                    ready = time.monotonic()
                    score = runner["score_blind"](row, net, records, torch, tok.encode("2").ids[0])
                    torch.cuda.synchronize()
                    end = time.monotonic()
                    publish(data, name, score, dict(kind="new_forward_only", host=HOST, device=idx, uuid=uid,
                            gpu=torch.cuda.get_device_name(), started_utc=stamp, gpu_seconds=end-start,
                            scoring_seconds=end-ready, torch=str(torch.__version__), precision="FP32; TF32 off"))
                    return
                except BaseException as exc:
                    runner["write_json"](OUT / "failures" / f"{name}-{HOST}-{os.getpid()}.json",
                            dict(host=HOST, uuid=uid, job=name, error=str(exc), gpu_seconds=time.monotonic()-start),
                            once=True)
                    raise
    raise RuntimeError("No idle A800")


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "reuse":
        reuse()
    elif action == "worker":
        worker(args[0], int(args[1]))
    elif action == "launch" and args and len(set(args)) == len(args):
        workers = [subprocess.Popen([sys.executable, "-Bsu", str(SCRIPT), "worker", name, str(3+i)])
                   for i, name in enumerate(args)]
        codes = [p.wait() for p in workers]
        if any(codes):
            raise RuntimeError(f"Worker failure {codes}")
    else:
        raise ValueError("Expected reuse, launch or worker")
