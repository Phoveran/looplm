"""Measure the archived reference panel at four inference depths on one A800."""
import hashlib
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v04/fixed-inference-cost"
SOURCE = ROOT / "runs/improve-v03/final/freeze.json"
SOURCE_PIN = "d80b834596b2062a2eb51e96f6889be5afc23a590ff64aec4fb3aa00e69f1606"
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    evaluator = runpy.run_path(str(ROOT / "scripts/final-eval-v03.py"))
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    evaluator["checked"](SOURCE, SOURCE_PIN)
    old = json.loads(SOURCE.read_bytes())
    for rel in ("scripts/benchmark-decode.py", "progen_loop/model.py", "scripts/export_reference.py",
                "vendor/progen/progen2/tokenizer.json", "runs/formal-matrix-v01/decode-cost.json"):
        evaluator["checked"](ROOT / rel, old["inputs"][rel])
    rows = [r.copy() for r in old["models"] if r["adapter"] is None]
    winner = old["selection"]["candidate"]
    for r in old["models"]:
        if r["group"] == winner:
            for depth in (1, 2, 4, 8):
                rows.append(dict(r, k=depth, name=f"fixed2-seed{r['seed']}-k{depth}"))
    if len(rows) != 14 or {r["seed"] for r in rows if r["adapter"]} != {42,43,44}:
        raise ValueError("Wrong archived reference panel")
    plan = {"source_freeze_sha256":SOURCE_PIN, "models": rows,
            "method":"v03 fixed continuation; two interleaved sweeps; 10 warmups, 30 timed repeats",
            "benchmark_script_sha256": evaluator["digest"](Path(__file__)),
            "runner_sha256": evaluator["digest"](ROOT / "scripts/final-eval-v03.py")}
    pin = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    target = OUT / "cost.json"
    with queue["claim"](OUT / "task.lock") as lock:
        if lock is None:
            raise SystemExit("Another worker is measuring the same panel")
        if target.exists():
            if json.loads(target.read_bytes())["pin"] != pin:
                raise ValueError("Existing result belongs to another plan")
            return
        for index, uuid in queue["idle_devices"]().items():
            with queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as gpu:
                if gpu is None or queue["idle_devices"]().get(index) != uuid:
                    continue
                started = time.time()
                os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
                import torch
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(ROOT / "vendor/progen/progen2/tokenizer.json"))
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                cost = evaluator["benchmark"](dict(old, models=rows), pin, torch, tok, uuid)
                metrics = {}
                for row in rows:
                    pair = cost["blocks"][row["name"]]
                    assert len(pair) == 2
                    metrics[row["name"]] = {
                        key: (max if key == "peak_allocated_mib" else mean)(p[key] for p in pair)
                        for key in pair[0]
                    }
                groups = {name:metrics[name] for name in ("small","medium")}
                for depth in (1,2,4,8):
                    entries = [metrics[r["name"]] for r in rows if r["adapter"] and r["k"] == depth]
                    groups[f"k{depth}"] = {
                        key:(max if key == "peak_allocated_mib" else mean)(m[key] for m in entries)
                        for key in entries[0]}
                elapsed = time.time() - started
                evaluator["write_json"](target, dict(cost, plan=plan, start=started, end=started+elapsed,
                    index=index, gpu_hours=elapsed/3600, metrics=metrics, groups=groups), once=True)
                return
    raise SystemExit("No idle A800")


if __name__ == "__main__":
    main()
