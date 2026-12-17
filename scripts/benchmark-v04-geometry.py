"""Independent synthetic-only A800 checks for the eleven frozen v04 layouts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v04/preflight/geometry"
sys.path.insert(0, str(ROOT))
CORES = {2: (5, 6), 4: (4, 7), 6: (3, 8)}
JOBS = {f"w{w}-k{k}": (w, k) for w, depths in
        [(2, [1, 2, 3, 4, 8]), (4, [2, 4, 8]), (6, [2, 4, 8])] for k in depths}
TIMEOUT = 260  # Even two attempts per job fit the 2 GPU-hour envelope.
STEPS = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, obj):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def expected(w, k):
    first, last = CORES[w]
    return list(range(1, first)) + list(range(first, last + 1)) * k + list(range(last + 1, 13))


def benchmark(record):
    # The only input tensors are the deterministic IDs and Gaussian placeholders below.
    os.environ.update(CUDA_VISIBLE_DEVICES=record["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import numpy as np
    import torch
    from export_reference import ProGenForCausalLM, UPSTREAM
    from progen_loop.model import ProGenLoop, _lora_active, CausalLMOutputWithPast
    from progen_loop.training import TrainingConfig, _train_step

    class LayoutCache(tuple):
        """Tag cache contents, including when two different layouts have the same depth."""

    class Fixture(ProGenLoop):
        def forward(self, input_ids, *, k, attention_mask=None, use_cache=False, past_key_values=None):
            w = self.width
            count = 12 + (k - 1) * w
            if past_key_values is not None and (len(past_key_values) != count or
                    getattr(past_key_values, "geometry", None) != (w, k)):
                raise ValueError("Changed geometry requires new prefill")
            active = _lora_active.set(True)
            try:
                blocks = self.model.transformer
                h = blocks.drop(blocks.wte(input_ids))
                if attention_mask is not None:
                    attention_mask = (1 - attention_mask[:, None, None, :].to(h.dtype)) * torch.finfo(h.dtype).min
                past = iter(past_key_values if past_key_values is not None else [None] * count)
                present = []

                def apply(start, stop, x):
                    for index in range(start, stop):
                        result = blocks.h[index](x, layer_past=next(past), attention_mask=attention_mask,
                                                 use_cache=use_cache)
                        x = result[0]
                        if use_cache:
                            present.append(result[1])
                    return x

                lo, hi = CORES[w]
                start = lo - 1
                h0 = apply(0, start, h)
                h = apply(start, hi, h0)
                for _ in range(1, k):
                    x = h + self.beta * h0
                    y = apply(start, hi, x)
                    h = h + self.gate(h).sigmoid() * (y - x)
                h = apply(hi, 12, h)
                cache = LayoutCache(present) if use_cache else None
                if use_cache:
                    cache.geometry = (w, k)
                return CausalLMOutputWithPast(logits=self.model.lm_head(blocks.ln_f(h)).float(),
                                              past_key_values=cache)
            finally:
                _lora_active.reset(active)

    def fingerprint(params):
        hasher = hashlib.sha256()
        for name, p in params:
            hasher.update(name.encode() + b"\0")
            hasher.update(p.detach().cpu().contiguous().numpy().tobytes())
        return hasher.hexdigest()

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    w, k = JOBS[record["job"]]
    base = ProGenForCausalLM.from_pretrained(UPSTREAM / "checkpoints/progen2-small", local_files_only=True)
    original = list(base.named_parameters())
    initial = fingerprint(original)
    model = Fixture(base, layers=(4, 5, 6, 7), rank=4, alpha=8)
    model.width = w
    device = torch.device("cuda")
    record["cuda_start"] = time.time()
    model.to(device)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    record.update(w=w, k=k, core=CORES[w], torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  backbone_before=initial, adapter_before=fingerprint(trainable),
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for _, p in trainable))
    assert record["parameters"] == 152462369 and record["trainable_parameters"] == 1313793
    assert not any(p.requires_grad for _, p in original)
    assert set(map(id, (p for _, p in original))) == {id(p) for p in model.parameters() if not p.requires_grad}
    lengths = [64, 128, 256, 384]
    inputs = [torch.cat((torch.tensor([3]), (torch.arange(lengths[i % 4]) + i) % 20 + 5,
                         torch.tensor([4]))) for i in range(128)]
    generator = np.random.default_rng(62)
    dummy = [generator.standard_normal((len(x) - 2, base.config.vocab_size), dtype=np.float32) for x in inputs]
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(73)).tolist()
    cfg = TrainingConfig(schedule="fixed2")
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / 3))
    record.update(lengths=lengths, microbatch=cfg.microbatch, accumulation=cfg.accumulation,
                  input_sha256=fingerprint([(str(i), inputs[i]) for i in order]),
                  dummy_sha256=hashlib.sha256(b"".join(dummy[i].tobytes() for i in order)).hexdigest(),
                  precision="BF16 autocast / FP32 weights", fixture="synthetic IDs and Gaussian dummy logits only")

    def step(i):
        start = 32 * (i % 4)
        return _train_step(model, opt, sched, inputs, order[start:start+32], cfg, k, 0, device, teacher=dummy)

    def inspect_gradients(*_):
        assert not any(p.grad is not None for _, p in original)
        missing = [n for n, p in trainable if p.grad is None]
        assert set(missing) == ({n for n, _ in trainable if n.startswith("gate.") or n == "beta"} if k == 1 else set())
        record["gradient_parameters"] = sum(p.numel() for _, p in trainable if p.grad is not None)

    model.train()
    hook = opt.register_step_pre_hook(inspect_gradients)
    warmup = step(0)
    hook.remove()
    record["warmup_seconds"] = warmup["step_seconds"]
    record["timed_start"] = time.time()
    steps = [step(i + 1) for i in range(STEPS)]
    record["timed_end"] = time.time()
    assert all(math.isfinite(row["objective_mean"]) for row in steps)
    seconds = [row["step_seconds"] for row in steps]
    tokens = sum(row["residue_tokens"] for row in steps)
    record.update(step_seconds=seconds, timed_tokens=tokens, median_step_seconds=statistics.median(seconds),
                  elapsed_steps=sum(seconds), gpu_hours_per_million=sum(seconds) * 1e6 / tokens / 3600,
                  peak_allocated_mib=max(r["peak_allocated_bytes"] for r in steps) / 2**20,
                  backbone_after=fingerprint(original), adapter_after=fingerprint(trainable))
    assert initial == record["backbone_after"] and record["adapter_before"] != record["adapter_after"]

    # Test after ephemeral updates so adapter and gate errors cannot hide behind zero initialization.
    model.eval()
    ids = inputs[0][None, :22].to(device)
    with torch.inference_mode():
        trace = []
        hooks = [b.register_forward_pre_hook(lambda block, args, n=n: trace.append((n, id(block))))
                 for n, b in enumerate(base.transformer.h, 1)]
        past = model(ids[:, :18], k=k, use_cache=True).past_key_values
        for hook in hooks:
            hook.remove()
        assert trace == [(i, id(base.transformer.h[i - 1])) for i in expected(w, k)]
        assert len(past) == len(trace) == 12 + (k - 1) * w
        record.update(block_trace=[i for i, _ in trace], shared_blocks=True, cache_layers=len(past))
        errors = []
        for position in range(18, 22):
            result = model(ids[:, position:position+1], k=k, use_cache=True, past_key_values=past)
            full = model(ids[:, :position+1], k=k, use_cache=False).logits[:, -1]
            pred = result.logits[:, -1]
            torch.testing.assert_close(pred, full, atol=1e-4, rtol=1e-4)
            errors.append((pred - full).abs().max().item())
            past = result.past_key_values
        record["cache_max_abs_errors"] = errors
        for new_w, new_k in [(w, k + 1), (4 if w != 4 else 2, k)]:
            model.width = new_w
            try:
                model(ids[:, :1], k=new_k, past_key_values=past, use_cache=True)
            except ValueError as exc:
                assert str(exc) == "Changed geometry requires new prefill"
            else:
                raise AssertionError("Wrong-layout cache accepted")
        record["cache_layout_guard"] = True
        ref = ProGenLoop.forward(model, ids, k=1, use_cache=False).logits
        for model.width in CORES:
            torch.testing.assert_close(model(ids, k=1, use_cache=False).logits, ref, rtol=0, atol=0)
        record["k1_exact_all_widths"] = True
        model.width = w
        if w == 2:
            ref = ProGenLoop.forward(model, ids, k=k, use_cache=False).logits
            torch.testing.assert_close(model(ids, k=k, use_cache=False).logits, ref, rtol=0, atol=0)
            record["v03_exact"] = True
    torch.cuda.synchronize()
    record["cuda_end"] = time.time()


def worker(job, preferred):
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    claim = queue["claim"]
    target = OUT / f"{job}.json"
    with claim(OUT / "locks" / (job + ".lock")) as job_lock:
        if job_lock is None or target.exists():
            return
        attempts = len(list((OUT / "attempts").glob(job + ".*.json")))
        if attempts >= 2:
            raise RuntimeError("Attempt cap reached")
        idle = queue["idle_devices"]()
        for index in sorted(idle, key=lambda i: (i - preferred) % 8):
            uuid = idle[index]
            with claim(queue["OUT"] / "locks" / f"device-{uuid}.lock") as lock:
                if lock is None or queue["idle_devices"]().get(index) != uuid:
                    continue
                path = OUT / "attempts" / f"{job}.{attempts + 1}.json"
                record = dict(job=job, host=socket.gethostname(), uuid=uuid, index=index, pid=os.getpid(),
                              start=time.time(), status="running", script_sha256=digest(Path(__file__)),
                              source_sha256={src: digest(ROOT / src) for src in (
                                  "progen_loop/model.py", "progen_loop/training.py", "scripts/evaluate-formal-queue.py")})
                publish(path, record)
                print("LOCKED", job, record["host"], index, uuid, record["start"], flush=True)
                def timeout(*_):
                    raise TimeoutError("Synthetic benchmark time cap")
                signal.signal(signal.SIGALRM, timeout)
                signal.alarm(TIMEOUT)
                try:
                    benchmark(record)
                    record["status"] = "passed"
                except Exception:
                    record.update(status="failed", error=traceback.format_exc())
                    raise
                finally:
                    signal.alarm(0)
                    record["end"] = time.time()
                    record["gpu_hours"] = (record["end"] - record["start"]) / 3600
                    publish(path, record)
                publish(target, record)
                print("PASSED", job, record["gpu_hours"], flush=True)
                return
    raise SystemExit("No idle A800 available")


def summarize():
    results = [json.loads((OUT / (key + ".json")).read_text()) for key in JOBS]
    attempts = [json.loads(p.read_text()) for p in sorted((OUT / "attempts").glob("*.json"))]
    for field in ("input_sha256", "dummy_sha256", "adapter_before", "backbone_before", "timed_tokens",
                  "script_sha256", "source_sha256", "precision", "microbatch", "accumulation"):
        assert all(r[field] == results[0][field] for r in results)
    assert results[0]["script_sha256"] == digest(Path(__file__))
    for key, r in zip(JOBS, results):
        assert r["job"] == key and r["status"] == "passed" and r in attempts
        assert r["block_trace"] == expected(*JOBS[key]) and r["cache_layers"] == len(r["block_trace"])
        assert r["shared_blocks"] and r["cache_layout_guard"] and r["k1_exact_all_widths"]
        assert r["w"] != 2 or r["v03_exact"]
        assert len(r["step_seconds"]) == STEPS and r["backbone_before"] == r["backbone_after"]
    def peak(start, end):
        return max(sum(b[start] <= a[start] < b[end] for b in results) for a in results)
    hours = sum((r.get("end", r["start"] + TIMEOUT) - r["start"]) / 3600 for r in attempts)
    assert hours < 2
    wall = max(r["end"] for r in results) - min(r["start"] for r in results)
    occupied = sum(r["end"] - r["start"] for r in results)
    timed_wall = max(r["timed_end"] for r in results) - min(r["timed_start"] for r in results)
    summary = dict(jobs=len(results), attempts=len(attempts), hosts=sorted(set(r["host"] for r in results)),
                   passed=sum(r["status"] == "passed" for r in results),
                   unique_conditions=len({(r["w"], r["k"]) for r in results}),
                   unique_gpu_uuids=len({r["uuid"] for r in results}),
                   successful_wall_seconds=wall, successful_occupation_seconds=occupied,
                   estimated_serial_over_wall=occupied/wall, timed_steps_wall_seconds=timed_wall,
                   timed_steps_sum_seconds=sum(r["elapsed_steps"] for r in results),
                   interpretation="Sum of successful device-lock durations divided by elapsed wall time. "
                                  "An estimated serial comparison only, not a measured speedup.",
                   start=min(r["start"] for r in results), end=max(r["end"] for r in results),
                   peak_locks=peak("start", "end"), peak_cuda=peak("cuda_start", "cuda_end"),
                   peak_timed_steps=peak("timed_start", "timed_end"), gpu_hours_including_attempts=hours,
                   max_cache_abs_error=max(max(r["cache_max_abs_errors"]) for r in results),
                   record_sha256={key: digest(OUT / f"{key}.json") for key in JOBS})
    publish(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("launch", "worker", "summarize"))
    parser.add_argument("jobs", nargs="*")
    parser.add_argument("--preferred", type=int, default=1)
    args = parser.parse_args()
    os.chdir(ROOT)
    (OUT / "attempts").mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        return summarize()
    if not args.jobs or not set(args.jobs) <= JOBS.keys():
        parser.error("Supply known geometry jobs")
    if args.mode == "worker":
        return worker(args.jobs[0], args.preferred)
    workers = [subprocess.Popen([sys.executable, "-B", "-u", __file__, "worker", job,
                                 "--preferred", str(i + 1)]) for i, job in enumerate(args.jobs)]
    codes = [p.wait() for p in workers]
    if any(codes):
        raise SystemExit(str(codes))


if __name__ == "__main__":
    main()
