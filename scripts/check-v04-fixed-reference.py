"""Replay three pinned FP32 models, exclusively on the public GFP and synthetic fixtures."""
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v04/preflight"
GFP = "runs/eval-size-v02/fluorescence"
PANEL = "runs/improve-v03/final/freeze.json"
LOOP = "expanded-kd-wide-fixed2.42"
PINNED = {
    PANEL: "d80b834596b2062a2eb51e96f6889be5afc23a590ff64aec4fb3aa00e69f1606",
    "runs/baseline/reference.pt": "9d3c1ed29df3963eacb9be2c43a15eccc4489f6d45e631c1d4fa8249810fa161",
    "runs/baseline/reference.json": "e87a3613c58edcf3d14f468694b1490479a1d4573eab34825da34a75306693ab",
    f"runs/improve-v03/final/gfp/{LOOP}.json.gz":
        "c9774319f909324807cf6841c2c1df4ed5886b8e26f923ba5ef15b60b47568c1",
}
SAMPLE_PIN = "f70aecd147ff8cfcd2fe8b7dbe5ee9f453a0905989b98e01fe3a001622cd28dc"
GFP_ATOL = 2e-5  # scripts/check-final-eval-v03.py
LOGIT_ATOL = 1e-4  # scripts/check-single-pass.py


def checked(path, expected):
    raw = (ROOT / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed input: {path}")
    return raw


def inputs():
    lock = json.loads(checked(PANEL, PINNED[PANEL]))
    best = lock["selection"]["candidate"]
    seeds = lock["selection"]["groups"][best]["seeds"]
    winner = min(seeds, key=lambda s: (seeds[s]["validation_residue_nll"], int(s)))
    if f"{best}.{winner}" != LOOP:
        raise ValueError("Unexpected validation-selected v03 checkpoint")
    rows = [r for r in lock["models"] if r["name"] in ("small", "medium", LOOP)]
    if [r["name"] for r in rows] != ["small", "medium", LOOP]:
        raise ValueError("Expected exactly three models")
    sources = dict(PINNED)
    for path in ("scripts/final-eval-v03.py", "scripts/evaluate-formal-queue.py",
                 "scripts/export_reference.py", "progen_loop/model.py", "progen_loop/metrics.py",
                 "vendor/progen/progen2/tokenizer.json", f"{GFP}/sequences.tsv.gz",
                 f"{GFP}/shards/progen2-small-00.json", f"{GFP}/shards/progen2-medium-00.json"):
        sources[path] = lock["inputs"][path]
    data = {p: checked(p, h) for p, h in sources.items()}
    raw = gzip.decompress(data[f"{GFP}/sequences.tsv.gz"]).decode().splitlines()
    sample = [s.split("\t") for s in raw[::16][:16]]
    ids = [k for k, _ in sample]
    if (len(set(ids)) != 16 or any(hashlib.sha256(s.encode()).hexdigest() != k for k, s in sample)
            or hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != SAMPLE_PIN):
        raise ValueError("Changed GFP sample")
    historical = {}
    for row in rows:
        name = row["name"]
        if name == LOOP:
            ref = json.loads(gzip.decompress(data[f"runs/improve-v03/final/gfp/{name}.json.gz"]))
            if ref["pin"] != PINNED[PANEL] or ref["k"] != row["k"] or ref["model"] != name:
                raise ValueError("Wrong v03 model or depth")
        else:
            ref = json.loads(data[f"{GFP}/shards/progen2-{name}-00.json"])
            if ref["base_sha256"] != lock["inputs"][row["base"] + "/pytorch_model.bin"]:
                raise ValueError("Wrong archived backbone")
        historical[name] = {k: ref["scores"][k] for k in ids}
        # load_model streams and verifies these large files directly before loading.
        for p in (row["base"] + "/pytorch_model.bin", row["base"] + "/config.json",
                  row["config"] if row["adapter"] else None, row["adapter"]):
            if p:
                sources[p] = lock["inputs"][p]
    return lock, rows, sample, historical, sources


def run(device, uuid, runner, fixtures):
    start = time.perf_counter()
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from tokenizers import Tokenizer
    from progen_loop.metrics import causal_token_metrics

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lock, rows, sample, historical, sources = fixtures
    tok = Tokenizer.from_file(str(runner["VENDOR"] / "tokenizer.json"))
    fixture = torch.load(ROOT / "runs/baseline/reference.pt", weights_only=True, map_location="cpu")
    spec = json.loads((ROOT / "runs/baseline/reference.json").read_bytes())
    ids = fixture["input_ids"]
    if ids.tolist() != spec["input_ids"] or tok.encode(spec["sequence"]).ids != ids[0].tolist():
        raise ValueError("Tokenizer drift on original FP32 fixture")
    eos = tok.encode("2").ids[0]
    gfp_inputs = [(k, k, tok.encode("1" + seq + "2").ids) for k, seq in sample]
    report = dict(host=socket.gethostname(), device=device, uuid=uuid, gpu=torch.cuda.get_device_name(),
                  precision="FP32, TF32 disabled", torch=str(torch.__version__), cuda=torch.version.cuda,
                  source_sha256=sources, script_sha256=runner["digest"](__file__),
                  gfp_selection="Archived sequences.tsv.gz, zero-based rows 0,16,...,240",
                  gfp_ids_sha256=SAMPLE_PIN, gfp_sequences=len(sample),
                  gfp_test="mean forward/reverse amino-acid log probability, vocabulary columns [5:30]",
                  nll="forward full-vocabulary residue NLL, no EOS or padding; no historical GFP NLL",
                  gfp_atol=GFP_ATOL, small_logits_atol=LOGIT_ATOL, small_logits_rtol=LOGIT_ATOL,
                  scope="Fixed fixtures only. No training, generation or blind split access.", models={})
    for row in rows:
        name = row["name"]
        begin = time.perf_counter()
        net = runner["load_model"](row, lock, torch)
        torch.cuda.synchronize()
        loaded = time.perf_counter()
        with torch.inference_mode():
            options = {"k": row["k"]} if row["adapter"] else {}
            actual = net(ids.cuda(), use_cache=False, **options).logits.cpu()
            if actual.dtype != torch.float32 or not torch.isfinite(actual).all():
                raise ValueError("Non-finite or non-FP32 output")
            metric = causal_token_metrics(actual, ids, eos_id=eos)
            nll = metric.residue_loss_sums.item() / metric.residue_counts.item()
            result = dict(k=row["k"], seed=row["seed"], synthetic_residue_nll=nll,
                          synthetic_residues=metric.residue_counts.item(), synthetic_ppl=math.exp(nll),
                          base_sha256=sources[row["base"] + "/pytorch_model.bin"],
                          adapter_sha256=sources.get(row["adapter"]))
            if name == "small":
                expected = fixture["logits"]
                torch.testing.assert_close(actual, expected, atol=LOGIT_ATOL, rtol=LOGIT_ATOL)
                result["historical_logits_max_abs"] = (actual - expected).abs().max().item()
            # score_gfp always passes k. Official single-pass models have no k argument.
            def score_model(x, *, k, use_cache):
                if k != row["k"]:
                    raise ValueError("Unexpected loop count")
                return net(x, use_cache=use_cache, **options)

            scores = runner["score_gfp"](row, score_model, sample, tok, torch)
            original = historical[name]
            if set(scores) != set(original):
                raise ValueError("GFP row mismatch")
            diffs = [abs(scores[k] - original[k]) for k in original]
            if not all(math.isfinite(d) and d < GFP_ATOL for d in diffs):
                raise ValueError(f"{name} GFP replay failed, maximum error {max(diffs)}")
            # This helper scores only the supplied in-memory GFP records. It opens no data.
            metrics = runner["score_blind"](row, net, gfp_inputs, torch, eos)["metrics"]
            if metrics["residue_tokens"] != sum(len(s) for _, s in sample) or metrics["eos_tokens"] != len(sample):
                raise ValueError("Residue or EOS counting error")
            result.update(gfp_max_abs=max(diffs), gfp_residue_nll=metrics["residue_nll"],
                          gfp_residues=metrics["residue_tokens"], gfp_ppl=metrics["ppl"],
                          scores=[dict(sha256=k, archived=original[k], replayed=scores[k]) for k in original])
        torch.cuda.synchronize()
        result.update(load_verify_seconds=loaded-begin, scoring_seconds=time.perf_counter()-loaded)
        report["models"][name] = result
        print(name, result["gfp_max_abs"], result["gfp_residue_nll"], flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    report.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.perf_counter()-start)
    report["gpu_hours"] = report["elapsed_seconds"] / 3600
    return report


def main():
    os.chdir(ROOT)
    fixtures = inputs()
    runner = runpy.run_path("scripts/final-eval-v03.py")
    queue = runpy.run_path("scripts/evaluate-formal-queue.py")
    target = OUT / "fixed-reference.json"
    with queue["claim"](OUT / "fixed-reference.lock") as task:
        if task is None or target.exists():
            raise SystemExit("Fixed reference already running or recorded")
        for device, uuid in queue["idle_devices"]().items():
            with queue["claim"](queue["OUT"] / "locks" / f"device-{uuid}.lock") as held:
                if held is None or queue["idle_devices"]().get(device) != uuid:
                    continue
                print("locked", socket.gethostname(), device, uuid, flush=True)
                result = run(device, uuid, runner, fixtures)
                runner["write_json"](target, result, once=True)
                print("passed", result["gpu_hours"], runner["digest"](target), flush=True)
                return
    raise RuntimeError("No idle A800")


if __name__ == "__main__":
    main()
