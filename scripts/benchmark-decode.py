"""Benchmark cached prefill and fixed-continuation decode on one CUDA GPU."""

import argparse
import json
import platform
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

sys.path.insert(0, str(ROOT))
from progen_loop.model import ProGenLoop


@torch.inference_mode()
def measure(forward, prefix, continuation, warmup, repeats):
    def iteration():
        output = forward(prefix, use_cache=True)
        past = output.past_key_values
        for token in continuation:
            output = forward(token, use_cache=True, past_key_values=past)
            past = output.past_key_values

    for _ in range(warmup):
        iteration()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    prefill_ms, decode_ms = [], []
    for _ in range(repeats):
        start, prefetched, done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        result = forward(prefix, use_cache=True)
        prefetched.record()
        past = result.past_key_values
        for token in continuation:
            result = forward(token, use_cache=True, past_key_values=past)
            past = result.past_key_values
        done.record()
        done.synchronize()
        prefill_ms.append(start.elapsed_time(prefetched))
        decode_ms.append(prefetched.elapsed_time(done) / len(continuation))
        del past, result

    quantiles = torch.tensor(decode_ms).quantile(torch.tensor([0.5, 0.95])).tolist()
    return {
        "prefill_tokens_per_s": 1000 * repeats * prefix.numel() / sum(prefill_ms),
        "decode_ms_per_token_p50": quantiles[0],
        "decode_ms_per_token_p95": quantiles[1],
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    warmup, repeats = 10, 30
    tokenizer = Tokenizer.from_file(str(UPSTREAM / "tokenizer.json"))
    ids = tokenizer.encode("1" + "ACDEFGHIKLMNPQRSTVWY" * 8).ids
    prefix = torch.tensor([ids[:128]], device="cuda")
    continuation = torch.tensor([ids[128:144]], device="cuda").split(1, dim=1)
    backbone = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints/progen2-small", local_files_only=True
    ).eval().cuda()
    results = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        results["official"] = measure(backbone, prefix, continuation, warmup, repeats)
        model = ProGenLoop(backbone).eval()
        for k in (1, 2):
            def forward(ids, **kwargs):
                return model(ids, k=k, **kwargs)
            results[f"initial_loop_k{k}"] = measure(forward, prefix, continuation, warmup, repeats)
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "python": platform.python_version(),
        "weights": "FP32", "autocast": "BF16", "batch_size": 1,
        "cache": True, "prefix_length": 128, "continuation_length": 16,
        "warmup": warmup, "repeats": repeats, "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
