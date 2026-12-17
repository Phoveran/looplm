"""Compare each cached decode prediction against an uncached full prefix."""

import sys

import torch

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

sys.path.insert(0, str(ROOT))
from progen_loop.model import ProGenLoop


def main():
    original = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints/progen2-small", local_files_only=True
    ).cuda()
    model = ProGenLoop(original).eval()
    ids = torch.load(ROOT / "runs/baseline/reference.pt", weights_only=True)["input_ids"].cuda()
    with torch.inference_mode():
        for k in (1, 2):
            initial = model(ids[:, :5], k=k, use_cache=True)
            past = initial.past_key_values
            assert len(past) == 10 + 2 * k
            for index in range(5, ids.shape[1]):
                cached = model(ids[:, index:index + 1], k=k, use_cache=True, past_key_values=past)
                reference = model(ids[:, :index + 1], k=k, use_cache=False)
                torch.testing.assert_close(
                    cached.logits[:, -1], reference.logits[:, -1], atol=1e-4, rtol=1e-4
                )
                past = cached.past_key_values
    print("PASS: cached and uncached decode agree for k=1 and k=2")


if __name__ == "__main__":
    main()
