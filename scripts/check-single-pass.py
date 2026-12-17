"""Verify official logits, initial LoRA, and bypass on the approved checkpoint."""

import sys

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

import torch

sys.path.insert(0, str(ROOT))
from progen_loop.model import LoRALinear, ProGenLoop


def main():
    reference = torch.load(ROOT / "runs/baseline/reference.pt", weights_only=True)
    model = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints/progen2-small", local_files_only=True
    ).eval().cuda()
    wrapped = ProGenLoop(model).eval()
    ids = reference["input_ids"].cuda()
    expected = reference["logits"].cuda()
    with torch.inference_mode():
        bypass = wrapped(ids, mode="bypass", use_cache=False).logits
        single = wrapped(ids, use_cache=False).logits
        torch.testing.assert_close(bypass, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(single, expected, atol=1e-4, rtol=1e-4)
        for adapter in wrapped.modules():
            if isinstance(adapter, LoRALinear):
                adapter.lora_b.weight.normal_(std=0.01)
        bypass_updated = wrapped(ids, mode="bypass", use_cache=False).logits
        single_updated = wrapped(ids, use_cache=False).logits
        torch.testing.assert_close(bypass_updated, expected, atol=1e-4, rtol=1e-4)
        if torch.allclose(single_updated, expected, atol=1e-4, rtol=1e-4):
            raise AssertionError("Modified adapters did not change loop logits")
    print("PASS: original, bypass, initial k=1, and bypass after LoRA change")


if __name__ == "__main__":
    main()
