"""Check finite gradients, sharing, and causality with the official checkpoint."""

import sys

import torch
from torch.nn import functional as F

from export_reference import ROOT, UPSTREAM, ProGenForCausalLM

sys.path.insert(0, str(ROOT))
from progen_loop.model import LoRALinear, ProGenLoop


def main():
    original = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints/progen2-small", local_files_only=True
    ).cuda()
    model = ProGenLoop(original).train()
    ids = torch.load(ROOT / "runs/baseline/reference.pt", weights_only=True)["input_ids"].cuda()
    adapters = [module for module in model.modules() if isinstance(module, LoRALinear)]
    assert len(adapters) == 8

    for k in (1, 2):
        model.zero_grad(set_to_none=True)
        logits = model(ids, k=k, use_cache=False).logits
        F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
        for adapter in adapters:
            assert torch.count_nonzero(adapter.lora_a.weight.grad) == 0
            assert torch.count_nonzero(adapter.lora_b.weight.grad) > 0
        assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        for parameter in (model.gate[1].weight, model.gate[1].bias, model.beta):
            if k == 1:
                assert parameter.grad is None
            else:
                assert torch.count_nonzero(parameter.grad) > 0

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    logits = model(ids, k=2, use_cache=False).logits
    F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    for adapter in adapters:
        grad = adapter.lora_a.weight.grad
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0

    model.eval()
    changed = ids.clone()
    changed[:, -3:] = ids[:, 1:4]
    with torch.no_grad():
        for k in (1, 2):
            original_logits = model(ids, k=k, use_cache=False).logits
            changed_logits = model(changed, k=k, use_cache=False).logits
            torch.testing.assert_close(original_logits[:, :-3], changed_logits[:, :-3], atol=1e-4, rtol=1e-4)
    print("PASS: k=1/2 LoRA and loop gradients, frozen parameters, causal prefix")


if __name__ == "__main__":
    main()
