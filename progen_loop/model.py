"""Shared low-rank projections for the middle ProGen2 blocks."""

import math
from contextvars import ContextVar

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

_lora_active = ContextVar("progen_loop_lora_active", default=False)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False).to(base.weight)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False).to(base.weight)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs):
        result = self.base(inputs)
        if _lora_active.get():
            result = result + self.scale * self.lora_b(self.lora_a(self.dropout(inputs)))
        return result


class ProGenLoop(nn.Module):
    """Reuse the original ProGen2 blocks with a shared middle loop."""

    def __init__(self, model, *, layers=(5, 6), rank=8, alpha=16):
        super().__init__()
        self.model = model
        self.model.requires_grad_(False)
        embedding = model.transformer.wte.weight
        width = embedding.shape[1]
        self.gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width)).to(embedding)
        nn.init.zeros_(self.gate[1].weight)
        nn.init.constant_(self.gate[1].bias, -4.0)
        self.beta = nn.Parameter(embedding.new_tensor(0.1))
        if (not layers or len(set(layers)) != len(layers)
                or any(type(i) is not int or not 1 <= i <= len(self.model.transformer.h) for i in layers)
                or type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("Specify distinct one-based LoRA layers, positive rank and positive alpha")
        for layer in sorted(layers):
            block = self.model.transformer.h[layer - 1]
            for module, names in (
                (block.attn, ("qkv_proj", "out_proj")),
                (block.mlp, ("fc_in", "fc_out")),
            ):
                for name in names:
                    setattr(module, name, LoRALinear(getattr(module, name), rank=rank, alpha=alpha))

    def forward(self, input_ids, *, mode="loop", k=1, **kwargs):
        if mode not in {"loop", "bypass"}:
            raise ValueError(f"Unknown mode: {mode}")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        past = kwargs.get("past_key_values")
        expected_layers = 12 if mode == "bypass" else 12 + 2 * (k - 1)
        if past is not None and len(past) != expected_layers:
            raise ValueError("Cache depth changed. Prefill again.")
        token = _lora_active.set(mode == "loop")
        try:
            if mode == "bypass" or k == 1:
                return self.model(input_ids, **kwargs)
            return self._loop_forward(input_ids, k, **kwargs)
        finally:
            _lora_active.reset(token)

    def _loop_forward(
        self, input_ids, k, *, attention_mask=None, use_cache=False, past_key_values=None
    ):
        transformer = self.model.transformer
        hidden = transformer.drop(transformer.wte(input_ids))
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(hidden.dtype)
            attention_mask = (1.0 - mask) * torch.finfo(hidden.dtype).min

        # Cache order follows execution: prelude, each core cycle, then coda.
        past = iter(past_key_values if past_key_values is not None else (None,) * (10 + 2 * k))
        present = []

        def run_block(block, states):
            outputs = block(
                states, layer_past=next(past), attention_mask=attention_mask, use_cache=use_cache
            )
            if use_cache:
                present.append(outputs[1])
            return outputs[0]

        for block in transformer.h[:4]:
            hidden = run_block(block, hidden)
        h0 = hidden
        core = transformer.h[4:6]
        for block in core:
            hidden = run_block(block, hidden)
        for _ in range(1, k):
            x = hidden + self.beta * h0
            transformed = x
            for block in core:
                transformed = run_block(block, transformed)
            hidden = hidden + self.gate(hidden).sigmoid() * (transformed - x)
        for block in transformer.h[6:]:
            hidden = run_block(block, hidden)
        logits = self.model.lm_head(transformer.ln_f(hidden)).float()
        return CausalLMOutputWithPast(logits=logits, past_key_values=tuple(present) if use_cache else None)
