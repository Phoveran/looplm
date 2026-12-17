"""Export the official FP32 forward pass for a fixed test input."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor" / "progen" / "progen2"
sys.path.insert(0, str(UPSTREAM))

from models.progen.modeling_progen import ProGenForCausalLM


def main():
    output_dir = ROOT / "runs" / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    model = ProGenForCausalLM.from_pretrained(
        UPSTREAM / "checkpoints" / "progen2-small", local_files_only=True
    ).eval().to(device="cuda", dtype=torch.float32)
    tokenizer = Tokenizer.from_file(str(UPSTREAM / "tokenizer.json"))
    sequence = "1ACDEFGHIKLMNPQRSTVWY2"
    input_ids = torch.tensor([tokenizer.encode(sequence).ids], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids, use_cache=False).logits.cpu()
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite FP32 logits")
    torch.save({"input_ids": input_ids.cpu(), "logits": logits}, output_dir / "reference.pt")
    metadata = {
        "sequence": sequence,
        "input_ids": input_ids.cpu().tolist(),
        "logits_shape": list(logits.shape),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tied_embedding_and_head": model.transformer.wte.weight is model.lm_head.weight,
    }
    (output_dir / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
