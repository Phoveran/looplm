"""Shared v04 operations on the versioned, verified train/validation inputs."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from export_reference import ProGenForCausalLM, UPSTREAM
from progen_loop.distillation import sha, TeacherCache
from progen_loop.model import ProGenLoop, _lora_active, CausalLMOutputWithPast
from progen_loop.training import TrainingConfig, _lr_multiplier, _train_step
from progen_loop.metrics import causal_token_metrics
from progen_loop.resume import TrainingCursor

OUT = Path("runs/improve-v04/screen")
INPUT_SHA = "c43e9a6b2e81443333c9a768634f0cf54d93e8604cecb054aea8cf7f5076c5ce"
CORES = {2: (5, 6), 4: (4, 7), 6: (3, 8)}
CONFIG = Path("runs/improve-v03/configs/expanded-kd-wide.yaml")
DEVICE = torch.device("cuda")


class LayoutCache(tuple):
    """Tag cache contents, including when two different layouts have the same depth."""

class ScreenLoop(ProGenLoop):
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


def fingerprint(parameters):
    d = hashlib.sha256()
    for name, p in parameters:
        d.update(name.encode() + b"\0")
        d.update(p.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def load_data(kd):
    if sha(OUT / "inputs.json") != INPUT_SHA:
        raise ValueError("Wrong screening input receipt")
    meta = json.loads((OUT / "inputs.json").read_bytes())
    pins = {**meta["sha256"], str(OUT / "tokens.npz"): meta["tokens_sha256"],
            "progen_loop/resume.py": "098f7098c83e5085e7f8a9880d7669286b7dc642c339dc367c7f5cc26ae2652a"}
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError("Changed input: " + path)
    data = {}
    with np.load(OUT / "tokens.npz", allow_pickle=False) as packed:
        for split, counts in meta["counts"].items():
            ids, offsets = packed[split], packed[split + "_offsets"]
            sizes = np.diff(offsets)
            assert offsets[0] == 0 and offsets[-1] == len(ids) and min(sizes) > 2
            assert len(sizes) == counts["sequences"] and sum(sizes - 2) == counts["residues"]
            assert np.all(ids[offsets[1:] - 1] == meta["eos"])
            data[split] = torch.from_numpy(ids).long().split(sizes.tolist())
    cfg = json.loads(CONFIG.read_bytes())
    teacher = None
    if kd:
        teacher = TeacherCache(cfg["distillation"]["cache"], source=meta["teacher_source"])
        if teacher.identity != meta["teacher_cache"] or len(teacher.rows) != len(data["train"]):
            raise ValueError("Teacher cache changed")
    return cfg, data, meta["eos"], teacher


def build(cfg, w, full, total, seed, key):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    base = ProGenForCausalLM.from_pretrained(UPSTREAM / "checkpoints/progen2-small", local_files_only=True)
    original = list(base.named_parameters())
    model = ScreenLoop(base, **cfg["lora"])
    model.width = w
    model.to(DEVICE).train()
    adapters = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert sum(p.numel() for n,p in adapters) == 1313793
    assert sum(p.numel() for n,p in original) == 151148576
    assert {id(p) for n,p in original} == {id(p) for p in model.parameters() if not p.requires_grad}
    tc = TrainingConfig(schedule="fixed2", seed=seed, **cfg["training"])
    groups = [dict(params=[p for _,p in adapters], lr=tc.lr)]
    if full:
        groups.append(dict(params=[p.requires_grad_(True) for _,p in original], lr=1e-5))
    opt = torch.optim.AdamW(groups, weight_decay=tc.weight_decay)
    warmup = math.ceil(tc.warmup_fraction * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, warmup, total))
    sampler = torch.Generator().manual_seed(seed)
    state = dict(model=model, optimizer=opt, scheduler=sched, sampler=sampler, run_key=key)
    return state, tc, original, adapters


def advance(state, cursor, tc, train, teacher, k):
    if cursor.next_sample == len(train):
        cursor.epoch += 1
        cursor.next_sample = 0
        cursor.order = torch.randperm(len(train), generator=state["sampler"])
    start = cursor.next_sample
    limit = (start // tc.segment_size + 1) * tc.segment_size
    indices = cursor.order[start:min(limit, start + tc.microbatch * tc.accumulation)]
    row = _train_step(state["model"], state["optimizer"], state["scheduler"], train,
                      indices.tolist(), tc, k, 0, DEVICE, teacher=teacher, temperature=2., weight=0.5)
    cursor.next_sample += len(indices)
    cursor.global_step += 1
    row.update(global_step=cursor.global_step, epoch=cursor.epoch+1, next_sample=cursor.next_sample,
               sample_sha256=hashlib.sha256(indices.numpy().tobytes()).hexdigest())
    return row


@torch.inference_mode()
def validate(model, k, validation, eos):
    model.eval()
    torch.cuda.synchronize()
    start = time.monotonic()
    totals = torch.zeros(4, dtype=torch.float64, device=DEVICE)
    for offset in range(0, len(validation), 4):
        labels = pad_sequence(validation[offset:offset+4], batch_first=True, padding_value=-100).to(DEVICE)
        mask = labels.ne(-100)
        scores = model(labels.masked_fill(~mask, 0), k=k, attention_mask=mask, use_cache=False).logits
        m = causal_token_metrics(scores, labels, eos_id=eos)
        totals[0] += m.residue_loss_sums.sum()
        totals[1] += m.residue_mask.sum()
        totals[2] += m.token_nll.double().sum()
        totals[3] += m.eos_mask.sum()
    loss, n, all_loss, sequences = totals.cpu().tolist()
    elapsed = time.monotonic() - start
    model.train()
    if sequences != len(validation) or n != sum(len(x)-2 for x in validation) or not math.isfinite(all_loss):
        raise ValueError("Validation coverage or loss mismatch")
    return dict(sequences=int(sequences), residues=int(n), residue_nll=loss/n,
                training_nll=all_loss/(n+sequences), ppl=math.exp(loss/n), seconds=elapsed)
