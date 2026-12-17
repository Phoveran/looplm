#!/usr/bin/env python3
"""Final exact FP32 evaluation (including one-shot v04_blind with 2,000-draw paired cluster bootstrap)
and same-GPU A800 KV-cache latency/VRAM benchmark for ProGen-Loop v06."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/progen/progen2"))

from models.progen.modeling_progen import ProGenForCausalLM
from progen_loop.loop_v2 import ProGenLoopV2, patch_fast_sdpa
from progen_loop.metrics import causal_token_metrics
from scripts.v06_loop_lab import (
    MEDIUM_PATH,
    SMALL_PATH,
    TOKENIZER_PATH,
    VAL_V01_DIR,
    VAL_V02_DIR,
)

BLIND_FASTA = ROOT / "runs/improve-v04/blind/splits/test.fasta"
BLIND_MANIFEST = ROOT / "runs/improve-v04/blind/splits/manifest.tsv"
UNSEEN_UNIREF_FASTA = ROOT / "runs/v06/eval_uniref90_unseen.fasta"


def load_fasta_with_ids(path: Path, tokenizer: Tokenizer):
    ids_list, seqs = [], []
    for block in path.read_text().split(">")[1:]:
        head, *lines = block.splitlines()
        seq = "".join(lines).strip()
        if not seq:
            continue
        ids_list.append(head.strip().split()[0])
        seqs.append(torch.tensor(tokenizer.encode("1" + seq + "2").ids, dtype=torch.long))
    return ids_list, seqs


def load_loop_from_run(run_dir: Path, ckpt_name="latest.pt", wise_bb: float = 1.0, wise_lp: float = 1.0):
    cfg = json.loads((run_dir / "config.json").read_text())
    ckpt = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    sd = ckpt["student"]

    base = ProGenForCausalLM.from_pretrained(SMALL_PATH, local_files_only=True)
    lora_layers = None
    if cfg.get("lora_all_layers"):
        lora_layers = list(range(1, len(base.transformer.h) + 1))
    elif cfg.get("lora_layers"):
        lora_layers = [int(x) for x in cfg["lora_layers"].split(",")]

    model = ProGenLoopV2(
        base,
        core_layers=(cfg["core_lo"], cfg["core_hi"]),
        k=cfg["k"],
        loop_style=cfg.get("loop_style", "cycle"),
        local_group_size=cfg.get("local_group_size", 2),
        lora_layers=lora_layers,
        lora_rank=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_shared=cfg.get("lora_shared", False),
        extra_only_lora=cfg.get("extra_only_lora", False),
        lora_dropout=0.0,
        freeze_backbone=False,
        gate_mode=cfg.get("gate_mode", "reslora"),
        alpha_init=cfg.get("alpha_init", 0.0),
        beta_init=cfg.get("beta_init", 0.1),
        use_beta=not cfg.get("no_beta", False),
        use_step_emb=not cfg.get("no_step_emb", False),
        depth_ln=not cfg.get("no_depth_ln", False),
        ffn_adapter_dim=cfg.get("ffn_adapter_dim", 0),
    )

    if wise_bb < 1.0 or wise_lp < 1.0:
        merged = {}
        sd0 = model.state_dict()
        for k_name, v_tr in sd.items():
            if "lora_a" in k_name or "gate_up" in k_name or ("loop_ffn" in k_name and "down" not in k_name):
                merged[k_name] = v_tr
            elif (
                "lora_b" in k_name
                or ".base_scales." in k_name
                or ("loop_ffn" in k_name and "down" in k_name)
                or k_name == "step_emb"
            ):
                merged[k_name] = (wise_lp * v_tr.float()).to(v_tr.dtype)
            else:
                merged[k_name] = ((1.0 - wise_bb) * sd0[k_name].float() + wise_bb * v_tr.float()).to(v_tr.dtype)
        model.load_state_dict(merged, strict=True)
    else:
        model.load_state_dict(sd, strict=True)

    return model, cfg, ckpt.get("step", -1)


@torch.inference_mode()
def score_per_sequence(model, sequences, *, eos_id, device, k_eval=None, batch_size=16):
    """Exact FP32 per-sequence residue loss sums and residue counts."""
    model.eval()
    if hasattr(model, "model"):
        patch_fast_sdpa(model.model, False)
    else:
        patch_fast_sdpa(model, False)
    ordered = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    loss_sums = np.zeros(len(sequences), dtype=np.float64)
    res_counts = np.zeros(len(sequences), dtype=np.float64)
    t0 = time.monotonic()
    for start in range(0, len(ordered), batch_size):
        idxs = ordered[start : start + batch_size]
        batch = [sequences[i] for i in idxs]
        labels = pad_sequence(batch, batch_first=True, padding_value=-100).to(device)
        mask = labels.ne(-100)
        ids = labels.masked_fill(~mask, 0)
        if hasattr(model, "k"):
            logits = model(ids, k=k_eval, attention_mask=mask, use_cache=False).logits
        else:
            logits = model(ids, attention_mask=mask, use_cache=False).logits
        m = causal_token_metrics(logits, labels, eos_id=eos_id)
        ls = m.residue_loss_sums.cpu().numpy()
        rc = m.residue_mask.sum(dim=-1).cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            loss_sums[orig_i] = float(ls[bi])
            res_counts[orig_i] = float(rc[bi])
    torch.cuda.synchronize(device)
    nll = float(loss_sums.sum() / res_counts.sum())
    return {
        "sequences": len(sequences),
        "residues": int(res_counts.sum()),
        "residue_nll": nll,
        "residue_ppl": math.exp(nll),
        "seconds": time.monotonic() - t0,
        "loss_sums": loss_sums,
        "res_counts": res_counts,
    }


def paired_cluster_bootstrap(loss_a, loss_b, res_counts, cluster_ids, *, n_draws=2000, seed=42):
    """Exact 2,000-draw paired cluster bootstrap of NLL(A) - NLL(B) (negative = A better)."""
    # Aggregate by cluster
    c_to_idx = {}
    c_la, c_lb, c_rc = [], [], []
    for la, lb, rc, cid in zip(loss_a, loss_b, res_counts, cluster_ids):
        if cid not in c_to_idx:
            c_to_idx[cid] = len(c_la)
            c_la.append(0.0)
            c_lb.append(0.0)
            c_rc.append(0.0)
        j = c_to_idx[cid]
        c_la[j] += la
        c_lb[j] += lb
        c_rc[j] += rc
    c_la = np.asarray(c_la, dtype=np.float64)
    c_lb = np.asarray(c_lb, dtype=np.float64)
    c_rc = np.asarray(c_rc, dtype=np.float64)
    n_clusters = len(c_la)

    point = float(c_la.sum() / c_rc.sum() - c_lb.sum() / c_rc.sum())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        den = c_rc[draw].sum()
        diffs[d] = (c_la[draw].sum() - c_lb[draw].sum()) / den
    lo, hi = np.quantile(diffs, [0.025, 0.975]).tolist()
    return {"clusters": n_clusters, "delta_nll": point, "ci95_low": lo, "ci95_high": hi}


@torch.inference_mode()
def benchmark_kv_cache(model, name, *, device, dtype=torch.float16, prompt_len=128, gen_steps=16, warmup=5, repeats=30):
    model = model.to(device=device, dtype=dtype).eval()
    if hasattr(model, "model"):
        patch_fast_sdpa(model.model, False)
    else:
        patch_fast_sdpa(model, False)
    prompt = torch.randint(5, 25, (1, prompt_len), device=device)
    prompt[0, 0] = 3

    def run_once():
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(dim=-1)
        for _ in range(gen_steps - 1):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(dim=-1)
        return nxt

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_once()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    med_ms = float(np.median(times))
    p90_ms = float(np.percentile(times, 90))
    total_params = sum(p.numel() for p in model.parameters())
    eff_layers = model.effective_layers() if hasattr(model, "effective_layers") else len(model.transformer.h)
    res = {
        "name": name,
        "dtype": str(dtype).replace("torch.", ""),
        "params": total_params,
        "effective_layers": eff_layers,
        "median_ms": round(med_ms, 2),
        "p90_ms": round(p90_ms, 2),
        "ms_per_gen_token": round(med_ms / gen_steps, 2),
        "peak_vram_mib": round(peak_mib, 1),
    }
    print(f"[KV-BENCH] {name:30s} params={total_params/1e6:6.1f}M effL={eff_layers:2d} {res['dtype']:7s} "
          f"median={med_ms:6.2f}ms ({res['ms_per_gen_token']:5.2f} ms/tok) peak_vram={peak_mib:6.1f} MiB", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--models", type=str, required=True,
                   help="Comma-separated spec: label=run_dir[:ckpt[:wise_bb[:wise_lp[:k_eval]]]]")
    p.add_argument("--include-blind", action="store_true")
    p.add_argument("--include-kv-bench", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    eos_id = tok.encode("2").ids[0]

    eval_sets = {}
    eval_sets["val_v01"] = load_fasta_with_ids(VAL_V01_DIR / "validation.fasta", tok)
    eval_sets["v02_conf"] = load_fasta_with_ids(VAL_V02_DIR / "test.fasta", tok)
    if UNSEEN_UNIREF_FASTA.is_file():
        eval_sets["uniref90_unseen_2k"] = load_fasta_with_ids(UNSEEN_UNIREF_FASTA, tok)
    blind_clusters = None
    if args.include_blind:
        b_ids, b_seqs = load_fasta_with_ids(BLIND_FASTA, tok)
        eval_sets["v04_blind"] = (b_ids, b_seqs)
        id_to_c = {}
        with BLIND_MANIFEST.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                id_to_c[row["accession"]] = row["cluster_id"]
        blind_clusters = [id_to_c[i] for i in b_ids]

    results = {"endpoints": {}, "models": {}, "blind_bootstrap": {}, "kv_benchmark": []}
    blind_loss_cache = {}
    blind_res_counts = None

    # 1. Official endpoints: small & medium
    for ep_name, ep_path in [("progen2-small", SMALL_PATH), ("progen2-medium", MEDIUM_PATH)]:
        m = ProGenForCausalLM.from_pretrained(ep_path, local_files_only=True).to(device).eval()
        results["endpoints"][ep_name] = {}
        for sname, (_, seqs) in eval_sets.items():
            r = score_per_sequence(m, seqs, eos_id=eos_id, device=device)
            results["endpoints"][ep_name][sname] = {
                k: v for k, v in r.items() if k not in ("loss_sums", "res_counts")
            }
            if sname == "v04_blind":
                blind_loss_cache[ep_name] = r["loss_sums"]
                blind_res_counts = r["res_counts"]
            print(f"[ENDPOINT] {ep_name:16s} {sname:18s}: NLL={r['residue_nll']:.6f} PPL={r['residue_ppl']:.4f}", flush=True)
        if args.include_kv_bench:
            results["kv_benchmark"].append(benchmark_kv_cache(m, ep_name, device=device, dtype=torch.float16))
        del m
        torch.cuda.empty_cache()

    def gap_pct(nll, sname):
        s0 = results["endpoints"]["progen2-small"][sname]["residue_nll"]
        m0 = results["endpoints"]["progen2-medium"][sname]["residue_nll"]
        return 100.0 * (s0 - nll) / (s0 - m0)

    # 2. Candidate models
    bench_done = set()
    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, rest = spec.split("=", 1)
        parts = rest.split(":")
        run_dir = Path(parts[0])
        ckpt_name = parts[1] if len(parts) > 1 and parts[1] else "latest.pt"
        wise_bb = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        wise_lp = float(parts[3]) if len(parts) > 3 and parts[3] else 1.0
        k_eval = int(parts[4]) if len(parts) > 4 and parts[4] else None

        model, cfg, step = load_loop_from_run(run_dir, ckpt_name=ckpt_name, wise_bb=wise_bb, wise_lp=wise_lp)
        model = model.to(device).eval()
        total_params = sum(p.numel() for p in model.parameters())
        eff_l = model.effective_layers(k=k_eval)
        results["models"][label] = {
            "run_dir": str(run_dir),
            "ckpt": ckpt_name,
            "step": step,
            "wise_bb": wise_bb,
            "wise_lp": wise_lp,
            "k_eval": k_eval if k_eval is not None else model.k,
            "total_params": total_params,
            "effective_layers": eff_l,
            "metrics": {},
        }
        for sname, (_, seqs) in eval_sets.items():
            r = score_per_sequence(model, seqs, eos_id=eos_id, device=device, k_eval=k_eval)
            gp = gap_pct(r["residue_nll"], sname)
            results["models"][label]["metrics"][sname] = {
                **{k: v for k, v in r.items() if k not in ("loss_sums", "res_counts")},
                "gap_recovery_pct": gp,
            }
            if sname == "v04_blind":
                blind_loss_cache[label] = r["loss_sums"]
            print(
                f"[MODEL]    {label:28s} {sname:18s}: NLL={r['residue_nll']:.6f} PPL={r['residue_ppl']:.4f} ({gp:+6.2f}%)",
                flush=True,
            )
        if args.include_kv_bench and k_eval is None and (run_dir.name not in bench_done):
            bench_done.add(run_dir.name)
            results["kv_benchmark"].append(benchmark_kv_cache(model, label, device=device, dtype=torch.float16))
        del model
        torch.cuda.empty_cache()

    # 3. Paired cluster bootstrap on v04_blind
    if args.include_blind and blind_clusters is not None:
        m_names = list(results["models"].keys())
        for name in m_names:
            results["blind_bootstrap"][f"{name} - progen2-small"] = paired_cluster_bootstrap(
                blind_loss_cache[name], blind_loss_cache["progen2-small"], blind_res_counts, blind_clusters
            )
            results["blind_bootstrap"][f"{name} - progen2-medium"] = paired_cluster_bootstrap(
                blind_loss_cache[name], blind_loss_cache["progen2-medium"], blind_res_counts, blind_clusters
            )
        # Pairwise between all evaluated models
        for i in range(len(m_names)):
            for j in range(i + 1, len(m_names)):
                a, b = m_names[i], m_names[j]
                results["blind_bootstrap"][f"{a} - {b}"] = paired_cluster_bootstrap(
                    blind_loss_cache[a], blind_loss_cache[b], blind_res_counts, blind_clusters
                )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved complete evaluation report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
