#!/usr/bin/env python3
"""Exact FP32 evaluation (including v04_blind 8,000-cluster paired bootstrap, multi-k_eval sweep,
clean same-GPU A800 FP16 KV-cache benchmark, and Q1-Q4/position gap anatomy) for ProGen-Loop v07.

Loads both v06 (ProGenLoopV2) and v07 (ProGenLoopV3) checkpoints seamlessly so every v07 model
is directly compared head-to-head against progen2-small, progen2-medium, and v06 k4-36L-1b-raw.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/progen/progen2"))

from models.progen.modeling_progen import ProGenForCausalLM
from scripts.v06_final_eval import (
    BLIND_FASTA,
    BLIND_MANIFEST,
    UNSEEN_UNIREF_FASTA,
    benchmark_kv_cache,
    load_fasta_with_ids,
    load_loop_from_run as load_v2_from_run,
    paired_cluster_bootstrap,
    score_per_sequence,
)
from scripts.v06_loop_lab import MEDIUM_PATH, SMALL_PATH, TOKENIZER_PATH, VAL_V01_DIR, VAL_V02_DIR
from scripts.v07_loop_lab import DEV_UNSEEN_FASTA, build_student_v3


def load_any_loop_from_run(run_dir: Path, ckpt_name: str = "latest.pt"):
    cfg = json.loads((run_dir / "config.json").read_text())
    is_v3 = any(
        k in cfg
        for k in ("moe_num_experts", "bridge_rank", "use_hyper_conn", "shared_lora_rank", "target_embd", "max_params")
    )
    if not is_v3:
        model, cfg, step = load_v2_from_run(run_dir, ckpt_name=ckpt_name, wise_bb=1.0, wise_lp=1.0)
        return model, cfg, step, "v2"

    ns = types.SimpleNamespace(**cfg)
    # Provide defaults for any optional keys missing from older v07 drafts
    defaults = dict(
        init_mode="small",
        target_embd=1536,
        target_heads=24,
        lora_all_layers=False,
        lora_layers=None,
        shared_lora_rank=0,
        shared_lora_alpha=128.0,
        lora_shared=False,
        extra_only_lora=True,
        lora_dropout=0.0,
        freeze_backbone=False,
        gate_mode="reslora",
        alpha_init=0.0,
        no_step_emb=False,
        no_depth_ln=False,
        ffn_adapter_dim=0,
        ffn_adapters_per_pass=1,
        moe_num_experts=0,
        moe_top_k=2,
        moe_mid_dim=2048,
        moe_per_pass=2,
        bridge_rank=0,
        bridge_per_step=False,
        use_hyper_conn=False,
        grad_checkpoint=False,
    )
    for k, v in defaults.items():
        if not hasattr(ns, k):
            setattr(ns, k, v)
    ns.grad_checkpoint = False
    ns.lora_dropout = 0.0
    model = build_student_v3(ns)
    ckpt = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["student"], strict=True)
    return model, cfg, int(ckpt.get("step", -1)), "v3"


def compute_gap_anatomy(small_ls, med_ls, model_ls, res_counts):
    """Q1-Q4 quartile breakdown by medium per-sequence NLL."""
    s_nll = small_ls / np.maximum(res_counts, 1.0)
    m_nll = med_ls / np.maximum(res_counts, 1.0)
    qs = np.quantile(m_nll, [0.0, 0.25, 0.5, 0.75, 1.0])
    total_gap_loss = float((small_ls - med_ls).sum())
    out = []
    for qi in range(4):
        lo, hi = qs[qi], qs[qi + 1]
        mask = (m_nll >= lo) & (m_nll <= hi if qi == 3 else m_nll < hi)
        rc = float(res_counts[mask].sum())
        sn = float(small_ls[mask].sum() / rc)
        mn = float(med_ls[mask].sum() / rc)
        xn = float(model_ls[mask].sum() / rc)
        gap_share = 100.0 * float((small_ls[mask] - med_ls[mask]).sum()) / max(total_gap_loss, 1e-12)
        rec = 100.0 * (sn - xn) / max(sn - mn, 1e-12)
        out.append({
            "quartile": f"Q{qi+1}",
            "med_nll_range": [round(float(lo), 4), round(float(hi), 4)],
            "small_nll": round(sn, 6),
            "medium_nll": round(mn, 6),
            "model_nll": round(xn, 6),
            "gap_share_pct": round(gap_share, 2),
            "gap_recovery_pct": round(rec, 2),
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated spec: label=run_dir[:ckpt[:k_eval]]",
    )
    p.add_argument("--endpoints-only-dev", action="store_true", help="Compute official small/medium NLL on v07_dev_unseen_2k only.")
    p.add_argument("--include-unseen-2k", action="store_true")
    p.add_argument("--include-blind", action="store_true")
    p.add_argument("--include-kv-bench", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    eos_id = tok.encode("2").ids[0]

    if args.endpoints_only_dev:
        _, seqs = load_fasta_with_ids(DEV_UNSEEN_FASTA, tok)
        ep_res = {}
        for ep_name, ep_path in [("progen2-small", SMALL_PATH), ("progen2-medium", MEDIUM_PATH)]:
            m = ProGenForCausalLM.from_pretrained(ep_path, local_files_only=True).to(device).eval()
            r = score_per_sequence(m, seqs, eos_id=eos_id, device=device)
            ep_res[ep_name] = {k: v for k, v in r.items() if k not in ("loss_sums", "res_counts")}
            print(f"[DEV-ENDPOINT] {ep_name:16s}: NLL={r['residue_nll']:.6f} PPL={r['residue_ppl']:.4f}", flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(ep_res, indent=2) + "\n")
        return

    eval_sets = {
        "val_v01": load_fasta_with_ids(VAL_V01_DIR / "validation.fasta", tok),
        "v02_conf": load_fasta_with_ids(VAL_V02_DIR / "test.fasta", tok),
    }
    if DEV_UNSEEN_FASTA.is_file():
        eval_sets["v07_dev_unseen_2k"] = load_fasta_with_ids(DEV_UNSEEN_FASTA, tok)
    if args.include_unseen_2k and UNSEEN_UNIREF_FASTA.is_file():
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

    results = {"endpoints": {}, "models": {}, "blind_bootstrap": {}, "gap_anatomy": {}, "kv_benchmark": []}
    loss_caches = {sn: {} for sn in eval_sets}
    res_caches = {}

    for ep_name, ep_path in [("progen2-small", SMALL_PATH), ("progen2-medium", MEDIUM_PATH)]:
        m = ProGenForCausalLM.from_pretrained(ep_path, local_files_only=True).to(device).eval()
        results["endpoints"][ep_name] = {}
        for sname, (_, seqs) in eval_sets.items():
            r = score_per_sequence(m, seqs, eos_id=eos_id, device=device)
            results["endpoints"][ep_name][sname] = {k: v for k, v in r.items() if k not in ("loss_sums", "res_counts")}
            loss_caches[sname][ep_name] = r["loss_sums"]
            res_caches[sname] = r["res_counts"]
            print(f"[ENDPOINT] {ep_name:16s} {sname:18s}: NLL={r['residue_nll']:.6f} PPL={r['residue_ppl']:.4f}", flush=True)
        if args.include_kv_bench:
            gc.collect()
            torch.cuda.empty_cache()
            results["kv_benchmark"].append(benchmark_kv_cache(m, ep_name, device=device, dtype=torch.float16))
        del m
        gc.collect()
        torch.cuda.empty_cache()

    def gap_pct(nll, sname):
        s0 = results["endpoints"]["progen2-small"][sname]["residue_nll"]
        m0 = results["endpoints"]["progen2-medium"][sname]["residue_nll"]
        return 100.0 * (s0 - nll) / (s0 - m0)

    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, rest = spec.split("=", 1)
        parts = rest.split(":")
        run_dir = Path(parts[0])
        ckpt_name = parts[1] if len(parts) > 1 and parts[1] else "latest.pt"
        k_eval = int(parts[2]) if len(parts) > 2 and parts[2] else None

        model, cfg, step, arch_ver = load_any_loop_from_run(run_dir, ckpt_name=ckpt_name)
        model = model.to(device).eval()
        pcounts = model.parameter_counts() if hasattr(model, "parameter_counts") else {
            "total_params": sum(p.numel() for p in model.parameters()),
            "active_params": sum(p.numel() for p in model.parameters()),
        }
        eff_l = model.effective_layers(k=k_eval)
        results["models"][label] = {
            "arch_version": arch_ver,
            "run_dir": str(run_dir),
            "ckpt": ckpt_name,
            "step": step,
            "k_train": model.k,
            "k_eval": k_eval if k_eval is not None else model.k,
            "total_params": pcounts["total_params"],
            "active_params": pcounts["active_params"],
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
            loss_caches[sname][label] = r["loss_sums"]
            print(
                f"[MODEL]    {label:28s} {sname:18s}: NLL={r['residue_nll']:.6f} PPL={r['residue_ppl']:.4f} ({gp:+6.2f}%)",
                flush=True,
            )
        anat_set = "v04_blind" if "v04_blind" in eval_sets else "v07_dev_unseen_2k"
        if anat_set in eval_sets:
            results["gap_anatomy"][label] = {
                "dataset": anat_set,
                "quartiles": compute_gap_anatomy(
                    loss_caches[anat_set]["progen2-small"],
                    loss_caches[anat_set]["progen2-medium"],
                    loss_caches[anat_set][label],
                    res_caches[anat_set],
                ),
            }
        if args.include_kv_bench:
            gc.collect()
            torch.cuda.empty_cache()
            # benchmark_kv_cache uses model.k; temporarily override for k_eval timing if requested
            orig_k = model.k
            if k_eval is not None:
                model.k = k_eval
            results["kv_benchmark"].append(benchmark_kv_cache(model, label, device=device, dtype=torch.float16))
            model.k = orig_k
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.include_blind and blind_clusters is not None:
        m_names = list(results["models"].keys())
        b_rc = res_caches["v04_blind"]
        for name in m_names:
            results["blind_bootstrap"][f"{name} - progen2-small"] = paired_cluster_bootstrap(
                loss_caches["v04_blind"][name], loss_caches["v04_blind"]["progen2-small"], b_rc, blind_clusters
            )
            results["blind_bootstrap"][f"{name} - progen2-medium"] = paired_cluster_bootstrap(
                loss_caches["v04_blind"][name], loss_caches["v04_blind"]["progen2-medium"], b_rc, blind_clusters
            )
        for i in range(len(m_names)):
            for j in range(i + 1, len(m_names)):
                a, b = m_names[i], m_names[j]
                results["blind_bootstrap"][f"{a} - {b}"] = paired_cluster_bootstrap(
                    loss_caches["v04_blind"][a], loss_caches["v04_blind"][b], b_rc, blind_clusters
                )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved v07 evaluation report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
