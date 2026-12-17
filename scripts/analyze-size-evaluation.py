"""Compare frozen ProGen2 and final Loop checkpoints on the two evaluation splits."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from progen_loop.bootstrap import paired_cluster_bootstrap

RUN = Path("runs/eval-size-v02")
OLD = Path("runs/formal-eval-v01")
TRIAL = Path("runs/data-audit/trial-5m-seed42")
SCHEDULES = ("fixed1", "fixed2", "curriculum")
SEEDS = (42, 43, 44)
SMALL, MEDIUM = "progen2-small", "progen2-medium"
LENGTHS = ((50, 150), (151, 300), (301, 512))


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loop(schedule, seed, k):
    return f"{schedule}-{seed}-e10-k{k}"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(actual, expected, label, tolerance=1e-9):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance),
            f"{label}: {actual} vs {expected}")


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, rows[0].keys(), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def sample_info(split):
    folder = TRIAL if split == "historical" else RUN / "confirmation"
    manifest = folder / "splits/manifest.tsv"
    with manifest.open() as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] == "test"]
    require(len({r["accession"] for r in rows}) == len(rows) > 0, f"Invalid {manifest}")
    if split == "historical" and Path("runs/data-audit/seed42-40000/verified.tsv").exists():
        read_verified = runpy.run_path(str(ROOT / "scripts/check-trial-split.py"))["read_verified"]
        _, records, domains = read_verified(Path("runs/data-audit/seed42-40000"))
        for row in rows:
            row["domain"] = domains[records[row["accession"]]["accession"]]
    elif split == "historical":
        snapshot = RUN / "statistics/historical"
        path = snapshot / "domains.tsv"
        require(sha(path) == load(snapshot/"audit.json")["output_sha256"][path.name], "Historical taxon snapshot")
        with path.open() as stream:
            domains = {r["accession"]: r["domain"] for r in csv.DictReader(stream, delimiter="\t")}
        require(domains.keys() == {r["accession"] for r in rows}, "Historical taxon membership")
        for row in rows:
            row["domain"] = domains[row["accession"]]
    require(all(r["domain"] and r["cluster_id"] for r in rows), "Missing domain/cluster")
    return manifest, rows


def count_groups(rows, counts, clusters):
    groups = {}
    domains = np.asarray([r["domain"] for r in rows])
    for label in sorted(set(domains)):
        groups["domain", label] = domains == label
    for lo, hi in LENGTHS:
        groups["length", f"{lo}-{hi}"] = (counts >= lo) & (counts <= hi)
    require(sum(int(mask.sum()) for (s, _), mask in groups.items() if s == "length") == len(rows),
            "Invalid length")
    bucket_counts = {(s, label): (len(counts[mask]), len(set(clusters[mask])), int(counts[mask].sum()))
                     for (s, label), mask in groups.items()}
    maxlen = {}
    for cluster, length in zip(clusters, counts):
        maxlen[cluster] = max(maxlen.get(cluster, 0), length)
    cluster_max = np.asarray(list(maxlen.values()))
    for pos in range(1, int(counts.max()) + 1):
        n = int((counts >= pos).sum())
        bucket_counts["position", str(pos)] = (n, int((cluster_max >= pos).sum()), n)
    for lo, hi in ((1, 1), (2, 50), (51, 150), (151, 300), (301, 512)):
        nt = int(np.clip(counts - lo + 1, 0, hi - lo + 1).sum())
        bucket_counts["position_band", f"{lo}-{hi}"] = (int((counts >= lo).sum()), int((cluster_max >= lo).sum()), nt)
    return groups, bucket_counts


def one_model(path, model, k, expected_sha, digest, rows, counts, clusters, masks, buckets):
    report = load(path)
    require(report["split"] == "test" and report["manifest_sha256"] == digest and report["k"] == k,
            f"Split/depth mismatch {path}")
    recorded_sha = report["execution"]["checkpoint_sha256"]
    require(expected_sha == recorded_sha, f"Checkpoint mismatch {path}")
    seq = {r["accession"]: r for r in report["sequences"]}
    require(len(seq) == len(rows) == len(report["sequences"]), f"Count mismatch {path}")
    ordered = [seq[r["accession"]] for r in rows]
    require(all(r["residues"] == n and r["cluster_id"] == c for r, n, c in zip(ordered, counts, clusters)),
            f"Accession/length/cluster mismatch {path}")
    losses = np.array([r["loss_sum"] for r in ordered], dtype=np.float64)
    require(np.isfinite(losses).all() and (losses >= 0).all(), f"Invalid sequence loss {path}")
    metrics = report["metrics"]
    seqs, n = len(rows), int(counts.sum())
    require((metrics["residue_tokens"], metrics["eos_tokens"], metrics["training_tokens"]) ==
            (n, seqs, n+seqs), f"Token denominators {path}")
    nll = float(losses.sum() / n)
    close(nll, metrics["residue_nll"], str(path))
    close(math.exp(nll), metrics["ppl"], str(path))
    close((nll*n + metrics["eos_nll"]*seqs) / (n + seqs), metrics["training_nll"], str(path))
    top1 = metrics["top1_accuracy"]
    require(math.isfinite(top1) and 0 <= top1 <= 1, str(path))
    close(top1*n, round(top1*n), str(path))
    result = dict(model=model, sequences=seqs, clusters=len(set(clusters)), residues=n, eos_tokens=seqs,
                  targets=n+seqs, residue_nll=nll, residue_ppl=math.exp(nll),
                  mean_sequence_ppl=float(np.exp(losses / counts).mean()), top1_accuracy=top1,
                  eos_nll=metrics["eos_nll"], loss_with_eos=metrics["training_nll"],
                  checkpoint_sha256=recorded_sha, raw_file=str(path), raw_sha256=sha(path))
    strata = []
    for (group, label), (num, nc, nt) in buckets.items():
        if group == "position":
            recorded = metrics["by_residue_position"][label]
            nll = recorded["nll"]
            require(recorded["tokens"] == nt, str(path))
        elif group == "position_band":
            lo, hi = map(int, label.split("-"))
            pieces = [metrics["by_residue_position"][str(pos)] for pos in range(lo, min(hi, int(counts.max()))+1)]
            require(sum(p["tokens"] for p in pieces) == nt, str(path))
            nll = sum(p["tokens"]*p["nll"] for p in pieces) / nt if nt else None
        else:
            nll = float(losses[masks[group, label]].sum() / nt) if nt else None
            if group == "length":
                recorded = metrics["by_length"][label]
                require(recorded["tokens"] == nt, str(path))
                if nt:
                    close(nll, recorded["nll"], str(path))
        strata.append(dict(model=model, group=group, level=label, sequences=num, clusters=nc,
                           residues=nt, residue_nll=nll))
    for group in ("length", "domain", "position", "position_band"):
        subset = [r for r in strata if r["group"] == group and r["residues"]]
        require(sum(r["residues"] for r in subset) == n, str(path))
        close(sum(r["residue_nll"]*r["residues"] for r in subset) / n, result["residue_nll"], str(path))
    return result, losses, strata


def paired(candidate_label, reference_label, candidates, references, losses, counts, clusters, kind, seed):
    diffs = [losses[c] - losses[r] for c, r in zip(candidates, references)]
    per_seed = [float(d.sum() / counts.sum()) for d in diffs]
    combined = np.mean(diffs, axis=0)
    # Each seed gets exactly the same test clusters in a draw. The denominators are identical.
    ci = paired_cluster_bootstrap(clusters, counts, combined, np.zeros_like(combined), repeats=2000, seed=42)
    close(ci["delta_nll"], np.mean(per_seed), "paired seed mean")
    lo, hi = ci["ci95"]
    return dict(family=kind, candidate=candidate_label, reference=reference_label, training_seed=seed,
                delta_nll=ci["delta_nll"], ci95_low=lo, ci95_high=hi, seed_delta_min=min(per_seed),
                seed_delta_max=max(per_seed), clusters=ci["clusters"], residues=ci["residues"])


def compare(losses, model_rows, counts, clusters):
    comparisons = []
    def add(kind, left, right, seed, candidates, references):
        require(len(candidates) == len(references), "Unequal matched runs")
        row = paired(left, right, candidates, references, losses, counts, clusters, kind, seed)
        comparisons.append(row)
        return row
    primary = add("size", MEDIUM, SMALL, "", [MEDIUM], [SMALL])
    nlls = {m["model"]: m["residue_nll"] for m in model_rows}
    for row in model_rows:
        name = row["model"]
        row["gap_closed"] = ((nlls[SMALL]-nlls[name]) / -primary["delta_nll"]
                             if primary["ci95_high"] < 0 else None)
    grouprows = []
    for schedule, k in itertools.product(SCHEDULES, (1, 2)):
        names = [loop(schedule, seed, k) for seed in SEEDS]
        by_model = {m["model"]: m for m in model_rows}
        group = dict(schedule=schedule, k=k, training_seeds="42,43,44")
        for metric in ("residue_nll", "residue_ppl", "mean_sequence_ppl", "top1_accuracy", "eos_nll",
                       "loss_with_eos", "gap_closed"):
            values = [by_model[n][metric] for n in names]
            if all(v is not None for v in values):
                group.update({metric+"_mean": float(np.mean(values)), metric+"_min": min(values),
                              metric+"_max": max(values)})
            else:
                group.update({metric+"_"+s: None for s in ("mean", "min", "max")})
        grouprows.append(group)
        for ref in (SMALL, MEDIUM):
            for seed, name in zip(SEEDS, names):
                add("vs_frozen", name, ref, seed, [name], [ref])
            add("vs_frozen", f"{schedule}-k{k}", ref, "mean", names, [ref]*len(names))
    contrasts = [("depth", s, 2, s, 1) for s in SCHEDULES]
    for first, second in (("fixed2", "fixed1"), ("curriculum", "fixed2"), ("curriculum", "fixed1")):
        for k in (1, 2):
            contrasts.append(("schedule", first, k, second, k))
    for kind, s1, k1, s2, k2 in contrasts:
        left = [loop(s1, seed, k1) for seed in SEEDS]
        right = [loop(s2, seed, k2) for seed in SEEDS]
        for seed, cand, ref in zip(SEEDS, left, right):
            add(kind, cand, ref, seed, [cand], [ref])
        add(kind, f"{s1}-k{k1}", f"{s2}-k{k2}", "mean", left, right)
    return comparisons, grouprows


def split_report(split, models, pairs, groups, strata):
    label = "历史测试集" if split == "historical" else "新确认集"
    small, medium = models[:2]
    primary = pairs[0]
    lines = [f"# {label}逐模型统计", "",
             f"两个官方模型及九份 Loop 最终权重在同一批 {small['sequences']:,} 条序列、"
             f"{small['clusters']:,} 个同源簇和 {small['residues']:,} 个残基上评分。"
             f"官方 medium 减 small 的 residue NLL 为 **{primary['delta_nll']:.5f}**，"
             f"95% CI [{primary['ci95_low']:.5f}, {primary['ci95_high']:.5f}]。",
             "", "| 官方权重 | residue NLL ↓ | residue PPL ↓ | 平均单序列 PPL ↓ | top-1 ↑ | EOS NLL ↓ | 含 EOS 的 loss ↓ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in (small, medium):
        lines.append(f"| {r['model']} | {r['residue_nll']:.5f} | {r['residue_ppl']:.4f} | "
                     f"{r['mean_sequence_ppl']:.4f} | {r['top1_accuracy']:.2%} | "
                     f"{r['eos_nll']:.4f} | {r['loss_with_eos']:.5f} |")
    lines += ["", "residue NLL 衡量模型对下一个真实氨基酸的预测，数值越小越好。"
              "residue PPL 给每个氨基酸相同权重，平均单序列 PPL 则把每条蛋白的困惑度单独算出再平均。"
              "top-1 是首选氨基酸恰好正确的比例。EOS 是序列结束符，单独报告 EOS NLL，同时列出将结束符也算作目标的 loss。"
              "两种 PPL 均依项目的正向完整词表评分协议计算。",
              "", "## 三次独立训练的结果", "",
              "每个深度报告种子 42、43、44 的算术平均及最小至最大值。缩小比例为模型追回的 small 与 medium 的 NLL 差距占比。"
              "0% 对应官方 small，100% 对应官方 medium。", "",
              "| 训练安排 | 推理深度 | residue NLL 均值 [范围] | 与 small 差值 | 与 medium 差值 | 缩小比例 |",
              "|---|---:|---|---:|---:|---:|"]
    for r in groups:
        value = r["residue_nll_mean"]
        gap = f"{r['gap_closed_mean']:.1%}" if r["gap_closed_mean"] is not None else "未判定"
        lines.append(f"| {r['schedule']} | {r['k']} | {value:.5f} [{r['residue_nll_min']:.5f}, "
                     f"{r['residue_nll_max']:.5f}] | {value-small['residue_nll']:+.5f} | "
                     f"{value-medium['residue_nll']:+.5f} | {gap} |")
    lines += ["", "## 改变推理深度或训练安排", "",
              "下表固定训练种子后做配对，再取三个种子的平均效应。差值小于零表示候选方案的预测更准。"
              "区间表示更换测试簇带来的波动，种子范围描述三次训练之间的波动。", "",
              "| 候选 | 参照 | 平均 ΔNLL | 95% CI | 三个种子差值范围 |",
              "|---|---|---:|---|---|"]
    for r in pairs:
        if r["family"] in ("depth", "schedule") and r["training_seed"] == "mean":
            lines.append(f"| {r['candidate']} | {r['reference']} | {r['delta_nll']:+.6f} | "
                         f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | "
                         f"[{r['seed_delta_min']:+.6f}, {r['seed_delta_max']:+.6f}] |")
    lines += ["", "## 长度、类群及序列位置", "",
              "按 UniProt 代表条目的分类记录归组。在同一层内重新按残基数加权。一个簇可跨层，下表各层簇数可能相加超过全库簇数。"
              "样本稀少的层需结合具体序列数和簇数解读。", "",
              "| 层 | 序列 | 簇 | 残基 | small NLL | medium NLL | ΔNLL |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    medium_strata = {(r["group"], r["level"]): r for r in strata if r["model"] == MEDIUM}
    for r in strata:
        if r["model"] == SMALL and r["group"] in ("length", "domain", "position_band") and r["residues"]:
            m = medium_strata[r["group"], r["level"]]["residue_nll"]
            prefix = {"domain": "类群 ", "length": "长度 ", "position_band": "位置 "}[r["group"]]
            level = "1" if r["level"] == "1-1" else r["level"]
            lines.append(f"| {prefix}{level} | {r['sequences']:,} | {r['clusters']:,} | {r['residues']:,} | "
                         f"{r['residue_nll']:.5f} | {m:.5f} | {m-r['residue_nll']:+.5f} |")
    lines += ["", "## 复核与完整数据", "",
              "主比较为 medium 对 small。配对 bootstrap 每次有放回抽取整簇，把模型放在完全相同的簇和残基上重新计分。"
              "按 seed 42 重复 2,000 次，报告 2.5% 和 97.5% 分位数。深度、训练安排、类群和位置结果属探索性分析，区间均为单项区间。"
              "含 EOS 的 loss 和 top-1 使用全库计数。原始记录提供每条序列的残基损失，未逐条保存 EOS 损失。",
              "", "- 20 个配置的指标、原始评分位置、权重和原始文件 SHA-256。[models.tsv](models.tsv)",
              "- 各次训练的配对差值、三种子的平均差值、种子范围和区间。[paired.tsv](paired.tsv)",
              "- 各训练安排、深度下三种子的指标均值和范围。[groups.tsv](groups.tsv)",
              "- 各模型在每个残基位置、长度档和类群的 NLL 及分母。位置由 1 开始。[strata.tsv](strata.tsv)",
              "- 输入指纹、模型数、交叉校验及主效应。[audit.json](audit.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("historical", "confirmation"))
    args = parser.parse_args()
    os.chdir(ROOT)
    manifest, rows = sample_info(args.split)
    digest = sha(manifest)
    counts = np.array([int(r["length"]) for r in rows])
    clusters = np.array([r["cluster_id"] for r in rows])
    masks, buckets = count_groups(rows, counts, clusters)
    orig = load(OLD / "summary.json")
    by_name = {loop(r["schedule"], r["seed"], r["k_eval"]) if r["seed"] is not None else SMALL: r
               for r in orig["test_comparisons"] if r["epoch"] in (None, 10)}
    expected = {n: r["checkpoint_sha256"] for n, r in by_name.items()}
    expected[MEDIUM] = load(Path("runs/model-size-loss/official-checkpoint.json"))["files_sha256"]["pytorch_model.bin"]
    official = {SMALL, MEDIUM}
    models, losses, strata = [], {}, []
    for name in (SMALL, MEDIUM, *(loop(s, seed, k) for s, seed, k in itertools.product(SCHEDULES, SEEDS, (1, 2)))):
        if args.split == "historical":
            folder = RUN / "test" if name in official else OLD / "results/test"
        else:
            folder = RUN / "confirmation/scores"
        path = folder / (name + ".json")
        k = 1 if name in official else int(name[-1])
        info, vec, bands = one_model(path, name, k, expected[name], digest, rows, counts, clusters, masks, buckets)
        losses[name] = vec
        models.append(info)
        strata.extend(bands)
    comparisons, groups = compare(losses, models, counts, clusters)
    audit = dict(split=args.split, manifest=str(manifest), manifest_sha256=digest,
                 fasta_sha256=sha(manifest.parent / "test.fasta"), models=len(models),
                 sequences=len(rows), clusters=len(set(clusters)), residues=int(counts.sum()),
                 targets=int(counts.sum())+len(counts), stratified_rows=len(strata),
                 paired_rows=len(comparisons), repeats=2000, bootstrap_seed=42,
                 primary=comparisons[0], archive=str(OLD / "summary.json"), archive_sha256=sha(OLD/"summary.json"))
    if args.split == "historical":
        prev = OLD/"results/test/baseline-k1.json"
        prior, vec, _ = one_model(prev, SMALL, 1, expected[SMALL], digest, rows, counts, clusters, masks, buckets)
        max_diff = float(np.max(np.abs((vec-losses[SMALL]) / counts)))
        close(max_diff, 0, "Small replay per-sequence mean NLL", tolerance=1e-5)
        audit.update(original_small_sha256=sha(prev), original_small_file=str(prev),
                     small_replay_max_sequence_nll_difference=max_diff, small_replay_nll_difference=models[0]["residue_nll"]-prior["residue_nll"])
        for r in models:
            if r["model"] == MEDIUM:
                continue
            archived = by_name[r["model"]]
            for a, b in (("residue_nll", "residue_nll"), ("residue_ppl", "ppl"), ("eos_nll", "eos_nll"),
                         ("top1_accuracy", "top1_accuracy")):
                close(r[a], archived[b], r["model"]+" "+a, 1e-5)
        for r in comparisons:
            if r["training_seed"] not in SEEDS:
                continue
            key = None
            if r["reference"] == SMALL:
                key = "vs_original"
            elif r["family"] == "depth":
                key = "vs_same_checkpoint_k1"
            elif r["family"] == "schedule":
                ref = "vs_" + r["reference"].split("-")[0]
                if ref in by_name[r["candidate"]]:
                    key = ref
            if key:
                old = by_name[r["candidate"]][key]
                for x, y in zip((r["delta_nll"], r["ci95_low"], r["ci95_high"]), (old["delta_nll"], *old["ci95"])):
                    close(x, y, "Archived effect "+r["candidate"], 1e-7)
        benchmark = load(TRIAL / "check/summary.json")
        require(digest == orig["manifest_sha256"] == benchmark["split_manifest_sha256"], "Historical manifest drift")
        for group in ("length", "domain"):
            for level, facts in benchmark["by_"+group]["test"].items():
                require(buckets[group, level] == (facts["sequences"], facts["clusters"], facts["residue_tokens"]),
                        f"Historical {group} {level}")
        audit["historical_crosscheck"] = "19 endpoints; 18 vs small, 9 depth and 12 schedule paired intervals; length/domain counts"
    else:
        freeze = RUN / "confirmation/freeze.json"
        frozen = load(freeze)
        require(digest == frozen["manifest_sha256"] and audit["fasta_sha256"] == frozen["fasta_sha256"], "Confirmation freeze")
        require((audit["sequences"], audit["clusters"], audit["residues"], audit["targets"]) ==
                tuple(frozen["counts"][k] for k in ("sequences", "clusters", "residue_tokens", "targets_including_eos")),
                "Confirmation frozen denominators")
        require(set(expected.values()) == set(frozen["models_sha256"].values()), "Confirmation frozen weights")
        audit["freeze_sha256"] = sha(freeze)
    outputs = {"models.tsv": table(models), "groups.tsv": table(groups), "paired.tsv": table(comparisons),
               "strata.tsv": table(strata), "REPORT.md": split_report(args.split, models, comparisons, groups, strata)}
    if args.split == "historical":
        outputs["domains.tsv"] = table([{"accession": r["accession"], "domain": r["domain"]} for r in rows])
    audit["output_sha256"] = {name: hashlib.sha256(data.encode()).hexdigest() for name, data in outputs.items()}
    outputs["audit.json"] = json.dumps(audit, indent=2, allow_nan=False)+"\n"
    output = RUN / "statistics" / args.split
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name, content in outputs.items():
            file = Path(tmp) / name
            file.write_text(content)
        for name in outputs:
            os.replace(Path(tmp)/name, output/name)
    print(json.dumps(audit["primary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
