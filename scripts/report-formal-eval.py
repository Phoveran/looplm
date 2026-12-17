"""Render the pre-specified held-out comparisons from a complete formal evaluation summary."""

import argparse
import json
import math
import os
import runpy
from pathlib import Path
from tempfile import NamedTemporaryFile


SEEDS = (42, 43, 44)
NAMES = {"fixed1": "固定单步", "fixed2": "固定双步", "curriculum": "课程训练"}


def difference(value):
    return f"{value:+.3g}" if value else "0"


def interval(comparison, expected_delta):
    delta = comparison["delta_nll"]
    if not math.isclose(delta, expected_delta, abs_tol=1e-10):
        raise ValueError("Paired delta disagrees with the recorded NLLs")
    lo, hi = comparison["ci95"]
    return f"{difference(delta)} [{difference(lo)}, {difference(hi)}]"


def main_table(tests, summary, decode):
    benchmark = runpy.run_path(str(Path(__file__).with_name("benchmark-formal-cost.py")))
    cases = list(benchmark["conditions"]())
    results, protocol = decode["results"], decode["protocol"]
    if set(results) != {case[0] for case in cases}:
        raise ValueError("The complete 25-condition decode benchmark is required")
    manifest_hash = protocol["inputs_sha256"]["runs/data-audit/trial-5m-seed42/splits/manifest.tsv"]
    if summary["manifest_sha256"] != manifest_hash:
        raise ValueError("Different data manifests in evaluation and decode protocols")
    lines = [
        "", "## 测试集质量与实测推理成本", "",
        f"所有推理成本均在 {protocol['gpu']} 上测量。权重为 {protocol['weights']}，计算使用 "
        f"{protocol['autocast']}，batch size 为 {protocol['batch_size']}。使用 KV cache，"
        f"输入 {protocol['prefix_length']} 个 token 后依次预测 {protocol['continuation_length']} 个 token，"
        f"预热 {protocol['warmup']} 次，计时 {protocol['repeats']} 次。prefill 为处理输入的速度。"
        "decode p50/p95 是各次计时中每个后续 token 平均耗时的中位数和第 95 百分位数。",
        "", "ΔNLL 栏依次列出点估计和配对 95% CI。训练残基和 GPU 小时累计至表中 epoch。"
        "原始模型的行记录微调前的测量。",
        "", "| 方案 | seed | epoch | k_eval | NLL | PPL | ΔNLL 相对原始 [CI] | ΔNLL 相对同权重单步 [CI] | 训练残基 | GPU 小时 | prefill (token/s) | decode p50/p95 (ms/token) | 峰值显存 (MiB) |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    original = tests["baseline", None, None, 1]["residue_nll"]
    for key, sched, seed, epoch, depth in cases:
        schedule = sched or "baseline"
        row = tests[schedule, seed, epoch, depth]
        measured = results[key]
        if row["checkpoint_sha256"] != measured["checkpoint_sha256"]:
            raise ValueError(f"Quality and timing refer to different weights for {key}")
        metrics = measured["metrics"]
        benchmark["verify_metrics"](metrics)
        if seed is None:
            row_name, rel_base, rel_single, tokens, hours = "原始 ProGen2", "参照", "参照", 0, 0.0
        else:
            row_name = NAMES[schedule]
            rel_base = interval(row["vs_original"], row["residue_nll"] - original)
            single = tests[schedule, seed, epoch, 1]["residue_nll"]
            rel_single = "参照" if depth == 1 else interval(row["vs_same_checkpoint_k1"], row["residue_nll"] - single)
            tokens, hours = row["cumulative_training_residues"], row["cumulative_training_gpu_hours"]
        lines.append(f"| {row_name} | {seed or '—'} | {epoch or '—'} | {depth} | {row['residue_nll']:.5f} "
                     f"| {row['ppl']:.3f} | {rel_base} | {rel_single} | {tokens:,} | {hours:.3f} "
                     f"| {metrics['prefill_tokens_per_s']:,.0f} | {metrics['decode_ms_per_token_p50']:.2f} / "
                     f"{metrics['decode_ms_per_token_p95']:.2f} | {metrics['peak_allocated_mib']:,.1f} |")
    return lines


def lookup_tests(summary):
    if summary["evaluations_summarized"] != 206 or summary["missing"]:
        raise ValueError("A completed 206-evaluation summary is required")
    rows = summary["test_comparisons"]
    tests = {(r["schedule"], r["seed"], r["epoch"], r["k_eval"]): r for r in rows}
    expected = {("baseline", None, None, 1)}
    for sched in NAMES:
        for seed in SEEDS:
            for epoch in ((2, 10) if sched == "curriculum" else (10,)):
                expected.update((sched, seed, epoch, k) for k in (1, 2))
    if len(rows) != 25 or set(tests) != expected:
        raise ValueError("Expected all 25 pre-specified test cases")
    if len(summary["validation_curve"]) != 181 or len(summary["best_validation_by_run_and_depth"]) != 18:
        raise ValueError("Incomplete validation curves or validation-best results")
    return tests


def render(summary, decode=None, loss_report_link=None):
    tests = lookup_tests(summary)
    original = tests["baseline", None, None, 1]
    evidence = tests["fixed1", 42, 10, 2]["vs_same_checkpoint_k1"]
    costs = {key[:2]: r["cumulative_training_gpu_hours"] for key, r in tests.items()
             if key[2:] == (10, 1)}
    if not all(x is not None and math.isfinite(x) and x > 0 for x in costs.values()):
        raise ValueError("Complete step-timing evidence is required")
    lines = [
        "# ProGen-Loop 正式训练结果", "",
        f"九次训练合计消耗 **{sum(costs.values()):.2f} GPU 小时**，按每次训练的优化步计时求和。"
        "三个方案各训练 10 个 epoch，使用相同的数据划分和三个随机种子（seed）。",
        "",
        f"测试集包含 {evidence['clusters']:,} 个同源簇，共 {evidence['residues']:,} 个氨基酸。"
        "这些簇在本次微调中留出。基础模型的预训练数据可能包含相同或相似的序列。"
        "主指标 NLL 按氨基酸个数加权，值越低，表示模型对真实下一个氨基酸的平均预测表现越好。",
        "",
        f"原始 ProGen2 的测试 NLL 为 **{original['residue_nll']:.5f}**，PPL 为 {original['ppl']:.3f}，"
        f"top-1 accuracy 为 {original['top1_accuracy']:.2%}。下文使用第 10 个 epoch 的 checkpoint 做主比较。",
        "",
        "## 同一组权重多运行一轮，预测是否改善？", "",
        "单步和双步分别指中间两层运行一次和两次。ΔNLL 按双步 NLL 减单步 NLL 计算。"
        f"每个 seed 在相同测试序列上按同源簇配对重抽 {summary['bootstrap_repeats']:,} 次，"
        "得到 95% 置信区间（CI）。区间全部低于零时，该 seed 的测试数据支持双步改善。",
        "",
        "| 训练方案 | seed | 单步 NLL | 双步 NLL | ΔNLL | 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    improved, worse = [], []
    for sched, name in NAMES.items():
        for seed in SEEDS:
            single, double = (tests[sched, seed, 10, k] for k in (1, 2))
            ci = double["vs_same_checkpoint_k1"]
            delta = double["residue_nll"] - single["residue_nll"]
            if not math.isclose(ci["delta_nll"], delta, abs_tol=1e-10):
                raise ValueError("Paired difference disagrees with the reported NLL values")
            lo, hi = ci["ci95"]
            if hi < 0:
                improved.append((sched, seed))
            if lo > 0:
                worse.append((sched, seed))
            lines.append(f"| {name} | {seed} | {single['residue_nll']:.5f} | {double['residue_nll']:.5f} "
                         f"| {difference(delta)} | [{difference(lo)}, {difference(hi)}] |")
    lines += [
        "",
        f"九项最终 checkpoint 比较中，{len(improved)} 项的区间完全低于零，"
        f"{len(worse)} 项完全高于零，{9-len(improved)-len(worse)} 项包含零。",
        "",
        "## 训练时固定双步，或先单步再双步，会怎样？", "",
        "每一行使用相同 seed 和推理深度。第一列差值回答固定双步训练相对固定单步训练的变化。"
        "第二列比较课程训练（前 2 个 epoch 单步、后 8 个双步）和固定双步训练。"
        "负值表示差值左侧方案的测试 NLL 较低。方括号内为同一 seed、同一推理深度配对重抽同源簇所得的 95% CI。",
        "",
        "| seed | 推理深度 | 固定双步 − 固定单步 | 课程训练 − 固定双步 |",
        "|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for k in (1, 2):
            single, double, curriculum = (tests[sched, seed, 10, k] for sched in NAMES)
            fixed_delta = interval(double["vs_fixed1"], double["residue_nll"] - single["residue_nll"])
            curriculum_delta = interval(curriculum["vs_fixed2"], curriculum["residue_nll"] - double["residue_nll"])
            lines.append(f"| {seed} | {k} | {fixed_delta} | {curriculum_delta} |")
    lines += [
        "", "## 训练成本", "",
        "| 训练方案 | seed 42 · GPU 小时 | seed 43 · GPU 小时 | seed 44 · GPU 小时 |",
        "|---|---:|---:|---:|"
    ]
    for sched, name in NAMES.items():
        lines.append("| " + name + " | " + " | ".join(f"{costs[sched, seed]:.3f}" for seed in SEEDS) + " |")
    if decode is not None:
        lines.extend(main_table(tests, summary, decode))
    lines += [
        "", "每个 GPU 小时代表一张 GPU 运行一小时。评估、启动和保存 checkpoint 的耗时另计。",
        "", "逐个 epoch 的验证结果、各 seed 的验证集最佳 epoch、课程切换前的测试结果，"
        "以及各 checkpoint 相对原始 ProGen2 的配对差值和 95% CI，均保存在汇总 JSON 中。", ""
    ]
    if loss_report_link:
        lines += [
            "## 不同参数规模的训练集与验证集 loss", "",
            "冻结各模型的权重，在同一训练集和验证集上分别计算平均每个目标 token 的交叉熵，"
            f"计分包含结束符 EOS。[查看逐模型和逐 seed 的比较]({loss_report_link})。", ""
        ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("runs/formal-eval-v01/summary.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/formal-eval-v01/REPORT.md"))
    parser.add_argument("--decode", type=Path, default=Path("runs/formal-matrix-v01/decode-cost.json"))
    parser.add_argument("--loss-report", type=Path, default=Path("runs/model-size-loss/REPORT.md"),
                        help="Link this model size comparison if the report exists")
    args = parser.parse_args()
    loss_link = os.path.relpath(args.loss_report, args.out.parent) if args.loss_report.is_file() else None
    report = render(json.loads(args.summary.read_text()), json.loads(args.decode.read_text()), loss_link)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(report)
    os.replace(tmp.name, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
