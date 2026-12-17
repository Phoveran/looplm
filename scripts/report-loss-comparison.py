"""Render train- and validation-split losses measured with frozen model weights."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


SPLITS = ("train", "validation")
SCHEDULES = {"fixed1": "固定单步", "fixed2": "固定双步", "curriculum": "课程训练"}


def schedule_name(row):
    if row["seed"] is None:
        return "原始权重"
    return SCHEDULES.get(row["schedule"], row["schedule"])


def number(value):
    return "—" if value is None else f"{value:.5f}"


def render(measurements, source_link):
    rows = measurements["rows"]
    groups = defaultdict(list)
    seen = set()
    counts = {}
    for row in rows:
        key = (row["model"], row["parameters"], row["schedule"], row["k_eval"])
        identity = (*key, row["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate measurement: {identity}")
        seen.add(identity)
        for split in SPLITS:
            score = row[split]
            count = score["target_tokens"]
            if count <= 0 or not math.isfinite(score["loss"]) or score["loss"] < 0:
                raise ValueError(f"Invalid loss or target count for {identity} on {split}")
            if counts.setdefault(split, count) != count:
                raise ValueError(f"Models scored different numbers of {split} targets")
        groups[key].append(row)

    def model_order(row):
        schedule = row["schedule"]
        order = list(SCHEDULES).index(schedule) if schedule in SCHEDULES else len(SCHEDULES)
        return (row["seed"] is not None, row["parameters"], row["model"], order, schedule or "")

    groups = sorted(groups.values(), key=lambda group: (model_order(group[0]), group[0]["k_eval"] or 0))
    baselines = sorted((r for r in rows if r["seed"] is None), key=lambda r: r["parameters"])
    reference = None
    if baselines and baselines[-1]["parameters"] > baselines[0]["parameters"]:
        reference = baselines[-1]
    pending = measurements.get("pending_model")

    lines = [
        "# 不同参数规模的 ProGen 模型在训练集和验证集上的 loss", "",
        "模型逐个预测序列中的下一个 token。我们把每个目标 token 的负对数概率相加，"
        "再除以目标 token 总数，得到交叉熵 loss。模型给真实 token 的概率越高，该位置的损失越小。"
        "计分包含每条序列的结束符 EOS，跳过 padding。", "",
        "train loss 和 validation loss 都在固定权重后测量。前者使用训练序列，"
        "后者使用本次微调留出的验证序列。原始模型按发布的预训练权重评估，"
        "微调模型使用第 10 个 epoch 结束时的 checkpoint。评估使用 FP32 权重并关闭 dropout。"
        "原始模型的预训练语料可能与当前数据重叠。", "",
    ]
    if counts:
        lines += [f"所有实测行都使用同一份数据划分。训练集参与计分的目标共 "
                  f"{counts['train']:,} 个 token，验证集共 {counts['validation']:,} 个。", ""]
    if reference:
        lines += ["要看两份官方预训练权重的差距，比较标为“原始权重”的两行。"
                  "ProGen-Loop 的权重还经过本项目训练，因此它与官方大模型的差值也包含微调的影响。", ""]
    if pending:
        lines += [f"**待测**　{pending} 的训练集和验证集 loss 尚无完整实测结果。", ""]
    if not rows:
        lines += ["当前没有已完成的两组 loss 测量。", ""]
    else:
        lines += ["## 模型比较", "",
                  "同一训练方案和推理深度（k_eval）的微调结果按 seed 取算术平均。"
                  "k_eval 为 1 或 2 表示中间两层运行一次或两次。原始模型各评估一次。", ""]
        headings = ["模型", "参数量", "训练方案", "k_eval", "实测次数", "train loss", "validation loss"]
        if reference:
            lines += [f"差值 Δ 等于本行 loss 减去原始 {reference['model']} 的对应 loss。"
                      "负值表示本行 loss 更低。", ""]
            headings += ["Δtrain loss", "Δvalidation loss"]
        lines += ["| " + " | ".join(headings) + " |",
                  "|---|---:|---|---:|---:|" + "---:|" * (len(headings) - 5)]
        for group in groups:
            row = group[0]
            values = [mean(item[split]["loss"] for item in group) for split in SPLITS]
            cells = [row["model"], f"{row['parameters']:,}", schedule_name(row),
                     str(row["k_eval"] or "—"), str(len(group)), *(number(value) for value in values)]
            if reference:
                cells.extend(f"{value - reference[split]['loss']:+.5f}" for split, value in zip(SPLITS, values))
            lines.append("| " + " | ".join(cells) + " |")

    runs = sorted((row for row in rows if row["seed"] is not None),
                  key=lambda row: (model_order(row), row["seed"], row["k_eval"]))
    if runs:
        lines += ["", "## 每次正式训练的结果", "",
                  "最后一列用第 10 个 epoch 的训练日志计算，将各步 loss_sum 之和除以目标 token 总数。"
                  "训练期间以 BF16 混合精度计算，权重随优化步更新。"
                  "同一 checkpoint 在两种 k_eval 下共用这一个日志值。"
                  "跨模型比较使用前两列固定权重的 loss。", "",
                  "| 模型 | 训练方案 | seed | k_eval | train loss | validation loss | 训练日志 loss（epoch 10） |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in runs:
            lines.append(f"| {row['model']} | {schedule_name(row)} | {row['seed']} | {row['k_eval']} | "
                         f"{number(row['train']['loss'])} | {number(row['validation']['loss'])} | "
                         f"{number(row.get('training_log_loss'))} |")
    lines += ["", f"数据划分清单 SHA-256 为 `{measurements['manifest_sha256']}`。"
              f"逐项 loss、目标 token 数及 checkpoint 标识见[实测数据]({source_link})。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=Path("runs/model-size-loss/measurements.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/model-size-loss/REPORT.md"))
    args = parser.parse_args()
    source_link = os.path.relpath(args.measurements, args.out.parent)
    report = render(json.loads(args.measurements.read_text()), source_link)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(report)
    os.replace(tmp.name, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
