"""Extract historical validation optima and descriptive curriculum-switch diagnostics on CPU."""
import csv
from bisect import bisect_left
import hashlib
import itertools
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("runs/eval-size-v02/statistics/training")
SCHEDULES = ("fixed1", "fixed2", "curriculum")
SEEDS = (42, 43, 44)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tsv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    source = Path("runs/formal-eval-v01/summary.json")
    source_data = json.loads(source.read_bytes())
    validation = {(r["schedule"], r["seed"], r["epoch"], r["k_eval"]): r
                  for r in source_data["validation_curve"] if r["seed"] is not None}
    require_all = set(itertools.product(SCHEDULES, SEEDS, range(1, 11), (1, 2)))
    if set(validation) != require_all:
        raise ValueError("Incomplete historical learning curves")
    old_best = {(r["schedule"], r["seed"], r["k_eval"]): r for r in source_data["best_validation_by_run_and_depth"]}
    curves = {key: [validation[key[0], key[1], epoch, key[2]] for epoch in range(1, 11)] for key in old_best}
    first_hour = max(curve[0]["cumulative_training_gpu_hours"] for curve in curves.values())
    last_hour = min(curve[-1]["cumulative_training_gpu_hours"] for curve in curves.values())
    if first_hour >= last_hour:
        raise ValueError("No common training-time interval")
    midpoint = (first_hour+last_hour)/2
    equal_hours = []
    for (schedule, seed, k), curve in curves.items():
        hours = [r["cumulative_training_gpu_hours"] for r in curve]
        if any(new <= old for old, new in zip(hours, hours[1:])):
            raise ValueError("Nonincreasing training budget")
        i = bisect_left(hours, midpoint)
        left, right = curve[i-1], curve[i]
        fraction = (midpoint-hours[i-1])/(hours[i]-hours[i-1])
        interpolated = left["residue_nll"] + fraction*(right["residue_nll"]-left["residue_nll"])
        equal_hours.append(dict(schedule=schedule, seed=seed, k=k,
                                common_low_hours=first_hour, common_high_hours=last_hour,
                                midpoint_gpu_hours=midpoint, lower_epoch=left["epoch"], upper_epoch=right["epoch"],
                                lower_hours=hours[i-1], upper_hours=hours[i],
                                lower_nll=left["residue_nll"], upper_nll=right["residue_nll"],
                                interpolation_weight=fraction, midpoint_validation_nll=interpolated,
                                equal_token_final_residues=curve[-1]["cumulative_training_residues"],
                                equal_token_final_hours=hours[-1], equal_token_final_nll=curve[-1]["residue_nll"]))
    best = []
    for s, seed, k in itertools.product(SCHEDULES, SEEDS, (1, 2)):
        chosen = min((validation[s, seed, epoch, k] for epoch in range(1, 11)),
                     key=lambda r: (r["residue_nll"], r["epoch"]))
        if chosen != old_best[s, seed, k]:
            raise ValueError("Incompatible validation optimum")
        final = validation[s, seed, 10, k]
        best.append(dict(schedule=s, seed=seed, k=k, best_epoch=chosen["epoch"],
                         best_validation_nll=chosen["residue_nll"], final_epoch=10,
                         final_validation_nll=final["residue_nll"],
                         final_minus_best_nll=final["residue_nll"]-chosen["residue_nll"],
                         best_checkpoint_sha256=chosen["checkpoint_sha256"]))
    test = {(r["schedule"],r["seed"],r["epoch"],r["k_eval"]):r
            for r in source_data["test_comparisons"] if r["seed"] is not None}
    diagnostic = []
    for s, seed in itertools.product(SCHEDULES, SEEDS):
        for epoch in ((2, 3, 10) if s == "curriculum" else (10,)):
            path = Path(f"runs/{s}/{seed}/checkpoints/epoch-{epoch:02d}.pt")
            digest = sha(path)
            v1, v2 = (validation[s, seed, epoch, k] for k in (1, 2))
            if digest != v1["checkpoint_sha256"] or digest != v2["checkpoint_sha256"]:
                raise ValueError(f"Unexpected diagnostic weights {path}")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["cursor"]["global_step"] != epoch * 620:
                raise ValueError(f"Unexpected diagnostic step {path}")
            params = checkpoint["adapter"]
            weight = params["gate.1.weight"].double()
            bias = params["gate.1.bias"].double()
            extra = test.get((s, seed, epoch, 2), {}).get("vs_same_checkpoint_k1", {})
            ci = extra.get("ci95", (None, None))
            diagnostic.append(dict(schedule=s, seed=seed, epoch=epoch, validation_k1_nll=v1["residue_nll"],
                                   validation_k2_nll=v2["residue_nll"],
                                   validation_k2_minus_k1=v2["residue_nll"]-v1["residue_nll"],
                                   historical_test_k2_minus_k1=extra.get("delta_nll"),
                                   historical_test_ci95_low=ci[0], historical_test_ci95_high=ci[1],
                                   beta=params["beta"].item(), gate_linear_bias_mean=bias.mean().item(),
                                   gate_linear_weight_rms=weight.square().mean().sqrt().item(),
                                   gate_bias_delta_from_initial_rms=(bias+4).square().mean().sqrt().item(),
                                   gate_layernorm_weight_delta_from_initial_rms=(params["gate.0.weight"].double()-1).square().mean().sqrt().item(),
                                   gate_layernorm_bias_rms=params["gate.0.bias"].double().square().mean().sqrt().item(),
                                   path=str(path), checkpoint_sha256=digest))
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        directory = Path(tmp)
        tsv(directory/"validation-best.tsv", best)
        tsv(directory/"switch.tsv", diagnostic)
        tsv(directory/"equal-hours.tsv", equal_hours)
        lines = ["# 训练过程诊断", "",
                 "验证集在训练期间每轮计分，可以观察模型何时表现最好。正式比较预先固定第 10 轮；本表单独回顾 10 轮中的最优点。"
                 "对每个随机种子及推理深度，选 validation residue NLL 最小的一轮，数值相同取较早轮。", "",
                 "| 训练安排 | 推理深度 | 最佳轮次（seed 42 / 43 / 44） | 第 10 轮比最佳轮平均高出的 NLL |",
                 "|---|---:|---|---:|"]
        for s, k in itertools.product(SCHEDULES, (1, 2)):
            group = [r for r in best if r["schedule"] == s and r["k"] == k]
            epochs = " / ".join(str(r["best_epoch"]) for r in group)
            lines.append(f"| {s} | {k} | {epochs} | {mean(r['final_minus_best_nll'] for r in group):.5f} |")
        token_counts = {r["equal_token_final_residues"] for r in equal_hours}
        if len(token_counts) != 1:
            raise ValueError("Final training budgets differ")
        lines += ["", "## 相同训练量与相同 GPU 时间", "",
                  f"主比较固定每份权重训练 {token_counts.pop():,} 个残基。另用 validation 曲线比较相同训练时间。"
                  f"各条曲线首轮训练耗时的最大值为 {first_hour:.5f} GPU 小时，末轮耗时的最小值为 {last_hour:.5f} GPU 小时。"
                  f"取共同区间中点 {midpoint:.5f} GPU 小时，在各自相邻两轮实测值间按时间作线性插值。"
                  "该列为估算，区间中的范围是三个训练种子的最小值至最大值。训练时间累计优化步骤的用时，评估与 checkpoint 写盘时间另计。", "",
                  "| 训练安排 | 推理深度 | 相同训练量的第 10 轮验证 NLL 均值 | 相同训练时间的验证 NLL 均值 [范围] |",
                  "|---|---:|---:|---|"]
        for s, k in itertools.product(SCHEDULES, (1, 2)):
            group = [r for r in equal_hours if r["schedule"]==s and r["k"]==k]
            values = [r["midpoint_validation_nll"] for r in group]
            final = mean(r["equal_token_final_nll"] for r in group)
            lines.append(f"| {s} | {k} | {final:.5f} | {mean(values):.5f} [{min(values):.5f}, {max(values):.5f}] |")
        lines += ["", "每行的前后实测轮次、耗时、NLL 及插值权重可用来复算。"
                  "[逐种子预算表](equal-hours.tsv) · [完整曲线](../../../formal-eval-v01/validation-cost.png)"]
        lines += ["", "## 课程切换", "",
                  "课程训练的前 2 轮使用单步，第 3 轮起使用双步。下表在三个训练种子间取平均。"
                  "β 决定额外一轮引入多少早期隐藏状态，gate 决定模型混入多少额外一轮产生的变化。"
                  "权重 RMS 是权重各元素平方均值的平方根。每个输入位置的实际 gate 还取决于该处的隐藏状态。",
                  "", "| 训练安排及轮次 | β | gate 线性层偏置均值 | gate 线性层权重 RMS | 验证集双步减单步 NLL | 历史测试集双步减单步 NLL |",
                  "|---|---:|---:|---:|---:|---:|"]
        for s, epoch in (("curriculum",2),("curriculum",3),("curriculum",10),("fixed1",10),("fixed2",10)):
            group = [r for r in diagnostic if r["schedule"]==s and r["epoch"]==epoch]
            def m(name):
                return mean(r[name] for r in group)
            held = f"{m('historical_test_k2_minus_k1'):+.6f}" if group[0]["historical_test_k2_minus_k1"] is not None else "未评分"
            lines.append(f"| {s} 第 {epoch} 轮 | {m('beta'):.6f} | {m('gate_linear_bias_mean'):.6f} | "
                         f"{m('gate_linear_weight_rms'):.6f} | {m('validation_k2_minus_k1'):+.6f} | {held} |")
        lines += ["", "gate 的线性层初始化为零权重和 −4.0 偏置，β 初值为 0.1。单步推理直接走一遍主模型，"
                  "无需执行额外一轮的 gate 与 β 运算。训练进入双步后，gate、β 与 LoRA 同时更新，因此这些数值描述随训练发生的变化，无法单独归因。",
                  "", "历史测试在课程第 2、10 轮留有评分，第 3 轮只有 validation 结果。"
                  "新确认集仅使用预先固定的第 10 轮权重。按种子可查明细及 checkpoint SHA-256。"
                  "[最优轮次](validation-best.tsv) · [课程切换与对照组](switch.tsv)", ""]
        (directory/"REPORT.md").write_text("\n".join(lines))
        evidence = dict(source=str(source), source_sha256=sha(source), best_validation_configurations=len(best),
                        checkpoint_measurements=len(diagnostic),
                        output_sha256={f.name:sha(f) for f in sorted(directory.iterdir())})
        (directory/"audit.json").write_text(json.dumps(evidence, indent=2)+"\n")
        for f in directory.iterdir():
            os.replace(f, OUT/f.name)
    print(f"{len(best)} validation optima and {len(diagnostic)} checkpoint measurements")


if __name__ == "__main__":
    main()
