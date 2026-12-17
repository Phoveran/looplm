"""Paired retrospective on released v03 sequences. No checkpoint selection."""
import gzip
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np

SCRIPT = Path(__file__).resolve()
SCORER = SCRIPT.with_name("v04-historical-v03-depth.py")
api = runpy.run_path(str(SCORER))
OUT = api["OUT"]
VAL_PIN = "f69d5d2dd9878d1842f6859b888a7d73a32b4c0907f18c7a9076953e8f35cfaa"
DEPTHS, SEEDS = (1, 2, 4, 8), (42, 43, 44)


def interval(x):
    a, b = np.quantile(x[1:], (.025, .975))
    return dict(estimate=float(x[0]), ci95_low=float(a), ci95_high=float(b))


def compile_report():
    data = api["setup"]()
    runner, lock, archive, expected, tasks = data
    val = json.loads(api["checked"](OUT.parent / "fixed-validation/results.json", VAL_PIN).read_bytes())
    clusters = {k: i for i, k in enumerate(sorted({c for c, _ in expected.values()}))}
    names = list(tasks)
    size = np.zeros(len(clusters), dtype=np.int64)
    losses = np.zeros((len(size), len(names)))
    for c, n in expected.values():
        size[clusters[c]] += n
    evidence = {}
    for j, name in enumerate(names):
        path = api["target"](name)
        obj = json.loads(gzip.decompress(path.read_bytes()))
        meta = obj["receipt"]
        cost = obj["execution"]
        if api["receipt"](data, name) != meta or obj["nll"] != api["validate"](obj, expected):
            raise ValueError(f"Receipt or aggregate mismatch for {name}")
        if meta["source"]:
            source = api["checked"](meta["source"], meta["source_sha256"])
            archived = json.loads(source.read_bytes())
            if (any(archived[k] != obj[k] for k in ("metrics", "sequences"))
                    or cost != dict(kind="verified_v03_reuse", gpu_seconds=0.0)):
                raise ValueError(f"Changed archival record for {name}")
        elif (cost["kind"] != "new_forward_only" or cost["precision"] != "FP32; TF32 off"
              or "A800" not in cost["gpu"] or not cost["gpu_seconds"] >= cost["scoring_seconds"] > 0):
            raise ValueError(f"Unrecognized execution for {name}")
        for r in obj["sequences"]:
            losses[clusters[r["cluster_id"]], j] += r["loss_sum"]
        evidence[name] = dict(file_sha256=api["digest"](path), source=meta["source"], execution=cost,
                              nll=obj["nll"], adapter_sha256=meta["adapter_sha256"])
    rng = np.random.default_rng(42)
    draws = np.empty((2001, len(names)))
    draws[0] = losses.sum(axis=0)/size.sum()
    for i in range(1, len(draws)):
        idx = rng.integers(0, len(clusters), size=len(clusters))
        draws[i] = losses[idx].sum(axis=0)/size[idx].sum()
    series = {name: draws[:, j] for j, name in enumerate(names)}
    for k in DEPTHS:
        series[f"k{k}"] = np.mean([series[f"k{k}-s{s}"] for s in SEEDS], axis=0)
    denominator = series["small"] - series["medium"]
    if not np.isfinite(draws).all() or np.any(denominator <= 0):
        raise ValueError("Unstable NLL or denominator")
    metrics = {name: dict(nll=interval(x), ppl=math.exp(x[0]), ppl_ci95=interval(np.exp(x)),
                          gap_recovered=interval((series["small"]-x)/denominator)) for name, x in series.items()}
    keys = {n: row["archived"] for n, row in tasks.items() if row["archived"]}
    keys.update(k1=api["GROUP"]+".k1", k2=api["GROUP"])
    differences = {}
    for label, original in keys.items():
        for endpoint, old_key in (("nll", "measures"), ("gap_recovered", "gap_recovery")):
            old = archive["blind"][old_key][original]
            for part, value in metrics[label][endpoint].items():
                differences[f"{label}/{endpoint}/{part}"] = abs(old[part]-value)
    if max(differences.values()) > 1e-10:
        raise ValueError("Cannot reproduce previously released estimates or intervals")
    pairs = [("medium","small")]
    for suffix in ("", "-s42", "-s43", "-s44"):
        for k in DEPTHS:
            pairs.extend((f"k{k}{suffix}", other) for other in ("small", "medium"))
            pairs.extend((f"k{k}{suffix}", f"k{prev}{suffix}") for prev in DEPTHS if prev < k)
    effects = {f"{a} minus {b}": interval(series[a]-series[b]) for a, b in pairs}
    cross = {}
    for key in ("k2 minus k1", "k4 minus k2", "k8 minus k2", "k8 minus k4"):
        x, y = val["effects"][key], effects[key]
        cross[key] = dict(validation=x, retrospective=y, same_direction=bool(x["estimate"]*y["estimate"] > 0))
    failures = [json.loads(p.read_bytes()) for p in sorted((OUT / "failures").glob("*.json"))]
    seconds = math.fsum(r["execution"]["gpu_seconds"] for r in evidence.values())
    failed = math.fsum(r["gpu_seconds"] for r in failures)
    result = dict(scope="Retrospective on previously scored and published v03 test set only; no selection",
                  source_sha256=api["ARCHIVE"], validation_sha256=VAL_PIN,
                  manifest_sha256=lock["inputs"][str(api["SPLIT"] / "manifest.tsv")],
                  fasta_sha256=lock["inputs"][str(api["SPLIT"] / "test.fasta")],
                  bootstrap=dict(seed=42, replicates=2000, unit="paired homology cluster", percentiles=[.025, .975],
                                 fixed_seeds=list(SEEDS)), clusters=len(clusters), sequence_count=len(expected),
                  residues=int(size.sum()), metrics=metrics, effects=effects, scores=evidence,
                  published_absolute_differences=differences, validation_comparison=cross,
                  failures=failures, failed_gpu_seconds=failed, successful_gpu_seconds=seconds,
                  gpu_hours=(seconds + failed)/3600, scorer_sha256=api["digest"](SCORER),
                  report_script_sha256=api["digest"](SCRIPT))
    runner["write_json"](OUT / "results.json", result)
    return result


def render(r):
    def fmt(x, factor=1, digits=6):
        a, b, c = (x[k]*factor for k in ("estimate", "ci95_low", "ci95_high"))
        return f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]"

    paired = r["validation_comparison"]
    changed = all(x["same_direction"] for x in paired.values())
    conclusion = "四项差值与原验证集方向一致。" if changed else "部分差值与原验证集方向不一致。"
    lines = ["# 已发布 v03 评测集的循环深度回顾", "",
             "固定 v03 双步训练的三份权重，只改变推理期间第 5–6 层运行的总遍数。" + conclusion,
             "本次复用已公开、已评分的 v03 旧评测集，共 2,046 条序列、2,000 个同源簇和 488,481 个残基。"
             "沿用 v03 为 seed 42、43、44 分别选定的第 10、9、10 个验证点。此次未重新选模、训练或生成序列，未读取 v04 新盲测集。", "",
             "| 固定模型 | residue NLL [95% 区间] | PPL [95% 区间] | 追回比例 % [95% 区间] |",
             "|---|---:|---:|---:|"]
    for name in ("small", "medium", "k1", "k2", "k4", "k8"):
        row = r["metrics"][name]
        lines.append(f"| {name} | {fmt(row['nll'])} | {fmt(row['ppl_ci95'],1,3)} | {fmt(row['gap_recovered'],100,2)} |")
    lines += ["", "## 与原验证集的配对差值比较", "",
              "ΔNLL 用前一项减去后一项。正值表示增加循环后损失升高。两个集合各自按簇重抽，未将二者合并或跨集合配对。", "",
              "| 推理深度 | 原验证集 ΔNLL [95% 区间] | v03 旧评测集 ΔNLL [95% 区间] |",
              "|---|---:|---:|"]
    for label, pair in paired.items():
        lines.append(f"| {label.replace(' minus ', ' 减 ')} | {fmt(pair['validation'])} | {fmt(pair['retrospective'])} |")
    lines += ["", "模型在真实序列前缀上做 FP32 前向评分，完整词表归一化，排除 EOS 与 padding。"
              "以同一组同源簇索引配对重抽 2,000 次，随机种子 42。每次按残基数加权，对三个固定 seed 的 NLL 取平均，PPL 为该均值的指数。"
              "追回比例为 (small − Loop) / (small − medium)，区间取 2.5% 和 97.5% 分位数。"
              "这项回顾只能说明现有双步权重改变推理深度后的效果，无法预测专门进行四步或八步训练后的结果。", "",
              "## 已发布记录与本次新增评分", "",
              "| 记录 | NLL | 依据或计算设备 | 新增 GPU 秒 |", "|---|---:|---|---:|"]
    for name in ("small", "medium", *[f"k{k}-s{s}" for k in DEPTHS for s in SEEDS]):
        row = r["scores"][name]
        cost = row["execution"]
        source = "已发布记录核验复用" if row["source"] else f"{cost['host']} GPU {cost['device']}"
        lines.append(f"| [{name}](scores/{name}.json.gz) | {row['nll']:.9f} | {source} | {cost['gpu_seconds']:.2f} |")
    diffs = r["published_absolute_differences"]
    lines += ["", f"8 份已发布的逐序列记录通过 SHA-256 和权重复核。复算历史点估计和区间共 {len(diffs)} 项，"
              f"最大绝对差为 {max(diffs.values()):.3g}。6 项新增评分含初始化、加载和计算，合计 **{r['gpu_hours']:.6f} GPU 小时**。", "",
              "[完整配对统计与指纹](results.json) · [原验证集](../fixed-validation/REPORT.md) · "
              "[v03 已发布报告](../../improve-v03/final/REPORT.md) · [评分脚本](../../../scripts/v04-historical-v03-depth.py) · "
              "[统计脚本](../../../scripts/report-v04-historical-v03-depth.py)"]
    tmp = OUT / f".report.{os.getpid()}.md"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(OUT / "REPORT.md")


if __name__ == "__main__":
    report = compile_report()
    render(report)
    print((OUT / "REPORT.md").read_text())
    for filename in ("results.json", "REPORT.md"):
        print(filename, api["digest"](OUT / filename))
