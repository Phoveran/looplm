"""Rebuild paired cluster intervals on v04's fixed-weight validation diagnostic."""
import gzip
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
SCORER = SCRIPT.with_name("v04-fixed-validation.py")
API = runpy.run_path(str(SCORER))
OUT = API["OUT"]
DIGEST = API["digest"]
DEPTHS = (1, 2, 4, 8)
SEEDS = (42, 43, 44)


def interval(values):
    lo, hi = np.quantile(values[1:], [.025, .975])
    return dict(estimate=float(values[0]), ci95_low=float(lo), ci95_high=float(hi))


def compile_report():
    runner, lock, jobs, expected, identity = API["setup"]()
    clusters = sorted({v[0] for v in expected.values()})
    cluster_idx = {c: i for i, c in enumerate(clusters)}
    sizes = np.zeros(len(clusters), dtype=np.int64)
    for cluster, length, _ in expected.values():
        sizes[cluster_idx[cluster]] += length
    names = list(jobs)
    sums = np.zeros((len(clusters), len(names)), dtype=np.float64)
    evidence = {}
    pins = lock["inputs"]
    for col, name in enumerate(names):
        job = jobs[name]
        path = API["result_file"](name)
        score = json.loads(gzip.decompress(path.read_bytes()))
        receipt = score["receipt"]
        nll = API["validate"](score, expected, job)
        cost = receipt["execution"]
        source = job.get("source")
        if (receipt["job"] != job or receipt["identity"] != identity or receipt["nll"] != nll
                or receipt["script_sha256"] != DIGEST(SCORER) or receipt["v03_lock_sha256"] != API["PIN"]
                or receipt["base_sha256"] != pins[job["base"] + "/pytorch_model.bin"]
                or receipt["adapter_sha256"] != pins.get(job["adapter"])
                or receipt["config_sha256"] != pins[job["config"]]
                or receipt["model_sha256"] != pins["progen_loop/model.py"]
                or receipt["scorer_sha256"] != pins["scripts/final-eval-v03.py"]
                or receipt["tokenizer_sha256"] != pins["vendor/progen/progen2/tokenizer.json"]
                or receipt["source_sha256"] != pins.get(source)):
            raise ValueError(f"Unmatched version, weight or split for {name}")
        if source:
            raw = API["read"](API["check"](source, pins[source]))
            if (raw["sequences"] != score["sequences"] or raw["metrics"] != score["metrics"]
                    or cost != dict(kind="verified_v03_reuse", gpu_seconds=0.0)):
                raise ValueError(f"Cached scores differ for {name}")
        elif (cost["kind"] != "new_forward_only" or cost["tf32"] or "A800" not in cost["gpu"]
              or not cost["gpu_seconds"] >= cost["scoring_seconds"] > 0):
            raise ValueError(f"Unexpected runtime for {name}")
        for record in score["sequences"]:
            sums[cluster_idx[record["cluster_id"]], col] += record["loss_sum"]
        evidence[name] = dict(file_sha256=DIGEST(path), execution=cost, source=source,
                              old_nll=job["old_nll"], nll=nll, epoch=job.get("epoch"),
                              new_minus_old=nll-job["old_nll"] if job["old_nll"] is not None else None)
    rng = np.random.default_rng(42)
    draws = np.empty((2001, len(names)))
    draws[0] = sums.sum(axis=0)/sizes.sum()
    for i in range(1, 2001):
        ix = rng.integers(0, len(sizes), size=len(sizes))
        draws[i] = sums[ix].sum(axis=0)/sizes[ix].sum()
    if not np.isfinite(draws).all():
        raise ValueError("Non-finite NLL")
    series = {n: draws[:, j] for j, n in enumerate(names)}
    for k in DEPTHS:
        series[f"k{k}"] = np.mean([series[f"k{k}-s{s}"] for s in SEEDS], axis=0)
    denom = series["small"] - series["medium"]
    if np.any(denom <= 0):
        raise ValueError("Check denominator before reporting gap recovery")
    results = {}
    for name, values in series.items():
        results[name] = dict(nll=interval(values), ppl=math.exp(values[0]),
                             gap_recovered=interval((series["small"] - values)/denom))
    pairs = [("medium", "small")]
    for suffix in ("", "-s42", "-s43", "-s44"):
        for k in DEPTHS:
            pairs.extend((f"k{k}{suffix}", model) for model in ("small", "medium"))
            pairs.extend((f"k{k}{suffix}", f"k{j}{suffix}") for j in DEPTHS if j < k)
    effects = {f"{a} minus {b}": interval(series[a]-series[b]) for a, b in pairs}
    failures = [API["read"](path) for path in sorted((OUT / "failures").glob("*.json"))]
    seconds = math.fsum(r["execution"]["gpu_seconds"] for r in evidence.values())
    attempts = math.fsum(r["gpu_seconds"] for r in failures)
    report = dict(scope="Original multi-taxon UniRef90 validation, fixed weights only",
                  identity=identity, sequence_count=len(expected), clusters=len(clusters), residues=int(sizes.sum()),
                  bootstrap=dict(unit="paired homology cluster", seed=42, replicates=2000,
                                 fixed_seeds=list(SEEDS), percentiles=[.025, .975]),
                  metrics=results, effects=effects, scores=evidence, failures=failures,
                  gpu_hours=(seconds + attempts)/3600, successful_gpu_seconds=seconds,
                  failed_gpu_seconds=attempts, scorer_sha256=DIGEST(SCORER), report_script_sha256=DIGEST(SCRIPT))
    runner["write_json"](OUT / "results.json", report)
    return report


def render(report):
    def fmt(record, scale=1, digits=6):
        a, b, c = (record[k]*scale for k in ("estimate", "ci95_low", "ci95_high"))
        return f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]"

    rows = report["metrics"]
    effects = report["effects"]
    best = min(DEPTHS, key=lambda k: rows[f"k{k}"]["nll"]["estimate"])
    lines = ["# v04 原验证集固定权重诊断", "",
             f"对 v03 双步训练的同一批权重，四种推理深度中，三种子平均 residue NLL 最低的是 **k_eval={best}**。"
             "本次只改变推理时第 5–6 层一共执行几遍。未经四步或八步训练的权重，不能用来判断专门训练成这些深度后的效果。", "",
             "沿用完整多类群 UniRef90 项目验证集，共 2,479 条序列、2,045 个同源簇和 619,581 个残基。"
             "逐条核对 accession、簇、长度和序列 SHA-256。模型读取真实前缀并预测下一个氨基酸，采用 FP32 完整词表计算，排除 EOS 和 padding。"
             "三个 seed 固定使用 v03 选中的第 10、9、10 个验证点。全程未更新模型、生成序列或读取新盲测集。", "",
             "| 固定模型 | residue NLL [95% 区间] | PPL | 追回比例 % [95% 区间] |",
             "|---|---:|---:|---:|"]
    for name in ("small", "medium", "k1", "k2", "k4", "k8"):
        row = rows[name]
        lines.append(f"| {name} | {fmt(row['nll'])} | {row['ppl']:.4f} | {fmt(row['gap_recovered'],100,2)} |")
    lines += ["", "## 同一权重增加循环的影响", "",
              "下表用后一种深度的 NLL 减去前一种深度的 NLL。负值表示多运行几遍后平均预测损失下降。", "",
              "| 对照 | ΔNLL [95% 区间] |", "|---|---:|"]
    for a, b in ((2, 1), (4, 2), (8, 2), (8, 4)):
        lines.append(f"| k={a} 减 k={b} | {fmt(effects[f'k{a} minus k{b}'])} |")
    lines += ["", "每次按相同的同源簇索引对所有模型配对重抽，再按残基数加权。固定三个训练 seed，在每次重抽内对三个 NLL 取均值，"
              "PPL 取平均 NLL 的指数。追回比例为 (small − Loop) / (small − medium)。使用随机种子 42，重抽 2,000 次，取 2.5% 与 97.5% 分位数。"
              "区间反映验证簇的抽样变化。原验证集已用于挑选 checkpoint，这些结果只用于诊断，不能代替 v04 独立训练和盲测。", "",
              "## 逐项评分与历史核对", "",
              "| 名称 | 验证点 | 本次 NLL | 已发布 NLL | 差值 | 来源 | GPU 秒 |",
              "|---|---:|---:|---:|---:|---|---:|"]
    for key in ("small", "medium", *[f"k{k}-s{s}" for k in DEPTHS for s in SEEDS]):
        r = report["scores"][key]
        e = r["execution"]
        old = f"{r['old_nll']:.9f}" if r["old_nll"] is not None else "—"
        diff = f"{r['new_minus_old']:+.2e}" if r["new_minus_old"] is not None else "—"
        source = f"{e['host']} GPU {e['device']}" if not r["source"] else "v03 核验复用"
        lines.append(f"| [{key}](scores/{key}.json.gz) | {r['epoch'] or '—'} | {r['nll']:.9f} | {old} | {diff} | {source} | {e['gpu_seconds']:.2f} |")
    lines += ["", f"11 项重新评分，3 项复用已冻结的 v03 原始记录。计入锁定设备后的初始化、加载和评分，总计 **{report['gpu_hours']:.6f} GPU 小时**。"
              "dgx4 上的一次 small 任务因设备锁已占用而在申请 GPU 前退出，随后在 dgx3 完成。"
              "每项的 GPU UUID、输入和权重指纹以及逐序列损失均保存在对应原始记录中。", "",
              "[完整配对统计和耗时](results.json) · [评分程序](../../../scripts/v04-fixed-validation.py) · [统计程序](../../../scripts/report-v04-fixed-validation.py)"]
    tmp = OUT / f".REPORT.{os.getpid()}.md"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(OUT / "REPORT.md")


if __name__ == "__main__":
    result = compile_report()
    render(result)
    print((OUT / "REPORT.md").read_text())
    for name in ("REPORT.md", "results.json"):
        print(name, DIGEST(OUT / name))
