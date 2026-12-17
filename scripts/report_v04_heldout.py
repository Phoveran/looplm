"""Render the verified v04 fixed-panel quality and cost tables."""
import json
import math
from pathlib import Path
from statistics import mean

from v04_fixed_panel import OUT, PIN, digest, registration


def read(path):
    return json.loads(path.read_bytes())


def estimate(x, pct=False):
    if x["estimate"] is None:
        return "分母不支持解释"
    scale = 100 if pct else 1
    fmt = ".2f" if pct else ".6f"
    unit = "%" if pct else ""
    point = f"{x['estimate']*scale:{fmt}}{unit}"
    if x["ci95"] is None:
        return point + "（区间未定义）"
    low,high = x["ci95"]
    return f"{point} [{low*scale:{fmt}}{unit}, {high*scale:{fmt}}{unit}]"


def report():
    reg = registration()
    raw = read(OUT/"statistics.json")
    cross = read(OUT/"independent-statistics.json")
    if raw["host"]==cross["host"] or cross["registration"]!=PIN or cross["statistics_sha256"]!=digest(OUT/"statistics.json") or cross["max_abs_difference"]>1e-10:
        raise ValueError("Independent statistics not verified")
    data=raw["statistics"]
    costs=read(OUT/"results/cost.json")
    passed=[read(f) for f in (OUT/"attempts").glob("cost-*.json") if read(f)["status"]=="passed"]
    if (len(passed)!=1 or passed[0]["output_sha256"]!=digest(OUT/"results/cost.json") or costs["registration"]!=PIN
        or costs["device"]!=passed[0]["device"] or "A800" not in costs["gpu"] or set(costs["blocks"])!=set(reg["models"])):
        raise ValueError("Incomplete single-device benchmark")
    timing={}
    for name,blocks in costs["blocks"].items():
        if len(blocks)!=2 or any(v<=0 or not math.isfinite(v) for block in blocks for v in block.values()):
            raise ValueError("Invalid timing block")
        timing[name]={k:(max if k=="peak_allocated_mib" else mean)(b[k] for b in blocks) for k in blocks[0]}
    for group in {r["group"] for r in reg["models"].values() if r["seed"] is not None}:
        members=[timing[n] for n,r in reg["models"].items() if r["group"]==group]
        timing[group]={k:(max if k=="peak_allocated_mib" else mean)(m[k] for m in members) for k in members[0]}
    models=data["models"]
    def answer(row):
        d=row["minus_medium"]
        if d["ci95"][1]<=0:
            return "配对区间支持至少追平 medium"
        if d["estimate"]<=0:
            return "点估计追平 medium，区间跨零"
        return "点估计仍落后 medium"
    labels={"A.loop":"v04 A 冻结骨干，四步","A.same_k1":"A 四步权重改跑单步","A.single":"A 独立单步",
            "B.loop":"v04 B 全骨干，双步","B.same_k1":"B 双步权重改跑单步","B.single":"B 独立单步",
            "v03":"v03 冻结骨干，双步","small":"官方 small","medium":"官方 medium"}
    def line(name):
        r=models[name];return f"| {labels.get(name,name)} | {estimate(r['nll'])} | {r['ppl']:.4f} | {estimate(r['minus_medium'])} | {estimate(r['gap_fraction'],True)} |"
    grouped=["small","medium","v03","A.loop","A.same_k1","A.single","B.loop","B.same_k1","B.single"]
    text=["# ProGen-Loop v04 天然序列独立盲测","",
          f"同一批 8,327 条天然序列覆盖 8,000 个同源簇、1,856,979 个真实残基。主实验 A 的三种子均值追回 small 到 medium 差距的 {estimate(models['A.loop']['gap_fraction'],True)}，{answer(models['A.loop'])}。容量对照 B 对应 {estimate(models['B.loop']['gap_fraction'],True)}，{answer(models['B.loop'])}。","",
          "验证阶段已预选冻结路线的 v03 seed 42 和全骨干路线的 B 循环 seed 42。两份部署候选和 v04 挑战组均在同一次盲测中评分。","",
          "## 天然序列预测","",
          "数值以真实残基数加权。方括号内为双侧 95% 区间。按同源簇配对重抽 2,000 次，三个 seed 在每次重抽内取平均。NLL 和 PPL 越低越好。","",
          "| 模型或三种子组 | residue NLL | PPL | NLL 减 medium | 追回比例 |","|---|---:|---:|---:|---:|"]
    text.extend(line(n) for n in grouped)
    text+=["","## 单份部署候选与逐 seed 结果","","| 权重与推理方式 | residue NLL | PPL | NLL 减 medium | 追回比例 |","|---|---:|---:|---:|---:|"]
    text.extend(line(n) for n in reg["models"] if reg["models"][n]["seed"] is not None)
    text+=["","## 同一权重增加循环与独立单步对照","","差值等于循环模型减去对照，两者对相同盲测簇评分。区间上界低于零表示证据支持循环模型的损失更低。","","| 比较 | 配对 NLL 差及 95% 区间 |","|---|---:|"]
    for name,val in data["contrasts"].items():
        if name.endswith(("same_k1","single")):
            text.append(f"| {name} | {estimate(val)} |")
    text+=["","## 同卡质量与成本","",
           f"在 {costs['host']} 的同一张 {costs['gpu']} 上对固定 128 个前缀 token、16 个后续 token 使用 KV cache 和 BF16 autocast。每个模型按正反顺序测两轮，每轮预热 10 次、计时 30 次。延迟为每轮 16 个 token 的平均单 token 耗时的 p50、p95，再取两轮平均。峰值显存取最大值。设备 UUID 为 `{costs['device']}`。","",
           "| 模型 | PPL | 前缀 token/s | 解码 p50，ms/token | 解码 p95，ms/token | 峰值 MiB |","|---|---:|---:|---:|---:|---:|"]
    for n in dict.fromkeys(grouped+list(reg["deployment"].values())):
        t=timing[n];text.append(f"| {labels.get(n,n)} | {models[n]['ppl']:.4f} | {t['prefill_tokens_per_s']:.0f} | {t['decode_ms_per_token_p50']:.3f} | {t['decode_ms_per_token_p95']:.3f} | {t['peak_allocated_mib']:.1f} |")
    for route in ("A","B"):
        key="decode_ms_per_token_p50"
        loop=timing[route+".loop"][key]
        extra_same=loop-timing[route+".same_k1"][key]
        extra_single=loop-timing[route+".single"][key]
        text+=["",f"{route} 的循环模型相对同权重单步每个 token 的中位耗时差为 {extra_same:+.3f} ms，相对独立单步为 {extra_single:+.3f} ms。"]
    text+=["","## 实际用时与核验",""]
    attempts=[read(f) for f in (OUT/"attempts").glob("*.json")]
    if any("end" not in a for a in attempts):
        raise ValueError("Open device lease")
    hours=sum(a["end"]-a["start"] for a in attempts)/3600
    audit=read(OUT/"cross-machine-audit.json")
    if (audit["registration"]!=PIN or audit["host"]!=cross["host"] or
        audit["statistics_sha256"]!=cross["statistics_sha256"] or
        abs(audit["gpu_seconds"]/3600-hours)>1e-10):
        raise ValueError("Cross-host costs disagree")
    for n, measures in audit["timings"].items():
        if any(abs(value-timing[n][key])>1e-10 for key,value in measures.items()):
            raise ValueError("Cross-host latency mismatch")
    text.append(f"阶段 4 设备实耗 {hours:.5f} / 24 GPU 小时，v04 全程 {147.17762495753874+hours:.5f} / 256 GPU 小时。教师缓存 6.03922 GPU 小时，三种子复核 58.22324 GPU 小时。{cross['host']} 根据冻结清单核对了全部输入与原始分数，并独立重算区间，最大绝对差为 {cross['max_abs_difference']:.3g}。盲测样本与项目训练集按同源簇隔离，与官方模型原预训练样本的逐条重合情况未知。")
    main=reg["deployment"]["A.deployment"]
    secondary=reg["deployment"]["B.deployment"]
    med=timing["medium"]["decode_ms_per_token_p50"]
    text+=["","## 预选部署配置","",
           f"冻结骨干路线保留预选的 {main}，全骨干对照使用 {secondary}。两者在同一张卡上的中位解码速度分别为 medium 的 {med/timing[main]['decode_ms_per_token_p50']:.2f} 倍和 {med/timing[secondary]['decode_ms_per_token_p50']:.2f} 倍。冻结骨干单份部署候选追回 {estimate(models[main]['gap_fraction'],True)}，全骨干单份候选追回 {estimate(models[secondary]['gap_fraction'],True)}。",
           "","[开盲前登记](registration.json) · [全部点估计和配对区间](statistics.json) · [跨机核验逐项差值](cross-machine-audit.json) · [同卡测速原始记录](results/cost.json)"]
    path=OUT/"REPORT.md"
    content="\n".join(text)+"\n"
    if path.exists() and path.read_text()!=content:
        raise ValueError("Conflicting final report")
    if not path.exists():
        with path.open("x") as f:f.write(content)
    print(path,hours)


if __name__=="__main__":
    report()

