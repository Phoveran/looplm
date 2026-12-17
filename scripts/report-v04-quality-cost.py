"""Join the historical-validation scores to the same-device latency measurements."""
from hashlib import sha256
from math import exp, fsum, isclose, isfinite
from pathlib import Path
from statistics import mean
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v04"
HIST = ROOT / "runs/improve-v03/final/freeze.json"
PANEL = {"small", "medium"} | {f"k{k}-s{s}" for k in (1, 2, 4, 8) for s in (42, 43, 44)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def main():
    cost = load(OUT / "fixed-inference-cost/cost.json")
    hist_hash = sha256(HIST.read_bytes()).hexdigest()
    frozen = load(HIST)
    require(cost["plan"]["source_freeze_sha256"] == hist_hash, "v03 fingerprint")
    require((cost["warmup"], cost["repeats"]) == (10, 30), "measurement blocks")
    require(sha256(json.dumps(cost["plan"], sort_keys=True).encode()).hexdigest() == cost["pin"], "cost plan")
    files = {p.name[:-len(".json.gz")]: p for p in (OUT / "fixed-validation/scores").glob("*.json.gz")}
    require(files.keys() == PANEL, "missing or extra validation models")
    nll, ids, depth_costs, rows = {}, None, {}, {}
    for row in cost["plan"]["models"]:
        group = f"k{row['k']}" if row["adapter"] else row["name"]
        key = f"{group}-s{row['seed']}" if row["adapter"] else row["name"]
        raw = load(files[key])
        receipt = raw["receipt"]
        require(receipt["v03_lock_sha256"] == hist_hash, key + " freeze")
        for field in ("k", "seed", "adapter", "config", "base"):
            require(row[field] == receipt["job"][field], key + "/" + field)
        if row["adapter"]:
            require(receipt["adapter_sha256"] == frozen["inputs"][row["adapter"]], key + " adapter")
        require(receipt["base_sha256"] == frozen["inputs"][row["base"] + "/pytorch_model.bin"], key + " base")
        seq = raw["sequences"]
        this_ids = {(r["accession"], r["cluster_id"], r["residues"]) for r in seq}
        require(len(seq) == len(this_ids) == 2479 and len({c for _, c, _ in this_ids}) == 2045, "membership")
        require(ids is None or ids == this_ids, key + " pairing")
        ids = this_ids
        count = sum(r["residues"] for r in seq)
        value = fsum(r["loss_sum"] for r in seq) / count
        require(count == 619581 and isclose(raw["metrics"]["residue_nll"], value, rel_tol=0, abs_tol=1e-9), key + " NLL")
        nll.setdefault(group, []).append(value)
        pair = cost["blocks"][row["name"]]
        require(len(pair) == 2 and all(isfinite(v) and v > 0 for b in pair for v in b.values()), key + " timing")
        result = {m: (max if m == "peak_allocated_mib" else mean)(b[m] for b in pair) for m in pair[0]}
        depth_costs.setdefault(group, []).append(result)
    nll = {k: mean(v) for k, v in nll.items()}
    for k in ("small", "medium", "k1", "k2", "k4", "k8"):
        blocks = depth_costs[k]
        require(len(blocks) == (1 if k in ("small", "medium") else 3), k + " checkpoint count")
        c = {m: (max if m == "peak_allocated_mib" else mean)(b[m] for b in blocks) for m in blocks[0]}
        require(all(isclose(v, cost["groups"][k][m], rel_tol=1e-12) for m, v in c.items()), k + " cost")
        gap = nll["small"] - nll["medium"]
        rows[k] = dict(nll=nll[k], ppl=exp(nll[k]), delta_medium=nll[k] - nll["medium"],
                       gap_recovered=(nll["small"] - nll[k])/gap if gap > 0 else None, **c)
    lines = ["# 固定权重在原验证集的质量与同卡推理成本", "",
             "质量来自原验证集的 2,479 条天然序列、2,045 个同源簇和 619,581 个残基。Loop 的四种深度使用同样的三份 v03 权重，报告三种子的平均 NLL。NLL 越低，模型给真实氨基酸的概率越高。PPL 为平均 NLL 的指数。", "",
             "| 模型 | residue NLL | PPL | 与 medium 的 NLL 差 | 追回差距 | 预填充 token/s | 解码 p50 / p95（ms/token） | 峰值显存 MiB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, r in rows.items():
        label = k if k in ("small", "medium") else "Loop k=" + k[1:]
        recovery = "—" if k in ("small", "medium") or r["gap_recovered"] is None else f"{r['gap_recovered']:.2%}"
        lines.append(f"| {label} | {r['nll']:.6f} | {r['ppl']:.3f} | {r['delta_medium']:+.6f} | {recovery} | {r['prefill_tokens_per_s']:.0f} | {r['decode_ms_per_token_p50']:.2f} / {r['decode_ms_per_token_p95']:.2f} | {r['peak_allocated_mib']:.1f} |")
    lines += ["", f"成本全部在 {cost['host']} 的同一张 {cost['gpu']} 上测量。每次先处理 128 个输入 token，再以 KV cache 处理 16 个预先固定的后续 token。batch 为 1，FP32 权重、BF16 计算。每个模型按正序和反序各测一批，每批预热 10 次、计时 30 次。延迟分位数按每轮 16 个 token 的平均耗时计算，再平均两批和各 seed；峰值显存取最大值。", "",
              "这些 Loop 权重以双步训练，并曾用这份验证集选择 checkpoint。此表检验已有权重改变推理深度的后果，不能据此推断专门训练四步或八步的成绩，也不能用来宣布新盲测追平。", "",
              "[逐模型验证记录](fixed-validation/REPORT.md) · [同卡成本原始记录](fixed-inference-cost/cost.json) · [统计规则](evaluation-protocol.json)"]
    shifts = []
    for key, (first, second) in cost["blocks"].items():
        x, y = first["decode_ms_per_token_p50"], second["decode_ms_per_token_p50"]
        shifts.append((abs(y-x)/((x+y)/2), key, x, y))
    spread, key, first, second = max(shifts)
    lines += ["", f"共享节点的负载可能随时间变化。14 个组合中，两批 p50 相对其均值的最大批间差为 {spread:.1%}（{key}，{first:.2f} 与 {second:.2f} ms/token）。"]
    (OUT / "quality-cost.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
