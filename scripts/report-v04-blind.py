"""Write the v04 holdout audit report from cross-checked receipts only."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"runs/improve-v04/blind"


def read(name):
    return json.loads((BASE/name).read_text())


def report():
    freeze, audit = read("freeze.json"), read("audit.json")
    receipt, local, replay = read("acceptance.json"), read("local-acceptance.json"), read("selection-replay.json")
    pin = hashlib.sha256((BASE/"freeze.json").read_bytes()).hexdigest()
    assert pin == receipt["freeze_sha256"] == local["freeze_sha256"] == replay["freeze_sha256"]
    assert receipt["counts"] == local["counts"] == freeze["counts"]
    assert replay["passed"] and receipt["final_cross_hits"] == local["final_cross_hits"] == 0
    assert receipt["final_cross_directions"] == local["final_cross_directions"] == 18
    when = datetime.fromisoformat(freeze["frozen_utc"]).astimezone(timezone(timedelta(hours=8)))
    n = freeze["counts"]
    with (BASE/"splits/manifest.tsv").open() as stream:
        rows = list(csv.DictReader(stream,delimiter="\t"))
    sequences = Counter((r["domain"],r["length_bin"]) for r in rows)
    draw = audit["search_stages"][0]
    final = audit["search_stages"][-1]
    queries = {r["report"]["search"]:r["report"] for r in final["records"]}
    lines = [
        "# v04 新盲测集的冻结与验收", "",
        f"北京时间 {when:%Y-%m-%d %H:%M:%S} 冻结 **{n['clusters']:,} 个同源簇、{n['sequences']:,} 条天然序列**，"
        f"共 {n['residue_tokens']:,} 个真实氨基酸，覆盖 {receipt['representative_taxids']:,} 个代表序列 TaxID。"
        "本次只构建独立评估名单，没有对盲测序列运行模型。"
        "正式评估前须先锁定所有候选、单步对照、checkpoint 和统计规则。", "",
        "## 怎样选出独立样本", "",
        f"复用 UniRef90 2026_04 已有的 220,000 条候选，其中 {audit['verified_representatives']:,} 条通过代表序列核验。"
        f"按 UniRef90 标识、代表 accession 和序列 SHA-256 排除历史成员后，剩 {audit['exact_unseen']:,} 条。"
        f"再合并六份历史比对中记录的直接和间接同源关系，得到 {audit['prior_eligible_clusters']:,} 个初步可选簇。"
        "这些簇中尚有未经完整双向比对的成员，仍需逐项复查。", "",
        f"按类群和长度分为 12 档，在各档内先按固定 seed 14304 的哈希顺序取 18,000 个完整簇，"
        f"共 {replay['stages'][0]['panel_sequences']:,} 条序列。第一轮有 {draw['rejected_sequences']:,} 条与历史样本达到同源阈值，相关簇整体排除。"
        f"最终从 {audit['eligible_clusters']:,} 个合格簇中用 seed 4304 抽取 8,000 个。"
        "两次抽样均按各档可选簇的比例分配名额，余数较大的档优先获得剩余名额。没有按功能或模型得分筛选。", "",
        "## 各档实际数量", "",
        "簇按簇内标识排序最靠前的成员归档。序列按各自的类群和长度统计，因此同一簇的成员可能落在不同档。", "",
        "| 类群 | 长度（氨基酸） | 可选簇 | 入选簇 | 入选序列 |", "|---|---:|---:|---:|---:|",
    ]
    names = {"Archaea":"古菌","Bacteria":"细菌","Eukaryota":"真核生物","outside_three_or_unknown":"其他或未知"}
    for row in sorted(audit["strata"],key=lambda r:(r["domain"],int(r["length_bin"].split("-")[0]))):
        domain,bin_name = row["domain"],row["length_bin"]
        lines.append(f"| {names[domain]} | {bin_name} | {row['eligible_clusters']:,} | "
                     f"{row['selected_clusters']:,} | {sequences[domain,bin_name]:,} |")
    lines += [
        "", "## 与旧数据的隔离检查", "",
        "使用 MMseqs2 20-ae60e。两条序列的比对区域中相同氨基酸占比至少为 30%，且比对区域在两条序列中各自覆盖至少 80%，即视为命中。"
        "只要簇内有一个成员命中历史数据，整个簇都会被排除。反向搜索能补充单向搜索可能遗漏的匹配。", "",
        f"首轮后共完成 {len(audit['search_stages'])-1} 轮实际名单复查。最终落盘 FASTA 与末轮比对输入的 SHA-256 一致。"
        f"内部自比对检出的 {receipt['final_self_edges']:,} 条非自身匹配均在同一簇内，下面 18 个跨集合方向均无达标匹配。", "",
        "| 保护集合 | 序列数 | 新盲测 → 旧集合 | 旧集合 → 新盲测 |", "|---|---:|---:|---:|",
    ]
    labels = {"train":"原训练集","expanded_train":"v03 扩展训练集（含原训练集）","validation":"共用验证集",
              "test":"历史 test","pilot":"早期 pilot（含未保留记录）","confirmation_v02":"v02 确认集",
              "blind_v03":"v03 已评分盲测","gfp_assay":"GFP 实验序列","fixed_examples":"固定评分与校验样本"}
    for key,label in labels.items():
        lines.append(f"| {label} | {audit['reference_counts'][key]:,} | "
                     f"{queries['to-'+key]['qualifying_nonself_rows']} | {queries['from-'+key]['qualifying_nonself_rows']} |")
    lines += [
        "", "这些检查覆盖本项目已有数据。MMseqs2 使用启发式搜索，零命中仅表明本次检索未发现达到设定阈值的关系。"
        "无法确定官方 ProGen 预训练是否见过其中某条序列或其同源序列。", "",
        "## 复算和指纹", "",
        f"{receipt['host']} 独立检查共享端历史来源、两向搜索收据和最终文件。{replay['host']} 另用图遍历重建同源簇，"
        f"重算两轮抽样规则和全部 {n['sequences']:,} 条序列的簇标签。本机再按落盘清单复核文件、精确重叠、配额和末轮结果。"
        "原验证集继续使用相同的 2,479 条序列和簇标签。", "",
        f"- 冻结记录 SHA-256 为 `{pin}`。",
        f"- 盲测清单 SHA-256 为 `{freeze['manifest_sha256']}`。",
        f"- 盲测 FASTA SHA-256 为 `{freeze['fasta_sha256']}`。",
        f"- 原验证集 FASTA SHA-256 为 `{freeze['validation_sha256']}`。", "",
        "[冻结清单](freeze.json) · [比对审计](audit.json) · [共享端验收](acceptance.json) · "
        "[分簇与抽样复算](selection-replay.json) · [本机验收](local-acceptance.json)",
    ]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    (BASE/"REPORT.md").write_text(report())
