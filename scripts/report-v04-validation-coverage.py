"""Describe taxon and length coverage of the previously scored project validation split."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "runs/improve-v03/data/expanded"
OUT = ROOT / "runs/improve-v04/fixed-validation"


def main():
    p = OLD / "splits/manifest.tsv"
    freeze = OLD / "freeze.json"
    if hashlib.sha256(freeze.read_bytes()).hexdigest() != "5aa22c7ea7974bcd8ace306e795f19507e1b535d89a6c64556cbace6d9751a20":
        raise ValueError("Changed manifest reference")
    if hashlib.sha256(p.read_bytes()).hexdigest() != json.loads(freeze.read_bytes())["manifest_sha256"]:
        raise ValueError("Changed manifest")
    with p.open() as stream:
        layout = {r["accession"]: r for r in csv.DictReader(stream, delimiter="\t") if r["split"] == "validation"}
    if len(layout) != 2479 or sum(int(r["length"]) for r in layout.values()) != 619581:
        raise ValueError("Unexpected validation set")
    panels = {}
    for name in ["small", "medium", *(f"k2-s{s}" for s in (42,43,44))]:
        with gzip.open(OUT / "scores" / (name + ".json.gz")) as stream:
            rows = json.load(stream)["sequences"]
        if len(rows) != len(layout) or {r["accession"] for r in rows} != set(layout):
            raise ValueError("Missing validation records")
        if any((r["cluster_id"], r["residues"]) != (layout[r["accession"]]["cluster_id"],
               int(layout[r["accession"]]["length"])) for r in rows):
            raise ValueError("Sequence pairing failure")
        panels[name] = {r["accession"]: r["loss_sum"] for r in rows}
    cells = defaultdict(list)
    for key, row in layout.items():
        for field in ("domain", "length_bin"):
            cells[field, row[field]].append(key)
    lines = ["# 原验证集包含哪些天然蛋白", "",
             "下表以原验证集的真实残基数加权，列出预先已有的 v03 双步模型、small、medium 的 NLL。Loop 对三份固定权重取平均。类群按代表序列的记录归属，长度单位是氨基酸。各组样本量不同，此表只描述验证集覆盖情况。", "",
             "| 分组 | 序列数 | 残基数 | 残基占比 | small NLL | Loop k=2 NLL | medium NLL |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (field, cell), keys in sorted(cells.items()):
        n = sum(int(layout[k]["length"]) for k in keys)
        values = {m:fsum(panel[k] for k in keys)/n for m, panel in panels.items()}
        v = fsum(values[f"k2-s{s}"] for s in (42,43,44))/3
        lines.append(f"| {cell} | {len(keys):,} | {n:,} | {n/619581:.1%} | {values['small']:.5f} | {v:.5f} | {values['medium']:.5f} |")
    lines += ["", "类群与长度是对同一批样本的两种分组，各自加总为 100%。本页未对分组差异做显著性检验。全体配对结果及区间见[原验证集报告](REPORT.md)。"]
    (OUT / "coverage.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
