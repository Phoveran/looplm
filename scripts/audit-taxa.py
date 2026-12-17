"""Collect one UniRef90 metadata row plus total hits per taxon and length stratum."""

import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://rest.uniprot.org"
RELEASE = "2026_04"
ROOT = Path(__file__).resolve().parents[1] / "runs/data-audit/taxa"
RANGES = [(50, 150), (151, 300), (301, 512)]
DOMAINS = {"Bacteria": 2, "Archaea": 2157, "Eukaryota": 2759}


def fetch(path, params, name, ext):
    for attempt in range(3):
        try:
            response = requests.get(BASE + path, params=params, timeout=(9, 45))
            response.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as error:
            if attempt == 2 or (error.response is not None and error.response.status_code in (400, 404)):
                raise
            time.sleep(2 ** attempt)
    release = response.headers.get("X-UniProt-Release")
    if release != RELEASE:
        raise ValueError(f"{name}: expected {RELEASE}, received {release}")
    (ROOT / (name + "." + ext)).write_bytes(response.content)
    (ROOT / (name + ".request.json")).write_text(json.dumps({
        "url": response.url, "release": release, "headers": dict(response.headers),
        "sha256": hashlib.sha256(response.content).hexdigest(),
    }, indent=2))
    return response


def measure(cell):
    label, criterion, lo, hi = cell
    name = f"{label}-{lo}-{hi}"
    params = {
        "query": f"identity:0.9 AND length:[{lo} TO {hi}] AND ({criterion})",
        "format": "tsv", "fields": "id,length,common_taxon,common_taxonid", "size": 1,
    }
    try:
        response = fetch("/uniref/search", params, name, "tsv")
        total = int(response.headers["X-Total-Results"])
        sample = list(csv.DictReader(response.text.splitlines(), delimiter="\t"))
        if len(sample) != min(total, 1):
            raise ValueError("row count disagrees with total")
        return {"domain": label, "length": f"{lo}-{hi}", "raw_hits": total, "sample": sample}
    except (requests.RequestException, ValueError, KeyError) as error:
        return {"domain": label, "length": f"{lo}-{hi}", "error": str(error)}


def summarize(rows):
    panel = {(row["domain"], row["length"]): row for row in rows}
    summary = ["# UniRef90 2026_04 类群与长度盘点", "",
               "| 代表序列长度 | 细菌 | 古菌 | 真核生物 | 三类群以外或缺分类 |",
               "|---|---:|---:|---:|---:|"]
    examples = []
    for lo, hi in RANGES:
        interval = f"{lo}-{hi}"
        group = [panel[name, interval] for name in DOMAINS]
        counts = [row["raw_hits"] for row in group]
        uncovered = panel["outside-three", interval]["raw_hits"]
        summary.append("| " + interval + " | " + " | ".join(f"{n:,}" for n in [*counts, uncovered]) + " |")
        examples.extend(row["sample"][0] for row in group)
    keys = [row["Cluster ID"].split("_", 1)[1] for row in examples]
    response = fetch("/uniprotkb/search", {
        "query": " OR ".join(f"accession:{key}" for key in keys),
        "size": len(set(keys)), "format": "tsv", "fields": "accession,organism_name,organism_id,length",
    }, "first-hit-representatives", "tsv")
    reps = {row["Entry"]: row for row in csv.DictReader(response.text.splitlines(), delimiter="\t")}
    if set(keys) != reps.keys() or any(row["Length"] != reps[key]["Length"] for key, row in zip(keys, examples)):
        raise ValueError("Representative metadata could not be matched to every first hit")
    n_species = len({rep["Organism (ID)"] for rep in reps.values()})
    mismatches = sum(row["Common taxon ID"] != reps[key]["Organism (ID)"] for key, row in zip(keys, examples))
    summary.extend([
        "", "每格以一个返回行读取 X-Total-Results，计数单位为筛选前的 UniRef90 簇。最后一列直接查询三个范围的补集。",
        "分类条件使用 taxonomy_id；长度对应代表序列。上游索引把代表成员的 organismTaxId 和分类谱系加入索引。返回字段 common_taxonid 给出全簇成员的最近共同分类。",
        "", f"九格各取排序首条，代表记录均通过 accession 与长度联查，合计 {n_species} 个不同代表 taxid，其中 {mismatches} 条的共同 taxid 与代表 taxid 不同。默认排序首条存在重复，不能代表真实物种比例。",
        "", "确定训练配额前仍需按可复现抽样估计各格完整性、去重及同源分组后的可用残基数。",
        "", "[UniRef 检索字段](https://rest.uniprot.org/configure/uniref/search-fields) · [UniProt 对共同分类的说明](https://www.uniprot.org/help/fasta-headers)",
        "[代表成员索引字段](https://github.com/ebi-uniprot/uniprot-store/blob/1735a90738a29b24b4ed468f6eb31b13519d3384/spark-indexer/src/main/java/org/uniprot/store/spark/indexer/uniref/converter/UniRefDocumentConverter.java) · [分类谱系索引](https://github.com/ebi-uniprot/uniprot-store/blob/1735a90738a29b24b4ed468f6eb31b13519d3384/spark-indexer/src/main/java/org/uniprot/store/spark/indexer/uniref/mapper/UniRefTaxonomyJoin.java)",
    ])
    (ROOT / "SUMMARY.md").write_text("\n".join(summary) + "\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cells = [(domain, f"taxonomy_id:{tax_id}", lo, hi)
             for lo, hi in RANGES for domain, tax_id in DOMAINS.items()]
    cells.append(("Bacteria-and-Eukaryota", "taxonomy_id:2 AND taxonomy_id:2759", 50, 512))
    for lo, hi in RANGES:
        cells.append(("outside-three", "NOT (taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:2759)", lo, hi))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(measure, cells))
    (ROOT / "counts.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["domain"], row["length"], row.get("raw_hits", row.get("error")), flush=True)
    if any("error" in row for row in rows):
        raise SystemExit(1)
    summarize(rows)


if __name__ == "__main__":
    main()
