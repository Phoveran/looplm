"""Cross-check the release-pinned sample against its UniProtKB representatives."""

import argparse
import csv
import hashlib
import json
import os
import runpy
import statistics
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

audit = runpy.run_path(str(Path(__file__).with_name("audit-uniref.py")))
root = Path(__file__).resolve().parents[1]
source = root / "data/candidates/uniref90-2026_04-seed42"
results = root / "runs/data-audit/seed42-40000"
raw = results / "raw"
DOMAINS = {"2": "Bacteria", "2157": "Archaea", "2759": "Eukaryota"}


def domain(row):
    ids = {item.strip().split(" ", 1)[0] for item in row["Taxonomic lineage (Ids)"].split(",")}
    ids.add(row["Organism (ID)"])
    matches = ids.intersection(DOMAINS)
    if len(matches) > 1:
        raise ValueError("Contradictory taxonomic lineage")
    return DOMAINS[matches.pop()] if matches else "outside_three_or_unknown"


def verify_batch(batch, *, offline=False):
    ids = [row["candidate_accession"] for row in batch]
    key = hashlib.sha256(",".join(ids).encode()).hexdigest()
    with (nullcontext(None) if offline else audit["client"]()) as session:
        records = audit["lookup"](session, ids, raw / f"{key}.tsv", cache=True)
    return [(item, records.get(item["candidate_accession"])) for item in batch]


def verify(out, *, offline=False):
    if not offline:
        raw.mkdir(parents=True, exist_ok=True)
    meta = json.loads((source / "summary.json").read_text())
    if meta["release"] != audit["RELEASE"]:
        raise ValueError("Unexpected release")
    for name, expected in meta["output_sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {name}")
    with (source / "candidates.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != meta["target"]:
        raise ValueError("Sample size differs from the requested candidate count")
    counts, taxa, tokens = Counter(), Counter(), Counter()
    group_counts, group_residues = Counter(), Counter()
    by_length = Counter()
    first = {}
    groups = [rows[i:i+96] for i in range(0, len(rows), 96)]
    with ThreadPoolExecutor(max_workers=3) as pool, (out / "verified.tsv.part").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["cluster", "accession", "taxid", "length", "sha256", "status", "duplicate_of"])
        for index, batch in enumerate(pool.map(partial(verify_batch, offline=offline), groups), 1):
            for item, row in batch:
                checksum = item["sequence_sha256"]
                taxid = row["Organism (ID)"] if row else ""
                if not row or not taxid:
                    status = "unverified"
                elif row["Entry Name"] != item["representative_id"]:
                    status = "id_mismatch"
                elif row["Length"] != item["length"] or hashlib.sha256(row["Sequence"].encode()).hexdigest() != checksum:
                    status = "sequence_mismatch"
                elif row["Fragment"].strip():
                    status = "fragment"
                elif checksum in first:
                    status = "duplicate"
                else:
                    status = "verified"
                    first[checksum] = item["cluster"]
                    taxa[taxid] += 1
                    tokens[item["length_bin"]] += int(item["length"])
                    by_length[item["length_bin"]] += 1
                    label = domain(row)
                    group_counts[label] += 1
                    group_residues[label] += int(item["length"])
                counts[status] += 1
                writer.writerow([item["cluster"], item["candidate_accession"], taxid, item["length"], checksum,
                                 status, first[checksum] if status == "duplicate" else ""])
            if not offline and (index % 10 == 0 or index == 1):
                print(index, "/", len(groups), dict(counts), flush=True)
    os.replace(out / "verified.tsv.part", out / "verified.tsv")
    report = {"release": meta["release"], "seed": meta["seed"], "input_records": len(rows),
              "status": dict(counts), "distinct_retained_taxids": len(taxa),
              "residues_by_bin": dict(tokens), "verified_residues": sum(tokens.values()),
              "maximum_sequences_per_taxid": max(taxa.values(), default=0),
              "manifest_sha256": hashlib.sha256((out / "verified.tsv").read_bytes()).hexdigest()}
    audit["write_json"](out / "summary.tmp", report)
    os.replace(out / "summary.tmp", out / "summary.json")
    return report, {"batches": len(groups), "records_by_bin": dict(by_length),
                    "records_by_domain": dict(group_counts), "residues_by_domain": dict(group_residues)}


def replay(repeats=3):
    expected = json.loads((results / "summary.json").read_text())
    manifest = results / "verified.tsv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected["manifest_sha256"]:
        raise ValueError("Original verification manifest digest mismatch")
    timings, breakdown = [], None
    for _ in range(repeats):
        with tempfile.TemporaryDirectory(dir=results) as work:
            started = time.perf_counter()
            report, current = verify(Path(work), offline=True)
            if report != expected or (breakdown is not None and current != breakdown):
                raise ValueError("Replayed results differ from the original or a previous repeat")
            if (Path(work) / "verified.tsv").read_bytes() != manifest.read_bytes():
                raise ValueError("Manifest differs from the original")
            timings.append(time.perf_counter() - started)
            breakdown = current
    return {**breakdown, "manifest_sha256": expected["manifest_sha256"],
            "network": "disabled", "identical_manifest_and_summary": True,
            "replay_seconds": timings, "median_seconds": statistics.median(timings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true",
                        help="Recheck cached batches three times offline and compare to the original files.")
    args = parser.parse_args()
    if args.replay:
        report = replay()
        audit["write_json"](results / "replay.tmp", report)
        os.replace(results / "replay.tmp", results / "replay.json")
    else:
        report, _ = verify(results)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
