"""Audit a bounded UniRef90 pilot, saving release-pinned raw evidence."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

RELEASE = "2026_04"
BASE = "https://rest.uniprot.org"
BINS = ((50, 150), (151, 300), (301, 512))
RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")
FIELDS = "accession,id,organism_id,lineage_ids,fragment,length,sequence"


def client():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.7, status_forcelist=(429, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def fetch(session, path, params, saved, cache):
    metadata = saved.with_suffix(".json")
    if cache and saved.exists() and metadata.exists():
        proof = json.loads(metadata.read_text())
        payload = saved.read_bytes()
        if (proof["release"] == RELEASE and proof["params"] == params and proof["url"].split("?")[0] == BASE + path and
                hashlib.sha256(payload).hexdigest() == proof["sha256"]):
            return payload.decode()
    if session is None:
        raise ValueError(f"Offline verification failed: missing or invalid cache for {saved.name}")
    response = session.get(BASE + path, params=params, timeout=(10, 65))
    response.raise_for_status()
    release = response.headers.get("X-UniProt-Release")
    if release != RELEASE:
        raise ValueError(f"Unexpected UniProt release {release} for {path}")
    payload = response.content
    saved.write_bytes(payload)
    write_json(metadata, {
        "release": release, "params": params, "url": response.url,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "total_results": response.headers.get("X-Total-Results")
    })
    return payload.decode()


def collect_bin(raw, limits, size):
    lo, hi = limits
    with client() as session:
        fasta = fetch(session, "/uniref/search", {
            "query": f"identity:0.9 AND length:[{lo} TO {hi}]",
            "size": size, "format": "fasta",
        }, raw / f"uniref-{lo}-{hi}.fasta", cache=True)
    rows = []
    for entry in fasta.split(">")[1:]:
        header, *lines = entry.splitlines()
        cluster = header.split()[0]
        rep = re.search(r"(?:^| )RepID=(\S+)", header)
        common = re.search(r"(?:^| )TaxID=(\d+)", header)
        sequence = "".join(lines)
        if not rep or not cluster.startswith("UniRef90_") or not lo <= len(sequence) <= hi:
            raise ValueError(f"Unexpected representative header or length: {cluster}")
        rows.append((cluster, rep.group(1), common.group(1) if common else "", sequence, f"{lo}-{hi}"))
    if not rows:
        raise ValueError(f"Empty bin {limits}")
    return rows


def lookup(session, accessions, saved, cache=False):
    text = fetch(session, "/uniprotkb/accessions", {
        "accessions": ",".join(accessions), "fields": FIELDS, "format": "tsv",
    }, saved, cache)
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    return {row["Entry"]: row for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/data-audit/pilot"))
    parser.add_argument("--per-bin", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    out = args.out
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = list(pool.map(lambda limits: collect_bin(raw, limits, args.per_bin), BINS))
    samples = [row for batch in batches for row in batch]
    accessions = sorted({row[0].split("_", 1)[1] for row in samples
                         if not row[0].startswith("UniRef90_UPI")})
    if not accessions:
        raise ValueError("No eligible UniProtKB accessions")
    with client() as session:
        started = time.perf_counter()
        grouped = lookup(session, accessions, raw / "grouped.tsv", cache=not args.benchmark)
        batch_seconds = time.perf_counter() - started
    counts = Counter()
    tokens = Counter()
    taxa = Counter()
    seen = set()
    report = []
    kept = []
    for cluster, rep, common_taxon, sequence, length_bin in samples:
        accession = cluster.split("_", 1)[1]
        row = grouped.get(accession)
        checksum = hashlib.sha256(sequence.encode()).hexdigest()
        if row is None:
            status = "no_verified_uniprotkb_record"
        elif row["Entry Name"] != rep:
            status = "representative_id_mismatch"
        elif row["Sequence"] != sequence or int(row["Length"]) != len(sequence):
            status = "sequence_mismatch"
        elif row["Fragment"].strip():
            status = "fragment"
        elif not set(sequence) <= RESIDUES:
            status = "nonstandard"
        elif checksum in seen:
            status = "duplicate"
        else:
            status = "retained"
            seen.add(checksum)
            kept.append(f">{cluster} {accession}\n{sequence}\n")
            tokens[length_bin] += len(sequence)
            taxa[row["Organism (ID)"]] += 1
        counts[status] += 1
        report.append({
            "cluster": cluster, "rep": rep, "accession": accession, "common_taxon": common_taxon,
            "rep_taxon": row["Organism (ID)"] if row else None,
            "lineage": next((v for k, v in row.items() if "lineage" in k.lower()), "") if row else None,
            "length_bin": length_bin, "length": len(sequence), "seq_sha256": checksum, "status": status,
        })
    (out / "retained.fasta").write_text("".join(kept))
    write_json(out / "rows.json", report)
    summary = {
        "release": RELEASE, "sampling": "first API results within each length bin; convenience pilot",
        "rows": len(samples), "valid_accessions_queried": len(accessions), "status": dict(counts),
        "residues_by_bin": dict(tokens), "retained_residues": sum(tokens.values()),
        "distinct_retained_taxa": len(taxa), "time_to_retained_fasta_s": time.perf_counter() - start,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    if args.benchmark:
        timings = {"serial": [], "batch": []}
        for order in (("serial", "batch"), ("batch", "serial"), ("serial", "batch")):
            for mode in order:
                with client() as session:
                    started = time.perf_counter()
                    if mode == "batch":
                        actual = lookup(session, accessions, raw / "grouped.tsv")
                    else:
                        actual = {}
                        for accession in accessions:
                            actual.update(lookup(session, [accession], raw / f"single-{accession}.tsv"))
                    timings[mode].append(time.perf_counter() - started)
                if actual != grouped:
                    raise AssertionError("Single and grouped lookups returned different records")
        single_seconds = median(timings["serial"])
        batch_seconds = median(timings["batch"])
        summary["lookup_benchmark"] = {
            "single_median_s": single_seconds, "grouped_median_s": batch_seconds, "timings": timings,
            "single_requests": len(accessions), "grouped_requests": 1,
            "ratio": single_seconds / batch_seconds, "all_rows_identical": True,
            "scope": "same accession endpoint and fields, fresh session per mode, three rounds, local cache disabled; upstream cache uncontrolled",
        }
        write_json(out / "summary.json", summary)
        print(json.dumps(summary["lookup_benchmark"]), flush=True)


if __name__ == "__main__":
    main()
