"""Check the trial split against the pinned verification and summarize its composition."""

import argparse
import csv
import hashlib
import itertools
import json
import runpy
import tempfile
from collections import defaultdict
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
splitter = runpy.run_path(str(SCRIPTS / "split-homology.py"))
domain_of = runpy.run_path(str(SCRIPTS / "verify-candidates.py"))["domain"]
SPLITS = tuple(splitter["SPLIT_WEIGHTS"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Counts:
    def __init__(self):
        self.sequences = self.residues = 0
        self.clusters = set()

    def count(self, length, cluster):
        self.sequences += 1
        self.residues += length
        self.clusters.add(cluster)

    def summary(self):
        return dict(sequences=self.sequences, residue_tokens=self.residues, clusters=len(self.clusters))


def read_verified(directory):
    proof = json.loads((directory / "summary.json").read_text())
    path = directory / "verified.tsv"
    if digest(path) != proof["manifest_sha256"]:
        raise ValueError("Verification manifest digest mismatch")
    with path.open() as handle:
        records = {row["cluster"]: row for row in csv.DictReader(handle, delimiter="\t")
                   if row["status"] == "verified"}
    if len(records) != proof["status"]["verified"]:
        raise ValueError("Verified record count mismatch")
    domains = {}
    taxa = {}
    for batch in sorted((directory / "raw").glob("*.tsv")):
        metadata = json.loads(batch.with_suffix(".json").read_text())
        if metadata["release"] != proof["release"] or metadata["sha256"] != digest(batch):
            raise ValueError(f"Raw verification evidence mismatch in {batch}")
        with batch.open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                accession = row["Entry"]
                domains[accession] = domain_of(row)
                taxa[accession] = row["Organism (ID)"]
    for record in records.values():
        if record["taxid"] != taxa.get(record["accession"]):
            raise ValueError(f"Missing or conflicting representative taxonomy for {record['cluster']}")
    return proof, records, domains


def confirm_searches(audit, counts):
    if counts != audit["split_counts"]:
        raise ValueError("Split counts disagree with the MMseqs2 audit")
    rounds = audit["cross_checks"]
    if not rounds or rounds[-1] != {"directed_cross_hits": 0, "new_merges": 0}:
        raise ValueError("Missing clean final cross-split round")
    expected = {f"check-{len(rounds)}-{a}-{b}": (a, b) for a, b in itertools.permutations(SPLITS, 2)}
    searches = [r for r in audit["searches"] if r["search"].startswith(f"check-{len(rounds)}-")]
    if len(searches) != len(expected) or {r["search"] for r in searches} != set(expected):
        raise ValueError("Missing or repeated final search direction")
    for r in searches:
        left, right = expected[r["search"]]
        if (r["qualifying_nonself_rows"] != 0 or r["query_count"] != counts[left]["sequences"]
                or r["target_count"] != counts[right]["sequences"]):
            raise ValueError(f"Cross-split search evidence mismatch for {r['search']}")


def summarize(folder, verification):
    proof, verified, domains = read_verified(verification)
    audit = json.loads((folder / "audit.json").read_text())
    by_split = {s: Counts() for s in SPLITS}
    by_taxon, by_domain, by_length = (defaultdict(Counts) for _ in range(3))
    expected_fasta = {s: {} for s in SPLITS}
    seen_ids, seen_sequences, ownership = set(), set(), {}
    manifest = folder / "manifest.tsv"
    with manifest.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            accession, sha = row["accession"], row["sha256"]
            s, cluster = row["split"], row["cluster_id"]
            length = int(row["length"])
            record = verified.get(accession)
            if not record or int(record["length"]) != length or record["sha256"] != sha:
                raise ValueError(f"Missing or inconsistent verification for {accession}")
            if accession in seen_ids or sha in seen_sequences or s not in by_split:
                raise ValueError(f"Duplicate sequence or invalid split for {accession}")
            if not cluster or ownership.setdefault(cluster, s) != s:
                raise ValueError(f"Empty or shared homology cluster for {accession}")
            seen_ids.add(accession)
            seen_sequences.add(sha)
            expected_fasta[s][accession] = (length, sha)
            domain = domains[record["accession"]]
            length_bin = "50-150" if length <= 150 else "151-300" if length <= 300 else "301-512"
            for bucket in (by_split[s], by_taxon[s, record["taxid"]], by_domain[s, domain],
                           by_length[s, length_bin]):
                bucket.count(length, cluster)

    if len(seen_ids) != audit["retained_records"] or not all(by_split[s].sequences for s in SPLITS):
        raise ValueError("Invalid manifest size or empty split")
    for cluster, s in ownership.items():
        if cluster not in expected_fasta[s]:
            raise ValueError(f"Missing homology representative {cluster}")
    fingerprints = {}
    for s in SPLITS:
        fasta = folder / f"{s}.fasta"
        actual = splitter["read_fasta"](fasta)
        observed = {a: (len(seq), hashlib.sha256(seq.encode()).hexdigest()) for a, seq in actual.items()}
        if observed != expected_fasta[s]:
            raise ValueError(f"{s}.fasta differs from its manifest rows")
        fingerprints[s] = digest(fasta)
    counts = {s: by_split[s].summary() for s in SPLITS}
    confirm_searches(audit, counts)
    by_category = lambda buckets: {s: {k: v.summary() for (part, k), v in sorted(buckets.items())
                                        if part == s} for s in SPLITS}
    return {
        "release": proof["release"], "seed": audit["split_seed"], "split_counts": counts,
        "by_domain": by_category(by_domain), "by_length": by_category(by_length),
        "distinct_taxids": {s: sum(1 for part, _ in by_taxon if part == s) for s in SPLITS},
        "final_cross_searches": 6, "final_directed_cross_hits": 0,
        "audit_rounds": len(audit["cross_checks"]), "search_scope": audit["search_scope"],
        "verified_manifest_sha256": proof["manifest_sha256"], "split_manifest_sha256": digest(manifest),
        "split_audit_sha256": digest(folder / "audit.json"), "split_fasta_sha256": fingerprints,
    }, by_taxon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("split", "verification", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    report, groups = summarize(args.split, args.verification)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        with (stage / "by-taxid.tsv").open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["split", "taxid", "sequences", "residue_tokens", "clusters"])
            for (s, taxid), counts in sorted(groups.items()):
                writer.writerow([s, taxid, counts.sequences, counts.residues, len(counts.clusters)])
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(args.out)
    print(json.dumps(report["split_counts"]))


if __name__ == "__main__":
    main()
