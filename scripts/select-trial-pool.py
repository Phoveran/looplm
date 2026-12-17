"""Select a reproducible trial pool sized for an 80/10/10 homology split."""

import argparse
import csv
import hashlib
import json
import os
import runpy
import tempfile
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(candidates, verification, output, train_residues, seed):
    source = json.loads((candidates / "summary.json").read_text())
    proof = json.loads((verification / "summary.json").read_text())
    if proof["release"] != source["release"] or proof["seed"] != source["seed"]:
        raise ValueError("Incompatible verification and sampling summaries")
    for file, expected in source["output_sha256"].items():
        if digest(candidates / file) != expected:
            raise ValueError(f"Changed input: {file}")
    if digest(verification / "verified.tsv") != proof["manifest_sha256"]:
        raise ValueError("Changed verification manifest")
    if train_residues <= 0 or train_residues * 10 > proof["verified_residues"] * 8:
        raise ValueError("Requested budget outside the verified pool")
    with (verification / "verified.tsv").open() as stream:
        verified = {r["cluster"]: r for r in csv.DictReader(stream, delimiter="\t") if r["status"] == "verified"}
    scripts = Path(__file__).resolve().parent
    split = runpy.run_path(str(scripts / "split-homology.py"))
    verifier = runpy.run_path(str(scripts / "verify-candidates.py"))
    sequences = split["read_fasta"](candidates / "candidates.fasta")
    domains = {}
    raw = verification / "raw"
    for file in sorted(raw.glob("*.tsv")):
        evidence = json.loads(file.with_suffix(".json").read_text())
        if evidence["release"] != proof["release"] or digest(file) != evidence["sha256"]:
            raise ValueError(f"Changed representative evidence: {file.name}")
        with file.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                domains[row["Entry"]] = verifier["domain"](row)
    strata = defaultdict(list)
    for cluster, record in verified.items():
        sequence = sequences[cluster]
        length = len(sequence)
        if length != int(record["length"]) or hashlib.sha256(sequence.encode()).hexdigest() != record["sha256"]:
            raise ValueError(f"Changed representative: {cluster}")
        length_bin = "50-150" if length <= 150 else ("151-300" if length <= 300 else "301-512")
        strata[(domains[record["accession"]], length_bin)].append(cluster)
    total = sum(len(sequences[key]) for key in verified)
    if total != proof["verified_residues"] or len(verified) != proof["status"]["verified"]:
        raise ValueError("Retained counts disagree with verification summary")
    selected, breakdown = [], []
    for (domain, length_bin), ids in sorted(strata.items()):
        ids.sort(key=lambda identifier: (hashlib.sha256(f"trial:{seed}:{identifier}".encode()).digest(), identifier))
        eligible = sum(len(sequences[key]) for key in ids)
        target = eligible * train_residues * 10 / (total * 8)
        count = residues = 0
        for key in ids:
            next_size = residues + len(sequences[key])
            if abs(next_size - target) > abs(residues - target):
                break
            selected.append(key)
            residues = next_size
            count += 1
        breakdown.append({"domain": domain, "length_bin": length_bin, "eligible": len(ids),
                          "eligible_residues": eligible, "selected": count, "selected_residues": residues})
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "pool"
        staged.mkdir()
        fasta = staged / "pool.fasta"
        split["write_fasta"](fasta, sequences, selected)
        report = {"release": proof["release"], "seed": seed, "requested_train_residues": train_residues,
                  "method": "Within each representative domain and length bin, take the closest prefix in seeded SHA-256 order to its proportional residue budget, prior to homology split.",
                  "selected_sequences": len(selected), "selected_residues": sum(len(sequences[k]) for k in selected),
                  "verified_manifest_sha256": proof["manifest_sha256"], "fasta_sha256": digest(fasta),
                  "strata": breakdown}
        (staged / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(staged, output)
    print(report["selected_sequences"], report["selected_residues"], report["fasta_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("verification", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-residues", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.candidates, args.verification, args.output, args.train_residues, args.seed)
