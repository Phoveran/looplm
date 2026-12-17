"""Independently check published data files using only the Python standard library."""

import argparse
import ast
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/improve-v03/data"
ORIGINAL = ROOT / "runs/data-audit/trial-5m-seed42/splits"
PROTECTED = {"validation", "test", "pilot", "gfp_assay", "fixed_examples", "confirmation_v02"}


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
        return digest.hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def fasta(path):
    result = {}
    key, parts = None, []
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                if key is not None:
                    result[key] = "".join(parts)
                key = line[1:].split()[0]
                assert key not in result, f"Duplicate identifier in {path}: {key}"
                parts = []
            else:
                assert key is not None
                parts.append(line.strip())
    if key is not None:
        result[key] = "".join(parts)
    return result


def checksums(data):
    return {key: hashlib.sha256(seq.encode()).hexdigest() for key, seq in data.items()}


def protect(evidence, orig_manifest, name):
    """Reconstruct every protected FASTA size and every known historical ID/digest."""
    prev = ROOT / "runs/eval-size-v02"
    pilot_dirs = [ROOT / "runs/data-audit" / label for label in ("pilot","pilot96")]
    fixed_code = ROOT / "vendor/progen/progen2/likelihood.py"
    fixed_log = ROOT / "runs/baseline/official-likelihood.log"
    gfp = prev / "fluorescence/sequences.tsv.gz"
    confirmation = prev / "confirmation/splits"
    required = {ORIGINAL / f"{split}.fasta" for split in ("train","validation","test")}
    required.update([ORIGINAL / "manifest.tsv", fixed_code, fixed_log, gfp,
                     confirmation / "manifest.tsv", confirmation / "test.fasta"])
    required.update(d / filename for d in pilot_dirs for filename in ("rows.json","retained.fasta"))
    assert {str(p.relative_to(ROOT)) for p in required} == evidence.keys()
    for path in required:
        assert sha(path) == evidence[str(path.relative_to(ROOT))], path
    groups = {split:{r["accession"] for r in orig_manifest if r["split"] == split}
              for split in ("train","validation","test")}
    for split in groups:
        assert fasta(ORIGINAL / f"{split}.fasta").keys() == groups[split]
    old_rows = orig_manifest + rows(confirmation / "manifest.tsv")
    groups["confirmation_v02"] = set(fasta(confirmation / "test.fasta"))
    assert groups["confirmation_v02"] == {r["accession"] for r in old_rows[len(orig_manifest):]}
    if name == "expanded":
        blind = DATA / "blind/splits"
        blind_rows = rows(blind / "manifest.tsv")
        groups["blind_v03"] = set(fasta(blind / "test.fasta"))
        assert groups["blind_v03"] == {r["accession"] for r in blind_rows}
        old_rows += blind_rows
    ids = {r["accession"] for r in old_rows}
    ids.update(r.get("representative_accession", r["accession"].removeprefix("UniRef90_")) for r in old_rows)
    hashes = {r["sha256"] for r in old_rows}
    groups["pilot"] = set()
    for directory in pilot_dirs:
        retained = fasta(directory / "retained.fasta")
        groups["pilot"].update(retained)
        hashes.update(checksums(retained).values())
        for r in json.loads((directory / "rows.json").read_text()):
            ids.update((r["cluster"],r["accession"]))
            hashes.add(r["seq_sha256"])
    groups["gfp_assay"] = set()
    with gzip.open(gfp,"rt") as stream:
        for line in stream:
            digest, seq = line.rstrip("\n").split("\t")
            assert hashlib.sha256(seq.encode()).hexdigest() == digest
            groups["gfp_assay"].add("gfp_" + digest)
            hashes.add(digest)
    literals = [node.value for node in ast.walk(ast.parse(fixed_code.read_text()))
                if isinstance(node,ast.Constant) and isinstance(node.value,str)]
    examples = {seq for text in literals + fixed_log.read_text().splitlines()
                if re.fullmatch(r"[12]?[ACDEFGHIKLMNPQRSTVWYUX]{50,}[12]?",text)
                for seq in (text.strip("12"),text.strip("12")[::-1])}
    digests = {hashlib.sha256(seq.encode()).hexdigest() for seq in examples}
    groups["fixed_examples"] = {"example_" + digest for digest in digests}
    hashes.update(digests)
    ids.update(k for members in groups.values() for k in members)
    return groups, ids, hashes


def check_directed(query, protected, n, direction):
    sizes = (n,len(protected)) if direction in ("to","forward") else (len(protected),n)
    assert (query["query_count"],query["target_count"]) == sizes, query["search"]


def check_legacy(tag, pairs, query, protected, original, meta, mixed_clusters, n):
    direction = tag.rsplit("-",1)[-1]
    check_directed(query, protected, n, direction)
    assert len(pairs) == query["qualifying_nonself_rows"], tag
    member_index = 0 if direction=="forward" else 1
    for pair in pairs:
        k = pair[member_index]
        assert k in original and pair[1-member_index] in protected, (tag,pair)
        assert meta[k]["cluster_id"] not in mixed_clusters, (tag,meta[k]["cluster_id"])

def verify(name):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertion checks; run without -O.")
    directory, orig_manifest = DATA / name, rows(ORIGINAL / "manifest.tsv")
    lock_path = directory / "freeze.json"
    lock = json.loads(lock_path.read_text())
    aud_path, splits = directory / "audit.json", directory / "splits"
    assert lock["release"] == "2026_04" and lock["seed"] == 4303
    assert sha(aud_path) == lock["audit_sha256"]
    assert sha(splits / "manifest.tsv") == lock["manifest_sha256"]
    assert sha(ROOT / "scripts/build-v03-data.py") == lock["builder_sha256"]
    aud = json.loads(aud_path.read_text())
    evidence = aud["exclusion_sha256"] if name == "blind" else aud["protected_input_sha256"]
    groups, known_ids, known_hashes = protect(evidence, orig_manifest, name)
    manifest = rows(splits / "manifest.tsv")
    meta = {r["accession"]: r for r in manifest}
    assert len(meta) == len(manifest) == len({r["sha256"] for r in manifest})
    assert len(meta) == len({r["representative_accession"] for r in manifest})
    partitions = {part: fasta(splits / f"{part}.fasta") for part in lock["fasta_sha256_by_split"]}
    for partition, data in partitions.items():
        assert sha(splits / f"{partition}.fasta") == lock["fasta_sha256_by_split"][partition]
        assert data.keys() == {k for k, r in meta.items() if r["split"] == partition}
        for key, digest in checksums(data).items():
            row = meta[key]
            assert digest == row["sha256"] and len(data[key]) == int(row["length"])
            lower, upper = map(int, row["length_bin"].split("-"))
            assert lower <= len(data[key]) <= upper
    main = "test" if name == "blind" else "train"
    data = partitions[main]
    assert lock["fasta_sha256"] == lock["fasta_sha256_by_split"][main]
    n = len(data)
    clusters = {meta[k]["cluster_id"] for k in data}
    tokens = sum(map(len, data.values()))
    assert lock["counts"] == dict(sequences=n, residue_tokens=tokens, clusters=len(clusters),
                                  targets_including_eos=tokens+n)
    round_id = f"{aud['rounds']:02}"
    by_tag = {r["search"]: r for r in aud["queries"]}
    labels = PROTECTED | ({"train"} if name == "blind" else {"blind_v03"})
    fresh = data.keys() if name=="blind" else data.keys()-groups["train"]
    assert set(fresh).isdisjoint(known_ids)
    assert {meta[k]["representative_accession"] for k in fresh}.isdisjoint(known_ids)
    assert {meta[k]["sha256"] for k in fresh}.isdisjoint(known_hashes)
    check_directed(by_tag[f"{round_id}-selected-self"],fresh,len(fresh),"to")
    for label in labels:
        for direction in ("to", "from"):
            tag = f"{round_id}-{direction}-{label}"
            check_directed(by_tag[tag],groups[label],len(fresh),direction)
            assert by_tag[tag]["qualifying_nonself_rows"] == 0, tag
    if name == "blind":
        assert len(clusters) == 2000 and partitions.keys() == {"test"}
        assert data.keys().isdisjoint(r["accession"] for r in orig_manifest)
        assert {meta[k]["sha256"] for k in data}.isdisjoint(r["sha256"] for r in orig_manifest)
    else:
        blind_path = DATA / "blind/freeze.json"
        assert datetime.fromisoformat(json.loads(blind_path.read_text())["frozen_utc"]) < datetime.fromisoformat(lock["frozen_utc"])
        assert aud["blind_freeze_sha256"] == sha(blind_path)
        assert aud["expanded_builder_sha256"] == sha(ROOT / "scripts/build-v03-expanded.py")
        assert aud["verification_builder_sha256"] == sha(ROOT / "scripts/verify-v03-sample.py")
        original = {r["accession"]: r for r in orig_manifest if r["split"] == "train"}
        assert original.keys() <= data.keys() and len(original) == 19_830
        assert sum(len(data[k]) for k in original) == 5_013_240
        assert all(meta[k]["sha256"] == r["sha256"] for k,r in original.items())
        assert n == 99_150 and abs(tokens - 25_066_200) <= 125_331
        assert partitions["validation"] == fasta(ORIGINAL / "validation.fasta")
        for row in orig_manifest:
            if row["split"] == "validation":
                assert meta[row["accession"]]["cluster_id"] == row["cluster_id"]
        old_clusters = {}
        for k, r in original.items():
            assert old_clusters.setdefault(r["cluster_id"], meta[k]["cluster_id"]) == meta[k]["cluster_id"]
        blind = rows(DATA / "blind/splits/manifest.tsv")
        for field in ("accession", "representative_accession", "sha256"):
            assert {r[field] for r in manifest}.isdisjoint({r[field] for r in blind})
        def strata(keys):
            return Counter((meta[k]["domain"], meta[k]["length_bin"]) for k in keys)
        assert strata(data) == {cell: 5 * v for cell, v in strata(original).items()}
        final = {r["search"]:r for r in aud["final_queries"]}
        assert final["final-train-self"]["query_count"] == final["final-train-self"]["target_count"] == n
        assert clusters <= data.keys()
        for label in clusters:
            assert meta[label]["cluster_id"] == label
        with_new = {meta[k]["cluster_id"] for k in fresh}
        for label in labels:
            for direction in ("forward", "reverse"):
                tag = f"{label}-{direction}"
                legacy = aud["final_legacy_cross_hits"][tag]
                check_legacy(tag,legacy,final["final-"+tag],groups[label],original,meta,with_new,n)
                if label == "blind_v03":
                    assert not legacy
    print(f"{name} verified: {n:,} sequences, {len(clusters):,} clusters, {tokens:,} residues, SHA-256 {sha(lock_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+", choices=["blind", "expanded"])
    parser.add_argument("--receipt", action="store_true", help="Publish the combined post-freeze acceptance record.")
    args = parser.parse_args()
    if args.receipt and set(args.sets) != {"blind", "expanded"}:
        parser.error("--receipt requires blind and expanded")
    for name in args.sets:
        verify(name)
    if args.receipt:
        receipt = dict(expanded_freeze_sha256=sha(DATA / "expanded/freeze.json"),
                       blind_freeze_sha256=sha(DATA / "blind/freeze.json"),
                       verifier_sha256=sha(Path(__file__)))
        with NamedTemporaryFile("w", dir=DATA, prefix=".accept-", delete=False) as tmp:
            tmp.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        Path(tmp.name).replace(DATA / "expanded.accepted.json")
