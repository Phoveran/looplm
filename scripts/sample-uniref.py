#!/usr/bin/env python3
"""Sample UniRef90 FASTA candidates in one pass using seeded SHA-256 priorities."""

import argparse
import csv
import gzip
import hashlib
import heapq
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

# UniRef REST counts measured on release 2026_04, before candidate filters.
BINS = ((50, 150), (151, 300), (301, 512))
REFERENCE_COUNTS = (26588258, 38967781, 34651403)
AA20 = b"ACDEFGHIKLMNPQRSTVWY"
ACCESSION = re.compile(rb"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[1-9][0-9]*)?")
FASTA_FIELDS = re.compile(rb" TaxID=(\d+) RepID=(\S+)\s*$")


def quotas(target):
    """Allocate all requested slots proportionally by largest remainder."""
    total = sum(REFERENCE_COUNTS)
    divisions = [divmod(target * count, total) for count in REFERENCE_COUNTS]
    result = [q for q, _ in divisions]
    order = sorted(range(len(BINS)), key=lambda i: -divisions[i][1])
    for i in order[:target - sum(result)]:
        result[i] += 1
    return result


class DigestReader:
    """Compute the compressed-file digest while gzip reads it."""
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        return data


def records(handle):
    header = None
    length = 0
    sequence = bytearray()
    for line in handle:
        if line.startswith(b">"):
            if header is not None:
                yield header, length, sequence
            header = line[1:].rstrip()
            length = 0
            sequence = bytearray()
        else:
            residues = line.strip()
            if header is None and residues:
                raise ValueError("Expected a FASTA header before sequence data")
            length += len(residues)
            if length <= 512:
                sequence.extend(residues)
    if header is not None:
        yield header, length, sequence


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample(args):
    out = args.out
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.target <= 0:
        raise ValueError("target must be positive")
    release_note_hash = None
    if args.release_note:
        if not re.search(r"Release:\s*2026_04\b", args.release_note.read_text()):
            raise ValueError("The release note does not identify UniRef 2026_04")
        release_note_hash = digest_file(args.release_note)

    limits = quotas(args.target)
    heaps = [[] for _ in BINS]
    in_bin = [0] * len(BINS)
    eligible = [0] * len(BINS)
    excluded = Counter()
    prefix = hashlib.sha256(b"uniref90-candidates-v1\0" + str(args.seed).encode("ascii") + b"\0")
    started = time.monotonic()
    count = 0
    with args.fasta.open("rb") as source:
        compressed = DigestReader(source)
        with gzip.GzipFile(fileobj=compressed, mode="rb") as fasta:
            for header, length, seq in records(fasta):
                count += 1
                if count % 1_000_000 == 0:
                    print(f"Read {count:,} records in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
                if length < 50 or length > 512:
                    excluded["out_of_length_range"] += 1
                    continue
                index = 0 if length <= 150 else 1 if length <= 300 else 2
                in_bin[index] += 1
                cluster = header.split(None, 1)[0]
                if not cluster.startswith(b"UniRef90_"):
                    raise ValueError(f"Expected UniRef90 identifier, found {cluster!r}")
                accession = cluster[len(b"UniRef90_"):]
                if not ACCESSION.fullmatch(accession):
                    excluded["no_candidate_uniprotkb_accession"] += 1
                    continue
                if seq.translate(None, AA20):
                    excluded["nonstandard_residue"] += 1
                    continue
                fields = FASTA_FIELDS.search(header)
                if fields is None or fields[2].startswith(b"UPI"):
                    excluded["no_kb_representative_header"] += 1
                    continue
                eligible[index] += 1
                if limits[index] == 0:
                    continue
                digest = prefix.copy()
                digest.update(cluster)
                # Higher heap key means a smaller SHA-256. Break collisions by cluster ID.
                key = (-int.from_bytes(digest.digest(), "big"), cluster)
                heap = heaps[index]
                if len(heap) == limits[index] and key <= heap[0][:2]:
                    continue
                entry = (*key, accession, fields[1], fields[2], bytes(seq))
                if len(heap) < limits[index]:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heapreplace(heap, entry)
    source_hash = compressed.digest.hexdigest()
    if args.expected_sha256 and source_hash != args.expected_sha256.lower():
        raise ValueError(f"Compressed FASTA SHA-256 mismatch: {source_hash}")
    if not count:
        raise ValueError("Empty FASTA")

    # Publish the complete inventory as one directory, after reading the gzip trailer.
    with tempfile.TemporaryDirectory(prefix=".uniref-sample-", dir=out.parent) as staging:
        result = Path(staging) / "result"
        result.mkdir()
        with (result / "candidates.tsv").open("w", newline="") as manifest, (result / "candidates.fasta").open("wb") as output:
            writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
            writer.writerow(("length_bin", "cluster", "candidate_accession", "representative_id", "common_taxon_id",
                             "length", "sequence_sha256", "priority_sha256"))
            for index, heap in enumerate(heaps):
                lo, hi = BINS[index]
                for rank, cluster, accession, common_taxon, rep, seq in sorted(heap, reverse=True):
                    output.write(b">" + cluster + b"\n" + seq + b"\n")
                    writer.writerow((f"{lo}-{hi}", cluster.decode(), accession.decode(), rep.decode(),
                                     common_taxon.decode(), len(seq), hashlib.sha256(seq).hexdigest(), f"{-rank:064x}"))
        report = {
            "stage": "candidates pending representative verification, deduplication and homology split",
            "release": "2026_04", "source": args.source or args.fasta.name,
            "release_note_sha256": release_note_hash,
            "compressed_sha256": source_hash, "compressed_bytes": args.fasta.stat().st_size,
            "seed": args.seed, "target": args.target, "records_read": count,
            "design": "lowest SHA-256(seed prefix + cluster ID) per length bin; largest remainder quotas proportional to raw release counts; no taxon balancing",
            "code_sha256": digest_file(Path(__file__)), "excluded": dict(excluded),
            "bins": [
                {"range": list(limits_pair), "quota_basis": REFERENCE_COUNTS[i], "quota": limits[i],
                 "observed": in_bin[i], "eligible": eligible[i], "selected": len(heaps[i])}
                for i, limits_pair in enumerate(BINS)
            ],
            "output_sha256": {p.name: digest_file(p) for p in sorted(result.iterdir())},
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        (result / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(result, out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="2026_04 uniref90.fasta.gz")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--target", type=int, required=True, help="Total candidate slots across length bins")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", help="Provenance URL or archive identifier")
    parser.add_argument("--release-note", type=Path, help="Check the pinned release in a companion release note")
    parser.add_argument("--expected-sha256", help="Check the digest of the compressed bytes")
    print(json.dumps(sample(parser.parse_args())))


if __name__ == "__main__":
    main()
