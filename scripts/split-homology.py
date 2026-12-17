"""Split a filtered protein FASTA by connected components of MMseqs2 alignments."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SPLIT_WEIGHTS = {"train": 8, "validation": 1, "test": 1}
COLUMNS = "query,target,nident,alnlen,qstart,qend,qlen,tstart,tend,tlen"


def read_fasta(path):
    opener = gzip.open if path.suffix == ".gz" else open
    entries = {}
    header = None
    chunks = []
    with opener(path, "rt") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries[header] = "".join(chunks).upper()
                tokens = line[1:].split()
                if not tokens or tokens[0] in entries:
                    raise ValueError(f"Missing or repeated FASTA identifier: {line}")
                header = tokens[0]
                chunks = []
            else:
                if header is None:
                    raise ValueError("Expected FASTA header before sequence")
                chunks.append(line)
    if header is not None:
        entries[header] = "".join(chunks).upper()
    if not entries:
        raise ValueError("Empty FASTA")
    for accession, sequence in entries.items():
        if not 50 <= len(sequence) <= 512 or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError(f"{accession}: expected complete filtered 50–512 residue input")
    return entries


def deduplicate(entries):
    representative = {}
    retained = {}
    aliases = {}
    for accession, sequence in sorted(entries.items()):
        if sequence in representative:
            aliases[accession] = representative[sequence]
        else:
            representative[sequence] = accession
            retained[accession] = sequence
    return retained, aliases


class Components:
    def __init__(self, ids):
        self.parents = {item: item for item in ids}

    def root(self, item):
        while item != self.parents[item]:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def merge(self, first, second):
        low, high = sorted((self.root(first), self.root(second)))
        if low == high:
            return False
        self.parents[high] = low
        return True


def partition(components, seed):
    groups = {}
    for accession in components.parents:
        groups.setdefault(components.root(accession), []).append(accession)
    if len(groups) < 3:
        raise ValueError("At least three independent homology components are needed")
    # Place largest components first. Approximate 80/10/10 by sequence counts.
    def order(cluster):
        return -len(groups[cluster]), hashlib.sha256(f"{seed}:{cluster}".encode()).digest()

    counts = dict.fromkeys(SPLIT_WEIGHTS, 0)
    split = {}
    for index, cluster in enumerate(sorted(groups, key=order)):
        size = len(groups[cluster])
        empty = [name for name in counts if not counts[name]]
        choices = empty if len(groups) - index == len(empty) else list(counts)
        # Increment in normalized squared error when placing this whole group.
        choice = min(choices, key=lambda name: (2 * counts[name] + size) / SPLIT_WEIGHTS[name])
        counts[choice] += size
        for accession in groups[cluster]:
            split[accession] = choice
    return split


def qualifies(nident, alnlen, qstart, qend, qlen, tstart, tend, tlen):
    if not (0 < alnlen and 0 <= nident <= alnlen and
            1 <= qstart <= qend <= qlen and 1 <= tstart <= tend <= tlen):
        raise ValueError("Invalid protein alignment coordinates")
    return (10 * nident >= 3 * alnlen and
            5 * (qend - qstart + 1) >= 4 * qlen and
            5 * (tend - tstart + 1) >= 4 * tlen)


def write_fasta(path, entries, ids, names=None):
    with path.open("w") as stream:
        for accession in sorted(ids):
            name = names[accession] if names else accession
            stream.write(f">{name}\n{entries[accession]}\n")


class Search:
    def __init__(self, binary, entries, work, threads, cap):
        self.binary = binary
        self.entries = entries
        self.work = work
        self.threads = threads
        self.cap = cap
        # MMseqs can interpret pipes in FASTA IDs. Use stable internal IDs.
        self.names = {acc: f"seq{i}" for i, acc in enumerate(sorted(entries))}
        self.original = {name: acc for acc, name in self.names.items()}
        self.history = []

    def hits(self, tag, queries, targets):
        with tempfile.TemporaryDirectory(dir=self.work) as tmp:
            work = Path(tmp)
            query, target = work / "query.fa", work / "target.fa"
            write_fasta(query, self.entries, queries, self.names)
            write_fasta(target, self.entries, targets, self.names)
            max_seqs = min(self.cap or len(targets), len(targets))
            flags = ["--threads", str(self.threads), "-s", "7.5", "-e", "10000",
                     "--max-seqs", str(max_seqs), "--alignment-mode", "3", "-a", "1",
                     "--seq-id-mode", "0", "--min-seq-id", "0.29", "--format-output", COLUMNS]
            result = work / "alignments.tsv"
            command = [self.binary, "easy-search", str(query), str(target),
                       str(result), str(work / "tmp"), *flags]
            with (work / "search.log").open("w+") as log:
                run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if run.returncode:
                    log.seek(0)
                    from collections import deque
                    tail = "".join(deque(log, maxlen=20))
                    raise RuntimeError(f"{tag}: MMseqs exited {run.returncode}\n{tail}")
            report = {"search": tag, "query_count": len(queries), "target_count": len(targets),
                      "flags": flags, "aligned_rows": 0, "qualifying_nonself_rows": 0}
            self.history.append(report)
            with result.open() as stream:
                for fields in csv.reader(stream, delimiter="\t"):
                    report["aligned_rows"] += 1
                    query_id, target_id = (self.original[name] for name in fields[:2])
                    numbers = tuple(map(int, fields[2:]))
                    if numbers[4] != len(self.entries[query_id]) or numbers[7] != len(self.entries[target_id]):
                        raise ValueError("MMseqs alignment lengths differ from the input FASTA")
                    if query_id != target_id and qualifies(*numbers):
                        report["qualifying_nonself_rows"] += 1
                        yield query_id, target_id, numbers


def verified_partition(entries, search, seed, on_merge):
    components = Components(entries)
    for first, second, alignment in search("all", entries, entries):
        if components.merge(first, second):
            on_merge("all", first, second, alignment)
    rounds = []
    while True:
        split = partition(components, seed)
        members = {name: [acc for acc, s in split.items() if s == name] for name in SPLIT_WEIGHTS}
        hit_count = merges = 0
        for left, right in itertools.permutations(SPLIT_WEIGHTS, 2):
            tag = f"check-{len(rounds) + 1}-{left}-{right}"
            for first, second, alignment in search(tag, members[left], members[right]):
                hit_count += 1
                if components.merge(first, second):
                    on_merge(tag, first, second, alignment)
                    merges += 1
        rounds.append({"directed_cross_hits": hit_count, "new_merges": merges})
        if not hit_count:
            return components, split, rounds
        if not merges:
            raise RuntimeError("Cross-split matches found without a component merge")


def run(args):
    binary = shutil.which(args.mmseqs)
    if not binary:
        raise ValueError(f"MMseqs executable unavailable: {args.mmseqs}")
    version = subprocess.check_output([binary, "version"], text=True).strip()
    if args.output.exists():
        raise ValueError(f"Choose a new output directory: {args.output}")
    if args.threads < 1 or args.max_seqs < 0:
        raise ValueError("threads must be positive and max-seqs nonnegative")
    entries, aliases = deduplicate(read_fasta(args.fasta))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        work = Path(temp)
        result = work / "result"
        result.mkdir()
        search = Search(binary, entries, work, args.threads, args.max_seqs)
        with gzip.open(result / "merge-edges.tsv.gz", "wt") as edges:
            edges.write("phase\t" + COLUMNS.replace(",", "\t") + "\n")

            def on_merge(tag, first, second, numbers):
                edges.write("\t".join(map(str, (tag, first, second, *numbers))) + "\n")

            components, split, rounds = verified_partition(entries, search.hits, args.seed, on_merge)
        with (result / "manifest.tsv").open("w") as manifest:
            manifest.write("accession\tlength\tsha256\tcluster_id\tsplit\n")
            for acc, seq in entries.items():
                digest = hashlib.sha256(seq.encode()).hexdigest()
                manifest.write(f"{acc}\t{len(seq)}\t{digest}\t{components.root(acc)}\t{split[acc]}\n")
        with (result / "aliases.tsv").open("w") as file:
            file.write("duplicate_accession\tretained_accession\n")
            for duplicate, retained in aliases.items():
                file.write(f"{duplicate}\t{retained}\n")
        stats = {}
        for name in SPLIT_WEIGHTS:
            members = [acc for acc in entries if split[acc] == name]
            write_fasta(result / f"{name}.fasta", entries, members)
            stats[name] = {"sequences": len(members), "clusters": len({components.root(a) for a in members}),
                           "residue_tokens": sum(len(entries[a]) for a in members)}
        with args.fasta.open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
        audit = {
            "input_sha256": checksum.hexdigest(), "input_records": len(entries) + len(aliases),
            "retained_records": len(entries), "duplicates": len(aliases), "split_seed": args.seed,
            "mmseqs_version": version, "mmseqs_path": binary, "split_counts": stats,
            "searches": search.history, "cross_checks": rounds,
            "identity": "identical residues / alignment columns including gaps >= 0.30",
            "coverage": "inclusive aligned span / sequence length >= 0.80 on both sequences",
            "search_scope": "MMseqs2 heuristic prefilter and local alignments; absence of reported "
                            "cross-split hits is conditional on the recorded search settings.",
        }
        (result / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        os.rename(result, args.output)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-seqs", type=int, default=0,
                        help="Prefilter candidate cap per query (0 uses target set size)")
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")
