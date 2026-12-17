"""Freeze a label-blind confirmation cohort from the project's verified UniRef90 sample."""
import argparse
import csv
import hashlib
import json
import os
import runpy
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SPLITTER = runpy.run_path(str(SCRIPTS / "split-homology.py"))
DOMAIN = runpy.run_path(str(SCRIPTS / "verify-candidates.py"))["domain"]
SOURCE = Path("data/candidates/uniref90-2026_04-seed42")
VERIFIED = Path("runs/data-audit/seed42-40000")
OLD = Path("runs/data-audit/trial-5m-seed42/splits")
OUT = Path("runs/eval-size-v02/confirmation")
BASE_CONFIG = Path("configs/formal-uniref90-v01.yaml")
BINARY = Path("tools/MMseqs2-20-ae60e/mmseqs/bin/mmseqs")
SCHEMES = ("fixed1", "fixed2", "curriculum")
SEEDS = (42, 43, 44)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def length_bin(length):
    return "50-150" if length <= 150 else ("151-300" if length <= 300 else "301-512")


def verified_pool():
    source = load(SOURCE / "summary.json")
    proof = load(VERIFIED / "summary.json")
    assert proof["release"] == source["release"] == "2026_04"
    assert proof["seed"] == source["seed"] == 42 and source["target"] == 40000
    for name, expected in source["output_sha256"].items():
        assert sha(SOURCE / name) == expected
    assert sha(VERIFIED / "verified.tsv") == proof["manifest_sha256"]
    sequences = SPLITTER["read_fasta"](SOURCE / "candidates.fasta")
    domains = {}
    raw_hashes = {}
    for file in sorted((VERIFIED / "raw").glob("*.tsv")):
        evidence = load(file.with_suffix(".json"))
        assert evidence["release"] == proof["release"] and sha(file) == evidence["sha256"]
        raw_hashes[file.name] = evidence["sha256"]
        for row in rows(file):
            domains[row["Entry"]] = DOMAIN(row)
    meta = {}
    for row in rows(VERIFIED / "verified.tsv"):
        if row["status"] == "verified":
            key = row["cluster"]
            seq = sequences[key]
            assert len(seq) == int(row["length"]) and hashlib.sha256(seq.encode()).hexdigest() == row["sha256"]
            row.update(domain=domains[row["accession"]], length_bin=length_bin(len(seq)))
            meta[key] = row
    assert len(meta) == proof["status"]["verified"] and len(sequences) == source["target"]
    return meta, sequences, {"candidate_sha256": source["output_sha256"], "verification": proof,
                             "compressed_release_sha256": source["compressed_sha256"],
                             "uniprot_evidence_digests": raw_hashes}


def historical(meta):
    old_sets = {}
    known_ids, known_hashes = set(), set()
    provenance = {}
    old_manifest = {r["accession"]: r for r in rows(OLD / "manifest.tsv")}
    for split in ("train", "validation", "test"):
        path = OLD / f"{split}.fasta"
        seqs = SPLITTER["read_fasta"](path)
        old_sets[split] = seqs
        assert set(seqs) == {k for k, r in old_manifest.items() if r["split"] == split}
        for key, seq in seqs.items():
            checksum = hashlib.sha256(seq.encode()).hexdigest()
            assert old_manifest[key]["sha256"] == checksum == meta[key]["sha256"]
            known_ids.update((key, meta[key]["accession"]))
            known_hashes.add(checksum)
        provenance[str(path)] = sha(path)
    provenance[str(OLD / "manifest.tsv")] = sha(OLD / "manifest.tsv")
    old_sets["pilot"] = {}
    for name in ("pilot", "pilot96"):
        directory = Path("runs/data-audit") / name
        path = directory / "rows.json"
        provenance[str(path)] = sha(path)
        for row in load(path):
            known_ids.update((row["cluster"], row["accession"]))
            known_hashes.add(row["seq_sha256"])
        path = directory / "retained.fasta"
        provenance[str(path)] = sha(path)
        for key, seq in SPLITTER["read_fasta"](path).items():
            assert key not in old_sets["pilot"] or old_sets["pilot"][key] == seq
            old_sets["pilot"][key] = seq
    return old_sets, known_ids, known_hashes, provenance


def select(groups, meta, seed, target):
    buckets = defaultdict(list)
    for group in groups:
        buckets[(meta[group]["domain"], meta[group]["length_bin"])].append(group)
    count = min(target, len(groups))
    total = len(groups)
    if total == 0:
        raise ValueError("No eligible independent components")
    quotas = {key: len(items) * count // total for key, items in buckets.items()}
    order = sorted(buckets, key=lambda key: (-(len(buckets[key]) * count % total), key))
    for key in order[:count - sum(quotas.values())]:
        quotas[key] += 1
    selected = set()
    counts = []
    for (domain, bin_name), ids in sorted(buckets.items()):
        ids.sort(key=lambda key: (hashlib.sha256(f"confirmation:{seed}:{key}".encode()).digest(), key))
        n = quotas[(domain, bin_name)]
        selected.update(ids[:n])
        counts.append(dict(domain=domain, length_bin=bin_name, eligible_clusters=len(ids), selected_clusters=n))
    assert len(selected) == count
    return selected, counts


def main(threads, workers, target, seed):
    os.chdir(ROOT)
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Confirmation cohort already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    meta, sequences, provenance = verified_pool()
    previous, old_ids, old_hashes, old_files = historical(meta)
    candidates = {key for key, r in meta.items() if not {key, r["accession"]} & old_ids and r["sha256"] not in old_hashes}
    old_union = {}
    for subset in previous.values():
        for key, seq in subset.items():
            assert key not in old_union or old_union[key] == seq
            old_union[key] = seq
    entries = {key: sequences[key] for key in candidates}
    assert set(entries).isdisjoint(old_union)
    entries.update(old_union)
    print(f"Unseen candidates {len(candidates)}; historical sequences {len(old_union)}", flush=True)
    config = yaml.safe_load(BASE_CONFIG.read_text())
    config["split_dir"] = str(OUT / "splits")
    config["filtered_fasta"] = str(OUT / "splits/test.fasta")
    with tempfile.TemporaryDirectory(prefix="confirmation-") as scratch, tempfile.TemporaryDirectory(dir=OUT) as tmp:
        work = Path(scratch)
        stage = Path(tmp)
        splits = stage / "splits"
        splits.mkdir()
        binary = str(BINARY.resolve())
        search = SPLITTER["Search"](binary, entries, work, threads, 0)
        comps = SPLITTER["Components"](candidates)
        excluded = set()

        def run_search(job):
            tag, query, targets = job
            hits = [(q, t) for q, t, _ in search.hits(tag, query, targets)]
            print(f"{tag} finished: {len(hits)} qualifying alignments", flush=True)
            return tag, hits

        def scan(jobs):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(run_search, jobs))

        for tag, hits in scan([("all-unused", candidates, candidates),
                               ("unused-to-history", candidates, old_union),
                               ("history-to-unused", old_union, candidates)]):
            for q, t in hits:
                if tag == "all-unused":
                    comps.merge(q, t)
                else:
                    excluded.add(q if q in candidates else t)
        rounds = []
        while True:
            all_groups = defaultdict(list)
            for key in candidates:
                all_groups[comps.root(key)].append(key)
            blocked = {comps.root(key) for key in excluded}
            groups = {g: members for g, members in all_groups.items() if g not in blocked}
            selected, strata = select(groups, meta, seed, target)
            picked = sorted(key for group in selected for key in groups[group])
            jobs = [("selected-self", picked, picked)]
            for name, subset in previous.items():
                jobs.extend([(f"selected-to-{name}", picked, subset), (f"{name}-to-selected", subset, picked)])
            new_exclusions, merges, cross_hits = set(), 0, 0
            for tag, hits in scan([(f"round{len(rounds) + 1}-{tag}", q, t) for tag, q, t in jobs]):
                if tag.endswith("selected-self"):
                    for q, t in hits:
                        merges += comps.merge(q, t)
                else:
                    cross_hits += len(hits)
                    new_exclusions.update(q if q in candidates else t for q, t in hits)
            rounds.append(dict(cross_hits=cross_hits, additional_component_merges=merges,
                               additional_blocked_members=len(new_exclusions)))
            if not new_exclusions and not merges:
                break
            excluded.update(new_exclusions)

        SPLITTER["write_fasta"](splits / "test.fasta", entries, picked)
        columns = ["accession", "length", "sha256", "cluster_id", "split", "domain", "length_bin", "representative_accession", "taxid"]
        with (splits / "manifest.tsv").open("w") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(columns)
            for key in picked:
                r = meta[key]
                writer.writerow([key, r["length"], r["sha256"], comps.root(key), "test", r["domain"],
                                 r["length_bin"], r["accession"], r["taxid"]])
        counts = defaultdict(list)
        for key in picked:
            counts[(meta[key]["domain"], meta[key]["length_bin"])].append(key)
        residues = sum(len(entries[k]) for k in picked)
        per_stratum = [dict(domain=g[0], length_bin=g[1], sequences=len(ids), clusters=len({comps.root(k) for k in ids}),
                            residues=sum(len(entries[k]) for k in ids)) for g, ids in sorted(counts.items())]
        verified_read = SPLITTER["read_fasta"](splits / "test.fasta")
        assert set(verified_read) == set(picked) == {r["accession"] for r in rows(splits / "manifest.tsv")}
        for r in rows(splits / "manifest.tsv"):
            seq = verified_read[r["accession"]]
            assert r["sha256"] not in old_hashes and r["representative_accession"] not in old_ids and r["accession"] not in old_ids
            assert hashlib.sha256(seq.encode()).hexdigest() == r["sha256"] and len(seq) == int(r["length"])
        (stage / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        summary = dict(sequences=len(picked), clusters=len(selected), residue_tokens=residues,
                       targets_including_eos=residues + len(picked), distinct_taxids=len({meta[k]["taxid"] for k in picked}))
        report = dict(release="2026_04", seed=seed, cluster_target=target, counts=summary, source=provenance,
                      historical_sha256=old_files, historical_counts={k: len(v) for k, v in previous.items()},
                      old_union_records=len(old_union), excluded_by_historical_ids_or_sha256=len(meta) - len(candidates),
                      unused_verified_candidates=len(candidates), all_unused_components=len(all_groups),
                      historical_hit_members=len(excluded), blocked_components=len(blocked),
                      removed_with_whole_components=sum(len(all_groups[g]) for g in blocked),
                      eligible_components=len(groups), eligible_sequences=sum(map(len, groups.values())),
                      cluster_stratum_counts=strata, sequence_stratum_counts=per_stratum, cross_checks=rounds,
                      search_runs=sorted(search.history, key=lambda x: x["search"]),
                      mmseqs_version=subprocess.check_output([binary, "version"], text=True).strip(), mmseqs_sha256=sha(BINARY),
                      method="Use release-verified canonical, non-fragment sequences of lengths 50-512. Remove identifiers or SHA256 matching historical splits and both pilot audit tables. Connect all remaining candidates by qualifying MMseqs2 alignment in either direction. Exclude whole components touching a historical/pilot hit. Allocate component quotas proportional to eligible component counts by domain and length bin of the lexicographically first member, using largest remainder and lexicographic ties. Within each stratum select the lowest SHA256(confirmation:seed:cluster_id), include every member. Recheck selected self and against each historic split and pilot in both directions, excluding/merging and resampling until clean.",
                      identity="identical residues / alignment columns including gaps >= 0.30",
                      coverage="aligned span / sequence length >= 0.80 independently on both query and target",
                      scope="Audit of observed alignments for project training, validation, test and available pilot sequences; MMseqs heuristic and unavailable pretraining membership limit conclusions.")
        dump(stage / "audit.json", report)
        weight_paths = [Path(config["checkpoint"]) / "pytorch_model.bin", Path("assets/checkpoints/progen2-medium/pytorch_model.bin")]
        weight_paths += [Path("runs") / s / str(seed_id) / "checkpoints/epoch-10.pt" for s in SCHEMES for seed_id in SEEDS]
        protocol_paths = [BASE_CONFIG, Path("runs/formal-matrix-v01/plan.json"), Path(config["tokenizer"]),
                          SCRIPTS / "build-confirmation-set.py", SCRIPTS / "split-homology.py", SCRIPTS / "verify-candidates.py"]
        if Path("EVALUATION_PLAN.md").is_file():
            protocol_paths.append(Path("EVALUATION_PLAN.md"))
        freeze = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), counts=summary, seed=seed,
                      config_sha256=sha(stage / "config.yaml"), manifest_sha256=sha(splits / "manifest.tsv"),
                      fasta_sha256=sha(splits / "test.fasta"), audit_sha256=sha(stage / "audit.json"),
                      models_sha256={str(p): sha(p) for p in weight_paths},
                      protocol_inputs_sha256={str(p.relative_to(ROOT) if p.is_absolute() else p): sha(p) for p in protocol_paths},
                      primary="Frozen progen2-medium minus frozen progen2-small forward residue-token-weighted NLL, excluding EOS. Paired bootstrap at homology component level, 2000 replicates, seed 42, two-sided percentile 95% CI. Upper endpoint < 0 supports medium.",
                      fixed_matrix="Frozen small and medium, then 3 schedules x 3 seeds x k_eval 1 and 2 using epoch 10.")
        dump(stage / "freeze.json", freeze)
        for file in ("splits", "config.yaml", "audit.json", "freeze.json"):
            if (OUT / file).exists():
                raise FileExistsError(OUT / file)
            os.rename(stage / file, OUT / file)
        print(json.dumps(freeze["counts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=12, help="per search")
    parser.add_argument("--workers", type=int, default=3, help="simultaneous independent searches")
    parser.add_argument("--clusters", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.threads, args.workers, args.clusters) < 1:
        parser.error("threads, workers and clusters must be positive")
    main(args.threads, args.workers, args.clusters, args.seed)
