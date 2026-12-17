"""Freeze the score-free v04 search universe. Only verified rows can later enter the homology graph."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("runs/improve-v04")
SCALE = OUT/"scale"
WORK = SCALE/"work"
POOL = WORK/"candidates"
AREA = WORK/"prealign"
INPUT = AREA/"inputs"
BUDGET = "d7a19cd8973e0a27d093c0ed99791e1d0834dca642cd55400fe120d4b652ee65"
SAMPLE = "54a2bb6962271ccaa14292104302d43c4fb7d7583435efa55b0a526aebb6f567"
SPLIT = "a10d9fac6ad820800d40adb33b2a8b51c122af144acda7d5f5280894ebf3b135"
BINARY = Path("tools/MMseqs2-20-ae60e/mmseqs/bin/mmseqs")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def check_inputs():
    audit = read(INPUT/"inventory.json")
    require(audit["source"]["budget"] == BUDGET and audit["source"]["summary"] == SAMPLE
            and audit["source"]["splitter"] == SPLIT and audit["source"]["mmseqs"] == sha(BINARY)
            and sha("scripts/split-homology.py") == SPLIT and sha(SCALE/"budget.json") == BUDGET
            and sha(POOL/"summary.json") == SAMPLE and sha(OUT/"blind/freeze.json") == audit["source"]["blind"]
            and sha(OUT/"blind/acceptance.json") == audit["source"]["acceptance"], "Changed search dependencies")
    require(set(audit["outputs"]) == {"protected.fasta","pool.fasta","excluded.tsv"}
            and all(sha(INPUT/name) == pin for name,pin in audit["outputs"].items()), "Changed search input")
    return audit


def inspect_row(r, seq, protected_ids, protected_hashes, fixed):
    key = r["cluster"]
    require(key == "UniRef90_"+r["candidate_accession"] and len(seq) == int(r["length"])
            and digest(seq) == r["sequence_sha256"], "Mismatched candidate identity, length or SHA-256")
    by_id = key in protected_ids or r["candidate_accession"] in protected_ids
    by_hash = r["sequence_sha256"] in protected_hashes
    if key in fixed:
        require(fixed[key] == seq and not (by_id or by_hash), "Original train conflicts with a protected sample")
    return "both" if by_id and by_hash else "id" if by_id else "hash" if by_hash else ""


def prepare():
    require(__debug__, "Do not disable the project integrity checks")
    require(sha(SCALE/"budget.json") == BUDGET and sha(POOL/"summary.json") == SAMPLE, "Unpinned inputs")
    budget, sample = read(SCALE/"budget.json"), read(POOL/"summary.json")
    lock, acceptance = read(OUT/"blind/freeze.json"), read(OUT/"blind/acceptance.json")
    require(sha(OUT/"blind/freeze.json") == budget["blind_freeze_sha256"] == acceptance["freeze_sha256"]
            and sha(OUT/"blind/acceptance.json") == budget["blind_acceptance_sha256"]
            and acceptance["exact_overlaps"] == acceptance["final_cross_hits"] == 0 and acceptance["no_model_scoring"]
            and sha(OUT/"blind/splits/test.fasta") == lock["fasta_sha256"]
            and sha(OUT/"blind/splits/manifest.tsv") == lock["manifest_sha256"]
            and lock["validation_sha256"] == budget["validation_sha256"]
            and sha(BINARY) == lock["mmseqs_sha256"] and sha("scripts/split-homology.py") == SPLIT
            and sha("scripts/build-v04-blind.py") == lock["builder_sha256"], "Protected inventory changed")
    require(sample["release"] == "2026_04" and sample["compressed_sha256"] == budget["source_sha256"]
            and sample["target"] == budget["pool_target"] == 1600000
            and all(sha(POOL/name) == pin for name,pin in sample["output_sha256"].items()), "Sample mismatch")
    b = runpy.run_path("scripts/build-v04-blind.py")
    _, _, refs, _, files, _ = b["inventory"]()
    fixed = refs.pop("expanded_train")
    require(refs.pop("train").items() <= fixed.items() and len(fixed) == 99150
            and sum(map(len,fixed.values())) == 25003178, "Original training set mismatch")
    refs["blind_v04"] = b["B"]["read"](OUT/"blind/splits/test.fasta")
    protected = b["B"]["merged"](refs.values())
    require(len(refs) == 8 and sum(map(len,refs.values())) == len(protected) == 44705,
            "Missing or overlapping protected identifiers")
    ids, hashes = set(protected), set(map(digest,protected.values()))
    ids.update(k.removeprefix("UniRef90_") for k in protected)
    for pilot in ("pilot","pilot96"):
        for row in read(Path("runs/data-audit")/pilot/"rows.json"):
            ids.update((row["cluster"],row["accession"]))
            hashes.add(row["seq_sha256"])
    for p in (b["V"]["OUT"], b["D"]/"blind", OUT/"blind"):
        for r in b["rows"](p/"splits/manifest.tsv"):
            ids.update((r["accession"],r["representative_accession"]))
            hashes.add(r["sha256"])
    original = b["rows"](b["D"]/"expanded/splits/manifest.tsv")
    counts = Counter((r["domain"],r["length_bin"]) for r in original if r["split"] == "train")
    require(len(counts) == 12 and sum(counts.values()) == len(fixed), "Missing original strata")
    for r in original:
        if r["split"] == "validation":
            ids.update((r["accession"],r["representative_accession"]))
            hashes.add(r["sha256"])
    print("Validated signed inputs. Checking all candidate IDs and sequence hashes.",flush=True)
    seqs = b["B"]["read"](POOL/"candidates.fasta")
    require(len(seqs) == sample["target"] and fixed.items() <= seqs.items(), "Missing original rows")
    seen, reject = set(), Counter()
    with tempfile.TemporaryDirectory(dir=AREA) as tmp:
        folder = Path(tmp)/"inputs"
        folder.mkdir()
        with (POOL/"candidates.tsv").open(newline="") as tab, (folder/"excluded.tsv").open("w") as rejected:
            rejected.write("cluster\treason\n")
            for r in csv.DictReader(tab,delimiter="\t"):
                k = r["cluster"]
                require(k not in seen, "Duplicate sample manifest row")
                seen.add(k)
                reason = inspect_row(r,seqs[k],ids,hashes,fixed)
                if reason:
                    rejected.write(k+"\t"+reason+"\n")
                    reject[reason] += 1
                    del seqs[k]
        require(len(seen) == len(seqs)+sum(reject.values()) == 1600000 and fixed.keys() <= seqs.keys()
                and seqs.keys().isdisjoint(protected), "Incomplete exact checks")
        for name,entries in [("protected",protected),("pool",seqs)]:
            b["S"]["write_fasta"](folder/(name+".fasta"),entries,entries)
        inv = dict(source=dict(budget=BUDGET,summary=SAMPLE,splitter=SPLIT,mmseqs=sha(BINARY),
                               blind=budget["blind_freeze_sha256"],acceptance=budget["blind_acceptance_sha256"],
                               script=sha(__file__),upstream=files),
                   outputs={p.name:sha(p) for p in folder.iterdir()}, checked=len(seen), excluded=dict(reject),
                   pool=len(seqs), protected=len(protected), protected_by_set={k:len(v) for k,v in refs.items()},
                   original=len(fixed), cells=[dict(domain=c[0],length_bin=c[1],original=n,added=n*7,total=n*8)
                                               for c,n in sorted(counts.items())],finished=time.time(),
                   usage="Alignment precomputation only. Retain edges only between verified vertices. "
                         "Training selection and the final per-set audit require separate receipts.")
        b["put"](folder/"inventory.json",inv)
        os.rename(folder,INPUT)
    return inv


if __name__ == "__main__":
    os.chdir(ROOT)
    AREA.mkdir(exist_ok=True)
    with (AREA/"inventory.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = check_inputs() if INPUT.exists() else prepare()
        print({k:result[k] for k in ("checked","excluded","pool","protected","original")},flush=True)
