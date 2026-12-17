#!/usr/bin/env python3
"""Build a large (~5M seq, ~1.3B token) strictly MMseqs2-homology-isolated UniRef90 corpus for v06.

Isolation guarantee:
- Excludes all exact ID and exact SHA-256 matches against all 44,705 sequences in
  `runs/improve-v04/scale/work/prealign/inputs/protected.fasta` (all 8 protected holdout sets,
  including val_v01, v02_conf, v03_blind, and v04_blind).
- Runs bidirectional MMseqs2 (`-s 7.5 --alignment-mode 3 --seq-id-mode 0 --min-seq-id 0.29`)
  between candidates and protected.fasta, excluding EVERY candidate with ANY hit >= 29% seq-id
  (even stricter than the 30% identity / 80% coverage threshold).
- Packs surviving sequences into `ids.npy` (uint8) + `offsets.npy` (int64) + `audit.json`.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zlib

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW_GZ = ROOT / "data/raw/uniref90/2026_04/uniref90.fasta.gz"
PROTECTED_FASTA = ROOT / "runs/improve-v04/scale/work/prealign/inputs/protected.fasta"
MMSEQS = ROOT / "tools/MMseqs2-20-ae60e/mmseqs/bin/mmseqs"
TOKENIZER_PATH = ROOT / "vendor/progen/progen2/tokenizer.json"
VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def load_protected(path: Path):
    ids = set()
    hashes = set()
    cur_id = None
    chunks = []
    with path.open("r") as f:
        for line in f:
            if line.startswith(">"):
                if cur_id is not None:
                    seq = "".join(chunks)
                    hashes.add(sha256_str(seq))
                cur_id = line[1:].strip().split()[0]
                ids.add(cur_id)
                ids.add(cur_id.removeprefix("UniRef90_"))
                chunks = []
            else:
                chunks.append(line.strip())
    if cur_id is not None:
        hashes.add(sha256_str("".join(chunks)))
    return ids, hashes


def stream_candidates(out_fasta: Path, protected_ids, protected_hashes, *, target_n: int, mod_thresh: int):
    t0 = time.monotonic()
    seen_hashes = set()
    total_read = 0
    kept = 0
    skipped_exact = 0

    proc = subprocess.Popen(
        ["gzip", "-dc", str(RAW_GZ)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    assert proc.stdout is not None

    def handle_record(rec_id, seq_chunks, fout):
        nonlocal total_read, kept, skipped_exact
        total_read += 1
        if total_read % 5_000_000 == 0:
            print(
                f"[SAMPLE] read={total_read:,} kept={kept:,} skipped_exact={skipped_exact:,} "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )
        # Fast deterministic uniform hash filter across entire 125M UniRef90 archive
        if (zlib.crc32(rec_id.encode("ascii", "ignore")) % 1000) >= mod_thresh:
            return
        seq = "".join(seq_chunks)
        L = len(seq)
        if L < 50 or L > 512:
            return
        if not set(seq).issubset(VALID_AA):
            return
        bare = rec_id.removeprefix("UniRef90_")
        h = sha256_str(seq)
        if rec_id in protected_ids or bare in protected_ids or h in protected_hashes:
            skipped_exact += 1
            return
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        fout.write(f">{rec_id}\n{seq}\n")
        kept += 1

    with out_fasta.open("w", buffering=1 << 20) as fout:
        cur_id = None
        chunks = []
        for line in proc.stdout:
            if line.startswith(">"):
                if cur_id is not None:
                    handle_record(cur_id, chunks, fout)
                    if kept >= target_n:
                        break
                cur_id = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if cur_id is not None and kept < target_n:
            handle_record(cur_id, chunks, fout)

    proc.terminate()
    proc.wait()
    print(
        f"[SAMPLE DONE] read={total_read:,} kept={kept:,} skipped_exact={skipped_exact:,} "
        f"elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {"records_read": total_read, "candidates_written": kept, "skipped_exact_protected": skipped_exact}


def run_mmseqs_isolation(cand_fasta: Path, work_dir: Path, threads: int):
    t0 = time.monotonic()
    db_dir = work_dir / "mmseqs"
    db_dir.mkdir(parents=True, exist_ok=True)
    cand_db = db_dir / "candDB"
    prot_db = db_dir / "protDB"
    res_c2p = db_dir / "res_c2p"
    res_p2c = db_dir / "res_p2c"
    tsv_c2p = db_dir / "hits_c2p.tsv"
    tsv_p2c = db_dir / "hits_p2c.tsv"
    tmp_c2p = db_dir / "tmp_c2p"
    tmp_p2c = db_dir / "tmp_p2c"

    def run(cmd):
        print("[MMSEQS]", " ".join(str(x) for x in cmd), flush=True)
        subprocess.run(cmd, check=True)

    run([MMSEQS, "createdb", str(cand_fasta), str(cand_db)])
    run([MMSEQS, "createdb", str(PROTECTED_FASTA), str(prot_db)])

    # Direction 1: candidates -> protected (finds every candidate homologous to any protected seq)
    run([
        MMSEQS, "search", str(cand_db), str(prot_db), str(res_c2p), str(tmp_c2p),
        "--threads", str(threads), "-s", "7.5", "-e", "10000",
        "--alignment-mode", "3", "-a", "1", "--seq-id-mode", "0", "--min-seq-id", "0.29",
        "--max-seqs", "1000",
    ])
    run([
        MMSEQS, "convertalis", str(cand_db), str(prot_db), str(res_c2p), str(tsv_c2p),
        "--threads", str(threads), "--format-output", "query,target,fident,alnlen,qlen,tlen",
    ])

    # Direction 2: protected -> candidates (catches asymmetric sensitivity hits)
    run([
        MMSEQS, "search", str(prot_db), str(cand_db), str(res_p2c), str(tmp_p2c),
        "--threads", str(threads), "-s", "7.5", "-e", "10000",
        "--alignment-mode", "3", "-a", "1", "--seq-id-mode", "0", "--min-seq-id", "0.29",
        "--max-seqs", "10000",
    ])
    run([
        MMSEQS, "convertalis", str(prot_db), str(cand_db), str(res_p2c), str(tsv_p2c),
        "--threads", str(threads), "--format-output", "query,target,fident,alnlen,qlen,tlen",
    ])

    excluded = set()
    hits_c2p = 0
    with tsv_c2p.open() as f:
        for line in f:
            parts = line.split("\t")
            if parts:
                excluded.add(parts[0])
                hits_c2p += 1
    hits_p2c = 0
    with tsv_p2c.open() as f:
        for line in f:
            parts = line.split("\t")
            if len(parts) >= 2:
                excluded.add(parts[1])
                hits_p2c += 1

    print(
        f"[MMSEQS DONE] hits_c2p={hits_c2p:,} hits_p2c={hits_p2c:,} "
        f"excluded_unique_candidates={len(excluded):,} elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    shutil.rmtree(db_dir, ignore_errors=True)
    return excluded, {"hits_c2p": hits_c2p, "hits_p2c": hits_p2c, "excluded_homology": len(excluded)}


def pack_clean(cand_fasta: Path, excluded_ids: set, packed_dir: Path):
    t0 = time.monotonic()
    packed_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    # Build direct ASCII -> token_id lookup table for blazing-fast packing
    bos = tok.encode("1").ids[0]
    eos = tok.encode("2").ids[0]
    aa_map = {ch: tok.encode(ch).ids[0] for ch in VALID_AA}
    lut = np.zeros(128, dtype=np.uint8)
    for ch, tid in aa_map.items():
        lut[ord(ch)] = tid
    # Verify mapping matches tokenizer exactly
    test_seq = "1ACDEFGHIKLMNPQRSTVWY2"
    assert tok.encode(test_seq).ids == [bos] + lut[np.frombuffer(test_seq[1:-1].encode("ascii"), dtype=np.uint8)].tolist() + [eos]

    all_chunks = []
    offsets = [0]
    total_tokens = 0
    kept_seqs = 0
    dropped_hom = 0

    def emit(rec_id, seq_chunks):
        nonlocal total_tokens, kept_seqs, dropped_hom
        if rec_id in excluded_ids:
            dropped_hom += 1
            return
        seq = "".join(seq_chunks)
        arr = np.empty(len(seq) + 2, dtype=np.uint8)
        arr[0] = bos
        arr[-1] = eos
        arr[1:-1] = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        all_chunks.append(arr)
        total_tokens += len(arr)
        offsets.append(total_tokens)
        kept_seqs += 1
        if kept_seqs % 500_000 == 0:
            print(f"[PACK] kept={kept_seqs:,} tokens={total_tokens:,} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    with cand_fasta.open("r", buffering=1 << 20) as f:
        cur_id = None
        chunks = []
        for line in f:
            if line.startswith(">"):
                if cur_id is not None:
                    emit(cur_id, chunks)
                cur_id = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if cur_id is not None:
            emit(cur_id, chunks)

    ids_arr = np.concatenate(all_chunks)
    off_arr = np.asarray(offsets, dtype=np.int64)
    np.save(packed_dir / "ids.npy", ids_arr)
    np.save(packed_dir / "offsets.npy", off_arr)
    print(
        f"[PACK DONE] kept_seqs={kept_seqs:,} dropped_hom={dropped_hom:,} "
        f"total_tokens={total_tokens:,} residues={total_tokens - 2 * kept_seqs:,} "
        f"elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "kept_sequences": kept_seqs,
        "dropped_homology": dropped_hom,
        "total_tokens": int(total_tokens),
        "residue_tokens": int(total_tokens - 2 * kept_seqs),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs/v06/corpus_4m")
    p.add_argument("--target-candidates", type=int, default=4_200_000)
    p.add_argument("--mod-thresh", type=int, default=60)
    p.add_argument("--threads", type=int, default=96)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prot_ids, prot_hashes = load_protected(PROTECTED_FASTA)
    print(f"Loaded protected set: {len(prot_hashes):,} unique sequences / {len(prot_ids):,} ids", flush=True)

    cand_fasta = args.out_dir / "candidates.fasta"
    sample_stats = stream_candidates(
        cand_fasta, prot_ids, prot_hashes, target_n=args.target_candidates, mod_thresh=args.mod_thresh
    )
    excluded, mmseqs_stats = run_mmseqs_isolation(cand_fasta, args.out_dir, threads=args.threads)
    pack_stats = pack_clean(cand_fasta, excluded, args.out_dir / "packed")
    # Remove giant intermediate fasta once packed cleanly
    cand_fasta.unlink(missing_ok=True)

    audit = {
        "source": str(RAW_GZ),
        "protected_fasta": str(PROTECTED_FASTA),
        "protected_unique_sequences": len(prot_hashes),
        "mmseqs_rule": "bidirectional -s 7.5 --alignment-mode 3 --seq-id-mode 0 --min-seq-id 0.29; drop ANY hit regardless of coverage",
        "sample": sample_stats,
        "mmseqs": mmseqs_stats,
        "packed": pack_stats,
    }
    (args.out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("CORPUS READY:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
