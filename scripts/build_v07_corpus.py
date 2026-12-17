#!/usr/bin/env python3
"""Build strictly MMseqs2-homology-isolated UniRef90 corpus shards and dev unseen holdout for v07.

Strictly preserves the v06 isolation standard while strengthening protection to ALSO exclude
`eval_uniref90_unseen.fasta` (2,000 seqs in crc32%1000 in [980, 998]):
- Exact ID and SHA-256 exclusion against `protected_v07.fasta` = `protected.fasta` U `eval_uniref90_unseen.fasta`.
- Bidirectional MMseqs2 in `/dev/shm` (`-s 7.5 --alignment-mode 3 --seq-id-mode 0 --min-seq-id 0.29 -c 0.70 --cov-mode 0`),
  then exact filtering of `fident >= 0.29 AND alnlen/qlen >= 0.75 AND alnlen/tlen >= 0.75`
  (identical to v06 `corpus_4m/audit.json`, strictly tighter than v04 30% / 80%).
- Supports disjoint deterministic hash ranges `[mod_lo, mod_hi)` on `zlib.crc32(rec_id) % 1000`
  so multiple shards build cleanly in parallel across nodes with zero overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import zlib

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW_GZ = ROOT / "data/raw/uniref90/2026_04/uniref90.fasta.gz"
PROTECTED_V04 = ROOT / "runs/improve-v04/scale/work/prealign/inputs/protected.fasta"
UNSEEN_V06 = ROOT / "runs/v06/eval_uniref90_unseen.fasta"
PROTECTED_V07 = ROOT / "runs/v07/protected_v07.fasta"
MMSEQS = ROOT / "tools/MMseqs2-20-ae60e/mmseqs/bin/mmseqs"
TOKENIZER_PATH = ROOT / "vendor/progen/progen2/tokenizer.json"
VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def iter_fasta(path: Path):
    cur_id = None
    chunks: list[str] = []
    with path.open("r", buffering=1 << 20) as f:
        for line in f:
            if line.startswith(">"):
                if cur_id is not None:
                    yield cur_id, "".join(chunks)
                cur_id = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
    if cur_id is not None:
        yield cur_id, "".join(chunks)


def ensure_protected_v07() -> tuple[set[str], set[str]]:
    """Build combined protected_v07.fasta (atomic rename) and return (ids, sha256_hashes)."""
    PROTECTED_V07.parent.mkdir(parents=True, exist_ok=True)
    if not PROTECTED_V07.is_file():
        tmp = PROTECTED_V07.with_suffix(f".tmp.{socket.gethostname()}.{os.getpid()}")
        seen_ids: set[str] = set()
        n_written = 0
        with tmp.open("w", buffering=1 << 20) as fout:
            for src in (PROTECTED_V04, UNSEEN_V06):
                if not src.is_file():
                    raise FileNotFoundError(f"Missing protected source: {src}")
                for rid, seq in iter_fasta(src):
                    if rid in seen_ids or not seq:
                        continue
                    seen_ids.add(rid)
                    fout.write(f">{rid}\n{seq}\n")
                    n_written += 1
        os.replace(tmp, PROTECTED_V07)
        print(f"[PROTECTED] Built {PROTECTED_V07} with {n_written:,} unique IDs", flush=True)

    ids: set[str] = set()
    hashes: set[str] = set()
    for rid, seq in iter_fasta(PROTECTED_V07):
        ids.add(rid)
        ids.add(rid.removeprefix("UniRef90_"))
        hashes.add(sha256_str(seq))
    return ids, hashes


def stream_candidates(
    out_fasta: Path,
    protected_ids: set[str],
    protected_hashes: set[str],
    *,
    mod_lo: int,
    mod_hi: int,
    target_n: int,
) -> dict:
    t0 = time.monotonic()
    seen_hashes: set[str] = set()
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

    def handle_record(rec_id: str, seq_chunks: list[str], fout):
        nonlocal total_read, kept, skipped_exact
        total_read += 1
        if total_read % 10_000_000 == 0:
            print(
                f"[SAMPLE {mod_lo}..{mod_hi}] read={total_read:,} kept={kept:,} "
                f"skipped_exact={skipped_exact:,} elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )
        bucket = zlib.crc32(rec_id.encode("ascii", "ignore")) % 1000
        if bucket < mod_lo or bucket >= mod_hi:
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
        chunks: list[str] = []
        for line in proc.stdout:
            if line.startswith(">"):
                if cur_id is not None:
                    handle_record(cur_id, chunks, fout)
                    if target_n > 0 and kept >= target_n:
                        break
                cur_id = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if cur_id is not None and (target_n <= 0 or kept < target_n):
            handle_record(cur_id, chunks, fout)

    proc.terminate()
    proc.wait()
    print(
        f"[SAMPLE DONE {mod_lo}..{mod_hi}] read={total_read:,} kept={kept:,} "
        f"skipped_exact={skipped_exact:,} elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "mod_lo": mod_lo,
        "mod_hi": mod_hi,
        "records_read": total_read,
        "candidates_written": kept,
        "skipped_exact_protected": skipped_exact,
    }


def run_mmseqs_isolation_shm(cand_fasta: Path, tag: str, threads: int) -> tuple[set[str], dict]:
    """Run bidirectional MMseqs2 entirely in /dev/shm with zero NFS intermediate pressure."""
    t0 = time.monotonic()
    shm = Path(f"/dev/shm/v07_mmseqs_{tag}_{os.getpid()}")
    shutil.rmtree(shm, ignore_errors=True)
    shm.mkdir(parents=True, exist_ok=True)
    try:
        cand_db = shm / "candDB"
        prot_db = shm / "protDB"
        res_c2p = shm / "res_c2p"
        res_p2c = shm / "res_p2c"
        tsv_c2p = shm / "hits_c2p.tsv"
        tsv_p2c = shm / "hits_p2c.tsv"
        tmp_c2p = shm / "tmp_c2p"
        tmp_p2c = shm / "tmp_p2c"

        def run(cmd):
            print(f"[MMSEQS {tag}]", " ".join(str(x) for x in cmd), flush=True)
            subprocess.run(cmd, check=True)

        run([MMSEQS, "createdb", str(cand_fasta), str(cand_db)])
        run([MMSEQS, "createdb", str(PROTECTED_V07), str(prot_db)])

        # Use -c 0.70 --cov-mode 0 (strictly looser than exact alnlen/len >= 0.75) for speed,
        # then filter exact fident >= 0.29 AND alnlen/qlen >= 0.75 AND alnlen/tlen >= 0.75.
        run([
            MMSEQS, "search", str(cand_db), str(prot_db), str(res_c2p), str(tmp_c2p),
            "--threads", str(threads), "-s", "7.5", "-e", "10000",
            "--alignment-mode", "3", "-a", "1", "--seq-id-mode", "0",
            "--min-seq-id", "0.29", "-c", "0.70", "--cov-mode", "0", "--max-seqs", "1000",
        ])
        run([
            MMSEQS, "convertalis", str(cand_db), str(prot_db), str(res_c2p), str(tsv_c2p),
            "--threads", str(threads), "--format-output", "query,target,fident,alnlen,qlen,tlen",
        ])
        shutil.rmtree(tmp_c2p, ignore_errors=True)

        run([
            MMSEQS, "search", str(prot_db), str(cand_db), str(res_p2c), str(tmp_p2c),
            "--threads", str(threads), "-s", "7.5", "-e", "10000",
            "--alignment-mode", "3", "-a", "1", "--seq-id-mode", "0",
            "--min-seq-id", "0.29", "-c", "0.70", "--cov-mode", "0", "--max-seqs", "10000",
        ])
        run([
            MMSEQS, "convertalis", str(prot_db), str(cand_db), str(res_p2c), str(tsv_p2c),
            "--threads", str(threads), "--format-output", "query,target,fident,alnlen,qlen,tlen",
        ])

        excluded: set[str] = set()
        c2p_hits = 0
        with tsv_c2p.open() as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 6:
                    if float(parts[2]) >= 0.29 and float(parts[3]) / float(parts[4]) >= 0.75 and float(parts[3]) / float(parts[5]) >= 0.75:
                        excluded.add(parts[0])
                        c2p_hits += 1

        p2c_hits = 0
        with tsv_p2c.open() as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 6:
                    if float(parts[2]) >= 0.29 and float(parts[3]) / float(parts[4]) >= 0.75 and float(parts[3]) / float(parts[5]) >= 0.75:
                        excluded.add(parts[1])
                        p2c_hits += 1

        elapsed = round(time.monotonic() - t0, 1)
        print(
            f"[MMSEQS DONE {tag}] c2p_hits={c2p_hits:,} p2c_hits={p2c_hits:,} "
            f"unique_excluded={len(excluded):,} elapsed={elapsed}s",
            flush=True,
        )
        return excluded, {
            "c2p_hits": c2p_hits,
            "p2c_hits": p2c_hits,
            "unique_excluded_homology": len(excluded),
            "mmseqs_seconds": elapsed,
        }
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def pack_clean(cand_fasta: Path, excluded_ids: set[str], packed_dir: Path, *, max_keep: int = 0, out_fasta: Path | None = None) -> dict:
    t0 = time.monotonic()
    packed_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    bos = tok.encode("1").ids[0]
    eos = tok.encode("2").ids[0]
    lut = np.zeros(128, dtype=np.uint8)
    for ch in VALID_AA:
        lut[ord(ch)] = tok.encode(ch).ids[0]
    test_seq = "1ACDEFGHIKLMNPQRSTVWY2"
    assert tok.encode(test_seq).ids == [bos] + lut[np.frombuffer(test_seq[1:-1].encode("ascii"), dtype=np.uint8)].tolist() + [eos]

    all_chunks: list[np.ndarray] = []
    offsets = [0]
    total_tokens = 0
    kept = 0
    dropped = 0
    fout = out_fasta.open("w", buffering=1 << 20) if out_fasta is not None else None
    try:
        for rid, seq in iter_fasta(cand_fasta):
            if rid in excluded_ids:
                dropped += 1
                continue
            if max_keep > 0 and kept >= max_keep:
                break
            if fout is not None:
                fout.write(f">{rid}\n{seq}\n")
            arr = np.empty(len(seq) + 2, dtype=np.uint8)
            arr[0] = bos
            arr[-1] = eos
            arr[1:-1] = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
            all_chunks.append(arr)
            total_tokens += len(arr)
            offsets.append(total_tokens)
            kept += 1
            if kept % 1_000_000 == 0:
                print(f"[PACK] kept={kept:,} tokens={total_tokens:,} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    finally:
        if fout is not None:
            fout.close()

    if out_fasta is None:
        ids_arr = np.concatenate(all_chunks)
        off_arr = np.asarray(offsets, dtype=np.int64)
        np.save(packed_dir / "ids.npy", ids_arr)
        np.save(packed_dir / "offsets.npy", off_arr)

    elapsed = round(time.monotonic() - t0, 1)
    print(
        f"[PACK DONE] kept={kept:,} dropped={dropped:,} total_tokens={total_tokens:,} "
        f"residues={total_tokens - 2 * kept:,} elapsed={elapsed}s",
        flush=True,
    )
    return {
        "kept_sequences": kept,
        "dropped_homology": dropped,
        "total_tokens": int(total_tokens),
        "residue_tokens": int(total_tokens - 2 * kept),
        "pack_seconds": elapsed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--mod-lo", type=int, required=True)
    p.add_argument("--mod-hi", type=int, required=True)
    p.add_argument("--target-candidates", type=int, default=4_600_000)
    p.add_argument("--max-keep", type=int, default=0, help="If >0, stop after keeping this many clean sequences.")
    p.add_argument("--emit-fasta", type=Path, default=None, help="If set, emit clean FASTA instead of packed npy.")
    p.add_argument("--threads", type=int, default=64)
    args = p.parse_args()

    # Safety guard: NEVER overlap v06 corpus [0, 60) or v06 unseen eval [980, 1000)
    assert 60 <= args.mod_lo < args.mod_hi <= 980, f"Unsafe hash range [{args.mod_lo}, {args.mod_hi})!"

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prot_ids, prot_hashes = ensure_protected_v07()
    print(f"[{args.tag}] Protected set ready: {len(prot_hashes):,} unique sequences", flush=True)

    cand_fasta = Path(f"/dev/shm/v07_cand_{args.tag}_{os.getpid()}.fasta")
    try:
        sample_stats = stream_candidates(
            cand_fasta,
            prot_ids,
            prot_hashes,
            mod_lo=args.mod_lo,
            mod_hi=args.mod_hi,
            target_n=args.target_candidates,
        )
        excluded, mmseqs_stats = run_mmseqs_isolation_shm(cand_fasta, args.tag, threads=args.threads)
        pack_stats = pack_clean(
            cand_fasta,
            excluded,
            args.out_dir / "packed",
            max_keep=args.max_keep,
            out_fasta=args.emit_fasta,
        )
    finally:
        cand_fasta.unlink(missing_ok=True)

    audit = {
        "tag": args.tag,
        "host": socket.gethostname(),
        "source": str(RAW_GZ),
        "protected_fasta": str(PROTECTED_V07),
        "protected_unique_sequences": len(prot_hashes),
        "mmseqs_rule": "bidirectional -s 7.5 --alignment-mode 3 --seq-id-mode 0; exclude fident>=0.29 AND qcov>=0.75 AND tcov>=0.75 (identical to v06, also protects eval_uniref90_unseen.fasta)",
        "sample": sample_stats,
        "mmseqs": mmseqs_stats,
        "packed": pack_stats,
        "total_elapsed_seconds": round(time.monotonic() - t_all, 1),
    }
    (args.out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[{args.tag} COMPLETE]", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
