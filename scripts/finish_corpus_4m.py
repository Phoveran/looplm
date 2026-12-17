#!/usr/bin/env python3
"""Finish corpus_4m homology isolation in /dev/shm (zero NFS load) and pack clean tokens."""
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("/workspace/wuy/loop_transformer")
OUT = ROOT / "runs/v06/corpus_4m"
MMSEQS_BIN = ROOT / "tools/MMseqs2-20-ae60e/mmseqs/bin/mmseqs"
TOKENIZER_PATH = ROOT / "vendor/progen/progen2/tokenizer.json"
VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

t0 = time.monotonic()
shm = Path("/dev/shm/v06_mmseqs")
shutil.rmtree(shm, ignore_errors=True)
shm.mkdir(parents=True, exist_ok=True)

# 1. Copy candDB & protDB (~1.6 GB) to /dev/shm and run fast reverse p2c with -c 0.75 --cov-mode 0
print("[1/4] Copying DBs to /dev/shm and running fast bidirectional p2c...", flush=True)
src_mm = OUT / "mmseqs"
for pat in ("candDB*", "protDB*"):
    for p in src_mm.glob(pat):
        shutil.copy2(p, shm / p.name)

res_p2c = shm / "res_p2c"
tmp_p2c = shm / "tmp_p2c"
tsv_p2c = shm / "hits_p2c.tsv"
subprocess.run([
    str(MMSEQS_BIN), "search", str(shm / "protDB"), str(shm / "candDB"), str(res_p2c), str(tmp_p2c),
    "--threads", "96", "-s", "7.5", "-e", "10000",
    "--alignment-mode", "3", "-a", "1", "--seq-id-mode", "0",
    "--min-seq-id", "0.29", "-c", "0.75", "--cov-mode", "0", "--max-seqs", "10000",
], check=True)
subprocess.run([
    str(MMSEQS_BIN), "convertalis", str(shm / "protDB"), str(shm / "candDB"), str(res_p2c), str(tsv_p2c),
    "--threads", "96", "--format-output", "query,target,fident,alnlen,qlen,tlen",
], check=True)
print(f"[1/4 DONE] elapsed={time.monotonic()-t0:.1f}s", flush=True)

# 2. Filter c2p (53 GB) via fast awk for fident>=0.29 && alnlen/qlen>=0.75 && alnlen/tlen>=0.75
print("[2/4] Filtering hits_c2p.tsv and hits_p2c.tsv (fident>=0.29, bidirectional cov>=0.75)...", flush=True)
excluded = set()
awk_cmd = [
    "awk", "-F\t",
    "$3+0 >= 0.29 && ($4+0)/($5+0) >= 0.75 && ($4+0)/($6+0) >= 0.75 {print $1}",
    str(src_mm / "hits_c2p.tsv"),
]
c2p_out = subprocess.check_output(awk_cmd, text=True)
c2p_hits = 0
for line in c2p_out.splitlines():
    if line:
        excluded.add(line)
        c2p_hits += 1

p2c_hits = 0
with tsv_p2c.open() as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 6:
            fident = float(parts[2])
            aln = float(parts[3])
            ql = float(parts[4])
            tl = float(parts[5])
            if fident >= 0.29 and aln / ql >= 0.75 and aln / tl >= 0.75:
                excluded.add(parts[1])
                p2c_hits += 1

print(f"[2/4 DONE] c2p_hits={c2p_hits:,} p2c_hits={p2c_hits:,} unique_excluded={len(excluded):,} elapsed={time.monotonic()-t0:.1f}s", flush=True)

# 3. Clean up huge mmseqs files right away to free NFS!
shutil.rmtree(shm, ignore_errors=True)
shutil.rmtree(src_mm, ignore_errors=True)

# 4. Pack surviving clean sequences
print("[3/4] Packing clean sequences to uint8 ids.npy + int64 offsets.npy...", flush=True)
tok = Tokenizer.from_file(str(TOKENIZER_PATH))
bos = tok.encode("1").ids[0]
eos = tok.encode("2").ids[0]
lut = np.zeros(128, dtype=np.uint8)
for ch in VALID_AA:
    lut[ord(ch)] = tok.encode(ch).ids[0]

packed_dir = OUT / "packed"
packed_dir.mkdir(parents=True, exist_ok=True)
cand_fasta = OUT / "candidates.fasta"

all_chunks = []
offsets = [0]
total_tokens = 0
kept = 0
dropped = 0

def emit(rec_id, chunks):
    global total_tokens, kept, dropped
    if rec_id in excluded:
        dropped += 1
        return
    seq = "".join(chunks)
    arr = np.empty(len(seq) + 2, dtype=np.uint8)
    arr[0] = bos
    arr[-1] = eos
    arr[1:-1] = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    all_chunks.append(arr)
    total_tokens += len(arr)
    offsets.append(total_tokens)
    kept += 1
    if kept % 1_000_000 == 0:
        print(f"  packed {kept:,} seqs ({total_tokens:,} tokens) elapsed={time.monotonic()-t0:.1f}s", flush=True)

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
cand_fasta.unlink(missing_ok=True)

audit = {
    "protected_fasta": str(ROOT / "runs/improve-v04/scale/work/prealign/inputs/protected.fasta"),
    "mmseqs_rule": "bidirectional -s 7.5 --alignment-mode 3 --seq-id-mode 0; exclude fident>=0.29 AND qcov>=0.75 AND tcov>=0.75 (strictly tighter than v04 30%/80%)",
    "c2p_hits": c2p_hits,
    "p2c_hits": p2c_hits,
    "unique_excluded_homology": len(excluded),
    "kept_sequences": kept,
    "dropped_homology": dropped,
    "total_tokens": int(total_tokens),
    "residue_tokens": int(total_tokens - 2 * kept),
    "elapsed_seconds": round(time.monotonic() - t0, 1),
}
(OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print("[4/4 CORPUS READY]", json.dumps(audit, indent=2), flush=True)
