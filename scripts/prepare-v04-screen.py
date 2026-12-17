"""Verify the frozen v03 sources once and pack integer IDs for the v04 screen."""
import os
import json
import hashlib
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from tokenizers import Tokenizer
from progen_loop.__main__ import read_split
from progen_loop.distillation import TeacherCache, sha

OUT = Path("runs/improve-v04/screen")
OLD = Path("runs/improve-v03")
UP = Path("vendor/progen/progen2")


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed input file {path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "inputs.json").exists():
        raise FileExistsError("Screening inputs already published")
    checked = {}
    for name, expected in json.loads(Path("runs/improve-v04/execution.json").read_bytes())["prior_input_pins"].items():
        check(name, expected)
        checked[name] = expected
    lock = json.loads((OLD / "final/freeze.json").read_bytes())["inputs"]
    pre = json.loads((OLD / "preflight.json").read_bytes())["code_sha256"]
    for path in [UP / "tokenizer.json", UP / "checkpoints/progen2-small/config.json",
                 UP / "checkpoints/progen2-small/pytorch_model.bin", OLD / "cache/expanded/cache.json",
                 OLD / "configs/expanded-kd-wide.yaml", Path("progen_loop/model.py"),
                 Path("progen_loop/training.py"), Path("progen_loop/metrics.py"),
                 Path("progen_loop/distillation.py"), Path("progen_loop/__main__.py")]:
        expected = lock.get(str(path)) or pre[str(path)]
        check(path, expected)
        checked[str(path)] = expected
    data = OLD / "data/expanded"
    split = data / "splits"
    freeze = json.loads((data / "freeze.json").read_bytes())
    check(split / "manifest.tsv", freeze["manifest_sha256"])
    checked[str(split / "manifest.tsv")] = freeze["manifest_sha256"]
    tok = Tokenizer.from_file(str(UP / "tokenizer.json"))
    counts = {}
    arrays = {}
    for key, n, residues in (("validation", 2479, 619581), ("train", 99150, 25003178)):
        path = split / (key + ".fasta")
        check(path, freeze["fasta_sha256_by_split"][key])
        checked[str(path)] = sha(path)
        records = read_split(split, key, tok)
        ids = np.concatenate([np.asarray(r[2], dtype=np.int32) for r in records])
        offsets = np.cumsum([0] + [len(r[2]) for r in records], dtype=np.int64)
        if len(records) != n or len(ids) != residues + 2*n or int(offsets[-1]) != len(ids):
            raise ValueError(key)
        counts[key] = dict(sequences=n, residues=residues)
        arrays[key] = ids
        arrays[key + "_offsets"] = offsets
    cache = TeacherCache(OLD / "cache/expanded", records, {
        "teacher": "545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2",
        "train_fasta": freeze["fasta_sha256"], "manifest": freeze["manifest_sha256"],
        "tokenizer": checked[str(UP / "tokenizer.json")]})
    if sum(len(a) for a in cache.arrays) != 25003178:
        raise ValueError("Teacher position count")
    tmp = OUT / f"tokens-{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    tmp.replace(OUT / "tokens.npz")
    result = dict(counts=counts, sha256=checked, teacher_cache=cache.identity, teacher_source=cache.source,
                  tokens_sha256=sha(OUT / "tokens.npz"), eos=tok.encode("2").ids[0],
                  teacher_rows=len(cache.rows), verified_at=time.time(), script_sha256=sha(__file__))
    temp = OUT / "inputs.json.partial"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(OUT / "inputs.json")
    print(counts, "teacher sequences", len(cache.rows), "all fingerprints verified")


if __name__ == "__main__":
    main()
