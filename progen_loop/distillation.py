"""Frozen full-vocabulary teacher logits indexed by sequence and causal target position."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


class TeacherCache:
    def __init__(self, folder, records=None, source=None):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "cache.json").read_text())
        self.identity = sha(self.folder / "cache.json")
        self.source = meta["source"]
        if source and any(self.source.get(k) != v for k, v in source.items()):
            raise ValueError("Teacher cache source differs from training source")
        self.arrays = []
        self.rows = []
        for index in meta["shards"]:
            header = self.folder / index["file"]
            if sha(header) != index["sha256"]:
                raise ValueError(f"Changed teacher shard header: {header}")
            part = json.loads(header.read_text())
            path = self.folder / part["array"]
            if part["source"] != self.source or sha(path) != part["sha256"]:
                raise ValueError(f"Changed teacher shard: {path}")
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.dtype != np.float32 or values.shape != (part["residues"], meta["vocab"]):
                raise ValueError(f"Invalid teacher logit specification: {path}")
            offset = 0
            shard = len(self.arrays)
            for name, fingerprint, length in part["records"]:
                self.rows.append((name, fingerprint, shard, offset, length))
                offset += length
            if offset != len(values):
                raise ValueError("Teacher logit index is incomplete")
            self.arrays.append(values)
        if len(self.rows) != meta["sequences"]:
            raise ValueError("Teacher sequence count mismatch")
        if records is not None:
            for (name, _, ids), (saved, fingerprint, _, _, length) in zip(records, self.rows, strict=True):
                if name != saved or length != len(ids)-2 or token_sha(ids) != fingerprint:
                    raise ValueError(f"Teacher token sequence or order differs for {name}")

    def __getitem__(self, idx):
        _, _, shard, offset, length = self.rows[idx]
        return self.arrays[shard][offset:offset+length]


def kd_loss_sum(logits, lengths, teacher, temperature):
    """Sum KL over true residue targets. Logit t predicts residue at input index t+1."""
    parts = [row[:length] for row, length in zip(logits, lengths, strict=True)]
    student = torch.cat(parts).float()
    if student.shape != teacher.shape:
        raise ValueError("Teacher and student residue logits have differing shapes")
    return F.kl_div(F.log_softmax(student/temperature, dim=-1),
                    F.softmax(teacher.float()/temperature, dim=-1), reduction="sum")
