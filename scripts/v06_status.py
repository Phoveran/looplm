#!/usr/bin/env python3
"""Print compact live status table for all v06 runs."""
import json
import pathlib
import sys

root = pathlib.Path("/workspace/wuy/loop_transformer/runs/v06")
prefix = sys.argv[1] if len(sys.argv) > 1 else "r1b-"
for d in sorted(root.glob(f"{prefix}*")):
    if not d.is_dir():
        continue
    vals = []
    vp = d / "validations.jsonl"
    if vp.is_file():
        for line in vp.read_text().splitlines():
            if line.strip():
                vals.append(json.loads(line))
    sp = d / "summary.json"
    done = "DONE" if sp.is_file() else "RUN "
    k1 = ""
    if sp.is_file():
        s = json.loads(sp.read_text())
        sk = s.get("same_weight_k1")
        if sk:
            k1 = (
                f" | same_k1={sk['val_v01']['gap_recovery_pct']:+.2f}%"
                f"/{sk['val_v02_conf']['gap_recovery_pct']:+.2f}%"
            )
    pts = " -> ".join(
        f"s{v['step']}:{v['val_v01']['gap_recovery_pct']:+.2f}%/{v['val_v02_conf']['gap_recovery_pct']:+.2f}%"
        for v in vals
    )
    if vals:
        n1 = vals[-1]["val_v01"]["residue_nll"]
        n2 = vals[-1]["val_v02_conf"]["residue_nll"]
        last = f"v01={n1:.5f} v02={n2:.5f}"
    else:
        last = "no eval"
    print(f"[{done}] {d.name:42s} {last} | {pts}{k1}")
