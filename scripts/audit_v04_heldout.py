"""Cross-host itemized verification of the final fixed-panel statistics and timing receipts."""
import json
import math
from pathlib import Path

from v04_fixed_panel import HOST, OUT, PIN, digest, registration, write
from v04_heldout_statistics import check, summarize


def differences(first, second, path=""):
    if isinstance(first, dict):
        for key in first:
            yield from differences(first[key], second[key], path + "/" + key)
    elif isinstance(first, list):
        for index, value in enumerate(first):
            yield from differences(value, second[index], path + "/" + str(index))
    elif isinstance(first, (float, int)):
        yield path, second - first


def audit():
    reg = registration()
    primary = json.loads((OUT/"statistics.json").read_bytes())
    if HOST == primary["host"]:
        raise ValueError("Verification requires a second host")
    independent = summarize(True)
    maximum = check(primary["statistics"], independent)
    deltas = dict(differences(primary["statistics"],independent))
    if max(map(abs,deltas.values())) != maximum:
        raise ValueError("Incorrect maximum discrepancy")
    inputs = {name:digest(name) for name in reg["inputs"]}
    if inputs != reg["inputs"]:
        raise ValueError("Input fingerprints changed")
    receipts=[json.loads(f.read_bytes()) for f in (OUT/"attempts").glob("*.json")]
    passed={r["role"]:r for r in receipts if r["status"]=="passed"}
    expected=set(reg["models"])|{"cost"}
    if set(passed)!=expected or len(passed)!=sum(r["status"]=="passed" for r in receipts):
        raise ValueError("Incomplete or duplicate task receipts")
    files={name:digest(OUT/"results"/(name+".json")) for name in expected}
    if any(files[n]!=passed[n]["output_sha256"] or passed[n]["registration"]!=PIN for n in expected):
        raise ValueError("Raw results changed")
    cost=json.loads((OUT/"results/cost.json").read_bytes())
    if cost["registration"]!=PIN or passed["cost"]["device"]!=cost["device"] or cost["order"]!=sorted(reg["models"]) or len(cost["blocks"])!=len(reg["models"]):
        raise ValueError("Timing identity mismatch")
    timing={}
    for n in sorted(reg["models"]):
        blocks=cost["blocks"][n]
        if len(blocks)!=2 or any(set(b)!=set(blocks[0]) for b in blocks):
            raise ValueError("Missing forward or reverse timing block")
        timing[n]={k:(max(b[k] for b in blocks) if k=="peak_allocated_mib" else math.fsum(b[k] for b in blocks)/2) for k in blocks[0]}
    result=dict(host=HOST,registration=PIN,statistics_sha256=digest(OUT/"statistics.json"),
                input_sha256=inputs,raw_sha256=files,numeric_differences=deltas,max_abs_difference=maximum,
                gpu_seconds=math.fsum(r["end"]-r["start"] for r in receipts),timings=timing,
                software_sha256={str(p):digest(p) for p in (Path("scripts/v04_fixed_panel.py"),Path("scripts/v04_heldout_statistics.py"),Path(__file__).resolve().relative_to(Path.cwd()))})
    path=OUT/"cross-machine-audit.json"
    if path.exists():
        check(json.loads(path.read_bytes()),result)
    else:
        write(path,result,once=True)
    print(len(deltas),len(files),maximum,path,digest(path))


if __name__=="__main__":
    audit()

