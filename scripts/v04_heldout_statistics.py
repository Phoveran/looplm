"""Cluster-paired statistics for the registered v04 evaluations, computed after every score is final."""
import argparse
import csv
from pathlib import Path
import json
import math

import numpy as np

from v04_fixed_panel import OUT, PIN, checked, digest, registration, write


def summarize(independent=False):
    reg = registration()
    manifest = OUT.parent / "blind/splits/manifest.tsv"
    checked(reg, manifest)
    with manifest.open() as stream:
        metadata = [(r["accession"], r["cluster_id"], int(r["length"])) for r in csv.DictReader(stream, delimiter="\t") if r["split"] == "test"]
    clusters = sorted({c for _, c, _ in metadata})
    index = {c:i for i,c in enumerate(clusters)}
    order = {a:(i,c,n) for i,(a,c,n) in enumerate(metadata)}
    cluster_ids = np.array([index[c] for _,c,_ in metadata])
    lengths = np.array([n for _,_,n in metadata])
    if (len(order),len(clusters),int(lengths.sum())) != (8327,8000,1856979):
        raise ValueError("Unexpected held-out panel size")
    sizes = np.bincount(cluster_ids, weights=lengths)
    models = reg["models"]
    names = sorted(models)
    totals = np.zeros((len(clusters),len(names)), dtype=np.float64)
    hashes = {}
    for j, name in enumerate(names):
        path = OUT / "results" / (name + ".json")
        receipts = [json.loads(f.read_bytes()) for f in (OUT/"attempts").glob(name+"-*.json")]
        passed = [r for r in receipts if r["status"]=="passed"]
        hashes[name] = digest(path)
        if len(passed)!=1 or passed[0]["output_sha256"]!=hashes[name] or passed[0]["registration"]!=PIN:
            raise ValueError("Missing or ambiguous scoring receipt for "+name)
        data = json.loads(path.read_bytes())
        rows = data["sequences"]
        if (data["registration"],data["role"],data["device"])!=(PIN,name,passed[0]["device"]) or len(rows)!=len(order):
            raise ValueError("Unexpected panel for "+name)
        seen = set()
        losses = np.empty(len(rows))
        for row in rows:
            a = row["accession"]
            i,c,n = order[a]
            loss = row["loss_sum"]
            if a in seen or (c,n)!=(row["cluster_id"],row["residues"]) or not math.isfinite(loss) or loss < 0:
                raise ValueError("Invalid paired sequence score")
            seen.add(a)
            losses[i] = loss
        totals[:,j] = np.bincount(cluster_ids,weights=losses)
        if abs(losses.sum()/lengths.sum()-data["metrics"]["residue_nll"])>1e-10:
            raise ValueError("Mean NLL disagrees with archived per-sequence scores")
    rng = np.random.default_rng(42)
    counts = len(clusters)
    draws = np.empty((2001,len(names)))
    draws[0] = totals.sum(axis=0)/sizes.sum()
    for i in range(1,2001):
        chosen = rng.integers(0,counts,size=counts)
        if independent:
            multiplicity = np.bincount(chosen,minlength=counts)
            draws[i] = (multiplicity @ totals)/(multiplicity @ sizes)
        else:
            draws[i] = totals[chosen].sum(axis=0)/sizes[chosen].sum()
    scores = dict(zip(names,draws.T))
    for group in sorted({r["group"] for r in models.values() if r["seed"] is not None}):
        seeds = [r for r in models.values() if r["group"]==group]
        if sorted(r["seed"] for r in seeds)!=[42,43,44]:
            raise ValueError("Incomplete three-seed group")
        scores[group] = np.mean([scores[r["name"]] for r in seeds],axis=0)
    def bounds(x):
        lo,hi=np.quantile(x[1:],[0.025,0.975],method="linear")
        return dict(estimate=float(x[0]),ci95=[float(lo),float(hi)])
    denom=scores["small"]-scores["medium"]
    result={}
    for name, x in scores.items():
        gap=dict(estimate=None,ci95=None)
        if denom[0]>0:
            gap["estimate"]=float((scores["small"][0]-x[0])/denom[0])
            if np.all(denom[1:]>0):
                gap=bounds((scores["small"]-x)/denom)
        result[name]=dict(nll=bounds(x),ppl=float(math.exp(x[0])),minus_medium=bounds(x-scores["medium"]),gap_fraction=gap)
    contrasts={}
    for route in ("A","B"):
        for control in ("single","same_k1"):
            for suffix in ("",".42",".43",".44"):
                left=route+".loop"+suffix
                right=route+"."+control+suffix
                contrasts[left+" minus "+right]=bounds(scores[left]-scores[right])
    return dict(registration=PIN,inputs=hashes,counts=reg["heldout"],models=result,contrasts=contrasts,
                nonpositive_denominator_draws=int((denom[1:]<=0).sum()))


def check(a,b,path=""):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):
            raise ValueError(path)
        return max((check(a[k],b[k],path+"/"+k) for k in a),default=0.)
    if isinstance(a,list):
        if len(a)!=len(b):
            raise ValueError(path)
        return max((check(x,y,path) for x,y in zip(a,b)),default=0.)
    if isinstance(a,float):
        delta=abs(a-b)
        if not math.isfinite(delta) or delta>1e-10:
            raise ValueError(f"{path}: {delta}")
        return delta
    if a!=b:
        raise ValueError(path)
    return 0.


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent",action="store_true")
    args=parser.parse_args()
    reg=registration()
    path=OUT/"statistics.json"
    if args.independent:
        from v04_fixed_panel import HOST
        if not path.exists():
            raise SystemExit("Primary statistics pending")
        for name in reg["inputs"]:
            checked(reg,name)
        expected=json.loads(path.read_bytes())
        if expected["host"]==HOST:
            raise ValueError("Verify on a second host")
        delta=check(expected["statistics"],summarize(True))
        output=OUT/"independent-statistics.json"
        report=dict(host=HOST,registration=PIN,statistics_sha256=digest(path),max_abs_difference=delta,
                    model_inputs=len(reg["inputs"]),scores=len(reg["models"]))
    else:
        from v04_fixed_panel import HOST
        output=path
        report=dict(host=HOST,statistics=summarize())
    if output.exists():
        check(json.loads(output.read_bytes()),report)
    else:
        write(output,report,once=True)
    print(output,digest(output))

