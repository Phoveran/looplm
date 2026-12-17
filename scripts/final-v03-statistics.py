"""Paired group contrasts for sequence prediction and the fixed GFP assay."""
import csv
import math
from pathlib import Path
import runpy

import numpy as np


def ci(point, draws):
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(point), "ci95_low": float(low), "ci95_high": float(high)}


def matrix_summary(values, names, models, sel, metric):
    columns = {name: values[:, col] for col, name in enumerate(names)}
    for group in sorted({m["group"] for m in models if m.get("seed") is not None}):
        members = [columns[m["name"]] for m in models if m["group"] == group]
        if len(members) != 3:
            raise ValueError(f"Expected three seeds for {group}")
        columns[group] = np.mean(members, axis=0)
    measures = {name: ci(x[0], x[1:]) for name, x in columns.items()}
    pairs = {("medium","small")}
    for m in models:
        name = m["name"]
        if m.get("seed") is None:
            continue
        pairs.update(((name,"small"),(name,"medium"),(m["group"],"small"),(m["group"],"medium")))
        if m["k"] == 2:
            pairs.add((name, f"{m['group']}.k1.{m['seed']}"))
            pairs.add((m["group"], m["group"]+".k1"))
            # Compare trained depths with the same data, loss and LoRA settings.
            matched = m["group"].removesuffix("-fixed2") + "-fixed1"
            if m["group"].endswith("-fixed2") and matched in columns:
                pairs.add((m["group"], matched))
                pairs.add((name, f"{matched}.{m['seed']}"))
    pairs.add((sel["candidate"], sel["single"]))
    if sel.get("double"):
        pairs.add((sel["double"], sel["single"]))
    for m in models:
        if m.get("seed") is not None and m["group"] == sel["candidate"] and sel["candidate"] != sel["single"]:
            pairs.add((m["name"],f"{sel['single']}.{m['seed']}"))
    pairs = sorted((a,b) for a,b in pairs if a != b)
    contrasts = []
    for a,b in pairs:
        delta = columns[a] - columns[b]
        contrasts.append(dict(candidate=a, reference=b, **ci(delta[0], delta[1:])))
    result = dict(measures=measures, contrasts=contrasts)
    if metric == "nll":
        denominator = columns["small"] - columns["medium"]
        gaps = {}
        for name in columns:
            numerator = columns["small"] - columns[name]
            gap = {"estimate": None, "ci95_low": None, "ci95_high": None,
                   "nonpositive_denominator_draws": int(np.sum(denominator[1:] <= 0))}
            if denominator[0] > 0:
                gap["estimate"] = float(numerator[0]/denominator[0])
            if np.all(denominator > 0):
                ratio = numerator/denominator
                gap.update(ci(ratio[0],ratio[1:]))
            gaps[name] = gap
        result["gap_recovery"]=gaps
    return result


def sequence_stats(manifest, raw, models, selection):
    with Path(manifest).open() as stream:
        expected={r["accession"]:(r["cluster_id"],int(r["length"])) for r in csv.DictReader(stream,delimiter="\t") if r["split"]=="test"}
    clusters=sorted({v[0] for v in expected.values()})
    if not clusters:
        raise ValueError("No test sequences in manifest")
    index={c:i for i,c in enumerate(clusters)}
    sizes=np.zeros(len(clusters),dtype=np.int64)
    for cluster,length in expected.values():
        sizes[index[cluster]]+=length
    names=[m["name"] for m in models]
    sums=np.zeros((len(clusters),len(names)))
    scores={}
    for j,name in enumerate(names):
        rows=raw[name]["sequences"]
        ids={r["accession"]:(r["cluster_id"],r["residues"]) for r in rows}
        if len(ids)!=len(rows) or ids!=expected:
            raise ValueError(f"Sequence pairing failed for {name}")
        for r in rows:
            sums[index[r["cluster_id"]],j]+=r["loss_sum"]
        metric=raw[name]["metrics"]
        nll=sums[:,j].sum()/sizes.sum()
        if not np.isclose(nll,metric["residue_nll"],rtol=0,atol=1e-8) or int(sizes.sum())!=metric["residue_tokens"]:
            raise ValueError(f"NLL reconstruction failed for {name}")
        scores[name]=dict(nll=nll,ppl=math.exp(nll),top1=metric["top1_accuracy"],eos_nll=metric["eos_nll"])
    values=np.empty((2001,len(names)))
    values[0]=sums.sum(axis=0)/sizes.sum()
    rng=np.random.default_rng(42)
    # Sample one vector of homology-cluster indices for every model and seed.
    for i in range(1,len(values)):
        selected=rng.integers(0,len(clusters),size=len(clusters))
        values[i]=sums[selected].sum(axis=0)/sizes[selected].sum()
    result=matrix_summary(values,names,models,selection,"nll")
    result.update(sequences=len(expected),clusters=len(clusters),residues=int(sizes.sum()),per_model=scores)
    return result


def gfp_stats(scores, labels, models, selection):
    helper=runpy.run_path(str(Path(__file__).with_name("report-loop-gfp.py")))
    names=[m["name"] for m in models]
    results={}
    for metric,(ids,y) in labels.items():
        xs=[np.array([scores[name][i] for i in ids]) for name in names]
        point,boot,error=helper["resample"](np.asarray(y),xs,metric)
        result=matrix_summary(np.vstack([point,boot]),names,models,selection,metric)
        result.update(n=len(y),independent_max_abs_error=error)
        results[metric]=result
    return results
