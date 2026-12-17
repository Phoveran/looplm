"""Independently recompute v03 statistics from verified score files, without loading a model."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/improve-v03"
FINAL=OUT/"final"
OLD=ROOT/"runs/eval-size-v02"
GFP=OLD/"fluorescence"
TOL=1e-10
FIELDS=("estimate","ci95_low","ci95_high")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    raw=path.read_bytes()
    if path.suffix==".gz":
        raw=gzip.decompress(raw)
    return json.loads(raw)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def nll_draws(manifest,scores):
    layout={r["accession"]:(r["cluster_id"],int(r["length"])) for r in table(manifest) if r["split"]=="test"}
    clusters=sorted({pair[0] for pair in layout.values()})
    keys=sorted(layout)
    index={c:i for i,c in enumerate(clusters)}
    ids=[index[layout[k][0]] for k in keys]
    lengths=np.bincount(ids,weights=[layout[k][1] for k in keys])
    names=list(scores)
    totals=[]
    for name in names:
        raw=scores[name]
        per={r["accession"]:r for r in raw["sequences"]}
        if len(raw["sequences"])!=len(layout) or set(per)!=set(keys):
            raise ValueError(f"Sequence IDs differ for {name}")
        if any((per[k]["cluster_id"],per[k]["residues"])!=layout[k] for k in keys):
            raise ValueError(f"Cluster or residue count differs for {name}")
        totals.append(np.bincount(ids,weights=[per[k]["loss_sum"] for k in keys]))
    # Multiply each cluster total by its draw multiplicity, shared across models.
    totals=np.column_stack(totals)
    draws=np.empty((2001,len(names)))
    draws[0]=totals.sum(axis=0)/lengths.sum()
    rng=np.random.Generator(np.random.PCG64(42))
    n=len(clusters)
    for start in range(1,2001,40):
        ix=rng.integers(0,n,size=(40,n))
        weights=np.stack([np.bincount(row,minlength=n) for row in ix]).astype(float)
        draws[start:start+40]=(weights@totals)/(weights@lengths)[:,None]
    return {name:draws[:,i] for i,name in enumerate(names)},len(layout),n


def ci(a):
    low,high=np.quantile(a[1:],[.025,.975],method="linear")
    return dict(zip(FIELDS,map(float,[a[0],low,high])))


def recovered(small,medium,student):
    den=small-medium
    if np.all(den>0):
        result=ci((small-student)/den)
    else:
        result=dict(estimate=float((small[0]-student[0])/den[0]) if den[0]>0 else None,
                    ci95_low=None,ci95_high=None)
    result["nonpositive_denominator_draws"]=int(np.sum(den[1:]<=0))
    return result


def rank(values):
    # Stable sort and assign each tie group the mean of its 1-based rank positions.
    x=np.asarray(values,dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite value in fluorescence assay")
    perm=np.argsort(x,kind="stable")
    starts=np.r_[0,np.flatnonzero(x[perm][1:]!=x[perm][:-1])+1]
    ends=np.r_[starts[1:],len(x)]
    result=np.empty(len(x))
    result[perm]=np.repeat((starts+1+ends)/2,ends-starts)
    return result


def labels():
    r=load(GFP/"test.json.gz")
    keys=[hashlib.sha256(v["primary"].encode()).hexdigest() for v in r]
    fluorescence=[float(np.asarray(v["log_fluorescence"]).item()) for v in r]
    with gzip.open(GFP/"author-binary/labels.tsv.gz","rt") as f:
        binary=list(csv.DictReader(f,delimiter="\t"))
    bkeys=[v["sha256"] for v in binary]
    y=np.array([int(v["binary"]) for v in binary])
    if (len(set(keys)),len(set(bkeys)),sum(y==1),len(keys),len(y))!=(27217,25517,8506,27217,25517):
        raise ValueError("Assay set or label prevalence differs")
    return keys,rank(fluorescence),bkeys,y


def point_scores(scores,truth):
    keys,truth_ranks,bkeys,y=truth
    if set(keys)!=scores.keys():
        raise ValueError("GFP score and assay IDs differ")
    rho=float(np.corrcoef(rank([scores[k] for k in keys]),truth_ranks)[0,1])
    x=np.array([scores[k] for k in bkeys])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite GFP score")
    # Count positive/negative pairs won, weighting a tied pair as one half.
    pos=x[y==1];neg=np.sort(x[y==0])
    wins=(np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right")).sum()/2
    return {"spearman":rho,"auc":float(wins/(len(pos)*len(neg)))}


def compare(name,actual,expected,checks):
    if (actual is None)!=(expected is None):
        raise ValueError(f"Undefined value disagreement at {name}")
    if actual is None:
        return
    error=abs(float(actual)-float(expected))
    if not np.isfinite(error):
        raise ValueError(f"Non-finite comparison at {name}")
    checks[name]=error


def seedscores(models,columns):
    for group in {m["group"] for m in models if m["seed"] is not None}:
        members=[m["name"] for m in models if m["group"]==group]
        if len(members)!=3:
            raise ValueError(f"Expected three seeds for {group}")
        columns[group]=np.mean([columns[k] for k in members],axis=0)


def add_official(name,pinned):
    scores={}
    for part in range(16):
        p=GFP/"shards"/f"progen2-{name}-{part:02d}.json"
        entry=load(pinned(p))
        if scores.keys() & entry["scores"].keys():
            raise ValueError("Duplicated official GFP scores")
        scores.update(entry["scores"])
    return scores


def final_replay():
    # Only this routine opens v03 assay data. Require the mirror's completed hash verification.
    receipt=load(FINAL/"local-verification.json")
    if sha(FINAL/"results.json")!=receipt["remote_sha256"]["results.json"]:
        raise ValueError("Local results differ from the verified mirror")
    result=load(FINAL/"results.json"); freeze=load(FINAL/"freeze.json")
    pin=sha(FINAL/"freeze.json")
    if receipt["pin"]!=pin or result["pin"]!=pin or freeze["bootstrap"]["draws"]!=2000 or freeze["bootstrap"]["seed"]!=42:
        raise ValueError("Frozen bootstrap design or verified result pin differs")
    hashes={}; checks={}
    def pinned(p):
        key=str(p.relative_to(ROOT))
        observed=sha(p)
        expected=freeze["inputs"].get(key) or result["raw_sha256"].get(key)
        if not expected or expected!=observed:
            raise ValueError(f"Input checksum mismatch: {key}")
        hashes[key]=observed
        return p
    manifest=pinned(OUT/"data/blind/splits/manifest.tsv")
    for p in (GFP/"test.json.gz",GFP/"author-binary/labels.tsv.gz"):
        pinned(p)
    models=freeze["models"]; select=freeze["selection"];cand=select["candidate"]
    def score(m,group,ext):
        path=pinned(FINAL/group/(m["name"]+ext))
        row=load(path)
        if (row["pin"],row["model"],row["k"])!=(pin,m["name"],m["k"]):
            raise ValueError(f"Model identity differs: {path}")
        return row
    columns,n,clusters=nll_draws(manifest,{m["name"]:score(m,"scores",".json") for m in models})
    seedscores(models,columns)
    gap=recovered(columns["small"],columns["medium"],columns[cand])
    for k,v in gap.items():
        compare("gap/"+k,v,result["blind"]["gap_recovery"][cand][k],checks)
    pairs={}
    for m in models:
        if m["k"]==2:
            pairs[m["name"]]=m["group"]+".k1."+str(m["seed"])
            pairs[m["group"]]=m["group"]+".k1"
    contrasts={(r["candidate"],r["reference"]):r for r in result["blind"]["contrasts"]}
    delta={}
    for left,right in sorted(pairs.items()):
        row=ci(columns[left]-columns[right]);delta[left+" minus "+right]=row
        for k in FIELDS:
            compare("delta/"+left+"/"+k,row[k],contrasts[left,right][k],checks)
    truth=labels();points={}
    for m in models:
        name=m["name"]
        data=score(m,"gfp",".json.gz")["scores"] if m["seed"] is not None else add_official(name,pinned)
        points[name]=point_scores(data,truth)
        for metric,p in points[name].items():
            compare("GFP/"+name+"/"+metric,p,result["gfp"][metric]["measures"][name]["estimate"],checks)
    largest=max(checks,key=checks.get)
    return dict(passed=checks[largest]<=TOL,tolerance=TOL,maximum_absolute_difference=checks[largest],
                comparison_count=len(checks),worst_comparison=largest,absolute_differences=checks,
                data=dict(sequences=n,clusters=clusters,gfp_continuous=27217,gfp_binary=25517),
                bootstrap=dict(unit="homology cluster",draws=2000,seed=42),candidate=cand,
                gap_recovery=gap,same_checkpoint_depth_delta=delta,gfp_points=points,input_sha256=hashes,
                frozen_sha256=pin,summary_sha256=sha(FINAL/"results.json"),
                mirror_receipt_sha256=sha(FINAL/"local-verification.json"))


def rehearsal():
    hist=OLD/"confirmation"
    mapping={"small":"progen2-small","medium":"progen2-medium","k2":"fixed2-42-e10-k2","k1":"fixed2-42-e10-k1"}
    scores={key:load(hist/"scores"/(v+".json")) for key,v in mapping.items()}
    for seed in (42,43,44):
        scores[f"single.{seed}"]=load(hist/"scores"/f"fixed1-{seed}-e10-k1.json")
    c,n,clusters=nll_draws(hist/"splits/manifest.tsv",scores)
    rows=table(OLD/"statistics/confirmation/paired.tsv");checks={}
    for a,b in (("medium","small"),("k2","k1"),("k1","small")):
        old=next(r for r in rows if r["candidate"]==mapping[a] and r["reference"]==mapping[b])
        new=ci(c[a]-c[b])
        for key,ref in zip(FIELDS,("delta_nll","ci95_low","ci95_high")):
            compare(f"{a}-{b}/{key}",new[key],float(old[ref]),checks)
    single=np.mean([c[f"single.{seed}"] for seed in (42,43,44)],axis=0)
    measured=recovered(c["small"],c["medium"],single)
    group=next(r for r in table(OLD/"statistics/confirmation/groups.tsv") if r["schedule"]=="fixed1" and r["k"]=="1")
    compare("group-gap/estimate",measured["estimate"],float(group["gap_closed_mean"]),checks)
    # The zero and one anchors and an interior synthetic ratio test draw-wise ratio logic.
    for f in (0.,.1,1.):
        gap=recovered(c["small"],c["medium"],c["small"]-f*(c["small"]-c["medium"]))
        for k in FIELDS:
            compare("ratio/"+str(f)+"/"+k,gap[k],f,checks)
    rows=table(GFP/"loop/models.tsv"); truth=labels()
    for short,name in mapping.items():
        if short in ("small","medium"):
            data=add_official(short,lambda p:p)
        else:
            data={}
            for part in range(16):
                data.update(load(GFP/"loop/shards"/f"{name}-{part:02d}.json.gz")["scores"])
        for metric,val in point_scores(data,truth).items():
            expected=next(float(r["estimate"]) for r in rows if r["model"]==name and r["metric"]==metric)
            compare("gfp/"+name+"/"+metric,val,expected,checks)
    return dict(passed=max(checks.values())<=TOL,maximum_absolute_difference=max(checks.values()),
                checks=checks,sequences=n,clusters=clusters,scope="v02 historical and synthetic only")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["rehearse","run","watch"])
    mode=parser.parse_args().mode
    if mode=="watch":
        actor=OUT/"acceptance/local-reproduction-observer.json"
        with (actor.with_suffix(".lock")).open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: return
            write(actor,dict(pid=os.getpid(),state="waiting_for_verified_local_mirror",interval_seconds=60))
            while not (FINAL/"local-verification.json").is_file():
                time.sleep(60)
            try:
                execute_final()
                write(actor,dict(pid=os.getpid(),state="finished"))
            except Exception as error:
                write(actor,dict(pid=os.getpid(),state="failed",error=str(error)))
                raise
    elif mode=="rehearse":
        result=rehearsal()
        write(OUT/"acceptance/local-reproduction-rehearsal.json",result)
        if not result["passed"]:
            raise RuntimeError("Historical rehearsal failed")
    else:
        execute_final()


def execute_final():
    dest=FINAL/"local-reproduction.json"
    if not (FINAL/"local-verification.json").is_file():
        raise RuntimeError("Awaiting verified local mirror")
    metadata=dict(python=platform.python_version(),numpy=np.__version__,host=platform.node(),script_sha256=sha(Path(__file__)))
    try:
        r=final_replay()
    except Exception as error:
        write(dest,dict(passed=False,error=str(error),**metadata))
        raise
    write(dest,dict(**r,**metadata))
    if not r["passed"]:
        raise RuntimeError("Local reproduction exceeded tolerance")


if __name__=="__main__":
    main()
