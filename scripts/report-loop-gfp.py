"""Reconstruct sequence-paired GFP metrics for all released and Loop checkpoints."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GFP = ROOT/"runs/eval-size-v02/fluorescence"
OUT = GFP/"loop"
DRAW_COUNT = 2000
PIN = "6ad08d61a5be05648bb126044512f9dc0490bcae9917fad249c71e4356b6a118"
SMALL, MEDIUM = "progen2-small", "progen2-medium"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_scores():
    protocol=json.loads((OUT/"protocol.json").read_text())
    assert sha(OUT/"protocol.json")==PIN
    for name,digest in protocol["inputs_sha256"].items():
        assert sha(ROOT/name)==digest, name
    seqs=gzip.decompress((GFP/"sequences.tsv.gz").read_bytes()).decode().splitlines()
    ids=[s.split("\t")[0] for s in seqs]
    raw=gzip.decompress((GFP/"test.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest()==protocol["test_sha256"]
    assays=json.loads(raw)
    assay_ids=[hashlib.sha256(r["primary"].encode()).hexdigest() for r in assays]
    assert set(ids)==set(assay_ids) and len(assays)==len(set(ids))==27217
    with gzip.open(GFP/"author-binary/labels.tsv.gz","rt") as f:
        authors=list(csv.DictReader(f,delimiter="\t"))
    binary_ids=[r["sha256"] for r in authors]
    assert len(authors)==len(set(binary_ids))==25517 and set(binary_ids)<=set(ids)
    truth={"spearman":np.array([np.asarray(r["log_fluorescence"]).item() for r in assays]),
           "auc":np.array([int(r["binary"]) for r in authors])}
    assert set(truth["auc"])=={0,1} and truth["auc"].sum()==8506
    original=json.loads((GFP/"result.json").read_text())
    loop_script=sha(ROOT/"scripts/score-loop-gfp.py")
    model_code=sha(ROOT/"progen_loop/model.py")
    official_config=json.loads((GFP/"shards/progen2-small-00.json").read_text())
    input_hashes={}
    scores={"spearman":[],"auc":[]}
    times,devices={},set()
    checks=[]
    for model in protocol["models"]:
        name=model["name"]
        by_id={}
        for part in range(16):
            if model["schedule"]:
                path=OUT/"shards"/f"{name}-{part:02d}.json.gz"
                data=json.loads(gzip.decompress(path.read_bytes()))
                assert data["k_eval"]==model["k_eval"] and data["seed"]==model["seed"] and data["epoch"]==10
                assert data["checkpoint_sha256"]==model["checkpoint_sha256"] and data["schedule"]==model["schedule"]
                assert data["protocol_sha256"]==PIN and data["script_sha256"]==loop_script
                assert data["model_code_sha256"]==model_code
                assert data["config_sha256"]==official_config["config_sha256"]
                assert data["tokenizer_sha256"]==official_config["tokenizer_sha256"]
                assert data["precision"]=="FP32; TF32 off" and data["batch"]==16
                devices.add((data["host"],data["gpu_uuid"]))
                key=(model["schedule"],model["seed"],part)
                times.setdefault(key,data["pair_seconds"])
                assert times[key]==data["pair_seconds"]
                if part==0:
                    checks.append(data["parity_max_abs"])
                input_hashes[path.name]=sha(path)
            else:
                path=GFP/"shards"/f"{name}-{part:02d}.json"
                assert sha(path)==original["shard_sha256"][path.name]
                data=json.loads(path.read_text())
            assert data["model"]==name and data["shard"]==part and data["total_shards"]==16
            assert data["test_sha256"]==protocol["test_sha256"] and data["base_sha256"]==model["base_sha256"]
            assert set(data["scores"])==set(ids[part::16])
            by_id.update(data["scores"])
        for endpoint,ordered in (("spearman",assay_ids),("auc",binary_ids)):
            scores[endpoint].append(np.array([by_id[i] for i in ordered],dtype=float))
    assert len(input_hashes)==288 and len(checks)==18 and max(checks)<1e-4
    audit=dict(protocol_sha256=PIN,rows=len(protocol["models"]),shards_sha256=input_hashes,
               checks=checks,max_forward_check_error=max(checks),device_count=len(devices),hosts=sorted({h for h,_ in devices}),
               scoring_gpu_hours=sum(times.values())/3600,scoring_time_scope="sums pair-shard scoring times once, excludes worker setup, input verification, queue and final writes")
    return protocol["models"],truth,scores,audit


def empirical_ranks(values):
    order=np.argsort(values,kind="stable")
    sorted_values=values[order]
    boundaries=np.r_[0,1+np.flatnonzero(sorted_values[1:]!=sorted_values[:-1]),len(values)]
    mid=(boundaries[:-1]+1+boundaries[1:])/2
    ranks=np.empty(len(values))
    ranks[order]=np.repeat(mid,np.diff(boundaries))
    return ranks


def check_point(y,x,endpoint):
    if endpoint=="spearman":
        return np.corrcoef(empirical_ranks(y),empirical_ranks(x))[0,1]
    neg=np.sort(x[y==0]);pos=x[y==1]
    return (neg.searchsorted(pos,"left")+neg.searchsorted(pos,"right")).mean()/(2*len(neg))


def resample(y,xs,endpoint):
    n=len(y)
    assert np.isfinite(y).all() and all(np.isfinite(x).all() for x in xs)
    data = ([y]+xs) if endpoint=="spearman" else xs
    groups=[np.unique(v,return_inverse=True)[1] for v in data]
    def weighted_ranks(idx,weights):
        tied=np.bincount(idx,weights=weights,minlength=int(idx.max())+1)
        return (tied.cumsum()-(tied-1)/2)[idx]
    def calc(w):
        if endpoint=="spearman":
            shift=(n+1)/2
            target=weighted_ranks(groups[0],w)-shift
            weighted_y=target*w
            var_y=np.sum(weighted_y*target)
            vals=[]
            for idx in groups[1:]:
                x=weighted_ranks(idx,w)-shift
                vals.append(np.sum(weighted_y*x)/math.sqrt(var_y*np.sum(w*x*x)))
            return vals
        pos=w*y
        npos=pos.sum()
        return [(np.sum(pos*weighted_ranks(idx,w))-(npos*(npos+1)/2))/(npos*(n-npos)) for idx in groups]
    point=np.array(calc(np.ones(n,dtype=int)))
    replay=np.array([check_point(y,x,endpoint) for x in xs])
    np.testing.assert_allclose(point,replay,rtol=0,atol=2e-12)
    boot=np.empty((DRAW_COUNT,len(xs)))
    rng=np.random.default_rng(42)
    for i in range(DRAW_COUNT):
        mult=np.bincount(rng.integers(n,size=n),minlength=n)
        boot[i]=calc(mult)
    return point,boot,float(np.max(abs(point-replay)))


def estimate(point,boot):
    lo,hi=np.quantile(boot,[0.025,0.975])
    return dict(estimate=float(point),ci95_low=float(lo),ci95_high=float(hi))


def main():
    models,truth,scores,audit=read_scores()
    names=[r["name"] for r in models]
    schedule_names=["fixed1","fixed2","curriculum"]
    model_table,group_table,contrast_table=[],[],[]
    audit["point_replay_max_abs"]={}
    for endpoint in ("spearman","auc"):
        n=len(truth[endpoint])
        point,boot,error=resample(truth[endpoint],scores[endpoint],endpoint)
        audit["point_replay_max_abs"][endpoint]=error
        model_cols={name:(point[i],boot[:,i]) for i,name in enumerate(names)}
        for r in models:
            name=r["name"]
            model_table.append(dict(metric=endpoint,n=n,model=name,schedule=r["schedule"],seed=r["seed"],
                                    k=r["k_eval"],**estimate(*model_cols[name])))
        for schedule in schedule_names:
            for k in (1,2):
                ix=[i for i,r in enumerate(models) if r["schedule"]==schedule and r["k_eval"]==k]
                assert len(ix)==3
                name=f"{schedule}-mean-k{k}"
                model_cols[name]=(point[ix].mean(),boot[:,ix].mean(axis=1))
                group_table.append(dict(metric=endpoint,n=n,model=name,schedule=schedule,k=k,
                                        seed_min=point[ix].min(),seed_max=point[ix].max(),**estimate(*model_cols[name])))
        pairs=[(MEDIUM,SMALL)]
        for name in list(model_cols):
            if name in (SMALL,MEDIUM): continue
            pairs.extend([(name,SMALL),(name,MEDIUM)])
            if name.endswith("k2"): pairs.append((name,name[:-1]+"1"))
        for a,b in pairs:
            ap,ab=model_cols[a];bp,bb=model_cols[b]
            contrast_table.append(dict(metric=endpoint,n=n,candidate=a,reference=b,**estimate(ap-bp,ab-bb)))
        reference=json.loads((GFP/("result.json" if endpoint=="spearman" else "author-auc.json")).read_text())["metrics"]
        for name in (SMALL,MEDIUM,"medium_minus_small"):
            values=model_cols[name] if name in model_cols else tuple(a-b for a,b in zip(model_cols[MEDIUM],model_cols[SMALL]))
            row=estimate(*values)
            np.testing.assert_allclose([row["estimate"],row["ci95_low"],row["ci95_high"]],
                [reference[name]["estimate"],*reference[name]["ci95"]],atol=2e-12,rtol=0)
        print(endpoint,"finished",flush=True)
    write_table("models.tsv",model_table)
    write_table("groups.tsv",group_table)
    write_table("paired.tsv",contrast_table)
    audit.update(bootstrap_draws=DRAW_COUNT,seed=42,models_rows=len(model_table),group_rows=len(group_table),
                 contrast_rows=len(contrast_table),official_baselines_and_paired_intervals_verified=True)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
