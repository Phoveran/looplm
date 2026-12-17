"""Publish matched validation curves from completed intervals only. No model execution or selection."""
import argparse
import hashlib
import json
import math
import time

import v04_scale_training_audit as audit
from v04_review_basis import publish_once
from v04_scale_inventory import OUT,SCALE,read,require,sha

train=audit.train
REF=OUT/"fixed-validation/results.json"
REF_PIN="f69d5d2dd9878d1842f6859b888a7d73a32b4c0907f18c7a9076953e8f35cfaa"


def interval(stream,start,end,j):
    digest=hashlib.sha256()
    totals=[]
    counts=letters=0
    for n in range(start+1,end+1):
        line=stream.readline()
        require(line.endswith(b"\n"),"Unfinished interval")
        r=json.loads(line)
        epoch,lo,hi=train.protocol.positions(n,j["sequences"])
        target,res=r["target_tokens"],r["residue_tokens"]
        require(r["global_step"]==n and r["epoch"]==epoch and r["next_sample"]==hi
                and r["sequences"]==hi-lo and target==res+hi-lo and 50*(hi-lo)<=res<=512*(hi-lo)
                and r["k_train"]==j["k"] and ("residue_kl_sum" in r)==j["kd"]
                and math.isclose(r["learning_rate"],train.protocol.lr(n,1e-4),abs_tol=1e-17)
                and math.isclose(r["backbone_lr"],train.protocol.lr(n,1e-5) if j["full"] else 0.,abs_tol=1e-18),
                "Mismatched step, depth, LR or exposure")
        ce=r["loss_sum"]/target
        require(math.isfinite(ce) and ce>0 and math.isclose(ce,r["training_nll"]),"Invalid CE")
        if j["kd"]:
            kd=.5*ce+2*r["residue_kl_sum"]/res
            require(math.isfinite(kd) and math.isclose(kd,r["objective_mean"]),"Invalid KD normalization")
        raw=bytes.fromhex(r["sample_sha256"])
        require(len(raw)==32,"Bad sample digest")
        digest.update(raw+res.to_bytes(4,"little"))
        totals.append(r["loss_sum"])
        letters+=res
        counts+=hi-lo
    return dict(steps=end-start,sequences=counts,residues=letters,targets_including_eos=counts+letters,
                train_nll_including_eos=math.fsum(totals)/(counts+letters),order_and_lengths=digest.hexdigest())


def contrast(values):
    def val(route,pool,loss):
        return values[f"{route}-{pool}-{loss}-s42"]
    require(len(values)==6 and all(math.isfinite(v) for v in values.values()),"Need six matched scores")
    diffs={f"{r}_{l}_expanded_minus_base":val(r,"expanded",l)-val(r,"base",l)
           for r,l in (("A","ce"),("A","kd"),("B","kd"))}
    for p in ("base","expanded"):
        diffs[f"A_{p}_kd_minus_ce"]=val("A",p,"kd")-val("A",p,"ce")
    return diffs


def summarize(step):
    require(step in train.GRID and sha(train.__file__)==audit.RUNNER and sha(REF)==REF_PIN,"Unrecognized grid or source")
    panel=train.admission()
    official=read(REF)["scores"]
    small,medium=[official[key]["nll"] for key in ("small","medium")]
    require(small>medium,"Reference gap cannot be interpreted")
    grid=[k for k in train.GRID if k<=step]
    jobs=panel["jobs"]
    table={}
    reference={}
    for name,j in jobs.items():
        folder=train.RUNS/name
        expected=train.ident(name,j)
        require(read(folder/"identity.json")==expected,"Run identity changed")
        _,_,last,errors=audit.leases(folder,expected,time.time(),set())
        require(not errors,"Unresolved device receipt")
        rows=[]
        with (folder/"steps.jsonl").open("rb") as log:
            previous=0
            for n in grid:
                role=f"val-{n:05d}"
                require(role in last and last[role]["status"]=="passed",f"Incomplete validation: {name} {n}")
                receipt=train.score_path(folder,n)
                v=read(receipt)
                require(v["step"]==n and v["run_key"]==expected["run_key"] and v["k"]==j["k"] and v["w"]==j["w"]
                        and v["checkpoint"]==str(train.snapshot(folder,n)) and len(v["sha256"])==64
                        and v["budget_sha256"]==panel["budget"] and v["protocol"]==train.SOURCE["protocol"]
                        and v["sequences"]==2479 and v["residues"]==619581 and math.isfinite(v["training_nll"])
                        and math.isclose(math.exp(v["residue_nll"]),v["ppl"]),"Incorrect validation evidence")
                counts=interval(log,previous,n,j)
                require(counts["sequences"]==79320 and counts["steps"]==2480,"Incomplete grid exposure")
                key=(j["pool"],n)
                require(reference.setdefault(key,counts["order_and_lengths"])==counts["order_and_lengths"],
                        "Different sequence order or counts within one pool")
                rows.append(dict(step=n,interval=counts,validation=v,receipt_sha256=sha(receipt),
                                 gap_percent=100*(small-v["residue_nll"])/(small-medium)))
                previous=n
        table[name]=rows
    changes={str(s):contrast({k:seq[i]["validation"]["residue_nll"] for k,seq in table.items()})
             for i,s in enumerate(grid)}
    return dict(script=sha(__file__),sources=train.SOURCE,reference_sha256=REF_PIN,metric="validation residue NLL",
                seed=42,reference=dict(small=small,medium=medium),through=step,grid=grid,runs=table,
                differences=changes,selection=None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int,required=True,choices=train.GRID)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    curve=summarize(args.step)
    path=SCALE/f"curve-{args.step:05d}.json"
    if args.record:
        publish_once(path,curve)
    if path.is_file():
        require(read(path)==curve,"Published summary differs")
        print("Verified",path,sha(path))
    for name,rows in curve["runs"].items():
        print(name,"validation NLL",*[round(r["validation"]["residue_nll"],8) for r in rows])
    print("Latest contrasts",curve["differences"][str(args.step)])
