"""Freeze and test the v04 data comparison without consuming sequences, caches or model weights."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from v04_scale_inventory import BUDGET, OUT, ROOT, SCALE, read, require, sha

STAGE2="cd22c4f5d78235f7852956b3da55453ee77537ae802b617445d6579684a44a92"
RUNTIME="e959fac4e99313ff3abdbdb01b1e1f2358ef1393ad035b8ba168253a021f508f"
CFG=Path("runs/improve-v03/configs/expanded-kd-wide.yaml")
CFG_SHA="9f763fdd3bb6349ff49986e9adfcc11d74994e236969226b86c712277a181630"
PANEL=SCALE/"comparison.json"
SEGMENT=19830
PER_STEP=32
STEPS=24800
STEP_GRID=list(range(2480,STEPS+1,2480))
TARGET=200025424


def positions(step,size):
    """Return epoch (one based), start, exclusive end. Short batches never cross segments."""
    require(type(step) is int and 1<=step<=STEPS and size in (99150,793200),"Bad step or data size")
    per_segment=math.ceil(SEGMENT/PER_STEP)
    segment,within=divmod(step-1,per_segment)
    epoch,local=divmod(segment,size//SEGMENT)
    start=local*SEGMENT+within*PER_STEP
    return epoch+1,start,min(start+PER_STEP,(local+1)*SEGMENT)


def lr(step,base):
    require(1<=step<=STEPS,"Outside fixed schedule")
    previous=step-1
    warmup=math.ceil(STEPS*0.05)
    if previous<warmup:
        return base*((previous+1)/warmup)
    return base*((1+math.cos(math.pi*(previous-warmup)/(STEPS-warmup)))/2)


def design(b,spec,selected):
    require(b["chosen_multiple"]==8 and b["base_sequences"]==99150 and b["train_sequences"]==793200
            and b["additional_sequences"]==694050 and b["target_exposure"]==8*b["base_residues"]==TARGET
            and b["exposure_tolerance_fraction"]==0.005 and b["steps_per_run"]==STEPS and b["seed"]==42
            and b["segment_size"]==SEGMENT and b["segments_per_validation"]==4
            and b["validation_steps"]==STEP_GRID,"Unrecognized workload")
    require(b["ceilings"]==dict(data=88,review=88,blind_reserved=24,planning_limit_each=70.4)
            and selected["stages_ab"]==dict(A="frozen-kd-w2-k4",B="full-kd-w2-k2",strongest_full_loop="full-kd-w2-k2")
            and selected["new_validations"]==140 and selected["reused_validations"]==20,"Changed screen selection")
    estimate=next(e for e in b["estimates"] if e["multiple"]==8)
    require(all(0<estimate[k]<=b["ceilings"]["planning_limit_each"] for k in ("data","review")),
            "Workload exceeds protected planning margin")
    jobs={}
    expected=0.0
    for route in ("A","B"):
        name=selected["stages_ab"][route]
        ref=b["routes"][route]
        j=spec["jobs"][name]
        require(ref["name"]==name and ref["w"]==j["w"]==2 and ref["k"]==j["k"]==(4 if route=="A" else 2)
                and j["full"]==(route=="B") and j["kd"],"Route mismatch")
        cost=b["measured_gpu_hours"][name]
        for pool,size in (("base",99150),("expanded",793200)):
            for loss in (("ce","kd") if route=="A" else ("kd",)):
                tag=f"{route}-{pool}-{loss}-s42"
                jobs[tag]=dict(route=route,pool=pool,loss=loss,seed=42,w=2,k=j["k"],full=j["full"],
                               kd=loss=="kd",sequences=size,epochs=793200//size,steps=STEPS,
                               initial_base=j["initial_base"],initial_adapter=j["initial_adapter"],
                               projected_train_hours=cost["train"]*4,projected_validation_hours=cost["validation"])
                expected+=cost["train"]*4+cost["validation"]
    require(len(jobs)==6 and len({(j["initial_adapter"],j["initial_base"]) for j in jobs.values()})==1
            and abs(expected-estimate["cores"])<1e-8
            and abs(expected+estimate["teacher"]-estimate["data"])<1e-8,"Cost or initialization mismatch")
    return jobs


def gate_scores(records):
    """Compare the ten validation measurements only. Resolve a tie by earlier step."""
    require(len(records)==10 and sorted(r["step"] for r in records)==STEP_GRID,"Incomplete validation grid")
    for r in records:
        require(r["sequences"]==2479 and r["residues"]==619581 and math.isfinite(r["residue_nll"])
                and r["residue_nll"]>=0,"Bad residue NLL or validation coverage")
    return min(records,key=lambda r:(r["residue_nll"],r["step"]))


def winners(jobs,scores):
    require(set(scores)==set(jobs) and len(jobs)==6,"Need six completed arms")
    best={key:gate_scores(values) for key,values in scores.items()}
    def rank(name):
        j=jobs[name]
        return (best[name]["residue_nll"],j["pool"]!="base",j["kd"])
    return {r:min((name for name,j in jobs.items() if j["route"]==r),key=rank) for r in ("A","B")}


def order_stream(size,seed):
    """Sampler only. Identical torch CPU generator and shuffle boundaries to v04_runtime.advance."""
    import torch
    rng=torch.Generator().manual_seed(seed)
    prev=0
    for step in range(1,STEPS+1):
        epoch,lo,hi=positions(step,size)
        if epoch!=prev:
            require(lo==0 and epoch==prev+1,"Incorrect epoch transition")
            order=torch.randperm(size,generator=rng)
            prev=epoch
        yield epoch,lo,hi,order[lo:hi]


def schedule(size,seed,expected_first=None):
    import numpy as np
    order=hashlib.sha256()
    rates=hashlib.sha256()
    counts=Counter()
    grid=[]
    seen=np.zeros(size,dtype=np.uint8)
    last=0
    n=0
    for step,(epoch,lo,hi,idx) in enumerate(order_stream(size,seed),1):
        if epoch!=last:
            if last:
                require(bool((seen==1).all()) and hi-lo==32,"Missing records in completed pass")
                seen.fill(0)
            last=epoch
        arr=idx.numpy().astype("<i8",copy=False)
        np.add.at(seen,arr,1)
        n+=len(idx)
        order.update(arr.tobytes())
        rates.update(struct.pack("<d",lr(step,1e-4)))
        counts[str(len(idx))]+=1
        if n==size and expected_first:
            require(order.hexdigest()==expected_first,"Base sample order differs from screen")
        if step in STEP_GRID:
            grid.append(dict(step=step,epoch=epoch,offset=hi,total_seen=n,
                             order_sha256=order.hexdigest(),adapter_lr_sha256=rates.hexdigest()))
    require(bool((seen==1).all()) and n==793200 and last==793200//size and counts=={"32":24760,"22":40}
            and [p["total_seen"] for p in grid]==list(range(79320,793201,79320)),"Coverage or partial batch mismatch")
    return dict(sequences=size,passes=last,batch_sizes=dict(counts),grid=grid)


def protocol():
    b=read(SCALE/"budget.json")
    require(sha(SCALE/"budget.json")==BUDGET and sha(OUT/"screen/final-audit.json")==STAGE2
            and sha(OUT/"screen/budget.json")==b["stage2_budget_sha256"]
            and sha("scripts/v04_runtime.py")==RUNTIME and sha(CFG)==CFG_SHA,"Dependencies changed")
    stage=read(OUT/"screen/budget.json")
    jobs=design(b,stage,read(OUT/"screen/final-audit.json"))
    tc=read(CFG)["training"]
    require(tc["microbatch"]*tc["accumulation"]==PER_STEP and tc["segment_size"]==SEGMENT
            and tc["lr"]==1e-4 and tc["warmup_fraction"]==.05,"Batch or learning rate differs")
    sampler={}
    for pool,size in (("base",99150),("expanded",793200)):
        first=stage["jobs"][b["routes"]["A"]["name"]]["order"] if pool=="base" else None
        sampler[pool]=schedule(size,42,first)
    for a,batch in zip(sampler["base"]["grid"],sampler["expanded"]["grid"]):
        require(a["step"]==batch["step"] and a["total_seen"]==batch["total_seen"]
                and a["adapter_lr_sha256"]==batch["adapter_lr_sha256"],"Unmatched grid")
    return dict(budget=BUDGET,screen=STAGE2,script=sha(__file__),runtime=RUNTIME,config=CFG_SHA,
                jobs=jobs,sampler=sampler,validation_steps=STEP_GRID,target_exposure=TARGET,
                tolerance=0.005,ceilings=b["ceilings"],estimates=b["estimates"][0],
                order_only=True,requires_accepted_data=True,no_model_scoring=True)


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    cfg=p.parse_args()
    data=protocol()
    if PANEL.exists():
        require(read(PANEL)==data,"Protocol differs from published evidence")
    elif cfg.record:
        with tempfile.NamedTemporaryFile("w",dir=SCALE,delete=False) as f:
            json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
        try:
            os.link(f.name,PANEL)
        finally:
            Path(f.name).unlink()
    print("Matched sampler, exposure grid and rates",len(data["jobs"]),"arms",len(STEP_GRID),"snapshots",
          "scheduled steps",sum(j["steps"] for j in data["jobs"].values()))
    if PANEL.exists():
        print("Protocol",sha(PANEL))


if __name__=="__main__":
    main()
