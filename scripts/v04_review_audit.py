"""Read-only v04 review accounting. Never dispatch jobs, choose winners or read blind data."""
import argparse
from collections import Counter
import hashlib
import json
import math
import time

import v04_review_worker as worker
import v04_review_incident as incident
from v04_scale_inventory import read,require,sha

ledger=worker.ledger
review=worker.review
train=worker.train
audit=review.audit
WORKER="6e27a69a29660b38d271b4b132921040c6e7b26adb9c2cb7a744486bfe41492d"
LEDGER="27a8e1630b651257a5d24f1ae769d44c04b151e250fc0cd5dd71217ec0d84ca6"


def coverage(shared):
    """Check each distinct pool and seed once against signed lengths and the frozen order."""
    import numpy as np
    directory=train.PACK.PACK
    pins=read(directory/"inputs.json")["outputs"]
    def array(name):
        path=directory/name
        require(sha(path)==pins[name],"Changed review input index")
        return np.load(path,allow_pickle=False)
    expanded=np.diff(array("offsets.npy"))-2
    old=array("base-index.npy")
    keep=old>=0
    require(len(expanded)==len(old)==793200 and np.array_equal(np.sort(old[keep]),np.arange(99150)),
            "Invalid original-to-expanded correspondence")
    base=np.empty(99150,dtype=np.int64)
    base[old[keep]]=expanded[keep]
    require(base.sum()*8==train.TOTAL["base"] and expanded.sum()==train.TOTAL["expanded"],
            "Review exposure changed")
    basis=read(review.basis.BASIS)["initialization_and_order"]
    for tag,records in shared.items():
        pool,seed=tag.split("/")
        seed=int(seed)
        lengths=base if pool=="base" else expanded
        stream=train.protocol.order_stream(len(lengths),seed)
        grid={r["step"]:r["order_sha256"] for r in basis[str(seed)]["sampler"][pool]["grid"]}
        order=hashlib.sha256()
        for step,(pin,count) in enumerate(records,1):
            idx=next(stream)[-1].numpy().astype("<i8",copy=False)
            raw=idx.tobytes()
            order.update(raw)
            require(hashlib.sha256(raw).hexdigest()==pin and int(lengths[idx].sum())==count,
                    f"Wrong order or residue count for {pool} seed {seed} at {step}")
            if step in grid:
                require(order.hexdigest()==grid[step],"Review order fingerprint mismatch")


def check_score(r,j,key,ck,step,deep):
    require(r["run_key"]==key and r["step"]==step and r["k"]==j["k"] and r["w"]==j["w"]
            and r["checkpoint"]==str(ck) and r["budget_sha256"]==train.protocol.BUDGET
            and r["protocol"]==train.SOURCE["protocol"] and r["sequences"]==2479 and r["residues"]==619581
            and math.isfinite(r["training_nll"]) and math.isfinite(r["residue_nll"]) and r["residue_nll"]>=0
            and math.isclose(r["ppl"],math.exp(r["residue_nll"])) and len(bytes.fromhex(r["sha256"]))==32
            and (not deep or sha(ck)==r["sha256"]),"Invalid review score or checkpoint")


def check_pair(r,best,key):
    require(r["run_key"]==key and r["source"]==best and best["k"]>1 and r["k"]==1 and r["w"]==best["w"]
            and r["split"]=="validation" and r["sequences"]==best["sequences"]==2479
            and r["residues"]==best["residues"]==619581 and math.isfinite(r["residue_nll"])
            and r["residue_nll"]>=0 and math.isclose(math.exp(r["residue_nll"]),r["ppl"])
            and math.isclose(r["loop_minus_single"],best["residue_nll"]-r["residue_nll"],abs_tol=1e-12),
            "Invalid same-checkpoint comparison")


def inspect(book,panel,history,now,deep=False):
    summary=ledger.summarize(history,book.plan,book.names,now)
    exception=incident.recognized(history) if book.pin==incident.PANEL else False
    errors=[x for x in summary["problems"] if not (exception and x[0]==incident.ROLE
            and x[1] in ("lease expired","last attempt failed"))]
    counts=Counter({k:0 for k in ("steps","sequences","residues","checkpoints","validations","trained",
                                    "selected","same_weight")})
    rows,shared={},{}
    for code,name in sorted(book.names.items()):
        reused=panel["reused"].get(name)
        j=reused["spec"] if reused else panel["jobs"][name]
        identity=worker.ident(name,j,book.pin)
        key=identity["run_key"]
        folder=worker.RUNS/name
        leases={k.split("/")[1]:v[-1] for k,v in history.items() if k.startswith(code+"/")}
        require(all(r["run_key"]==key for r in leases.values()),"Review lease identity mismatch")
        active=sorted(k for k,r in leases.items() if r["status"]=="running")
        info=dict(reused=bool(reused),active=active,steps=0,checkpoints=0,validations=0,best_nll=None,
                  same_weight=False,ready=[])
        rows[name]=info
        if leases or (folder/"identity.json").exists():
            require(read(folder/"identity.json")==identity,"Unexpected review job definition")
        def passed(role,path):
            lease=leases.get(role)
            if exception and code+"/"+role==incident.ROLE:
                info["accepted_overrun"]=dict(role=incident.ROLE,original_status=lease["status"],
                    charged_gpu_hours=lease["gpu_hours"],receipt_sha256=sha(incident.path()))
                return True
            if lease and lease["status"]=="passed":
                require(path.is_file(),"Missing result of passed role "+name+"/"+role)
                return True
            require(not path.exists() or (lease and lease["status"]=="running"),
                    "Unaccounted review result "+name+"/"+role)
            return False
        best=None
        if reused:
            require(not (folder/"steps.jsonl").exists() and not (folder/"trained.json").exists()
                    and not any(folder.glob("step-*.pt")) and not any(folder.glob("validation-*.json")),
                    "Reused loop must not have new training outputs")
            best=reused["best"]
            info.update(source=reused["source"],best_nll=best["residue_nll"],best_step=best["step"])
        else:
            values,records=audit.log_rows(folder,j,train.protocol,now)
            info.update(values)
            require(info["steps"]<=j["steps"] and (not info["steps"] or "train" in leases),"Unleased steps")
            audit.check_common(shared,f"{j['pool']}/{j['seed']}",records)
            for k in ("steps","sequences","residues"):
                counts[k]+=info[k]
            if "train" in leases:
                r=leases["train"]
                info.update({k:r[k] for k in ("host","pid","uuid","index")})
                if "train" in active and info.get("last_step_age_s",now-r["start"])>300:
                    errors.append([name,"no review step for 300s"])
            else:
                info["ready"].append("train")
            scores=[]
            for step in train.GRID:
                ck=train.snapshot(folder,step)
                val=train.score_path(folder,step)
                role=f"val-{step:05d}"
                if ck.is_file():
                    require(ck.stat().st_size>0 and info["steps"]>=step,"Invalid review checkpoint")
                    info["checkpoints"]+=1
                    if role not in leases:
                        info["ready"].append(role)
                        if now-ck.stat().st_mtime>300:
                            errors.append([name,step,"review validation not running"])
                else:
                    require(info["steps"]<=step and role not in leases,"Missing scheduled review checkpoint")
                if passed(role,val):
                    score=read(val)
                    check_score(score,j,key,ck,step,deep)
                    scores.append(score)
            info["validations"]=len(scores)
            counts["validations"]+=len(scores)
            counts["checkpoints"]+=info["checkpoints"]
            if scores:
                current=min(scores,key=lambda v:(v["residue_nll"],v["step"]))
                info.update(best_nll=current["residue_nll"],best_step=current["step"])
            complete=passed("train",folder/"trained.json")
            if complete:
                done=read(folder/"trained.json")
                require(done["run_key"]==key and done["steps"]==info["steps"]==24800
                        and done["sequences"]==info["sequences"]==793200 and info["checkpoints"]==10
                        and done["residues"]==info["residues"]==identity["residues"]
                        and done["steps_sha256"]==sha(folder/"steps.jsonl"),"Incomplete review training")
                counts["trained"]+=1
            if complete and len(scores)==10:
                choice=read(folder/"chosen.json")
                best=train.protocol.gate_scores(scores)
                require(choice["run_key"]==key and choice["best"]==best and choice["final"]==scores[-1]
                        and choice["curve"]==[s["residue_nll"] for s in scores],"Wrong chosen review weight")
                counts["selected"]+=1
        pair=folder/"eval-k1.json"
        if passed("eval-k1",pair):
            require(best is not None and j["k"]>1,"Premature paired score")
            result=read(pair)
            check_pair(result,best,key)
            if deep:
                require(sha(best["checkpoint"])==best["sha256"],"Changed paired weights")
            info.update(same_weight=True,loop_minus_single=result["loop_minus_single"])
            counts["same_weight"]+=1
        elif best is not None and j["k"]>1 and "eval-k1" not in leases:
            info["ready"].append("eval-k1")
    if deep and shared:
        coverage(shared)
    require(summary["passed"]+int(exception)==counts["trained"]+counts["validations"]+counts["same_weight"],
            "Unmatched review leases and results")
    if summary["gpu_hours"]>book.plan["review_limit_s"]/3600:
        errors.append(["review","GPU budget exceeded"])
    return {"review_"+k:v for k,v in counts.items()},rows,errors,summary["gpu_hours"]


def collect(now,deep=False):
    require(sha(worker.__file__)==WORKER and sha(ledger.__file__)==LEDGER,"Review dependencies changed")
    if not review.PANEL.is_file():
        require(not (ledger.DIR/"lease-history.json").exists() and not worker.RUNS.exists(),
                "Review work without a frozen panel")
        return {},{},[],0.
    book=ledger.admitted()
    panel=read(review.PANEL)
    require(sha(review.PANEL)==book.pin,"Changed selection")
    history=book.snapshot()["history"]
    try:
        return inspect(book,panel,history,now,deep)
    except (ValueError,FileNotFoundError):
        # A worker may publish its first lease and next result between two directory reads.
        latest=book.snapshot()["history"]
        if latest==history:
            raise
        return inspect(book,panel,latest,time.time(),deep)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep",action="store_true")
    counts,rows,errors,hours=collect(time.time(),p.parse_args().deep)
    print(json.dumps(dict(counts=counts,runs=rows,errors=errors,review_gpu_hours=hours),indent=2,allow_nan=False))
