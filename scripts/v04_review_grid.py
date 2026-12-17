"""Read-only paired validation diagnostics at a common step or on the two frozen seed-42 weights."""
import argparse
import json
import math

import v04_review_summary as summary
from v04_scale_inventory import require,read,sha

audit=summary.audit
worker=summary.worker
train=summary.train
review=summary.review
ledger=summary.ledger
LEGACY={0:"2e4e3b2bdec943d689e2e244f88fad62b7818a6720c9eb93d3ec494f27ca0f14",
        2480:"ade8af3d48c8ca0bcf26883ef21a5b7cad134944aea47961f7686f6ae2836167"}


def compare(loop,single,depth,step,shared):
    """One paired difference. Never mix an early checkpoint with an independently selected minimum."""
    for value,k in ((loop,depth),(single,1)):
        require(value["sequences"]==2479 and value["residues"]==619581 and value["k"]==k and value["w"]==2
                and math.isfinite(value["residue_nll"]) and value["residue_nll"]>=0
                and math.isclose(value["ppl"],math.exp(value["residue_nll"])),"Wrong validation metrics")
    require(depth in (2,4) and step in train.GRID and loop["step"]==step,"Invalid loop depth or step")
    if shared:
        require(single["source"]==loop and single["split"]=="validation","Single pass changed weights")
    else:
        require(single["step"]==step and single["run_key"]!=loop["run_key"]
                and single["checkpoint"]!=loop["checkpoint"],"Not independent matched trajectories")
    return dict(step=step,k=depth,loop_nll=loop["residue_nll"],single_nll=single["residue_nll"],
                loop_minus_single=loop["residue_nll"]-single["residue_nll"])


def eligible(panel,history,step):
    needed=[]
    for pair in panel["pairs"]:
        route,seed=pair["route"],pair["seed"]
        if not step:
            if seed==42:
                needed.append(ledger.capacity.slot(route,pair["same_weight_eval"][1],seed)+"/eval-k1")
            continue
        for name in (pair["loop"],pair["single"]):
            if name not in panel["reused"]:
                j=panel["jobs"][name]
                needed.append(ledger.capacity.slot(route,j["k"],seed)+f"/val-{step:05d}")
    require(len(set(needed))==len(needed)==(10 if step else 2),"Unexpected comparison roster")
    return sorted(role for role in needed if not history.get(role) or history[role][-1]["status"]!="passed")


def build(step=0):
    require(not step or step in train.GRID,"Not a scheduled validation point")
    book=ledger.admitted()
    panel=read(review.PANEL)
    require(sha(review.PANEL)==book.pin,"Changed review decision")
    history=book.snapshot()["history"]
    missing=eligible(panel,history,step)
    accepted=None
    if step==7440 and audit.incident.ROLE in missing and audit.incident.recognized(history):
        audit.incident.verified(book,history)
        accepted=sha(audit.incident.path())
        missing.remove(audit.incident.ROLE)
    if missing:
        return None,missing
    records,files={},{}
    def load(path):
        value=read(path)
        files[str(path)]=sha(path)
        return value
    def score(name,n):
        old=panel["reused"].get(name)
        j=old["spec"] if old else panel["jobs"][name]
        src=train.RUNS/old["source"] if old else worker.RUNS/name
        identity=load(src/"identity.json")
        if old:
            require(identity["run_key"]==old["best"]["run_key"],"Changed source identity")
        else:
            code=ledger.capacity.slot(j["route"],j["k"],j["seed"])
            lease=history[code+f"/val-{n:05d}"][-1]
            require(identity==worker.ident(name,j,book.pin) and lease["run_key"]==identity["run_key"],
                    "Wrong review identity")
        r=load(train.score_path(src,n))
        audit.check_score(r,j,identity["run_key"],train.snapshot(src,n),n,False)
        return r
    for pair in panel["pairs"]:
        route,seed=pair["route"],pair["seed"]
        if not step and seed!=42:
            continue
        loop,single=pair["loop"],pair["single"]
        old=panel["reused"].get(loop)
        j=old["spec"] if old else panel["jobs"][loop]
        require(j["route"]==route and j["seed"]==seed and j["k"]==(4 if route=="A" else 2)
                and panel["jobs"][single]==dict(j,k=1) and bool(old)==(seed==42),"Mismatched review arms")
        n=step or old["best"]["step"]
        a=score(loop,n)
        if step:
            b=score(single,n)
        else:
            b=load(worker.RUNS/loop/"eval-k1.json")
            code=ledger.capacity.slot(route,j["k"],seed)
            key=worker.ident(loop,j,book.pin)["run_key"]
            require(a==old["best"] and history[code+"/eval-k1"][-1]["run_key"]==key,"Changed replay source")
            audit.check_pair(b,a,key)
        row=compare(a,b,j["k"],n,not step)
        row.update(loop=loop,single=single if step else loop,loop_checkpoint_sha256=a["sha256"],
                   single_checkpoint_sha256=b["sha256"] if step else a["sha256"])
        records.setdefault(route,{})[str(seed)]=row
    require(set(records)=={"A","B"} and all(set(v)==({"42","43","44"} if step else {"42"})
                                            for v in records.values()),"Incomplete paired records")
    means={}
    if step:
        for route,rows in records.items():
            means[route]={k:summary.mean([row[k] for row in rows.values()])
                          for k in ("loop_nll","single_nll","loop_minus_single")}
    result=dict(decision=book.pin,script=sha(__file__),split="validation",selection=None,
                comparison="independently trained, same step" if step else "same selected seed-42 weights",
                grid_step=step or None,rows=records,three_seed_means=means,receipt_sha256=files)
    if accepted:
        result["exception_sha256"]=accepted
    return result,[]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int,choices=train.GRID)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    value,missing=build(args.step or 0)
    path=ledger.DIR/(f"paired-{args.step:05d}.json" if args.step else "seed42-replay.json")
    if missing:
        require(not path.exists(),"Missing receipts for a prior comparison")
        print("Pending validation roles:",missing)
        if args.record:
            raise SystemExit(2)
    else:
        # These two immutable reports predate the incident. Compare all recomputed
        # values against the original build and preserve its recorded script hash.
        if path.exists() and sha(path)==LEGACY.get(args.step or 0):
            value["script"]=read(path)["script"]
        if args.record:
            review.basis.publish_once(path,value)
        if path.exists():
            require(read(path)==value,"Stored paired results differ")
            print("Verified",path,sha(path))
        print(json.dumps(value["three_seed_means"] or value["rows"],sort_keys=True))
