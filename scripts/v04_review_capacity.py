"""Bound the review queue using the locked comparison budget, without selecting a winner."""
import argparse
import math

import v04_review_protocol as review
from v04_scale_inventory import SCALE,read,require,sha

CAPACITY=review.basis.DIR/"capacity.json"
PROTOCOL="493eeb0cb9d1c5b982635a6e76f428b370a90a3790b3dc6c7e9c9b507c6fb593"
LIMITS=review.train.QUOTA
SINGLE="full-kd-w2-k1"
CYCLES={"A":"frozen-kd-w2-k4","B":"full-kd-w2-k2"}


def slot(route,k,seed):
    return f"{route}-k{k}-s{seed}"


def build():
    panel,_=review.inputs()
    require(sha(review.__file__)==PROTOCOL and sha(SCALE/"budget.json")==panel["budget"],
            "Changed review rules or source budget")
    budget=read(SCALE/"budget.json")
    hours=budget["measured_gpu_hours"]
    require(budget["ceilings"]==panel["ceilings"] and panel["ceilings"]["review"]==88
            and panel["ceilings"]["blind_reserved"]==24 and LIMITS==dict(train=41400,validation=300),
            "Wrong budget or per-attempt limits")
    slots={}
    for route,source in CYCLES.items():
        k=budget["routes"][route]["k"]
        require(k==(4 if route=="A" else 2) and budget["routes"][route]["name"]==source,
                "Screening depth changed")
        for seed in review.basis.SEEDS:
            for depth in (1,k):
                reuse=depth>1 and seed==42
                method=source if depth>1 else SINGLE
                training=0 if reuse else hours[method]["train"]*4
                validation=0 if reuse else hours[method]["validation"]
                slots[slot(route,depth,seed)]=dict(route=route,k=depth,seed=seed,reuse=reuse,
                    measured_reference=method,estimated_train_hours=training,
                    estimated_grid_hours=validation,new_validations=0 if reuse else len(review.train.GRID),
                    same_weight_single=int(depth>1))
    fresh=[s for s in slots.values() if not s["reuse"]]
    checks=sum(s["same_weight_single"] for s in slots.values())
    grid=sum(s["new_validations"] for s in slots.values())
    training=math.fsum(s["estimated_train_hours"] for s in fresh)
    confirm=training+math.fsum(s["estimated_grid_hours"] for s in fresh)
    single=hours[SINGLE]["validation"]*checks/len(review.train.GRID)
    estimated=confirm+single
    require(len(slots)==12 and len(fresh)==10 and checks==6 and grid==100
            and math.isclose(estimated,panel["estimates"]["review"],rel_tol=1e-12)
            and math.isclose(confirm,panel["estimates"]["confirm"],rel_tol=1e-12)
            and math.isclose(single,panel["estimates"]["extra_single_evals"],rel_tol=1e-12)
            and estimated<=panel["ceilings"]["planning_limit_each"],"Review projection differs from v04")
    total=panel["ceilings"]["review"]*3600
    validation_reserve=(grid+checks)*LIMITS["validation"]
    pool=total-validation_reserve
    # Initial reservations are not expenditure. Once a role passes, its surplus is released.
    for v in slots.values():
        seconds=math.floor(pool*v["estimated_train_hours"]/training)
        require(3600*v["estimated_train_hours"]<=seconds<=LIMITS["train"],"Invalid training reserve")
        v["initial_train_reserve_s"]=seconds
    require(sum(v["initial_train_reserve_s"] for v in slots.values())+validation_reserve<=total,
            "Overcommitted GPU budget")
    return dict(script=sha(__file__),protocol=PROTOCOL,budget=panel["budget"],basis=review.BASIS_PIN,
                estimate_gpu_hours=estimated,review_limit_s=total,validation_reserve_s=validation_reserve,
                slots=slots,new_training_runs=len(fresh),new_validation_scores=grid,
                extra_single_evaluations=checks,selected_arms=None,dispatched=False)


def bind(capacity,decision):
    """Only bind to the names in a separately frozen review decision."""
    require(decision["script"]==capacity["protocol"] and decision["basis"]==capacity["basis"]
            and decision["review_gpu_hour_limit"]*3600==capacity["review_limit_s"]
            and decision["blind_reserved"]==24 and decision["validation_steps"]==review.train.GRID,
            "Decision does not match capacity")
    assigned={}
    for reused,group in ((False,decision["jobs"]),(True,decision["reused"])):
        for name,item in group.items():
            j=item["spec"] if reused else item
            code=slot(j["route"],j["k"],j["seed"])
            s=capacity["slots"].get(code)
            require(s is not None and s["reuse"]==reused and code not in assigned and name not in assigned.values(),
                    "Duplicate or mismatched review slot")
            assigned[code]=name
    require(set(assigned)==set(capacity["slots"]),"Incomplete review roster")
    return assigned


def reservations(capacity):
    out={}
    for code,s in capacity["slots"].items():
        if not s["reuse"]:
            out[code+"/train"]=s["initial_train_reserve_s"]
            for step in review.train.GRID:
                out[code+f"/val-{step:05d}"]=LIMITS["validation"]
        if s["same_weight_single"]:
            out[code+"/eval-k1"]=LIMITS["validation"]
    require(len(out)==116 and sum(out.values())<=capacity["review_limit_s"],"Invalid reserve ledger")
    return out


def available_seconds(capacity,role,history):
    """Caller must hold the shared budget lock through publication of the new lease.
    history maps role to chronological attempts. A running attempt commits its full lease.
    """
    planned=reservations(capacity)
    require(role in planned and set(history)<=set(planned),"Unknown role in budget ledger")
    committed=0.
    remaining=0.
    for key,reserve in planned.items():
        limit=LIMITS["train" if key.endswith("/train") else "validation"]
        spent=0.
        state="pending"
        for number,r in enumerate(history.get(key,()),1):
            require(state in ("pending","failed") and r["attempt"]==number and
                    0<r["allowed_seconds"]<=limit-spent and r["status"] in ("running","failed","passed"),
                    "Invalid attempt or duplicate lease")
            state=r["status"]
            if state=="running":
                require("end" not in r,"Ended lease marked running")
                spent+=r["allowed_seconds"]
            else:
                elapsed=r["end"]-r["start"]
                require(0<=elapsed<=r["allowed_seconds"] and math.isfinite(elapsed),"Lease duration exceeds limit")
                spent+=elapsed
        if key==role:
            require(state in ("pending","failed"),"Role already running or passed")
            committed+=spent
            remaining=limit-spent
        elif state in ("passed","running"):
            committed+=spent
        else:
            committed+=max(spent,reserve)
    return max(0,math.floor(min(remaining,capacity["review_limit_s"]-committed)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    plan=build()
    ledger=reservations(plan)
    if args.record:
        review.basis.publish_once(CAPACITY,plan)
    if CAPACITY.exists():
        require(plan==read(CAPACITY),"Capacity differs from recorded evidence")
        print("Verified review capacity",sha(CAPACITY))
    print("Estimated GPU hours",plan["estimate_gpu_hours"],"initial reserved seconds",sum(ledger.values()),
          "of",plan["review_limit_s"],"No jobs dispatched.")
