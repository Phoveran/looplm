"""Summarize complete paired v04 validation trajectories. No scoring or blind-set access."""
import argparse
import json
import math
import time

import v04_review_audit as audit
import v04_scale_curve as curve
from v04_scale_inventory import read,require,sha

review=audit.review
train=audit.train
worker=audit.worker
ledger=audit.ledger
OUTPUT=ledger.DIR/"validation-summary.json"
SEEDS=review.basis.SEEDS


def mean(values):
    require(len(values)==3 and all(math.isfinite(x) for x in values),"Expected three finite seed scores")
    return math.fsum(values)/3


def references():
    require(sha(curve.REF)==curve.REF_PIN,"Changed validation reference")
    report=read(curve.REF)
    require(report["sequence_count"]==2479 and report["residues"]==619581 and
            report["bootstrap"]["fixed_seeds"]==list(SEEDS),"Different validation sample or seeds")
    scores=report["scores"]
    old=[scores[f"k2-s{s}"]["nll"] for s in SEEDS]
    require(math.isclose(mean(old),report["metrics"]["k2"]["nll"]["estimate"],abs_tol=1e-12),
            "Incorrect v03 mean")
    return dict(small=scores["small"]["nll"],medium=scores["medium"]["nll"],
                v03_loop_k2=mean(old),v03_by_seed={str(s):v for s,v in zip(SEEDS,old)})


def metrics(nll,ref):
    require(math.isfinite(nll) and nll>=0,"Invalid residue NLL")
    denom=ref["small"]-ref["medium"]
    return dict(residue_nll=nll,ppl=math.exp(nll),minus_medium=nll-ref["medium"],
                gap_fraction=(ref["small"]-nll)/denom if denom>0 else None)


def complete(counts,rows,errors,hours,panel):
    expected=dict(steps=248000,checkpoints=100,validations=100,trained=10,selected=10,
                  same_weight=6,sequences=7932000,
                  residues=sum(train.TOTAL[j["pool"]] for j in panel["jobs"].values()))
    require(not errors and 0<hours<=88 and len(panel["jobs"])==10 and len(panel["reused"])==2
            and len(rows)==12 and set(rows)==set(panel["jobs"])|set(panel["reused"])
            and all(counts.get("review_"+k)==v for k,v in expected.items()),"Incomplete review evidence")
    for name,r in rows.items():
        reused=name in panel["reused"]
        j=panel["reused"][name]["spec"] if reused else panel["jobs"][name]
        require(not r["active"] and not r["ready"] and r["reused"]==reused
                and r["same_weight"]==(j["k"]>1) and r["steps"]==(0 if reused else 24800)
                and r["validations"]==r["checkpoints"]==(0 if reused else 10),
                "Incomplete review arm "+name)


def paired_rows(panel,choices,same,ref):
    require(len(panel["pairs"])==6 and set(choices)==set(panel["jobs"])|set(panel["reused"])
            and len(choices)==12 and len(same)==6,"Missing paired review results")
    specs={**panel["jobs"],**{n:v["spec"] for n,v in panel["reused"].items()}}
    rows={"A":{},"B":{}}
    seen=set()
    for pair in panel["pairs"]:
        route,seed=pair["route"],pair["seed"]
        loop,single=pair["loop"],pair["single"]
        require(route in rows and seed in SEEDS and seed not in rows[route] and loop in same and
                loop not in seen and single not in seen and loop!=single,"Repeated or missing review pair")
        seen.update([loop,single])
        j=specs[loop]
        require(j["seed"]==seed and j["route"]==route and j["k"]==(4 if route=="A" else 2)
                and specs[single]==dict(j,k=1) and pair["same_weight_eval"]==[1,j["k"]]
                and (loop in panel["reused"])==(seed==42),"Unmatched depth, initialization or training data")
        for name in (loop,single):
            c=choices[name]
            best,last=c["best"],c["final"]
            require(len(c["curve"])==10 and all(math.isfinite(x) and x>=0 for x in c["curve"])
                    and best["step"]==train.GRID[c["curve"].index(min(c["curve"]))]
                    and best["residue_nll"]==min(c["curve"]) and last["step"]==24800
                    and last["residue_nll"]==c["curve"][-1] and best["run_key"]==last["run_key"]==c["run_key"]
                    and all(v["k"]==specs[name]["k"] and v["w"]==j["w"] and v["residues"]==619581
                            and v["sequences"]==2479 for v in (best,last)),"Invalid selected or final weight")
        source=choices[loop]["best"]
        other=choices[single]["best"]
        require(source["run_key"]!=other["run_key"],"Independent control must have a separate training identity")
        replay=same[loop]
        audit.check_pair(replay,source,replay["run_key"])
        l=source["residue_nll"]
        s=other["residue_nll"]
        r=replay["residue_nll"]
        rows[route][seed]=dict(loop=loop,single=single,loop_best=metrics(l,ref),single_best=metrics(s,ref),
            loop_final=metrics(choices[loop]["final"]["residue_nll"],ref),
            single_final=metrics(choices[single]["final"]["residue_nll"],ref),
            same_weight_k1=metrics(r,ref),loop_minus_same_weight_k1=l-r,loop_minus_trained_k1=l-s)
    require(seen==set(choices),"Incomplete review roster")
    return rows


def aggregate(rows,ref):
    out={}
    for route in ("A","B"):
        group=rows[route]
        require(set(group)==set(SEEDS),"All seeds required")
        result={k:metrics(mean([group[s][k]["residue_nll"] for s in SEEDS]),ref)
                for k in ("loop_best","single_best","loop_final","single_final","same_weight_k1")}
        for k in ("loop_minus_same_weight_k1","loop_minus_trained_k1"):
            result[k]=mean([group[s][k] for s in SEEDS])
        for arm in ("loop","single"):
            low=min(group[s][arm+"_best"]["residue_nll"] for s in SEEDS)
            result[arm+"_lowest_validation_seeds"]=[s for s in SEEDS if group[s][arm+"_best"]["residue_nll"]==low]
        result["loop_minus_v03"]=result["loop_best"]["residue_nll"]-ref["v03_loop_k2"]
        out[route]=result
    return out


def build():
    book=ledger.admitted()
    panel=read(review.PANEL)
    require(sha(review.PANEL)==book.pin,"Changed review panel")
    lease_pin=sha(book.path)
    counts,rows,errors,hours=audit.collect(time.time(),deep=True)
    complete(counts,rows,errors,hours,panel)
    ref=references()
    choices,same,files={},{},{}
    for name,r in rows.items():
        source=panel["reused"].get(name)
        folder=worker.RUNS/name
        original=train.RUNS/source["source"] if source else folder
        pick=original/"chosen.json"
        c=read(pick)
        require(c["best"]["step"]==r["best_step"] and c["best"]["residue_nll"]==r["best_nll"]
                and (not source or (c["best"]==source["best"] and c["final"]==source["final"])),
                "Choice disagrees with independent audit")
        choices[name]=c
        files[str(pick)]=sha(pick)
        if r["same_weight"]:
            path=folder/"eval-k1.json"
            same[name]=read(path)
            job=source["spec"] if source else panel["jobs"][name]
            key=worker.ident(name,job,book.pin)["run_key"]
            audit.check_pair(same[name],c["best"],key)
            files[str(path)]=sha(path)
    pairs=paired_rows(panel,choices,same,ref)
    averages=aggregate(pairs,ref)
    require(sha(book.path)==lease_pin and sha(review.PANEL)==book.pin,"Evidence changed during summary")
    return dict(scope="Validation only. No blind scores, intervals or deployment freeze.",
                accepted_overruns=[r["accepted_overrun"] for r in rows.values() if "accepted_overrun" in r],
                decision_sha256=book.pin,ledger_sha256=lease_pin,reference_sha256=curve.REF_PIN,
                script=sha(__file__),audit=sha(audit.__file__),receipts=files,reference=ref,counts=counts,
                review_gpu_hours=hours,choices=choices,paired_by_seed=pairs,means=averages,
                frozen_v04_improved_on_v03=averages["A"]["loop_minus_v03"]<0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    if not review.PANEL.is_file() or not (ledger.DIR/"lease-history.json").is_file():
        require(not OUTPUT.exists(),"Unexpected review summary before admission")
        print("Awaiting complete review. Validation references:",json.dumps(references(),sort_keys=True))
        if args.record:
            raise SystemExit(2)
    else:
        book=ledger.admitted()
        history=book.snapshot()["history"]
        required=ledger.capacity.reservations(book.plan)
        exception=audit.incident.recognized(history)
        if not all((history.get(k) and history[k][-1]["status"]=="passed") or
                   (exception and k==audit.incident.ROLE) for k in required):
            require(not OUTPUT.exists(),"Unexpected summary with incomplete leases")
            print("Waiting for all 116 review roles. No results published.")
            if args.record:
                raise SystemExit(2)
        else:
            summary=build()
            if args.record:
                review.basis.publish_once(OUTPUT,json.loads(json.dumps(summary,allow_nan=False)))
            if OUTPUT.exists():
                require(read(OUTPUT)==json.loads(json.dumps(summary)),"Stored review summary differs")
            print(json.dumps(summary["means"],indent=2,allow_nan=False))
