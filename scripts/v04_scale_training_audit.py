"""Check all stage-3 leases, actual step order, exposure and validation receipts. Never runs a model."""
from collections import Counter,defaultdict
import argparse
import hashlib
import json
import math
import time

import v04_scale_train as train
from v04_scale_inventory import read,require,sha

RUNNER="c9406739dc36ec665f4b03186311c21a71204ca669056fcf958d6079193c7b30"
PREFIX="scale_data_"


def leases(folder,identity,now,owners):
    active=[]
    problems=[]
    durations=defaultdict(float)
    last={}
    attempts=Counter()
    roles={"train"}|{f"val-{s:05d}" for s in train.GRID}
    for f in sorted(folder.glob("*.attempt.json")):
        r=read(f)
        role=r["role"]
        attempts[role]+=1
        limit=train.QUOTA["train" if role=="train" else "validation"]
        require(role in roles and r["attempt"]==attempts[role] and r["run_key"]==identity["run_key"]
                and r["name"]==identity["name"] and r["status"] in ("running","failed","passed")
                and f.name==f'{role}.{r["attempt"]:03d}.attempt.json'
                and r["allowed_seconds"]==math.floor(limit-durations[role])
                and (role not in last or last[role]["status"]=="failed"),"Invalid scale lease history")
        last[role]=r
        running=r["status"]=="running"
        elapsed=r.get("end",now)-r["start"]
        require(running==("end" not in r) and elapsed>=-5 and math.isfinite(elapsed) and
                (running or (elapsed>=0 and abs(elapsed-r["gpu_hours"]*3600)<1e-5)),"Invalid scale timestamp")
        durations[role]+=max(0.,elapsed)
        if durations[role]>limit:
            problems.append([identity["name"],role,"device limit exceeded"])
        if running:
            require(r["uuid"] not in owners,"Device held by multiple stage-3 roles")
            owners.add(r["uuid"])
            active.append(role)
    for role,r in last.items():
        if r["status"]=="failed":
            problems.append([identity["name"],role,"failed attempt"])
    return math.fsum(durations.values())/3600,active,last,problems


def log_rows(folder,j,protocol,now):
    path=folder/"steps.jsonl"
    seqs=residues=n=0
    digests=[]
    if not path.exists():
        return dict(steps=0,sequences=0,residues=0),digests
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            r=json.loads(line)
            n+=1
            epoch,lo,hi=protocol.positions(n,j["sequences"])
            require(r["global_step"]==n and r["epoch"]==epoch and r["next_sample"]==hi
                    and r["k_train"]==j["k"] and r["sequences"]==hi-lo and ("residue_kl_sum" in r)==j["kd"]
                    and math.isclose(r["learning_rate"],protocol.lr(n,1e-4),abs_tol=1e-17)
                    and math.isclose(r["backbone_lr"],protocol.lr(n,1e-5) if j["full"] else 0.,abs_tol=1e-18)
                    and r["target_tokens"]==r["residue_tokens"]+r["sequences"]
                    and 50*r["sequences"]<=r["residue_tokens"]<=512*r["sequences"]
                    and len(r["sample_sha256"])==64 and math.isfinite(r["training_nll"])
                    and math.isclose(r["training_nll"],r["loss_sum"]/r["target_tokens"])
                    and math.isfinite(r.get("objective_mean",0.)) and math.isfinite(r.get("residue_kl_sum",0.)),
                    f"Invalid step {folder.name} {n}")
            seqs+=r["sequences"]
            residues+=r["residue_tokens"]
            digests.append((r["sample_sha256"],r["residue_tokens"]))
    v=dict(steps=n,sequences=seqs,residues=residues)
    if n:
        v.update(last_step_age_s=max(0,round(now-r["finished_at"])),last_batch_training_nll=r["training_nll"])
    return v,digests


def check_common(seen,pool,current):
    prior=seen.get(pool,[])
    common=min(len(prior),len(current))
    require(prior[:common]==current[:common],"Unmatched sequence order or residue counts in "+pool)
    if len(current)>len(prior):
        seen[pool]=current


def audit_sampler(shared,panel):
    """Reconstruct both samplers from the locked seed and the signed row offsets on CPU."""
    import numpy as np
    folder=train.PACK.PACK
    pins=read(folder/"inputs.json")["outputs"]
    def load(name):
        path=folder/name
        require(sha(path)==pins[name],"Changed sample index")
        return np.load(path,allow_pickle=False)
    expanded=np.diff(load("offsets.npy"))-2
    idx=load("base-index.npy")
    keep=idx>=0
    require(len(expanded)==len(idx)==793200 and np.array_equal(np.sort(idx[keep]),np.arange(99150))
            and expanded.min()>=50 and expanded.max()<=512,"Bad sample index")
    base=np.empty(99150,dtype=np.int64)
    base[idx[keep]]=expanded[keep]
    require(base.sum()*8==train.TOTAL["base"] and expanded.sum()==train.TOTAL["expanded"],
            "Unexpected total residue exposure")
    for pool,lengths in (("base",base),("expanded",expanded)):
        stream=train.protocol.order_stream(len(lengths),42)
        digest=hashlib.sha256()
        pins={r["step"]:r["order_sha256"] for r in panel["sampler"][pool]["grid"]}
        for step,(sample_hash,count) in enumerate(shared.get(pool,[]),1):
            rows=next(stream)[-1].numpy().astype("<i8",copy=False)
            raw=rows.tobytes()
            digest.update(raw)
            require(hashlib.sha256(raw).hexdigest()==sample_hash and int(lengths[rows].sum())==count,
                    f"Wrong sample or residue exposure in {pool} at step {step}")
            if step in pins:
                require(digest.hexdigest()==pins[step],"Order diverges from frozen sampler")


def collect(now,deep=False):
    require(sha(train.__file__)==RUNNER,"Changed stage 3 runner")
    b=train.admission()
    sums=Counter({k:0 for k in ("steps","checkpoints","validations","selected","trained","sequences","residues")})
    rows,failures,owners,shared,scores={},[],set(),{},{}
    hours=[]
    for name,j in b["jobs"].items():
        folder=train.RUNS/name
        key=train.ident(name,j)
        if not (folder/"identity.json").is_file():
            require(not list(folder.glob("*.attempt.json")) and not (folder/"steps.jsonl").exists(),"Missing identity")
            failures.append([name,"not launched"])
            continue
        require(read(folder/"identity.json")==key,"Changed run metadata")
        cost,active,last,errors=leases(folder,key,now,owners)
        hours.append(cost)
        failures.extend(errors)
        info,steps=log_rows(folder,j,train.protocol,now)
        check_common(shared,j["pool"],steps)
        info.update(active=active,checkpoints=0,validations=0,gpu_hours=cost,best_nll=None)
        if "train" in last:
            info.update({k:last["train"][k] for k in ("host","pid","uuid","index")})
        if "train" in active:
            if info.get("last_step_age_s",now-last["train"]["start"])>300:
                failures.append([name,"no step for 300s"])
        elif not (folder/"trained.json").exists() and now-(folder/"identity.json").stat().st_mtime>600:
            failures.append([name,"no training lease"])
        for k in ("steps","sequences","residues"):
            sums[k]+=info[k]
        scores[name]=[]
        for step in train.GRID:
            ck=train.snapshot(folder,step)
            val=train.score_path(folder,step)
            if ck.is_file():
                require(ck.stat().st_size>0 and step<=info["steps"],"Bad scheduled checkpoint")
                info["checkpoints"]+=1
                if not val.exists() and f"val-{step:05d}" not in active and now-ck.stat().st_mtime>300:
                    failures.append([name,step,"validation not running"])
            elif info["steps"]>step:
                raise ValueError("Missing checkpoint after passing a validation boundary")
            if not val.is_file():
                continue
            r=read(val)
            require(ck.is_file() and r["run_key"]==key["run_key"] and r["protocol"]==train.SOURCE["protocol"]
                    and r["step"]==step and r["k"]==j["k"] and r["w"]==j["w"]
                    and r["sequences"]==2479 and r["residues"]==619581 and r["checkpoint"]==str(ck)
                    and math.isfinite(r["training_nll"]) and math.isclose(r["ppl"],math.exp(r["residue_nll"]))
                    and (not deep or sha(ck)==r["sha256"]),"Invalid validation result")
            scores[name].append(r)
            info["validations"]+=1
            if info["best_nll"] is None or r["residue_nll"]<info["best_nll"]:
                info.update(best_nll=r["residue_nll"],best_step=step)
        for k in ("checkpoints","validations"):
            sums[k]+=info[k]
        if (folder/"trained.json").exists():
            done=read(folder/"trained.json")
            require(done["steps"]==info["steps"]==24800 and done["residues"]==info["residues"]==key["residues"]
                    and done["sequences"]==info["sequences"]==793200 and done["run_key"]==key["run_key"]
                    and info["checkpoints"]==10 and done["steps_sha256"]==sha(folder/"steps.jsonl"),
                    "Invalid training completion")
            sums["trained"]+=1
        if (folder/"chosen.json").exists():
            choice=read(folder/"chosen.json")
            require((folder/"trained.json").exists() and choice["run_key"]==key["run_key"]
                    and choice["best"]==train.protocol.gate_scores(scores[name]) and choice["final"]==scores[name][-1]
                    and choice["curve"]==[r["residue_nll"] for r in scores[name]],"Incorrect model selection")
            sums["selected"]+=1
        rows[name]=info
    if deep:
        audit_sampler(shared,b)
    total=math.fsum(hours)
    require(total+read(train.teacher.MARK)["gpu_hours"]<=88,"Stage-3 data budget exceeded")
    winners=train.protocol.winners(b["jobs"],scores) if sums["selected"]==6 else None
    return {PREFIX+k:v for k,v in sums.items()},rows,failures,total,winners


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--deep",action="store_true")
    args=parser.parse_args()
    counts,rows,errors,hours,winners=collect(time.time(),args.deep)
    print(json.dumps(dict(counts=counts,runs=rows,errors=errors,training_gpu_hours=hours,
                          winners=winners),indent=2,allow_nan=False))
