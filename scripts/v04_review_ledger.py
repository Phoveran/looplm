"""Serialize device-time commitments for the 88-hour review pool. Never starts a job."""
import fcntl
import math
import os
import socket
import time
from contextlib import contextmanager
from pathlib import Path

import v04_review_capacity as capacity
from v04_scale_inventory import read,require,sha

review=capacity.review
DIR=review.basis.DIR
CAPACITY_PIN="21032eb8cd4f44c8807b5f8a1430d14783cbc8a1214bfeded007a11eb8430e8d"


def validate(history,plan,names):
    roles=capacity.reservations(plan)
    require(set(history)<=set(roles),"Unrecognized device role")
    occupied={}
    budgeted=[]
    for role,attempts in history.items():
        code,action=role.split("/")
        limit=capacity.LIMITS["train" if action=="train" else "validation"]
        spent=0.
        last=None
        require(attempts,"Missing attempts")
        for i,r in enumerate(attempts,1):
            require(r["role"]==role and r["name"]==names[code] and r["attempt"]==i
                    and r["run_key"]==attempts[0]["run_key"]
                    and r["status"] in ("running","passed","failed")
                    and (last is None or (last["status"]=="failed" and last["end"]<=r["start"]))
                    and type(r["allowed_seconds"]) is int and 0<r["allowed_seconds"]<=limit-spent
                    and math.isfinite(r["start"]) and r["uuid"] and r["pid"]>0,
                    "Invalid review lease history")
            last=r
            if r["status"]=="running":
                require("end" not in r and "gpu_hours" not in r,"Running lease has a completion time")
                spent+=r["allowed_seconds"]
                end=math.inf
            else:
                end=r["end"]
                elapsed=end-r["start"]
                require(math.isfinite(elapsed) and 0<=elapsed and
                        (elapsed<=r["allowed_seconds"] or r["status"]=="failed") and
                        math.isclose(r["gpu_hours"]*3600,elapsed,abs_tol=1e-6),"Bad review lease time")
                spent+=elapsed
            occupied.setdefault(r["uuid"],[]).append((r["start"],end))
        # A late process exit must remain visible and block new allocations in available_seconds.
        budgeted.append(min(spent,limit))
    for intervals in occupied.values():
        intervals.sort()
        require(all(prev[1]<=nxt[0] for prev,nxt in zip(intervals,intervals[1:])),"Overlapping GPU leases")
    if math.fsum(budgeted)>plan["review_limit_s"]:
        require(any(r["status"]=="failed" and r["end"]-r["start"]>r["allowed_seconds"]
                    for rows in history.values() for r in rows),"Review commitments exceed budget")


def summarize(history,plan,names,now):
    validate(history,plan,names)
    times=[]
    running=[]
    failures=[]
    passes=0
    for role,rows in history.items():
        for r in rows:
            duration=r.get("end",now)-r["start"]
            require(duration>=-5 and math.isfinite(duration),"Bad device clock")
            times.append(max(0.,duration))
            if r["status"]=="running":
                running.append(role)
            if duration>r["allowed_seconds"]:
                failures.append([role,"lease expired"])
        if rows[-1]["status"]=="failed":
            failures.append([role,"last attempt failed"])
        passes+=int(rows[-1]["status"]=="passed")
    return dict(gpu_hours=math.fsum(times)/3600,passed=passes,active=sorted(running),
                problems=sorted(failures),attempts=sum(len(v) for v in history.values()))


class Ledger:
    """A single writer lock protects the read-check-publish transaction across all hosts."""
    def __init__(self,folder,plan,names,decision_pin):
        self.folder=Path(folder)
        self.plan,self.names,self.pin=plan,names,decision_pin
        self.path=self.folder/"lease-history.json"

    @contextmanager
    def locked(self):
        with (self.folder/"lease-history.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=self.snapshot()
            yield state
            validate(state["history"],self.plan,self.names)
            review.train.publish(self.path,state)

    def snapshot(self):
        state=read(self.path) if self.path.exists() else dict(decision=self.pin,capacity=CAPACITY_PIN,history={})
        require(state["decision"]==self.pin and state["capacity"]==CAPACITY_PIN,"Changed review selection or budget")
        validate(state["history"],self.plan,self.names)
        return state

    def begin(self,role,device,uuid,run_key):
        """Called only while owning the role lock and the assigned A800 lock."""
        with self.locked() as state:
            history=state["history"]
            cap=capacity.available_seconds(self.plan,role,history)
            require(cap>=15,"Insufficient GPU time for role")
            attempts=history.setdefault(role,[])
            require(not any(r["status"]=="running" and r["uuid"]==uuid for rr in history.values() for r in rr),
                    "Already using device")
            require(all(r["run_key"]==run_key for r in attempts),"Attempt changed the run identity")
            lease=dict(role=role,name=self.names[role.split("/")[0]],run_key=run_key,
                       attempt=len(attempts)+1,uuid=uuid,index=device,host=socket.gethostname().split(".")[0],
                       pid=os.getpid(),allowed_seconds=cap,status="running",start=time.time())
            attempts.append(lease)
        return lease

    def finish(self,lease,error=None):
        end=time.time()
        with self.locked() as state:
            row=state["history"][lease["role"]][-1]
            require(row==lease and row["status"]=="running" and row["pid"]==os.getpid()
                    and row["host"]==socket.gethostname().split(".")[0],"Lease no longer belongs to this process")
            if end-row["start"]>row["allowed_seconds"]:
                error="Device time exceeded"
            row.update(status="passed" if error is None else "failed",end=end,gpu_hours=(end-row["start"])/3600)
            if error is not None:
                row["error"]=str(error)[-2400:]
        return row


def admitted():
    require(review.PANEL.is_file(),"Review decision is not frozen")
    plan=capacity.build()
    require(sha(capacity.CAPACITY)==CAPACITY_PIN and read(capacity.CAPACITY)==plan,"Changed capacity")
    decision=read(review.PANEL)
    require(decision["sources"]==review.train.SOURCE and decision["audit"]==review.AUDIT_PIN
            and decision["counts"]["scale_data_trained"]==decision["counts"]["scale_data_selected"]==6
            and decision["counts"]["scale_data_validations"]==60 and decision["counts"]["scale_data_steps"]==148800,
            "Incomplete comparison evidence")
    panel,values=review.inputs()
    require(set(decision["receipts"])==set(panel["jobs"]),"Incomplete comparison provenance")
    scores={}
    for name,spec in panel["jobs"].items():
        folder=review.train.RUNS/name
        pins=decision["receipts"][name]
        paths=[review.train.score_path(folder,s) for s in review.train.GRID]
        paths.extend(folder/k for k in ("identity.json","trained.json","chosen.json"))
        paths.extend(sorted(folder.glob("*.attempt.json")))
        require({p.name:sha(p) for p in paths}==pins,"Changed comparison receipt")
        scores[name]=[read(review.train.score_path(folder,s)) for s in review.train.GRID]
        identity=review.train.ident(name,spec)
        require(read(folder/"identity.json")==identity and all(v["run_key"]==identity["run_key"]
                and v["step"]==s for v,s in zip(scores[name],review.train.GRID)),"Wrong comparison checkpoint")
    design=review.expand(panel,values,scores)
    require(all(decision[k]==v for k,v in design.items()),"Decision no longer matches validation results")
    return Ledger(DIR,plan,capacity.bind(plan,decision),sha(review.PANEL))


if __name__=="__main__":
    import json
    if not review.PANEL.exists():
        require(not (DIR/"lease-history.json").exists(),"Unexpected review leases")
        print("No frozen decision. No review leases or scores requested.")
    else:
        ledger=admitted()
        print(json.dumps(summarize(ledger.snapshot()["history"],ledger.plan,ledger.names,time.time()),indent=2))
