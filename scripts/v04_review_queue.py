"""One bounded handoff from the six-arm comparison to the frozen v04 review. No blind jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import v04_review_audit as audit
from v04_scale_inventory import read,require,sha

ledger=audit.ledger
review=audit.review
train=audit.train
worker=audit.worker
QUEUE=ledger.DIR/"handoff"
# Separate the four new loop jobs. The final entry on dgx6 and dgx8 is evaluation only.
SLOTS={"dgx3":("A-k4-s43","B-k1-s42","A-k1-s44"),
       "dgx4":("B-k2-s43","A-k1-s42","B-k1-s44"),
       "dgx6":("A-k4-s44","B-k1-s43","A-k4-s42"),
       "dgx8":("B-k2-s44","A-k1-s43","B-k2-s42")}


def check_plan():
    require(sha(worker.__file__)==audit.WORKER and sha(ledger.__file__)==audit.LEDGER,
            "Review implementation changed")
    plan=ledger.capacity.build()
    require(sha(ledger.capacity.CAPACITY)==ledger.CAPACITY_PIN and read(ledger.capacity.CAPACITY)==plan,
            "Capacity changed")
    codes=[code for group in SLOTS.values() for code in group]
    require(len(codes)==len(set(codes))==12 and set(codes)==set(plan["slots"]),"Incomplete review assignment")
    require(sum(not s["reuse"] for s in plan["slots"].values())==10 and
            sum(s["same_weight_single"] for s in plan["slots"].values())==6,"Unexpected review scope")
    return plan


def complete_receipts(jobs):
    """A cheap readiness test. Only the subsequent full audit can authorize publication."""
    require(len(jobs)==6,"Incomplete comparison")
    roles={"train"}|{f"val-{s:05d}" for s in train.GRID}
    for name in jobs:
        d=train.RUNS/name
        if not all((d/f).is_file() for f in ("trained.json","chosen.json")):
            return False
        if not all(train.score_path(d,s).is_file() and train.snapshot(d,s).is_file() for s in train.GRID):
            return False
        recent={}
        for path in sorted(d.glob("*.attempt.json")):
            r=read(path)
            recent[r["role"]]=r["status"]
        if set(recent)!=roles or set(recent.values())!={"passed"}:
            return False
    return True


def maybe_freeze(panel,values):
    if review.PANEL.is_file():
        return True
    if not complete_receipts(panel["jobs"]):
        return False
    with train.screen.claim(QUEUE/"freeze.lock") as lock:
        if lock is None:
            return False
        if not review.PANEL.exists():
            check_plan()
            decision=review.freeze(panel,values)
            review.basis.publish_once(review.PANEL,decision)
            print("Verified full audit and published decision",sha(review.PANEL),flush=True)
    return True


def next_actions(host,plan,history,started):
    """No automatic retries. Normal grid validations are dispatched by the pinned worker."""
    tasks=[]
    for code in SLOTS[host]:
        spec=plan["slots"][code]
        if not spec["reuse"]:
            role=code+"/train"
            if role not in history and role not in started:
                tasks.append(role)
        if not spec["same_weight_single"]:
            continue
        role=code+"/eval-k1"
        if role in started or role in history:
            continue
        sources=[code+"/train"]+[code+f"/val-{s:05d}" for s in train.GRID]
        if spec["reuse"] or all(history.get(k) and history[k][-1]["status"]=="passed" for k in sources):
            tasks.append(role)
    return tasks


def launch(book,role,index,host):
    code,action=role.split("/")
    require(code in SLOTS[host] and action in ("train","eval-k1") and
            role in ledger.capacity.reservations(book.plan),"Unexpected launch target")
    name=book.names[code]
    folder=worker.RUNS/name
    folder.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,"-Bu",str(Path(worker.__file__).resolve()),name,"--preferred",str(index),"--wait"]
    if action=="eval-k1":
        args.append("--eval-k1")
    with (folder/(action+".log")).open("a") as log:
        proc=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              close_fds=True,start_new_session=True)
    print("dispatched",host,role,name,"pid",proc.pid,"preferred",index,flush=True)
    return proc


def watch(host):
    require(host in SLOTS,"Use an admitted host")
    with train.screen.claim(QUEUE/(host+".lock")) as owned:
        require(owned is not None,"Handoff already running on this host")
        plan=check_plan()
        panel,values=review.inputs()
        start=time.time()
        status=QUEUE/(host+".json")
        def save(state,**extra):
            train.publish(status,dict(host=host,pid=os.getpid(),started=start,observed=time.time(),
                                      state=state,slots=SLOTS[host],**extra))
        save("waiting-for-comparison")
        print("waiting for 6 complete trajectories and 60 scores",host,flush=True)
        while not maybe_freeze(panel,values):
            require(time.time()-start<4*3600,"Comparison not ready after four hours")
            time.sleep(20)
        book=ledger.admitted()
        require(plan==book.plan and sha(review.PANEL)==book.pin,"Review definition changed")
        initial=time.time()
        started={}
        finished={}
        expected={role for role in ledger.capacity.reservations(plan)
                  if role.split("/")[0] in SLOTS[host] and not "/val-" in role}
        while True:
            history=book.snapshot()["history"]
            for role,proc in started.items():
                if role not in finished and proc.poll() is not None:
                    finished[role]=proc.returncode
                    print("child exit",role,proc.returncode,flush=True)
            ready=next_actions(host,plan,history,started)
            if ready:
                require(sha(review.PANEL)==book.pin and sha(worker.__file__)==audit.WORKER,
                        "Selection or worker changed while queued")
                devices=sorted(train.screen.QUEUE["idle_devices"]())
                for role,index in zip(ready,devices):
                    started[role]=launch(book,role,index,host)
            live={k:p.pid for k,p in started.items() if k not in finished}
            pending=sorted(expected-set(history))
            failed=[role for role in expected if history.get(role) and history[role][-1]["status"]=="failed"]
            failed.extend(role for role,rc in finished.items() if rc and role not in failed)
            done=all(history.get(r) and history[r][-1]["status"]=="passed" for r in expected)
            state="complete" if done else "inspect" if failed else "monitoring"
            save(state,decision=book.pin,pending=pending,children=live,exits=finished,failed=failed)
            if done:
                return
            require(time.time()-initial<13*3600,"Handoff window expired. Inspect pending roles.")
            time.sleep(30)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true",help="Wait for full audit then start this host's roles once")
    args=p.parse_args()
    if args.watch:
        watch(train.screen.HOST)
    else:
        plan=check_plan()
        panel,_=review.inputs()
        print(json.dumps(dict(comparison_ready=complete_receipts(panel["jobs"]),
              decision_frozen=review.PANEL.is_file(),roles={h:next_actions(h,plan,{},set()) for h in SLOTS},
              launched=False)))
