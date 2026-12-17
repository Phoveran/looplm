"""Run one frozen v04 review role. No blind split access or implicit selection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import v04_review_ledger as ledger
from v04_scale_inventory import read,require,sha

review=ledger.review
train=review.train
RUNS=ledger.DIR/"runs"


def ident(name,j,pin):
    info=dict(name=name,decision=pin,spec=j,worker=sha(__file__),ledger=sha(ledger.__file__),
              trainer=sha(train.__file__),source=train.SOURCE,validation_steps=train.GRID,
              residues=train.TOTAL[j["pool"]],capacity=ledger.CAPACITY_PIN)
    return dict(info,run_key=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest())


def role_for(book,panel,name,step,single):
    require(name in book.names.values() and not (single and step),"Invalid review request")
    require(step==0 or step in train.GRID,"Invalid validation step")
    reused=name in panel["reused"]
    require(not reused or single,"Seed 42 loop is already trained and validated")
    j=panel["reused"][name]["spec"] if reused else panel["jobs"][name]
    code=ledger.capacity.slot(j["route"],j["k"],j["seed"])
    action="eval-k1" if single else f"val-{step:05d}" if step else "train"
    role=code+"/"+action
    require(book.names[code]==name and role in ledger.capacity.reservations(book.plan),"Unbudgeted role")
    return j,role


def selected(book,panel,name,j,identity):
    """Return the original loop's best receipt without writing in its directory."""
    reused=panel["reused"].get(name)
    if reused:
        src=train.RUNS/reused["source"]
        key=read(src/"identity.json")["run_key"]
    else:
        src=RUNS/name
        key=identity["run_key"]
        history=book.snapshot()["history"]
        code=ledger.capacity.slot(j["route"],j["k"],j["seed"])
        for action in ["train"]+[f"val-{s:05d}" for s in train.GRID]:
            attempts=history.get(code+"/"+action,[])
            require(attempts and attempts[-1]["status"]=="passed" and attempts[-1]["run_key"]==key,
                    "Incomplete source leases")
    chosen=read(src/"chosen.json")
    scores=[read(train.score_path(src,s)) for s in train.GRID]
    require(chosen["run_key"]==key and read(src/"trained.json")["run_key"]==key
            and all(r["run_key"]==key and r["step"]==s and r["k"]==j["k"] and r["w"]==j["w"]
                    and r["checkpoint"]==str(train.snapshot(src,s))
                    for s,r in zip(train.GRID,scores)),"Wrong source trajectory")
    best=train.protocol.gate_scores(scores)
    require(best==chosen["best"] and (not reused or best==reused["best"])
            and sha(best["checkpoint"])==best["sha256"],"Changed loop selection or checkpoint")
    return best


def same_weight(folder,j,identity,best):
    from v04_runtime import build,load_data,torch,validate
    cfg,data,eos,_=load_data(False)
    cfg["training"]["epochs"]=j["epochs"]
    state,_,_,_=build(cfg,j["w"],j["full"],j["steps"],j["seed"],best["run_key"])
    model=state["model"]
    saved=torch.load(best["checkpoint"],weights_only=True,mmap=True,map_location="cpu")
    active={n:p for n,p in model.named_parameters() if p.requires_grad}
    require(saved["run_key"]==best["run_key"] and saved["cursor"]["global_step"]==best["step"]
            and active.keys()==saved["adapter"].keys(),"Wrong paired checkpoint")
    with torch.no_grad():
        for n,p in active.items():
            p.copy_(saved["adapter"][n])
    values=validate(model,1,data["validation"],eos)
    require(values["sequences"]==best["sequences"]==2479 and values["residues"]==best["residues"]==619581
            and math.isfinite(values["residue_nll"]) and sha(best["checkpoint"])==best["sha256"],
            "Changed paired checkpoint or population")
    values.update(k=1,w=j["w"],run_key=identity["run_key"],source=best,
                  loop_minus_single=best["residue_nll"]-values["residue_nll"],split="validation")
    review.basis.publish_once(folder/"eval-k1.json",values)


def dispatch(folder,name,step,index):
    if train.score_path(folder,step).exists():
        return
    with (folder/f"validation-{step:05d}.log").open("a") as log:
        return subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),name,"--validate",str(step),
                                 "--preferred",str((index+4)%8),"--wait"],stdout=log,stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)


def train_one(folder,j,identity,loaded,index):
    # This CLI runs one role in its own interpreter. Keep the locked trainer on disk unchanged.
    original=train.dispatch
    try:
        train.dispatch=dispatch
        train.train(folder,j,identity,loaded,index)
    finally:
        train.dispatch=original


def on_device(book,role,index,uid,key,work):
    def deadline(*args):
        raise TimeoutError("Device lease exhausted")
    os.environ["CUDA_VISIBLE_DEVICES"]=uid
    previous=signal.signal(signal.SIGALRM,deadline)
    error=None
    try:
        lease=book.begin(role,index,uid,key)
        try:
            signal.alarm(max(1,int(lease["allowed_seconds"]-(time.time()-lease["start"])-5)))
            import torch
            require(not torch.cuda.is_initialized(),"Premature GPU access")
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            require(torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name(0),"Expected one A800")
            print("device",role,uid,flush=True)
            work(index)
        except BaseException:
            error=traceback.format_exc()
            raise
        finally:
            signal.alarm(0)
            receipt=book.finish(lease,error)
        require(receipt["status"]=="passed","Device lease failed")
    finally:
        signal.signal(signal.SIGALRM,previous)


def execute(name,preferred=0,step=0,single=False,wait=False):
    book=ledger.admitted()
    panel=read(review.PANEL)
    require(sha(review.PANEL)==book.pin,"Decision changed during admission")
    j,role=role_for(book,panel,name,step,single)
    identity=ident(name,j,book.pin)
    folder=RUNS/name
    folder.mkdir(parents=True,exist_ok=True)
    action=role.split("/")[1]
    done=folder/"eval-k1.json" if single else train.score_path(folder,step) if step else folder/"trained.json"
    with train.screen.claim(folder/(action+".lock")) as owned:
        if owned is None:
            return
        history=book.snapshot()["history"]
        past=history.get(role,[])
        if done.is_file():
            require(past and past[-1]["status"]=="passed" and read(done)["run_key"]==identity["run_key"]
                    ==past[-1]["run_key"],"Output has no matching successful lease")
            return
        require(ledger.capacity.available_seconds(book.plan,role,history)>=15,"No remaining device budget")
        if step or (single and name not in panel["reused"]):
            require(read(folder/"identity.json")==identity,"Changed review identity")
        else:
            review.basis.publish_once(folder/"identity.json",identity)
        if step:
            require(train.snapshot(folder,step).is_file(),"Missing validation checkpoint")
        best=selected(book,panel,name,j,identity) if single else None
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        loaded=None if step or single else train.preload(j)
        def work(i):
            if single:
                same_weight(folder,j,identity,best)
            elif step:
                train.validate(folder,j,identity,step)
            else:
                train_one(folder,j,identity,loaded,i)
            require(read(done)["run_key"]==identity["run_key"],"Missing or mismatched result")
        queue=train.screen.QUEUE
        while True:
            devices=queue["idle_devices"]()
            for i in sorted(devices,key=lambda x:(x-preferred)%8):
                uid=devices[i]
                with train.screen.claim(queue["OUT"]/"locks"/f"device-{uid}.lock") as device:
                    if device is None or queue["idle_devices"]().get(i)!=uid:
                        continue
                    require(sha(review.PANEL)==book.pin,"Decision changed while waiting")
                    return on_device(book,role,i,uid,identity["run_key"],work)
            if not wait:
                raise RuntimeError("No idle A800")
            time.sleep(25)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",nargs="?")
    p.add_argument("--preferred",type=int,default=0)
    p.add_argument("--wait",action="store_true")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--validate",type=int,choices=train.GRID)
    g.add_argument("--eval-k1",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.check:
        if review.PANEL.exists():
            admitted=ledger.admitted()
            print("Admitted review names",sorted(admitted.names.values()))
        else:
            require(not (ledger.DIR/"lease-history.json").exists(),"Unexpected review history")
            print("Waiting for the complete comparison. No review selection or GPU lease.")
    elif not args.name:
        p.error("Specify one frozen review name")
    else:
        execute(args.name,args.preferred,args.validate or 0,args.eval_k1,args.wait)
