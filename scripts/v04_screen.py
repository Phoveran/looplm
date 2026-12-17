"""Execute one pinned v04 stage-2 student or score one of its ten validation checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = Path("runs/improve-v04/screen")
BUDGET = "fc12e7e0c7bd09aa7ed91e7748043d6b82f415c0732d2cd23b9e7e3ff6adc7a5"
QUEUE = runpy.run_path("scripts/evaluate-formal-queue.py")
claim = QUEUE["claim"]
digest = QUEUE["file_sha"]
HOST = socket.gethostname().split(".")[0]


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    tmp = path.with_name(f".{path.name}.{HOST}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def budget():
    path = OUT/"budget.json"
    if digest(path)!=BUDGET:
        raise ValueError("Unrecognized budget")
    b = read(path)
    for file,pin in b["code"].items():
        if digest(Path(file))!=pin:
            raise ValueError("Source changed: "+file)
    assert sum(j["max_seconds"] for j in b["jobs"].values()) <= 48*3600-210
    return b


def quotas(j):
    val = math.ceil(1.5*j["validation_seconds"]+65)
    return j["max_seconds"]-10*val, val


def key(name):
    return hashlib.sha256((BUDGET+" seed=42 "+name).encode()).hexdigest()


def snapshot(folder,step):
    return folder/f"step-{step:05d}.pt"


def score_path(folder,step):
    return folder/f"validation-{step:05d}.json"


def finish(folder,b):
    paths = [score_path(folder,s) for s in b["validation_steps"]]
    if not (folder/"trained.json").is_file() or not all(p.is_file() for p in paths):
        return
    rows = [read(p) for p in paths]
    for step,row in zip(b["validation_steps"],rows,strict=True):
        assert row["step"]==step and row["budget_sha256"]==BUDGET
        assert row["residues"]==619581 and row["sequences"]==2479 and math.isfinite(row["residue_nll"])
    best = min(rows,key=lambda x:(x["residue_nll"],x["step"]))
    publish(folder/"chosen.json",dict(best=best,final=rows[-1],curve=[x["residue_nll"] for x in rows]))


def score(name,j,b,folder,step):
    from v04_runtime import build, load_data, torch, validate
    ck = snapshot(folder,step)
    identity = digest(ck)
    cfg,data,eos,_ = load_data(False)
    state,_,_,_ = build(cfg,j["w"],j["full"],b["steps"],42,key(name))
    model = state["model"]
    saved = torch.load(ck,weights_only=True,mmap=True,map_location="cpu")
    assert saved["run_key"]==key(name) and saved["cursor"]["global_step"]==step
    trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
    assert saved["adapter"].keys()==trainable.keys()
    with torch.no_grad():
        for n,p in trainable.items():
            p.copy_(saved["adapter"][n])
    values = validate(model,j["k"],data["validation"],eos)
    assert values["sequences"]==2479 and values["residues"]==619581
    assert identity==digest(ck)
    values.update(step=step,checkpoint=str(ck),sha256=identity,k=j["k"],w=j["w"],budget_sha256=BUDGET)
    publish(score_path(folder,step),values)
    finish(folder,b)
    print("validated",name,step,values["residue_nll"],flush=True)


def launch_validation(name,folder,step,index):
    if score_path(folder,step).exists():
        return
    with (folder/f"validation-{step:05d}.log").open("a") as log:
        return subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),name,
                                 "--validate",str(step),"--preferred",str((index+4)%8)],
                                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                start_new_session=True,close_fds=True)


def train(name,j,b,folder,index):
    from v04_runtime import (torch,build,load_data,fingerprint,TrainingCursor,advance)
    from progen_loop.resume import save_checkpoint,restore_checkpoint
    from progen_loop.training import _rewind_log
    cfg,data,_,teacher = load_data(j["kd"])
    state,tc,original,adapters = build(cfg,j["w"],j["full"],b["steps"],42,key(name))
    assert fingerprint(original)==j["initial_base"] and fingerprint(adapters)==j["initial_adapter"]
    order = torch.randperm(len(data["train"]),generator=state["sampler"])
    assert hashlib.sha256(order.numpy().tobytes()).hexdigest()==j["order"]
    cursor = TrainingCursor(0,0,0,order)
    paths = [(s,snapshot(folder,s)) for s in b["validation_steps"] if snapshot(folder,s).is_file()]
    log_path = folder/"steps.jsonl"
    if paths:
        last,ck = max(paths)
        assert all(snapshot(folder,s).exists() for s in b["validation_steps"] if s<=last)
        cursor = restore_checkpoint(ck,**state)
        assert cursor.global_step==last and len(cursor.order)==len(data["train"])
    _rewind_log(log_path,cursor.global_step)
    seen = 0
    if log_path.exists():
        with log_path.open() as log:
            for seen,line in enumerate(log,1):
                assert json.loads(line)["global_step"]==seen
    if seen!=cursor.global_step:
        raise ValueError("Incomplete training log for resume")
    ident = dict(name=name,seed=42,budget_sha256=BUDGET,run_key=key(name),spec=j,steps=b["steps"],
                 validation_steps=b["validation_steps"],inputs=b["inputs_sha256"])
    if (folder/"identity.json").exists() and read(folder/"identity.json")!=ident:
        raise ValueError("Changed run")
    publish(folder/"identity.json",ident)
    children = []
    with log_path.open("a",buffering=1) as stream:
        while cursor.global_step<b["steps"]:
            base_lr = state["optimizer"].param_groups[-1]["lr"] if j["full"] else 0.
            row = advance(state,cursor,tc,data["train"],teacher,j["k"])
            row.update(backbone_lr=base_lr,finished_at=time.time(),training_nll=row["loss_sum"]/row["target_tokens"])
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            s = cursor.global_step
            if s==1 or s%100==0:
                print(name,s,row["training_nll"],row["step_seconds"],flush=True)
            if s in b["validation_steps"]:
                stream.flush()
                os.fsync(stream.fileno())
                save_checkpoint(snapshot(folder,s),cursor=cursor,**state)
                proc = launch_validation(name,folder,s,index)
                if proc is not None:
                    children.append(proc)
                children = [p for p in children if p.poll() is None]
    assert (fingerprint(original)!=j["initial_base"])==j["full"]
    assert fingerprint(adapters)!=j["initial_adapter"]
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(rows)==b["steps"] and sum(r["residue_tokens"] for r in rows)==50006356
    assert sum(r["sequences"] for r in rows)==198300
    publish(folder/"trained.json",dict(steps=len(rows),residues=50006356,steps_sha256=digest(log_path),
                                       budget_sha256=BUDGET,completed_at=time.time()))
    finish(folder,b)


def execute(name,preferred,step):
    b = budget()
    if name in b["reused"]:
        raise ValueError("Historical control already validated")
    j = b["jobs"][name]
    folder = OUT/"runs"/name
    folder.mkdir(parents=True,exist_ok=True)
    role = f"val-{step:05d}" if step else "train"
    if step and (step not in b["validation_steps"] or not snapshot(folder,step).is_file()):
        raise ValueError("Missing or out-of-protocol checkpoint")
    completed = score_path(folder,step) if step else folder/"trained.json"
    with claim(folder/(role+".lock")) as job_lock:
        if job_lock is None or completed.is_file():
            return
        prev = [read(p) for p in folder.glob(role+".*.attempt.json")]
        if any("end" not in r for r in prev):
            raise RuntimeError("Review unfinished device receipt before retry")
        cap = quotas(j)[int(bool(step))] - sum(r["end"]-r["start"] for r in prev)
        if cap<10:
            raise RuntimeError("No remaining time for this unit")
        devices = QUEUE["idle_devices"]()
        for idx in sorted(devices,key=lambda i:(i-preferred)%8):
            uid = devices[idx]
            with claim(QUEUE["OUT"]/"locks"/f"device-{uid}.lock") as device:
                if device is None or QUEUE["idle_devices"]().get(idx)!=uid:
                    continue
                attempt = folder/f"{role}.{len(prev)+1}.attempt.json"
                info = dict(name=name,role=role,index=idx,uuid=uid,host=HOST,pid=os.getpid(),
                            budget_sha256=BUDGET,runner_sha256=digest(Path(__file__)),
                            status="running",start=time.time(),allowed_seconds=math.floor(cap))
                publish(attempt,info)
                print("start",info,flush=True)
                def expired(*_):
                    raise TimeoutError("Unit GPU-hour limit")
                signal.signal(signal.SIGALRM,expired)
                signal.alarm(math.floor(cap)-2)
                try:
                    os.environ.update(CUDA_VISIBLE_DEVICES=uid,CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                      OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false",
                                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
                    import torch
                    torch.use_deterministic_algorithms(True)
                    torch.backends.cuda.matmul.allow_tf32=False
                    torch.backends.cudnn.allow_tf32=False
                    if step:
                        score(name,j,b,folder,step)
                    else:
                        train(name,j,b,folder,idx)
                    info["status"]="passed"
                except BaseException:
                    info.update(status="failed",error=traceback.format_exc())
                    raise
                finally:
                    signal.alarm(0)
                    info["end"]=time.time()
                    info["gpu_hours"]=(info["end"]-info["start"])/3600
                    publish(attempt,info)
                return
    raise SystemExit("No idle A800 available. Work remains pending.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--preferred",type=int,default=0)
    parser.add_argument("--validate",type=int,default=0)
    args=parser.parse_args()
    execute(args.job,args.preferred,args.validate)
