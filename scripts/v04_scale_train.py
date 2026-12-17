"""Execute the six admitted stage-3 comparisons. Only the validation split can be scored here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import v04_scale_protocol as protocol
import v04_scale_teacher as teacher
import v04_screen as screen
from v04_scale_inventory import ROOT,SCALE,read,require,sha

os.chdir(ROOT)
PACK=teacher.pack
RUNS=SCALE/"runs"
SOURCE=dict(acceptance="415309a2ca5ae196bd7ba85b3f55352c55947fed606e2a20b70b59f13b0ad8d8",
            index="de9e5b65de50e1a5d8ff772ad0ce34a605a5743136980dabdcb78b6d2a9914af",
            cache="f621a5545bf61e9367815e6877ed985ee8e898bc70019c86b1ddf7ea9c75262e",
            protocol="fc9c685fdf678880a5f006698f1d8b1436d1254fa06f1b82724691d080edbe07")
TOTAL=dict(base=200025424,expanded=199683814)
QUOTA=dict(train=41400,validation=300)
GRID=protocol.STEP_GRID
publish=screen.publish
snapshot=screen.snapshot
score_path=screen.score_path


def admission():
    require(__debug__ and sha(teacher.__file__)=="23b79344589397d32911d057611fb95df0ce34572ff45281940cabc0da58054a"
            and sha(screen.__file__)=="df4db3a500e9179ba941b5cbc52f6d5234a94b14055ab44d41604d69bf8d4fc9"
            and sha("scripts/v04_runtime.py")==protocol.RUNTIME
            and sha(PACK.ADMISSION)==SOURCE["acceptance"] and sha(PACK.PACK/"inputs.json")==SOURCE["index"]
            and sha(teacher.MARK)==SOURCE["cache"] and sha(protocol.PANEL)==SOURCE["protocol"],"Unrecognized scale input")
    teacher.fixed()
    b=read(protocol.PANEL)
    a=read(PACK.ADMISSION)
    idx=read(PACK.PACK/"inputs.json")
    cache=read(teacher.MARK)
    require(all(cache["source"][k]==SOURCE[k] for k in ("acceptance","index","protocol"))
            and idx["source"]["acceptance"]==SOURCE["acceptance"] and idx["source"]["teacher_cache"]==cache["source"]["prior"]
            and a["status"]=="accepted" and a["new_cross_hits"]==a["exact_overlaps"]==0 and a["strata"]==12
            and a["counts"]["residue_tokens"]==idx["residues"]==TOTAL["expanded"]
            and cache["computed"]==idx["additional"]==694050 and cache["prior"]==99150
            and cache["new_positions"]+cache["prior_positions"]==TOTAL["expanded"]
            and cache["prior_positions"]*8==TOTAL["base"] and len(cache["header_sha256"])==teacher.PARTS
            and b["validation_steps"]==GRID and len(b["jobs"])==6
            and 0<cache["gpu_hours"]<=12.8 and
            cache["gpu_hours"]+6*(QUOTA["train"]+10*QUOTA["validation"])/3600<=b["ceilings"]["data"]==88,
            "Unmatched panel, schedule or GPU budget")
    return b


def ident(name,j):
    info=dict(name=name,script=sha(__file__),spec=j,source=SOURCE,steps=protocol.STEPS,
              validation_steps=GRID,residues=TOTAL[j["pool"]],quotas=QUOTA)
    return dict(info,run_key=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest())


class Sequences:
    def __init__(self,ids,off):
        self.ids,self.off=ids,off

    def __len__(self):
        return len(self.off)-1

    def __getitem__(self,i):
        return self.ids[int(self.off[i]):int(self.off[i+1])]


class JointTeacher:
    """Index directly by the frozen FASTA row. Old IDs never index an incremental array."""
    def __init__(self,prior,old,new,lengths,source,headers):
        import numpy as np
        self.prior,self.old,self.lengths=prior,old,lengths
        self.which=np.full(len(old),-1,dtype=np.int16)
        self.starts=np.zeros(len(old),dtype=np.int64)
        self.values=[None]*teacher.PARTS
        def load(part):
            folder=teacher.DIR/teacher.tag(part)
            require(sha(folder/"header.json")==headers[part],"Changed teacher header")
            h=teacher.check_part(part,source,False)
            rows,ends,pin=teacher.part_info(part,new,lengths)
            require(h["order_sha256"]==pin and h["residues"]==int(ends[-1]),"Wrong teacher target ordering")
            blob=(folder/"values.npy").read_bytes()
            require(hashlib.sha256(blob).hexdigest()==h["sha256"],"Teacher array changed")
            arr=np.load(io.BytesIO(blob),allow_pickle=False)
            require(arr.dtype==np.float32 and arr.shape==(int(ends[-1]),32),"Wrong teacher array shape")
            self.which[rows]=part
            self.starts[rows]=ends[:-1]
            self.values[part]=arr
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(load,range(teacher.PARTS)):
                pass
        require(np.array_equal(self.which>=0,old<0),"Incomplete teacher mapping")

    def attach(self,prior):
        import numpy as np
        require(len(prior.rows)==99150 and all(prior.rows[int(self.old[i])][4]==self.lengths[i]
                for i in np.flatnonzero(self.old>=0)),
                "Old target count mismatch")
        self.prior=prior

    def __getitem__(self,i):
        previous=int(self.old[i])
        if previous>=0:
            return self.prior[previous]
        k=int(self.which[i])
        start=int(self.starts[i])
        require(k>=0,"Unassigned new row")
        return self.values[k][start:start+int(self.lengths[i])]


def preload(j):
    if j["pool"]=="base":
        return None
    import numpy as np
    info=read(PACK.PACK/"inputs.json")
    for file,pin in info["outputs"].items():
        require(sha(PACK.PACK/file)==pin,"Changed packed input "+file)
    cache=read(teacher.MARK)
    teacher.SOURCE=cache["source"]
    ids,off,new,lengths=teacher.load_arrays()
    old=np.load(PACK.PACK/"base-index.npy",allow_pickle=False)
    require((ids[off[:-1]]==info["bos"]).all() and (ids[off[1:]-1]==info["eos"]).all(),"Bad BOS/EOS")
    joint=JointTeacher(None,old,new,lengths,cache["source"],cache["header_sha256"]) if j["kd"] else None
    return np.array(ids,copy=True),off,lengths,joint


def dataset(j,loaded):
    import numpy as np
    from v04_runtime import load_data,torch
    cfg,data,eos,kd=load_data(j["kd"])
    cfg["training"]["epochs"]=j["epochs"]
    if j["pool"]=="base":
        data["lengths"]=np.array([len(s)-2 for s in data["train"]],dtype=np.int64)
    else:
        ids,off,lengths,joint=loaded
        require(read(PACK.PACK/"inputs.json")["eos"]==eos,"Inconsistent EOS")
        data["train"]=Sequences(torch.from_numpy(ids).long(),off)
        data["lengths"]=lengths
        if kd is not None:
            joint.attach(kd)
            kd=joint
    require(len(data["train"])==j["sequences"] and int(data["lengths"].sum())*j["epochs"]==TOTAL[j["pool"]]
            and (kd is not None)==j["kd"],"Exposure mismatch")
    return cfg,data,kd


def verify_step(j,row,expected,lengths):
    s=row["global_step"]
    epoch,lo,hi,idx=expected
    arr=idx.numpy()
    require((epoch,lo,hi)==protocol.positions(s,j["sequences"]) and row["epoch"]==epoch and row["next_sample"]==hi
            and row["sequences"]==hi-lo and row["sample_sha256"]==hashlib.sha256(arr.tobytes()).hexdigest()
            and row["residue_tokens"]==int(lengths[arr].sum()) and row["target_tokens"]==row["residue_tokens"]+hi-lo
            and row["k_train"]==j["k"] and ("residue_kl_sum" in row)==j["kd"]
            and math.isclose(row["learning_rate"],protocol.lr(s,1e-4),abs_tol=1e-17)
            and math.isclose(row["backbone_lr"],protocol.lr(s,1e-5) if j["full"] else 0.,abs_tol=1e-18)
            and math.isfinite(row["training_nll"]) and math.isfinite(row.get("objective_mean",0.))
            and math.isfinite(row.get("residue_kl_sum",0.)),"Unexpected sample, learning rate or loss at "+str(s))


def finish(folder,identity):
    files=[score_path(folder,s) for s in GRID]
    if not (folder/"trained.json").is_file() or not all(f.is_file() for f in files):
        return
    scores=[read(p) for p in files]
    require(all(r["step"]==s and r["run_key"]==identity["run_key"] for s,r in zip(GRID,scores)),
            "Validation belongs to another job")
    publish(folder/"chosen.json",dict(best=protocol.gate_scores(scores),final=scores[-1],
                                       curve=[x["residue_nll"] for x in scores],run_key=identity["run_key"]))


def validate(folder,j,identity,step):
    from v04_runtime import build,load_data,torch,validate as evaluate
    ck=snapshot(folder,step)
    before=sha(ck)
    cfg,data,eos,_=load_data(False)
    cfg["training"]["epochs"]=j["epochs"]
    state,_,_,_=build(cfg,j["w"],j["full"],j["steps"],j["seed"],identity["run_key"])
    model=state["model"]
    saved=torch.load(ck,weights_only=True,mmap=True,map_location="cpu")
    active={n:p for n,p in model.named_parameters() if p.requires_grad}
    require(saved["run_key"]==identity["run_key"] and saved["cursor"]["global_step"]==step
            and active.keys()==saved["adapter"].keys(),"Wrong validation checkpoint")
    with torch.no_grad():
        for name,p in active.items():
            p.copy_(saved["adapter"][name])
    values=evaluate(model,j["k"],data["validation"],eos)
    require(before==sha(ck) and values["residues"]==619581 and values["sequences"]==2479,
            "Changed checkpoint or validation population")
    values.update(step=step,checkpoint=str(ck),sha256=before,k=j["k"],w=j["w"],run_key=identity["run_key"],
                  budget_sha256=protocol.BUDGET,protocol=SOURCE["protocol"])
    publish(score_path(folder,step),values)
    finish(folder,identity)
    print("validated",identity["name"],step,values["residue_nll"],flush=True)


def dispatch(folder,name,step,index):
    if score_path(folder,step).exists():
        return
    with (folder/f"validation-{step:05d}.log").open("a") as out:
        return subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),name,"--validate",str(step),
                                 "--preferred",str((index+4)%8),"--wait"],
                                stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                start_new_session=True,close_fds=True)


def train(folder,j,identity,loaded,device):
    from v04_runtime import torch,build,advance,TrainingCursor,fingerprint
    from progen_loop.training import _rewind_log
    from progen_loop.resume import save_checkpoint,restore_checkpoint
    cfg,data,kd=dataset(j,loaded)
    state,tc,original,adapters=build(cfg,j["w"],j["full"],j["steps"],j["seed"],identity["run_key"])
    require(fingerprint(original)==j["initial_base"] and fingerprint(adapters)==j["initial_adapter"],
            "Different official initialization")
    cursor=TrainingCursor(0,0,0,torch.randperm(len(data["train"]),generator=state["sampler"]))
    ready=[s for s in GRID if snapshot(folder,s).is_file()]
    require(ready==GRID[:len(ready)],"Missing prior checkpoint")
    if ready:
        cursor=restore_checkpoint(snapshot(folder,ready[-1]),**state)
        require(cursor.global_step==ready[-1] and len(cursor.order)==j["sequences"],"Incorrect resume state")
    path=folder/"steps.jsonl"
    _rewind_log(path,cursor.global_step)
    expected=protocol.order_stream(j["sequences"],j["seed"])
    n=residues=done=0
    children=[]
    if path.exists():
        with path.open() as f:
            for done,line in enumerate(f,1):
                r=json.loads(line)
                require(r["global_step"]==done,"Discontinuous log")
                verify_step(j,r,next(expected),data["lengths"])
                n+=r["sequences"]
                residues+=r["residue_tokens"]
    require(done==cursor.global_step,"Missing resume log")
    for step in ready:
        proc=dispatch(folder,identity["name"],step,device)
        if proc is not None:
            children.append(proc)
    start=time.time()
    with path.open("a",buffering=1) as out:
        while cursor.global_step<j["steps"]:
            lr=state["optimizer"].param_groups[-1]["lr"] if j["full"] else 0.
            r=advance(state,cursor,tc,data["train"],kd,j["k"])
            r.update(backbone_lr=lr,finished_at=time.time(),training_nll=r["loss_sum"]/r["target_tokens"])
            verify_step(j,r,next(expected),data["lengths"])
            out.write(json.dumps(r,allow_nan=False)+"\n")
            n+=r["sequences"]
            residues+=r["residue_tokens"]
            s=cursor.global_step
            if s==1 or s%100==0:
                print(identity["name"],s,r["training_nll"],r["step_seconds"],flush=True)
            if s in GRID:
                out.flush()
                os.fsync(out.fileno())
                save_checkpoint(snapshot(folder,s),cursor=cursor,**state)
                proc=dispatch(folder,identity["name"],s,device)
                if proc is not None:
                    children.append(proc)
                children=[p for p in children if p.poll() is None]
    require(n==793200 and residues==identity["residues"] and (fingerprint(original)!=j["initial_base"])==j["full"]
            and fingerprint(adapters)!=j["initial_adapter"],"Training coverage or update mismatch")
    publish(folder/"trained.json",dict(steps=j["steps"],sequences=n,residues=residues,steps_sha256=sha(path),
                run_key=identity["run_key"],completed_at=time.time(),last_session_seconds=time.time()-start))
    finish(folder,identity)


def remaining(prior,role,identity):
    limit=QUOTA["train" if role=="train" else "validation"]
    for i,r in enumerate(prior,1):
        require(r["run_key"]==identity["run_key"] and r["role"]==role and r["attempt"]==i
                and r["status"]=="failed" and r["end"]>=r["start"],"Inspect previous lease before resuming")
        limit-=r["end"]-r["start"]
    return math.floor(limit)


def execute(name,preferred,step,wait):
    b=admission()
    j=b["jobs"][name]
    identity=ident(name,j)
    require(step==0 or step in GRID,"Invalid validation step")
    folder=RUNS/name
    folder.mkdir(parents=True,exist_ok=True)
    role=f"val-{step:05d}" if step else "train"
    done=score_path(folder,step) if step else folder/"trained.json"
    with screen.claim(folder/(role+".lock")) as owned:
        if owned is None or done.is_file():
            return
        idfile=folder/"identity.json"
        if idfile.exists():
            require(read(idfile)==identity,"Run definition changed")
        else:
            require(not step,"No existing run")
            publish(idfile,identity)
        if step:
            require(snapshot(folder,step).is_file(),"No checkpoint")
        past=[read(p) for p in sorted(folder.glob(role+".*.attempt.json"))]
        cap=remaining(past,role,identity)
        require(cap>=15,"Insufficient remaining device time")
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        print("preparing",name,role,"CPU",flush=True)
        loaded=None if step else preload(j)
        print("preload complete",name,role,flush=True)
        while True:
            devices=screen.QUEUE["idle_devices"]()
            for i in sorted(devices,key=lambda x:(x-preferred)%8):
                uid=devices[i]
                with screen.claim(screen.QUEUE["OUT"]/"locks"/f"device-{uid}.lock") as device:
                    if device is None or screen.QUEUE["idle_devices"]().get(i)!=uid:
                        continue
                    os.environ["CUDA_VISIBLE_DEVICES"]=uid
                    record=folder/f"{role}.{len(past)+1:03d}.attempt.json"
                    row=dict(name=name,run_key=identity["run_key"],role=role,attempt=len(past)+1,index=i,uuid=uid,
                             host=screen.HOST,pid=os.getpid(),start=time.time(),allowed_seconds=cap,status="running")
                    publish(record,row)
                    print("device",name,role,uid,flush=True)
                    def deadline(*args):
                        raise TimeoutError("Device lease exhausted")
                    signal.signal(signal.SIGALRM,deadline)
                    try:
                        signal.alarm(cap-5)
                        import torch
                        require(not torch.cuda.is_initialized(),"CUDA initialized before GPU assignment")
                        torch.use_deterministic_algorithms(True)
                        torch.backends.cuda.matmul.allow_tf32=False
                        torch.backends.cudnn.allow_tf32=False
                        require(torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name(0),"Unexpected device")
                        if step:
                            validate(folder,j,identity,step)
                        else:
                            train(folder,j,identity,loaded,i)
                        row["status"]="passed"
                    except BaseException:
                        row.update(status="failed",error=traceback.format_exc()[-2600:])
                        raise
                    finally:
                        signal.alarm(0)
                        row.update(end=time.time())
                        row["gpu_hours"]=(row["end"]-row["start"])/3600
                        publish(record,row)
                    return
            if not wait:
                raise RuntimeError("No idle A800")
            time.sleep(25)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",nargs="?")
    parser.add_argument("--preferred",type=int,default=0)
    parser.add_argument("--validate",type=int,default=0)
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.check:
        b=admission()
        print("Verified jobs",sorted(b["jobs"]),"steps",protocol.STEPS,"validation",GRID)
    else:
        execute(args.job,args.preferred,args.validate,args.wait)
