"""Build only missing medium FP32 rows after signed data acceptance and exact token alignment."""
import argparse
import fcntl
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import runpy
import signal
import socket
import sys
import tempfile
import time
import traceback

from v04_scale_inventory import ROOT,SCALE,read,require,sha
from v04_scale_prealign import put
import v04_scale_pack as pack

HOST=socket.gethostname().split(".")[0]
DIR=SCALE/"teacher"
MARK=DIR/"cache.json"
WEIGHTS=Path("assets/checkpoints/progen2-medium")
QUEUE=Path("scripts/evaluate-formal-queue.py")
QPIN="120af8bdf3151d8c53d54b821a2e102c494d8632b774346166de2cb7d8455ee7"
PACKPIN="bf1d0fd817be7285554622c441e3a3c0da5e39daa4fb97a87386e28d42f5d59d"
PARTS=64
ADDED=694050
LIMIT=720
BATCH=16


def bounds(part,n=ADDED,parts=PARTS):
    require(type(part)==int and 0<=part<parts<=n,"Bad part index")
    return n*part//parts,n*(part+1)//parts


def tag(part):
    return f"shard-{part:02d}"


def allowance(receipts,part):
    elapsed=0.
    for attempt,r in enumerate(receipts,1):
        require(r["part"]==part and r["attempt"]==attempt and r["status"]=="failed" and "end" in r
                and r["end"]>=r["start"] and r["script"]==sha(__file__),"Inspect existing teacher attempt")
        elapsed+=r["end"]-r["start"]
    return math.floor(LIMIT-elapsed)


def fixed():
    require(sha(pack.__file__)==PACKPIN and sha(QUEUE)==QPIN,"Changed token or device code")
    meta=pack.metadata()
    budget=read(pack.protocol.PANEL)
    require(budget["estimates"]["cores"]+PARTS*LIMIT/3600<budget["ceilings"]["planning_limit_each"]
            and budget["ceilings"]["data"]==88,"Teacher reserve over budget")
    return meta["teacher_source"]


def inputs():
    source=fixed()
    data=pack.check()
    require(sha(WEIGHTS/"pytorch_model.bin")==source["teacher"] and sha(WEIGHTS/"config.json")==source["teacher_config"]
            and data["source"]["tokenizer"]==source["tokenizer"],"Original teacher or tokenizer mismatch")
    return dict(script=sha(__file__),index=sha(pack.PACK/"inputs.json"),prior=data["source"]["teacher_cache"],
                acceptance=data["source"]["acceptance"],teacher=source["teacher"],teacher_config=source["teacher_config"],
                tokenizer=source["tokenizer"],new_positions=data["new_positions"],manifest=data["source"]["manifest"],
                train_fasta=data["source"]["train_fasta"],protocol=pack.PROTOCOL)


def load_arrays():
    import numpy as np
    ids,offsets,old=[np.load(pack.PACK/k,mmap_mode="r",allow_pickle=False) for k in pack.PARTS[:3]]
    require(len(offsets)==793201 and offsets[0]==0 and offsets[-1]==len(ids) and len(old)==793200
            and np.array_equal(np.sort(old[old>=0]),np.arange(99150)) and int((old==-1).sum())==ADDED,
            "Old row map incomplete")
    new=np.flatnonzero(old<0)
    lengths=np.diff(offsets)-2
    require(lengths.min()>=50 and lengths.max()<=512 and lengths[old>=0].sum()==25003178
            and lengths[new].sum()==SOURCE["new_positions"],"Position count mismatch")
    return ids,offsets,new,lengths


def part_info(part,new,lengths):
    import numpy as np
    lo,hi=bounds(part)
    rows=new[lo:hi]
    offsets=np.zeros(len(rows)+1,dtype="<i8")
    np.cumsum(lengths[rows],out=offsets[1:])
    proof=hashlib.sha256(rows.astype("<i8",copy=False).tobytes()+offsets.tobytes()).hexdigest()
    return rows,offsets,proof


def validate_header(h,part,source):
    lo,hi=bounds(part)
    require(h["source"]==source and h["part"]==part and h["range"]==[lo,hi] and h["computed"]==hi-lo
            and h["vocab"]==32 and h["dtype"]=="float32" and 50*(hi-lo)<=h["residues"]<=512*(hi-lo) and h["attempt"]>0
            and h["probes"]==[0,(hi-lo)//2,hi-lo-1] and len(h["max_abs"])==3
            and all(math.isfinite(e) and 0<=e<=.001 for e in h["max_abs"]),"Bad teacher header")


def check_part(part,source,checksum=True):
    dst=DIR/tag(part)
    h=read(dst/"header.json")
    validate_header(h,part,source)
    if checksum:
        require(sha(dst/"values.npy")==h["sha256"],"Changed teacher values")
    return h


def calculate(part,model,attempt,uid):
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence
    if model is None:
        from export_reference import ProGenForCausalLM
        model=ProGenForCausalLM.from_pretrained(WEIGHTS,local_files_only=True).float().cuda().eval()
        require(model.lm_head.out_features==32,"Wrong vocabulary")
    rows,ends,order=part_info(part,NEW,LENGTHS)
    def item(j,full=False):
        index=rows[j]
        return torch.tensor(IDS[OFF[index]:OFF[index+1]-(0 if full else 1)],dtype=torch.long)
    with tempfile.TemporaryDirectory(dir=DIR,prefix=".teacher-") as tmp:
        stage=Path(tmp)/tag(part)
        stage.mkdir()
        dest=stage/"values.npy"
        values=np.lib.format.open_memmap(dest,mode="w+",dtype=np.float32,shape=(int(ends[-1]),32))
        by_length=np.argsort(LENGTHS[rows],kind="stable")
        with torch.inference_mode():
            for start in range(0,len(rows),BATCH):
                batch=by_length[start:start+BATCH]
                ids=pad_sequence([item(i) for i in batch],batch_first=True,padding_value=0).cuda()
                out=model(ids,attention_mask=ids.ne(0),use_cache=False).logits.float().cpu().numpy()
                for j,logits in zip(batch,out,strict=True):
                    values[ends[j]:ends[j+1]]=logits[:ends[j+1]-ends[j]]
            probes=[0,len(rows)//2,len(rows)-1]
            errors=[]
            for j in probes:
                ids=item(j,True)[None,:].cuda()
                truth=model(ids,use_cache=False).logits[0,:ids.shape[1]-2].float().cpu().numpy()
                errors.append(float(np.max(np.abs(values[ends[j]:ends[j+1]]-truth))))
        for start in range(0,len(values),65536):
            require(bool(np.isfinite(values[start:start+65536]).all()),"Non-finite teacher value")
        values.flush()
        del values
        h=dict(part=part,source=SOURCE,range=list(bounds(part)),computed=len(rows),residues=int(ends[-1]),
               dtype="float32",vocab=32,order_sha256=order,sha256=sha(dest),attempt=attempt,host=HOST,
               uuid=uid,probes=probes,max_abs=errors)
        validate_header(h,part,SOURCE)
        put(stage/"header.json",h)
        os.rename(stage,DIR/tag(part))
    return model


def timeout(*_):
    raise TimeoutError("Teacher part device lease exhausted")


def worker(device,uid):
    model=None
    claim=Q["claim"]
    with claim(Q["OUT"]/"locks"/f"device-{uid}.lock") as lock:
        if lock is None or Q["idle_devices"]().get(device)!=uid:
            return
        os.environ.update(CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        signal.signal(signal.SIGALRM,timeout)
        for part in range(PARTS):
            name=tag(part)
            if (DIR/name).exists():
                continue
            with claim(DIR/"locks"/(name+".lock")) as owned:
                if owned is None or (DIR/name).exists():
                    continue
                prior=[read(p) for p in sorted(DIR.glob(name+".*.attempt.json"))]
                cap=allowance(prior,part)
                require(cap>15,"Insufficient budget for another teacher attempt")
                number=len(prior)+1
                record=DIR/f"{name}.{number:03d}.attempt.json"
                info=dict(start=time.time(),part=part,attempt=number,status="running",host=HOST,uuid=uid,
                          index=device,pid=os.getpid(),allowed_seconds=cap,source=SOURCE,script=sha(__file__))
                put(record,info)
                print(HOST,device,name,"start",flush=True)
                try:
                    signal.alarm(cap-5)
                    if model is None:
                        import torch
                        torch.backends.cuda.matmul.allow_tf32=False
                        torch.backends.cudnn.allow_tf32=False
                    model=calculate(part,model,number,uid)
                    info["status"]="passed"
                except BaseException:
                    info.update(status="failed",error=traceback.format_exc()[-1800:])
                    raise
                finally:
                    signal.alarm(0)
                    info["end"]=time.time()
                    info["gpu_hours"]=(info["end"]-info["start"])/3600
                    put(record,info)
                print(HOST,device,name,"passed",round(info["gpu_hours"]*3600,2),flush=True)


def finalize():
    import numpy as np
    headers=[]
    residues=0
    duration=0.
    for part in range(PARTS):
        h=check_part(part,SOURCE)
        folder=DIR/tag(part)
        rows,ends,order=part_info(part,NEW,LENGTHS)
        values=np.load(folder/"values.npy",mmap_mode="r",allow_pickle=False)
        require(values.shape==(int(ends[-1]),32) and values.dtype==np.float32 and h["residues"]==int(ends[-1])
                and h["order_sha256"]==order,"Changed row assignment or shape")
        attempts=[read(p) for p in sorted(DIR.glob(tag(part)+".*.attempt.json"))]
        require(len(attempts)==h["attempt"] and attempts[-1]["status"]=="passed" and
                attempts[-1]["uuid"]==h["uuid"] and all(r["source"]==SOURCE and r["part"]==part
                and r["status"]==("passed" if i==len(attempts) else "failed") and r["attempt"]==i
                and r["end"]>=r["start"] for i,r in enumerate(attempts,1)),"Incomplete device receipts")
        elapsed=sum(r["end"]-r["start"] for r in attempts)
        require(elapsed<=LIMIT,"Part exceeded its reserve")
        duration+=elapsed
        residues+=h["residues"]
        headers.append(sha(folder/"header.json"))
    require(residues==SOURCE["new_positions"] and SOURCE==inputs(),"Input or position drift")
    return dict(source=SOURCE,header_sha256=headers,computed=ADDED,prior=99150,new_positions=residues,
                prior_positions=25003178,gpu_hours=duration/3600,vocab=32,dtype="float32",
                semantics="Ordered novel rows only. Position t predicts the residue at t+1. No EOS or padding.")


def ready():
    return all((DIR/tag(i)/"header.json").exists() for i in range(PARTS))


def main():
    global Q,SOURCE,IDS,OFF,NEW,LENGTHS
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT))
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    fixed()
    if args.check and not (pack.PACK/"inputs.json").exists():
        print("Pending accepted token index. No devices requested.")
        return
    DIR.mkdir(exist_ok=True)
    with (DIR/(HOST+(".check.lock" if args.check else ".lock"))).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while args.wait and not (pack.PACK/"inputs.json").is_file():
            time.sleep(20)
        SOURCE=inputs()
        IDS,OFF,NEW,LENGTHS=load_arrays()
        if args.check:
            if MARK.exists():
                require(read(MARK)==finalize(),"Changed cache manifest")
                print("Final cache verified")
            else:
                completed=[check_part(i,SOURCE) for i in range(PARTS) if (DIR/tag(i)/"header.json").is_file()]
                print("Partial cache verified",len(completed),"of",PARTS)
            return
        Q=runpy.run_path(str(QUEUE))
        ctx=multiprocessing.get_context("fork")
        while not ready() and not MARK.exists():
            devices=Q["idle_devices"]()
            workers=[ctx.Process(target=worker,args=(i,uid)) for i,uid in devices.items()]
            for child in workers:
                child.start()
            for child in workers:
                child.join()
            require(all(c.exitcode==0 for c in workers),"Review failed teacher attempts")
            if not args.wait or ready():
                break
            time.sleep(30)
        if ready():
            with Q["claim"](DIR/"locks"/"finalize.lock") as lock:
                if lock is not None and not MARK.exists():
                    for _ in range(30):
                        if not any(read(p)["status"]=="running" for p in DIR.glob("*.attempt.json")):
                            break
                        time.sleep(1)
                    put(MARK,finalize())
                    print("Published",MARK,flush=True)


if __name__=="__main__":
    main()
