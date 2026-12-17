"""Audit only the additional query/target pairs. Reuse every immutable base-pool receipt."""
import argparse
from collections import Counter
import fcntl
import multiprocessing
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import time
import traceback

import v04_scale_prealign as align
import v04_scale_preaudit as audit
import v04_scale_inventory as base
import v04_scale_extend_verify as verify
from v04_scale_inventory import ROOT,INPUT,OUT,BINARY,read,sha,require,digest
from v04_scale_extend import D,TAKE,put

AREA=D/"prealign"
EXTRA=AREA/"inputs"
SHARDS=AREA/"shards"
HOST=align.HOST
LAYOUT=(("new","old",20),("old","new",24),("new","new",8),("new","refs",4),("refs","new",2))
VERIFIER="5fb3feee303f98ac05c1c8cd9a3a8ec7b039e03dd79b7b3b9429e1338e55c319"
INDEX="old pool, supplement, protected; each sorted by ID; zero-based uint32 little endian"
OLD=1582613
REFS=44705


def jobs():
    for a,b,n in LAYOUT:
        for i in range(n):
            yield f"{a}-{b}-{i:03d}",a,b,i,n


def domains(old,new,refs):
    return {"old":range(old),"new":range(old,old+new),"refs":range(old+new,old+new+refs)}


def check_dependencies():
    require(sha(verify.__file__)==VERIFIER and sha(INPUT/"inventory.json")==align.PIN
            and sha(align.__file__)==audit.ENGINE and sha(audit.__file__)=="0c7acb20c636c074ddd494d41cd87ae933439dd0e524c8f684a55fb58a269cd0"
            and sha(base.__file__)=="93633d5da349c67c131c3251292148350ef934fc9b561744e4133816b6d2087e"
            and sha(D/"plan.json")==verify.PLAN,"Changed supplemental dependencies")
    inv=base.check_inputs()
    require(inv["pool"]==OLD and inv["protected"]==REFS and
            sha("scripts/build-v04-blind.py")==read(OUT/"blind/freeze.json")["builder_sha256"],"Wrong pinned source")
    return inv


def prepare(inv):
    sample=verify.check_sample()
    original,sets=audit.references(inv)
    b=runpy.run_path("scripts/build-v04-blind.py")
    ids={k for v in sets.values() for k in v}
    hashes={digest(s) for group in sets.values() for s in group.values()}
    ids.update(k.removeprefix("UniRef90_") for k in list(ids))
    for pilot in ("pilot","pilot96"):
        for r in read(Path("runs/data-audit")/pilot/"rows.json"):
            ids.update((r["cluster"],r["accession"]))
            hashes.add(r["seq_sha256"])
    for p in (b["V"]["OUT"],b["D"]/"blind",OUT/"blind",b["D"]/"expanded"):
        for r in audit.rows(p/"splits/manifest.tsv"):
            if p==b["D"]/"expanded" and r["split"]!="validation":
                continue
            ids.update((r["accession"],r["representative_accession"]))
            hashes.add(r["sha256"])
    seqs=b["B"]["read"](verify.S/"extra.fasta")
    require(len(seqs)==2*TAKE and seqs.keys().isdisjoint(original),"Duplicate supplemental candidate")
    for r in audit.rows(base.POOL/"candidates.tsv"):
        require(r["cluster"] not in seqs,"Supplement overlaps earlier candidate IDs")
    reject=Counter()
    with tempfile.TemporaryDirectory(dir=AREA) as tmp:
        stage=Path(tmp)/"inputs"
        stage.mkdir()
        with (stage/"excluded.tsv").open("w") as out:
            out.write("cluster\treason\n")
            for r in audit.rows(verify.S/"extra.tsv"):
                k=r["cluster"]
                reason=base.inspect_row(r,seqs[k],ids,hashes,original)
                if reason:
                    reject[reason]+=1
                    out.write(k+"\t"+reason+"\n")
                    del seqs[k]
        require(len(seqs)+sum(reject.values())==2*TAKE,"Missing exact checks")
        b["S"]["write_fasta"](stage/"new.fasta",seqs,seqs)
        info=dict(plan=verify.PLAN,sample=sample,base=align.PIN,old=OLD,protected=REFS,checked=2*TAKE,
                  excluded=dict(reject),new=len(seqs),script=sha(__file__),finished=time.time(),
                  outputs={p.name:sha(p) for p in stage.iterdir()},no_model_scoring=True)
        put(stage/"inventory.json",info)
        os.rename(stage,EXTRA)
        print("exact checks",info["checked"],"remaining",info["new"],flush=True)


def inventory(checksum=True):
    x=read(EXTRA/"inventory.json")
    require(x["plan"]==verify.PLAN and x["sample"]==sha(verify.S/"summary.json") and x["base"]==align.PIN
            and x["script"]==sha(__file__) and x["old"]==OLD and x["protected"]==REFS and x["no_model_scoring"]
            and x["checked"]==2*TAKE==x["new"]+sum(x["excluded"].values()) and 0<x["new"]<=2*TAKE
            and set(x["outputs"])=={"new.fasta","excluded.tsv"}
            and all((EXTRA/p).is_file() and (not checksum or sha(EXTRA/p)==v) for p,v in x["outputs"].items()),
            "Supplement inventory mismatch")
    return x,sha(EXTRA/"inventory.json")


def validate_pair(job,q,t,di):
    _,a,b,i,n=job
    return q in di[a][i::n] and t in di[b] and q!=t


def receipt(job,pin,new,checksum=True,endpoints=False):
    tag,a,b,i,n=job
    d=SHARDS/tag
    r=read(d/"done.json")
    s=r["report"]
    e=d/"edges.bin"
    di=domains(OLD,new,REFS)
    require(r["inventory"]==pin and r["script"]==sha(__file__) and r["index"]==INDEX
            and r["job"]==list(job) and s["search"]==tag and s["query_count"]==len(di[a][i::n])
            and s["target_count"]==len(di[b]) and 0<=s["qualifying_nonself_rows"]<=s["aligned_rows"]
            and e.stat().st_size==align.PAIR.size*s["qualifying_nonself_rows"]
            and 0<r["threads"]<=40 and (not checksum or sha(e)==r["edges_sha256"]),"Invalid receipt "+tag)
    audit.verify_flags(s,r["threads"])
    if endpoints:
        import numpy as np
        data=np.fromfile(e,dtype="<u4").reshape(-1,2)
        q,t=data.T
        left,right=di[a],di[b]
        require(bool(((q>=left.start)&(q<left.stop)&((q-left.start)%n==i)&(t>=right.start)&(t<right.stop)
                      &(q!=t)).all()),"Bad endpoints "+tag)
    return r


def attempt(job,threads):
    tag,a,b,i,n=job
    target=SHARDS/tag
    with (SHARDS/(tag+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (target/"done.json").exists():
            receipt(job,PIN,NEW,False)
            return
        require(shutil.disk_usage(align.SCRATCH).free>110*1024**3,"Low local scratch space")
        rec=dict(job=list(job),inventory=PIN,index=INDEX,script=sha(__file__),threads=threads,
                 host=HOST,pid=os.getpid(),started=time.time())
        state=SHARDS/(tag+".state.json")
        put(state,dict(rec,status="running"))
        print(HOST,tag,"start",flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=SHARDS,prefix="."+tag) as tmp:
                stage=Path(tmp)/tag
                stage.mkdir()
                path=stage/"edges.bin"
                count=0
                with path.open("wb",buffering=1048576) as out:
                    for q,t,_ in SEARCH.hits(tag,KEYS[a][i::n],KEYS[b]):
                        out.write(align.PAIR.pack(OFFSETS[q],OFFSETS[t]))
                        count+=1
                s=SEARCH.history[-1]
                require(s["qualifying_nonself_rows"]==count and path.stat().st_size==count*8,"Truncated output")
                audit.verify_flags(s,threads)
                rec.update(report=s,edges_sha256=sha(path),finished=time.time())
                put(stage/"done.json",rec)
                os.rename(stage,target)
            receipt(job,PIN,NEW,True,True)
            put(state,dict(rec,status="complete"))
            print(HOST,tag,"done",count,flush=True)
        except Exception:
            put(state,dict(rec,status="failed",error=traceback.format_exc()[-2500:]))
            raise


def worker(threads):
    for job in jobs():
        attempt(job,threads)


def main(args):
    global KEYS,OFFSETS,SEARCH,PIN,NEW
    os.chdir(ROOT)
    require(1<=args.threads<=40 and 1<=args.jobs<=4,"CPU allocation exceeds per-node budget")
    AREA.mkdir(exist_ok=True)
    SHARDS.mkdir(exist_ok=True)
    while args.wait and not (verify.S/"summary.json").exists():
        time.sleep(15)
    if args.wait and args.check:
        while not all((SHARDS/job[0]/"done.json").is_file() for job in jobs()):
            time.sleep(20)
    inv=check_dependencies()
    if not args.check:
        with (AREA/"inputs.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not EXTRA.exists():
                prepare(inv)
    info,PIN=inventory()
    NEW=info["new"]
    if args.check:
        receipts={}
        for job in jobs():
            d=SHARDS/job[0]
            if (d/"done.json").exists():
                r=receipt(job,PIN,NEW,True,True)
                receipts[job[0]]=dict(receipt=sha(d/"done.json"),edges=r["edges_sha256"],
                                       pairs=r["report"]["qualifying_nonself_rows"])
        print(len(receipts),"of",len(list(jobs())),"validated")
        if len(receipts)==len(list(jobs())):
            audit_result=dict(inventory=PIN,script=sha(__file__),receipts=receipts,no_model_scoring=True)
            proof=AREA/"preaudit.json"
            with (AREA/"audit.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if proof.exists():
                    require(read(proof)==audit_result,"Different prior audit")
                else:
                    put(proof,audit_result)
        return
    with (AREA/(HOST+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        entries={}
        KEYS={}
        for key,path,size in (("old",INPUT/"pool.fasta",OLD),("new",EXTRA/"new.fasta",NEW),
                              ("refs",INPUT/"protected.fasta",REFS)):
            seqs=align.fasta(path,size)
            require(entries.keys().isdisjoint(seqs),"Overlapping search IDs")
            KEYS[key]=list(seqs)
            entries.update(seqs)
        OFFSETS={k:i for i,k in enumerate(entries)}
        SEARCH=runpy.run_path("scripts/split-homology.py")["Search"](str(BINARY.resolve()),entries,align.SCRATCH,args.threads,0)
        while True:
            capacity=min(args.jobs,int((len(os.sched_getaffinity(0))-os.getloadavg()[0]-16)//args.threads),
                         int(shutil.disk_usage(align.SCRATCH).free//(120*1024**3)))
            if capacity>0:
                break
            time.sleep(20)
        children=[multiprocessing.get_context("fork").Process(target=worker,args=(args.threads,)) for _ in range(capacity)]
        for p in children:
            p.start()
        for p in children:
            p.join()
        require(all(p.exitcode==0 for p in children),"Failed incremental alignment")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--threads",type=int,default=40)
    parser.add_argument("--jobs",type=int,default=4)
    main(parser.parse_args())
