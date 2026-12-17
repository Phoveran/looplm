"""Run a separate audit on the actual v04 proposal. Never promotes a panel to training or evaluates a model."""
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
import v04_scale_select as selection
import v04_scale_preaudit as audit
from v04_scale_inventory import ROOT, WORK, BINARY, INPUT, require, sha, read, digest

PANEL = selection.PROPOSAL
AREA = WORK/"recheck-000"
SHARDS = AREA/"shards"
PROOF = "4ed3bc550b0916ab9946791f094e9a985904c499a0efd8ad0db82b184e87defc"
SELECTOR = "fd199d1dd76e0cc0be32cc27457b31954af5c51bb0c9f1aa13404d03cf576360"
LABELS = ("gfp_assay","blind_v04","validation","test","confirmation_v02","blind_v03","pilot","fixed_examples")


def jobs():
    # Keep all targets available. Split the largest query sets over available CPUs.
    for name in LABELS:
        for direction in ("to","from"):
            count = (4 if direction=="to" else 2) if name=="gfp_assay" else 1
            for i in range(count):
                yield f"{direction}-{name}-{i:02d}",name,direction,i,count
    for i in range(16):
        yield f"self-{i:02d}",None,"self",i,16


def sets(job,train,refs):
    tag,name,direction,i,n=job
    q,t=train,train if name is None else refs[name]
    if direction=="from":
        q,t=t,q
    return q[i::n],t


def validate_panel(info,inv,seqs,original,protected):
    require(len(seqs)==info["total"]==793200 and original.items()<=seqs.items() and len(original)==99150,
            "Missing original members")
    require(info["original"]==len(original) and info["added"]==694050, "Unexpected addition count")
    allowed={r["cluster"]:(r["accession"],r["sha256"],r["domain"],r["length_bin"],r["taxid"])
             for r in audit.rows(WORK/"representatives.tsv") if r["cluster"] in seqs}
    require(allowed.keys()==seqs.keys(),"Unverified proposal members")
    ids=set(protected)
    ids.update(k.removeprefix("UniRef90_") for k in protected)
    deny={digest(s) for s in protected.values()}
    seen=set()
    cells=Counter()
    heads=set()
    order=iter(seqs)
    count=total=0
    for r in audit.rows(PANEL/"manifest.tsv"):
        k=r["accession"]
        rep=r["representative_accession"]
        require(k==next(order,None) and r["split"]=="train" and k=="UniRef90_"+rep and k not in ids
                and rep not in ids and k in seqs, "Manifest ordering or ID overlap")
        h=digest(seqs[k])
        length=len(seqs[k])
        c=r["domain"],r["length_bin"]
        require(h==r["sha256"] and h not in seen and h not in deny and length==int(r["length"])
                and allowed[k]==(rep,h,*c,r["taxid"]), "Representative mismatch or sequence overlap")
        head=r["cluster_id"]
        require(head==k or head in heads,"Invalid component label")
        heads.add(head)
        seen.add(h)
        cells[c]+=1
        total+=length
        count+=1
    require(count==len(seqs) and total==info["residues"] and len(heads)==info["clusters"]
            and abs(total-200025424)*200<=200025424, "Proposal count or residue exposure mismatch")
    require(cells=={(r["domain"],r["length_bin"]):r["total"] for r in inv["cells"]},
            "Proposal stratum mismatch")
    return dict(sequences=count,clusters=len(heads),residues=total,original=len(original),
                new=count-len(original),strata=len(cells),exact_overlaps=0)


def inputs():
    info=read(PANEL/"proposal.json")
    require(info["status"]=="provisional_pending_final_search" and info["no_model_scoring"]
            and info["inventory"]==align.PIN and info["preaudit"]==sha(audit.PREAUDIT)==PROOF
            and sha(selection.__file__)==info["script"]==SELECTOR
            and info["verification"]==sha(WORK/"verification.json"),"Unexpected proposal inputs")
    require(set(info["outputs"])=={"train.fasta","manifest.tsv"}
            and all(sha(PANEL/p)==pin for p,pin in info["outputs"].items()),"Proposal changed")
    inv,_,_=selection.evidence()
    orig,refs=audit.references(inv)
    require(set(refs)==set(LABELS),"Missing protected set")
    seqs=align.fasta(PANEL/"train.fasta",793200)
    protected=align.fasta(INPUT/"protected.fasta",44705)
    panel_id=sha(PANEL/"proposal.json")
    check=AREA/"source-check.json"
    with (AREA/"source.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if check.exists():
            v=read(check)
            require(v["proposal"]==panel_id and v["script"]==sha(__file__) and v["counts"]["sequences"]==len(seqs),
                    "Unrelated input receipt")
        else:
            counts=validate_panel(info,inv,seqs,orig,protected)
            align.put(check,dict(proposal=panel_id,script=sha(__file__),counts=counts,host=align.HOST,
                                 no_model_scoring=True,finished=time.time()))
    return panel_id,seqs,protected,{k:sorted(v) for k,v in refs.items()},set(orig)


def receipt(job,panel_id,checksum=True):
    tag=job[0]
    dst=SHARDS/tag
    rec=read(dst/"done.json")
    inv=read(INPUT/"inventory.json")
    q,t=sets(job,range(793200),{key:range(n) for key,n in inv["protected_by_set"].items()})
    report=rec["report"]
    require(rec["proposal"]==panel_id and rec["script"]==sha(__file__) and rec["inventory"]==align.PIN
            and rec["format"]=="u32le-pairs-v1" and rec["query_stride"]==list(job[3:])
            and report["search"]==tag and (report["query_count"],report["target_count"])==(len(q),len(t))
            and report["aligned_rows"]>=report["qualifying_nonself_rows"]>=0
            and (dst/"edges.bin").stat().st_size==8*report["qualifying_nonself_rows"],"Bad audit receipt "+tag)
    audit.verify_flags(report,rec["threads"])
    if checksum:
        require(sha(dst/"edges.bin")==rec["edges_sha256"],"Bad output hash "+tag)
    return rec


def attempt(job,threads):
    tag,name,direction,i,n=job
    dst=SHARDS/tag
    if dst.exists():
        receipt(job,PANEL_ID,False)
        return
    with (SHARDS/(tag+".lock")).open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if dst.exists():
            receipt(job,PANEL_ID,False)
            return
        q,t=sets(job,TRAIN,REFS)
        state=SHARDS/(tag+".state.json")
        rec=dict(host=align.HOST,pid=os.getpid(),started=time.time(),threads=threads,proposal=PANEL_ID,
                 script=sha(__file__),inventory=align.PIN,query_stride=[i,n],format="u32le-pairs-v1",
                 index="Sorted proposal train.fasta then sorted protected.fasta, zero based")
        align.put(state,dict(rec,status="running"))
        print(tag,"start",len(q),len(t),flush=True)
        try:
            require(shutil.disk_usage("/tmp").free>110*1024**3,"Insufficient scratch space")
            old=[]
            new=set()
            with tempfile.TemporaryDirectory(dir=SHARDS,prefix="."+tag+"-") as tmp:
                stage=Path(tmp)/tag
                stage.mkdir()
                edge=stage/"edges.bin"
                with edge.open("wb",buffering=1048576) as out:
                    for a,b,_ in SEARCH.hits(tag,q,t):
                        out.write(align.PAIR.pack(INDEX[a],INDEX[b]))
                        if direction!="self":
                            k=a if direction=="to" else b
                            if k in FIXED:
                                old.append((a,b))
                            else:
                                new.add(k)
                report=SEARCH.history[-1]
                require(report["search"]==tag and edge.stat().st_size==8*report["qualifying_nonself_rows"],
                        "Incomplete output")
                rec.update(finished=time.time(),edges_sha256=sha(edge),report=report,legacy=old,
                           new_hits=sorted(new),no_model_scoring=True)
                align.put(stage/"done.json",rec)
                os.rename(stage,dst)
            receipt(job,PANEL_ID)
            align.put(state,dict(rec,status="complete"))
            print(tag,"finished",len(old),len(new),flush=True)
        except Exception:
            align.put(state,dict(rec,status="failed",error=traceback.format_exc()[-1800:]))
            raise


def run(threads):
    for job in jobs():
        attempt(job,threads)


def available_jobs(requested,threads):
    free_cpu=max(0,len(os.sched_getaffinity(0))-int(os.getloadavg()[0]))
    free_gib=shutil.disk_usage("/tmp").free//(1024**3)
    return max(0,min(requested,free_cpu//threads,(free_gib-110)//80))


def main():
    global TRAIN,REFS,FIXED,PANEL_ID,SEARCH,INDEX
    os.chdir(ROOT)
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--wait",action="store_true")
    args.add_argument("--check",action="store_true")
    args.add_argument("--threads",type=int,default=40)
    args.add_argument("--jobs",type=int,default=4)
    cfg=args.parse_args()
    require(0<cfg.threads<=64 and 0<cfg.jobs<=4 and cfg.jobs*cfg.threads<=192,"Invalid worker size")
    if cfg.check:
        if not (PANEL/"proposal.json").is_file():
            print("Pending proposal. No rechecks counted.")
            return
        pin=sha(PANEL/"proposal.json")
        done=[receipt(j,pin) for j in jobs() if (SHARDS/j[0]/"done.json").is_file()]
        print("verified",len(done),"of",len(list(jobs())),"new direct members",
              len({k for rec in done for k in rec["new_hits"]}),"old pairs",sum(len(r["legacy"]) for r in done))
        return
    SHARDS.mkdir(exist_ok=True,parents=True)
    with (AREA/(align.HOST+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cfg.wait:
            print("Waiting for a verified proposal before claiming any CPU work",flush=True)
            while not (PANEL/"proposal.json").is_file():
                time.sleep(30)
        slots=available_jobs(cfg.jobs,cfg.threads)
        while not slots and cfg.wait:
            if all((SHARDS/job[0]/"done.json").is_file() for job in jobs()):
                return
            time.sleep(45)
            slots=available_jobs(cfg.jobs,cfg.threads)
        require(slots>0,"No free CPU slot or scratch space")
        PANEL_ID,seqs,protected,REFS,FIXED=inputs()
        TRAIN=list(seqs)
        seqs.update(protected)
        INDEX={k:i for i,k in enumerate(seqs)}
        search=runpy.run_path("scripts/split-homology.py")["Search"]
        SEARCH=search(str(BINARY.resolve()),seqs,Path("/tmp"),cfg.threads,0)
        ctx=multiprocessing.get_context("fork")
        workers=[ctx.Process(target=run,args=(cfg.threads,)) for _ in range(slots)]
        for p in workers:
            p.start()
        for p in workers:
            p.join()
        require(all(p.exitcode==0 for p in workers),"Inspect failed rechecks")
        print(align.HOST,"no unclaimed checks",flush=True)


if __name__=="__main__":
    main()
