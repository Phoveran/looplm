"""Verify the supplemental inventory in original rank order, using one release-pinned queue."""
import argparse
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
from itertools import islice
import os
from pathlib import Path
import runpy
import threading
import time

from v04_scale_extend import ROOT,D,WORK,PREVIOUS,BINS,TAKE,read,require,sha,pin,put

PLAN="22574fd355bbc4a8490c15c2561e96e78204e8d708d69a75adab1ceb1f2accea"
ORIGINAL="c0cbab4069f3b1a250e3641df6a0121dc2cd17b2bfa19fcc51715f9e1e467ba5"
S=D/"sample"
BASE=Path("scripts/verify-v04-scale.py")
LOCAL=threading.local()
BATCH=96


def validate_rows(manifest,fasta,borders,take):
    previous={k:int(v,16) for k,v in borders.items()}
    prefix=hashlib.sha256(b"uniref90-candidates-v1\0"+b"42\0")
    with manifest.open(newline="") as f,fasta.open("rb") as seq:
        rows=csv.DictReader(f,delimiter="\t")
        for i,r in enumerate(rows):
            k=r["cluster"].encode()
            h=prefix.copy()
            h.update(k)
            rank=h.hexdigest()
            c=r["length_bin"]
            require(i<take*2 and c==BINS[i//take] and rank==r["priority_sha256"]
                    and int(rank,16)>previous[c] and k==b"UniRef90_"+r["candidate_accession"].encode()
                    and seq.readline()==b">"+k+b"\n","Supplement ID, order or rank mismatch")
            previous[c]=int(rank,16)
            s=seq.readline().rstrip(b"\n")
            require(len(s)==int(r["length"]) and 151<=len(s)<=512 and BINS[int(len(s)>300)]==c
                    and hashlib.sha256(s).hexdigest()==r["sequence_sha256"],"Supplement sequence mismatch")
        require(rows.line_num==take*2+1 and not seq.read(1),"Supplement coverage mismatch")


def check_sample():
    meta,_=pin()
    plan=read(D/"plan.json")
    summary=read(S/"summary.json")
    require(sha(D/"plan.json")==summary["plan"]==PLAN and sha("scripts/v04_scale_extend.py")==plan["code"]
            and summary["source"]==meta["compressed_sha256"] and summary["records_read"]==meta["records_read"]
            and summary["skipped"]==plan["prior_counts"] and summary["extra"]==summary["reserve"]==2*TAKE
            and set(summary["outputs"])=={"extra.tsv","extra.fasta","reserve.tsv","reserve.fasta"}
            and all(sha(S/name)==want for name,want in summary["outputs"].items()),"Bad supplemental receipt")
    validate_rows(S/"extra.tsv",S/"extra.fasta",plan["prior_max"],TAKE)
    return sha(S/"summary.json")


def ordered(fetch,batches):
    yield fetch(next(batches))
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending=deque(pool.submit(fetch,b) for b in islice(batches,24))
        while pending:
            yield pending.popleft().result()
            nxt=next(batches,None)
            if nxt is not None:
                pending.append(pool.submit(fetch,nxt))


def verify(offline=False):
    sample=check_sample()
    require(sha(BASE)==ORIGINAL,"Base verifier changed")
    base=runpy.run_path(str(BASE))
    for path,want in base["PINS"].items():
        require(sha(path)==want,"Changed dependency "+str(path))
    api=runpy.run_path("scripts/audit-uniref.py")
    domain=runpy.run_path("scripts/verify-candidates.py")["domain"]
    old=read(WORK/"verification.json")
    require(api["RELEASE"]==old["release"]=="2026_04" and sha(WORK/"representatives.tsv")==old["representatives_sha256"]
            and base["BATCH"]==BATCH,"Prior release, rows or batch size changed")
    rows=base["rows"]
    seen={r["sha256"] for r in rows(WORK/"representatives.tsv")}
    require(len(seen)==old["total_verified"]==1517613,"Prior coverage changed")
    def fetch(batch):
        ids=[r["candidate_accession"] for r in batch]
        key=base["sha"](",".join(ids))
        path=base["CACHE"]/(key+".tsv")
        if not offline and not hasattr(LOCAL,"client"):
            LOCAL.client=api["client"]()
        for attempt in range(5):
            try:
                data=api["lookup"](None if offline else LOCAL.client,ids,path,cache=True)
                require(set(data)<=set(ids) and len(data)==sum(1 for _ in rows(path)),"Duplicate or unexpected IDs")
                return batch,key,data,sha(path)
            except ValueError:
                raise
            except Exception:
                if offline or attempt==4:
                    raise
                time.sleep(2**(attempt+1))
    it=rows(S/"extra.tsv")
    batches=iter(lambda:list(islice(it,BATCH)),[])
    counts=Counter()
    strata=Counter()
    hashes={}
    pending=D/"representatives.tsv.pending"
    start=time.time()
    total=2*TAKE//BATCH
    with pending.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=base["FIELDS"],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        for n,(batch,key,data,digest) in enumerate(ordered(fetch,batches),1):
            require(key not in hashes and len(batch)==BATCH,"Repeated or truncated batch")
            hashes[key]=digest
            for r in batch:
                status,good=base["verify_row"](r,data.get(r["candidate_accession"]),domain,seen)
                counts[status]+=1
                if good:
                    writer.writerow(good)
                    strata[good["domain"]+"/"+good["length_bin"]]+=1
            if n==1 or n%25==0 or n==total:
                out.flush()
                progress=dict(plan=PLAN,sample=sample,prior=PREVIOUS,release=api["RELEASE"],batches=n,
                              total_batches=total,processed=n*BATCH,novel_status=counts,strata=strata,
                              started=start,updated_at=time.time(),code=sha(__file__),base_script=ORIGINAL)
                put(D/"representatives-progress.json",progress)
                print(n,"batches",counts["verified"],"verified",flush=True)
    require(sum(counts.values())==2*TAKE and len(hashes)==total and
            len(seen)-old["total_verified"]==counts["verified"]==sum(strata.values()),"Incomplete lookup")
    output=D/"representatives.tsv"
    pending.replace(output)
    put(D/"verification.json",dict(**progress,new_batch_sha256=hashes,representatives_sha256=sha(output),
                                  finished_at=time.time()))


if __name__=="__main__":
    os.chdir(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    with (D/"verify.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(sha(D/"plan.json")==PLAN,"Plan mismatch")
        if (D/"verification.json").exists():
            require(sha(D/"representatives.tsv")==read(D/"verification.json")["representatives_sha256"],
                    "Existing result changed")
            raise SystemExit(0)
        while args.wait and not (S/"summary.json").exists():
            time.sleep(15)
        with (WORK/"verify.lock").open("a") as parent:
            fcntl.flock(parent,fcntl.LOCK_EX|fcntl.LOCK_NB)
            verify(args.offline)
