"""Extend only the two short candidate strata by consecutive seed-42 ranks. Preserve every old file."""
from collections import Counter
import csv
import fcntl
import gzip
import hashlib
import heapq
import os
from pathlib import Path
import runpy
import tempfile
import time
from v04_scale_inventory import ROOT,WORK,POOL,SAMPLE,BUDGET,SCALE,read,require,sha
from v04_scale_prealign import put

D=WORK/"supplement-001"
SOURCE=Path("data/raw/uniref90/2026_04/uniref90.fasta.gz")
SHORT="0dee19bace1743f31d0ff951d7d3d3ef34297b8091d0ea80336fabf85d97bb72"
PREVIOUS="889605264e64954057860bef58c7822c9791dcfe9f06fba09e203dc406b665d8"
BINS=("151-300","301-512")
TAKE=240000
CAP=480000


def pin():
    require(sha(WORK/"verification.json")==PREVIOUS and sha(WORK/"selection-progress.json")==SHORT
            and sha(POOL/"summary.json")==SAMPLE and sha(SCALE/"budget.json")==BUDGET,
            "Prior evidence does not match")
    info=read(POOL/"summary.json")
    require(info["seed"]==42 and info["release"]=="2026_04" and info["target"]==1600000
            and sha("scripts/sample-uniref.py")==info["code_sha256"]
            and sha(POOL/"candidates.tsv")==info["output_sha256"]["candidates.tsv"],"Changed candidate ranks")
    shortage={r["length_bin"]:r["added"]-r["available"] for r in read(WORK/"selection-progress.json")["cells"]
              if r["added"]>r["available"] and r["domain"]=="Bacteria"}
    require(shortage=={"151-300":12479,"301-512":8038},"Unexpected deficit")
    return info,shortage


def borders(path):
    last={}
    counts=Counter()
    with path.open(newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            c=r["length_bin"]
            if c in BINS:
                rank=int(r["priority_sha256"],16)
                require(rank>last.get(c,-1),"Non-increasing priorities")
                last[c]=rank
                counts[c]+=1
    return last,counts


def offer(heap,cap,rank,entry):
    if len(heap)==cap and rank >= -heap[0][0]:
        return
    value=(-rank,*entry)
    if len(heap)==cap:
        heapq.heapreplace(heap,value)
    else:
        heapq.heappush(heap,value)


def scan():
    meta,shortage=pin()
    sampler=runpy.run_path("scripts/sample-uniref.py")
    limits,counts=borders(POOL/"candidates.tsv")
    require(counts=={"151-300":622194,"301-512":553275},"Wrong initial bucket sizes")
    start=time.time()
    heaps={c:[] for c in BINS}
    skipped=Counter()
    prefix=hashlib.sha256(b"uniref90-candidates-v1\0"+b"42\0")
    plan=dict(base=SAMPLE,verification=PREVIOUS,deficit_evidence=SHORT,shortage=shortage,seed=42,
              release=meta["release"],source=meta["compressed_sha256"],algorithm=meta["code_sha256"],
              code=sha(__file__),per_bin=TAKE,reserve_per_bin=CAP-TAKE,prior_counts=dict(counts),
              prior_max={k:f"{v:064x}" for k,v in limits.items()},budget=BUDGET,
              reason="Only the two depleted length bins. Continue the exact seeded rank order. "
                     "No change to final strata, homology thresholds, training size, or protected sets.")
    if (D/"plan.json").is_file():
        require(read(D/"plan.json")==plan,"Do not replace a different supplemental plan")
    else:
        put(D/"plan.json",plan)
    with SOURCE.open("rb") as f:
        src=sampler["DigestReader"](f)
        with gzip.GzipFile(fileobj=src,mode="rb") as z:
            for n,(header,length,seq) in enumerate(sampler["records"](z),1):
                if n%1000000==0:
                    put(D/"scan-progress.json",dict(read=n,started=start,updated=time.time()))
                    print(n,"records",round(time.time()-start,1),"s",flush=True)
                if not 151<=length<=512:
                    continue
                c=BINS[int(length>300)]
                key=header.split(None,1)[0]
                require(key.startswith(b"UniRef90_"),"Wrong source")
                acc=key[9:]
                if not sampler["ACCESSION"].fullmatch(acc) or seq.translate(None,sampler["AA20"]):
                    continue
                fields=sampler["FASTA_FIELDS"].search(header)
                if fields is None or fields[2].startswith(b"UPI"):
                    continue
                h=prefix.copy()
                h.update(key)
                rank=int.from_bytes(h.digest(),"big")
                if rank<=limits[c]:
                    skipped[c]+=1
                    continue
                heap=heaps[c]
                if len(heap)<CAP or rank < -heap[0][0]:
                    offer(heap,CAP,rank,(key,acc,fields[1],fields[2],bytes(seq)))
    require(n==meta["records_read"] and src.digest.hexdigest()==meta["compressed_sha256"]
            and skipped==counts and all(len(h)==CAP for h in heaps.values()),"Source ranks changed")
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        stage=Path(tmp)/"sample"
        stage.mkdir()
        seen=set()
        for c in BINS:
            heaps[c].sort(reverse=True)
        for label,lo,hi in (("extra",0,TAKE),("reserve",TAKE,CAP)):
            with (stage/(label+".tsv")).open("w",newline="") as mf,(stage/(label+".fasta")).open("wb") as fa:
                writer=csv.writer(mf,delimiter="\t",lineterminator="\n")
                writer.writerow(("length_bin","cluster","candidate_accession","representative_id",
                                 "common_taxon_id","length","sequence_sha256","priority_sha256"))
                for c in BINS:
                    for neg,key,acc,tax,rep,seq in heaps[c][lo:hi]:
                        require(key not in seen and -neg>limits[c],"Duplicate supplemental rank")
                        seen.add(key)
                        writer.writerow((c,key.decode(),acc.decode(),rep.decode(),tax.decode(),len(seq),
                                         hashlib.sha256(seq).hexdigest(),f"{-neg:064x}"))
                        fa.write(b">"+key+b"\n"+seq+b"\n")
        receipt=dict(plan=sha(D/"plan.json"),records_read=n,source=src.digest.hexdigest(),
                     skipped=dict(skipped),extra=TAKE*2,reserve=(CAP-TAKE)*2,
                     outputs={p.name:sha(p) for p in stage.iterdir()},finished=time.time())
        put(stage/"summary.json",receipt)
        os.rename(stage,D/"sample")
        print("New candidates",receipt["extra"],"reserved",receipt["reserve"],flush=True)


if __name__=="__main__":
    os.chdir(ROOT)
    D.mkdir(exist_ok=True)
    with (D/"scan.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (D/"sample").exists():
            raise FileExistsError("Supplement already published")
        scan()
