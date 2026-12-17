"""Check the v04 public UniRef90 candidate inventory using only release-pinned UniProtKB records."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
BASE = Path("runs/improve-v04/scale")
WORK = BASE/"work"
OLD = Path("runs/improve-v03/data/work")
POOL = WORK/"candidates"
CACHE = WORK/"uniprot-cache"
PINS = {
    BASE/"budget.json": "d7a19cd8973e0a27d093c0ed99791e1d0834dca642cd55400fe120d4b652ee65",
    BASE.parent/"screen/final-audit.json": "cd22c4f5d78235f7852956b3da55453ee77537ae802b617445d6579684a44a92",
    OLD/"verification.json": "9fbd02059adbd3d1be47f8380581a5ae944f6a301b45e644f5c7e8cb865fb3fc",
    OLD/"representatives.tsv": "06d80c9580d9fa3d54bc28c4f861f13ea601762fd1e75b850cf647532112c28e",
    OLD/"candidates/summary.json": "29bb86c4c079c6a964cceebb9a38146682c17ae7f4b83d31d0cc639563690813",
    OLD/"candidates/candidates.tsv": "0fae72b758d384fe1d7f95ae53f8d6ca36325b274defb6ecb2e196f463a2d149",
    Path("scripts/audit-uniref.py"): "af7e1b287189ce8862b841c4e1f643f38d1fe749c520e0c59aa918eab5fa8f9e",
    Path("scripts/verify-candidates.py"): "9be2139bfadf5cb577011322ef5168c8e62d01f56d15ccec581a5e712aed1f8e",
}
FIELDS = ["cluster","accession","length","sha256","taxid","domain","length_bin"]
BATCH = 96
LOCAL = threading.local()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(path)


def rows(path):
    with path.open(newline="") as src:
        yield from csv.DictReader(src,delimiter="\t")


def novel_batches():
    """Verify that each historical candidate appears identically in the larger seeded sample."""
    prior = {r["cluster"]:r for r in rows(OLD/"candidates/candidates.tsv")}
    require(len(prior)==220000,"Old sample size")
    keys = set()
    batch = []
    for row in rows(POOL/"candidates.tsv"):
        k = row["cluster"]
        require(k not in keys and k=="UniRef90_"+row["candidate_accession"],"Modified cluster ID")
        keys.add(k)
        if k in prior:
            require(prior.pop(k)==row,"Changed historical candidate")
            continue
        batch.append(row)
        if len(batch)==BATCH:
            yield batch
            batch=[]
    if batch:
        yield batch
    require(not prior and len(keys)==1600000,"Candidate coverage differs from plan")


def verify_row(r,item,domain,seen):
    if item is None:
        return "unverified",None
    if r["representative_id"]!=item["Entry Name"]:
        return "rep_id_mismatch",None
    if r["length"]!=item["Length"] or r["sequence_sha256"]!=sha(item["Sequence"]):
        return "sequence_mismatch",None
    if item["Fragment"].strip():
        return "fragment",None
    if not item["Organism (ID)"]:
        return "missing_taxid",None
    if r["sequence_sha256"] in seen:
        return "duplicate",None
    seen.add(r["sequence_sha256"])
    return "verified",dict(cluster=r["cluster"],accession=r["candidate_accession"],length=r["length"],
                           sha256=r["sequence_sha256"],taxid=item["Organism (ID)"],
                           domain=domain(item),length_bin=r["length_bin"])


def verify(offline=False):
    for path,pin in PINS.items():
        require(digest(path)==pin,f"Input changed: {path}")
    plan=load(BASE/"budget.json")
    meta=load(POOL/"summary.json")
    require(meta["release"]=="2026_04" and meta["target"]==plan["pool_target"]==1600000 and
            meta["seed"]==42 and meta["records_read"]==125724408 and
            meta["code_sha256"]==plan["sample_code_sha256"] and
            meta["compressed_sha256"]==plan["source_sha256"],"Source version or sample mismatch")
    for name in ("candidates.tsv","candidates.fasta"):
        require(digest(POOL/name)==meta["output_sha256"][name],"Sample fingerprint mismatch")
    api=runpy.run_path("scripts/audit-uniref.py")
    domain=runpy.run_path("scripts/verify-candidates.py")["domain"]
    require(api["RELEASE"]==meta["release"],"Release mismatch")
    CACHE.mkdir(exist_ok=True)
    def fetch(batch):
        ids=[r["candidate_accession"] for r in batch]
        key=sha(",".join(ids))
        file=CACHE/(key+".tsv")
        if not offline and not hasattr(LOCAL,"client"):
            LOCAL.client=api["client"]()
        for attempt in range(5):
            try:
                data=api["lookup"](None if offline else LOCAL.client,ids,file,cache=True)
                require(set(data)<=set(ids),"Unexpected UniProtKB response")
                require(len(data)==sum(1 for _ in rows(file)),"Repeated identifiers in response")
                return batch,key,data,digest(file)
            except ValueError:
                raise
            except Exception:
                if offline or attempt==4:
                    raise
                time.sleep(2**(attempt+1))
    seen=set()
    counts=Counter()
    cells=Counter()
    hashes={}
    tmp=WORK/"representatives.tsv.pending"
    started=time.time()
    with tmp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS,delimiter="\t",lineterminator="\n")
        writer.writeheader()
        for r in rows(OLD/"representatives.tsv"):
            require(r["sha256"] not in seen,"Old verified set contains duplicates")
            seen.add(r["sha256"])
            cells[r["domain"]+"/"+r["length_bin"]]+=1
            writer.writerow(r)
        require(len(seen)==208794,"Original verified count")
        batches=novel_batches()
        # Probe one new batch before allowing parallel requests. Keep submission bounded
        # and consume in sample order so duplicate handling is independent of timing.
        def ordered():
            yield fetch(next(batches))
            from itertools import islice
            with ThreadPoolExecutor(max_workers=8) as pool:
                from collections import deque
                pending=deque(pool.submit(fetch,b) for b in islice(batches,24))
                while pending:
                    yield pending.popleft().result()
                    nxt=next(batches,None)
                    if nxt is not None:
                        pending.append(pool.submit(fetch,nxt))
        for idx,(batch,key,data,pin) in enumerate(ordered(),1):
            require(key not in hashes,"Duplicate batch")
            hashes[key]=pin
            for r in batch:
                status,good=verify_row(r,data.get(r["candidate_accession"]),domain,seen)
                counts[status]+=1
                if good:
                    cells[good["domain"]+"/"+good["length_bin"]]+=1
                    writer.writerow(good)
            if idx==1 or idx%25==0 or idx==14375:
                stream.flush()
                info=dict(batches=idx,total_batches=14375,processed=sum(counts.values()),novel_status=counts,
                          verified_including_old=len(seen),updated_at=time.time(),started=started)
                publish(WORK/"representatives-progress.json",info)
                print("Verified batches",idx,"accepted new",counts["verified"],flush=True)
    require(len(hashes)==14375 and sum(counts.values())==1380000 and len(cells)==12,"Incomplete lookup")
    output=WORK/"representatives.tsv"
    tmp.replace(output)
    publish(WORK/"verification.json",dict(release="2026_04",source_sha256=meta["compressed_sha256"],
            candidate_sha256=meta["output_sha256"],earlier_verified=208794,reused_candidates=220000,
            novel_status=counts,total_verified=len(seen),strata=cells,representatives_sha256=digest(output),
            old_verification_sha256=PINS[OLD/"verification.json"],new_batch_sha256=hashes,
            script_sha256=digest(__file__),finished_at=time.time()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-for-sample",action="store_true")
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    with (WORK/"verify.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (WORK/"verification.json").exists():
            require(digest(WORK/"representatives.tsv")==load(WORK/"verification.json")["representatives_sha256"],
                    "Existing verified file mismatch")
            return
        while args.wait_for_sample and not (POOL/"summary.json").exists():
            pid=int((WORK/"sample.pid").read_text())
            if not Path(f"/proc/{pid}").exists() and not (POOL/"summary.json").exists():
                raise RuntimeError("Sampling exited without publishing a receipt")
            time.sleep(15)
        verify(args.offline)


if __name__=="__main__":
    main()
