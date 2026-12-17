"""Compute resumable, score-free MMseqs2 edges for the fixed v04 candidate universe."""
import argparse
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import shutil
import socket
import struct
import tempfile
import time
import traceback

from v04_scale_inventory import ROOT, AREA, BINARY, INPUT, require, sha, read, check_inputs

PIN = "ef1896d3d0392d6198e5ca45006b09d167d51ff4cd9587588bb2f976335883ff"
SHARDS = (("to-protected", 8), ("from-protected", 4), ("pool-self", 64))
WORK = AREA/"shards"
HOST = socket.gethostname().split(".")[0]
PAIR = struct.Struct("<II")
SCRATCH = Path("/tmp")


def jobs():
    for direction, count in SHARDS:
        for i in range(count):
            yield f"{direction}-{i:03d}", direction, i, count


def partition(direction, i, count, candidates, protected):
    # Only slice queries. Each search sees the complete target, as in the original audit.
    if direction == "from-protected":
        queries, targets = protected, candidates
    elif direction == "to-protected":
        queries, targets = candidates, protected
    elif direction == "pool-self":
        queries, targets = candidates, candidates
    else:
        raise ValueError(direction)
    return queries[i::count], targets


def fasta(path, count):
    # The pinned files are exactly two lines per record. References include short fixtures.
    entries = {}
    with path.open() as src:
        last = ""
        for line in src:
            key = line[1:].strip()
            seq = next(src).strip()
            require(line.startswith(">") and last < key and seq, "Invalid search inventory")
            entries[key] = seq
            last = key
    require(len(entries) == count, "Invalid search count")
    return entries


def put(path, data):
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as tmp:
        json.dump(data,tmp,sort_keys=True,indent=2)
        tmp.write("\n")
    os.replace(tmp.name,path)


def verify_receipt(job, checksum=True):
    tag, direction, i, count = job
    folder = WORK/tag
    rec = read(folder/"done.json")
    report = rec["report"]
    q, t = partition(direction,i,count,range(1582613),range(44705))
    require(rec["inventory"] == PIN and rec["format"] == "u32le-pairs-v1"
            and rec["query_stride"] == [i,count] and report["search"] == tag
            and report["query_count"] == len(q) and report["target_count"] == len(t)
            and report["aligned_rows"] >= report["qualifying_nonself_rows"] >= 0
            and (folder/"edges.bin").stat().st_size == PAIR.size*report["qualifying_nonself_rows"],
            f"Inconsistent receipt for {tag}")
    if checksum:
        require(sha(folder/"edges.bin") == rec["edges_sha256"], f"Changed edge file for {tag}")
    return rec


def attempt(job, threads):
    tag, direction, i, count = job
    folder = WORK/tag
    if (folder/"done.json").is_file():
        verify_receipt(job,False)
        return
    with (WORK/(tag+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (folder/"done.json").is_file():
            verify_receipt(job,False)
            return
        require(shutil.disk_usage(SCRATCH).free > 110*1024**3, "Insufficient local scratch")
        q,t = partition(direction,i,count,CANDIDATES,PROTECTED)
        started = time.time()
        rec = dict(inventory=PIN,query_stride=[i,count],started=started,host=HOST,pid=os.getpid(),
                   script_sha256=SCRIPT,format="u32le-pairs-v1",threads=threads,
                   index="Zero-based positions in sorted pool.fasta, then protected.fasta")
        path = WORK/(tag+".state.json")
        put(path,dict(rec,status="running"))
        print(HOST,tag,"start",len(q),len(t),os.getpid(),flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=WORK,prefix="."+tag+"-") as tmp:
                stage = Path(tmp)/tag
                stage.mkdir()
                edge = stage/"edges.bin"
                n = 0
                with edge.open("wb",buffering=1048576) as out:
                    for a,b,_ in SEARCH.hits(tag, q, t):
                        out.write(PAIR.pack(OFFSETS[a],OFFSETS[b]))
                        n += 1
                report = SEARCH.history[-1]
                require(report["search"] == tag and report["qualifying_nonself_rows"] == n
                        and PAIR.size*n == edge.stat().st_size, "Truncated edge file")
                rec.update(finished=time.time(),report=report,edges_sha256=sha(edge))
                put(stage/"done.json",rec)
                os.rename(stage,folder)
            verify_receipt(job)
            put(path,dict(rec,status="complete"))
            print(HOST,tag,"finished",n,round(time.time()-started,1),flush=True)
        except Exception:
            put(path,dict(rec,status="failed",error=traceback.format_exc()[-2500:]))
            raise


def worker(threads):
    for job in jobs():
        attempt(job,threads)


def main():
    global SEARCH, OFFSETS, CANDIDATES, PROTECTED, SCRIPT
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=40)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    require(0 < args.threads <= 64 and 0 < args.jobs <= 4 and args.threads*args.jobs <= 192,
            "Invalid CPU allocation")
    require(sha(INPUT/"inventory.json") == PIN, "Changed inventory")
    inv = check_inputs()
    if args.check:
        done = [verify_receipt(job) for job in jobs() if (WORK/job[0]/"done.json").exists()]
        print(len(done),"of",len(list(jobs())),"receipts verified",flush=True)
        return
    WORK.mkdir(exist_ok=True)
    with (AREA/(HOST+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        SCRIPT = sha(__file__)
        entries = fasta(INPUT/"pool.fasta", inv["pool"])
        CANDIDATES = list(entries)
        refs = fasta(INPUT/"protected.fasta", inv["protected"])
        PROTECTED = list(refs)
        require(entries.keys().isdisjoint(refs), "Overlapping IDs")
        entries.update(refs)
        OFFSETS = {k:i for i,k in enumerate(entries)}
        search = runpy.run_path("scripts/split-homology.py")["Search"]
        SEARCH = search(str(BINARY.resolve()),entries,SCRATCH,args.threads,0)
        # Fork after the read-only files and ID maps have been loaded once per machine.
        ctx = multiprocessing.get_context("fork")
        procs = [ctx.Process(target=worker,args=(args.threads,)) for _ in range(args.jobs)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        require(all(p.exitcode == 0 for p in procs), "Check failed shard receipts")
        print(HOST,"no unclaimed shards remain",flush=True)


if __name__ == "__main__":
    main()
