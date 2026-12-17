"""Verify every v04 prealignment edge and reconcile immutable train hits. No model access."""
import argparse
from collections import Counter
import csv
import fcntl
import os
from pathlib import Path
import runpy
import time

import v04_scale_prealign as align
from v04_scale_inventory import ROOT, AREA, INPUT, OUT, WORK, require, check_inputs, sha, read

PREAUDIT = AREA/"preaudit.json"
ORIG = Path("runs/improve-v03/data/expanded")
ENGINE = "0813a550c0d61d52959c159327c50b9f9c7b8e1a45c871c3e1d3cff3885bdba3"


def rows(path):
    with path.open(newline="") as src:
        yield from csv.DictReader(src,delimiter="\t")


def references(inv):
    require(__debug__, "Enable integrity checks")
    b = runpy.run_path("scripts/build-v04-blind.py")
    _,_,sets,_,files,_ = b["inventory"]()
    original = sets.pop("expanded_train")
    require(sets.pop("train").items() <= original.items() and files == inv["source"]["upstream"],
            "Prior records changed")
    blind = read(OUT/"blind/freeze.json")
    require(sha(OUT/"blind/splits/test.fasta")==blind["fasta_sha256"]
            and sha(OUT/"blind/splits/manifest.tsv")==blind["manifest_sha256"]
            and sha(OUT/"blind/audit.json")==blind["audit_sha256"],"Changed holdout")
    sets["blind_v04"]=b["B"]["read"](OUT/"blind/splits/test.fasta")
    require({k:len(v) for k,v in sets.items()}==inv["protected_by_set"]
            and b["B"]["merged"](sets.values())==align.fasta(INPUT/"protected.fasta",inv["protected"]),
            "Protected set mismatch")
    require(len(original)==99150 and sum(map(len,original.values()))==25003178,"Original cohort mismatch")
    return original,sets


def verify_flags(report,threads):
    flags = ["--threads",str(threads),"-s","7.5","-e","10000","--max-seqs",str(report["target_count"]),
             "--alignment-mode","3","-a","1","--seq-id-mode","0","--min-seq-id","0.29",
             "--format-output","query,target,nident,alnlen,qstart,qend,qlen,tstart,tend,tlen"]
    require(report["flags"]==flags, "Search flags changed")


def validate_edges(edge, job, n, m):
    tag,direction,part,stride = job
    a,b = edge[:,0],edge[:,1]
    if direction=="pool-self":
        valid=(a<n)&(b<n)&(a!=b)&(a%stride==part)
    elif direction=="to-protected":
        valid=(a<n)&(b>=n)&(b<n+m)&(a%stride==part)
    elif direction=="from-protected":
        valid=(a>=n)&(a<n+m)&(b<n)&((a-n)%stride==part)
    else:
        raise ValueError(direction)
    require(bool(valid.all()),"Invalid index or wrong query shard "+tag)


def validate():
    import numpy as np
    require(sha(INPUT/"inventory.json")==align.PIN and sha(align.__file__)==ENGINE, "Changed prealignment code or data")
    inv=check_inputs()
    original,refs=references(inv)
    ref_label={k:name for name,group in refs.items() for k in group}
    keys=list(align.fasta(INPUT/"pool.fasta",inv["pool"]))
    names=sorted(ref_label)
    require(len(names)==inv["protected"] and original.keys()<=set(keys),"Lost inventory members")
    legacy=read(ORIG/"audit.json")["final_legacy_cross_hits"]
    previous={(x,y) for pairs in legacy.values() for x,y in pairs}
    seen, direct, old, unexpected=set(),set(),Counter(),[]
    counts=Counter()
    evidence={}
    tally=Counter()
    for job in align.jobs():
        tag,direction,part,stride=job
        folder=align.WORK/tag
        rec=align.verify_receipt(job)
        require(rec["script_sha256"]==ENGINE,"Mixed worker versions")
        verify_flags(rec["report"],rec["threads"])
        data=np.fromfile(folder/"edges.bin",dtype="<u4").reshape(-1,2)
        validate_edges(data,job,len(keys),len(names))
        evidence[tag]=dict(receipt=sha(folder/"done.json"),edges=rec["edges_sha256"],pairs=len(data))
        tally[direction]+=len(data)
        if direction=="pool-self":
            continue
        for x,y in align.PAIR.iter_unpack(data):
            forward=direction=="to-protected"
            i,j=(x,y-len(keys)) if forward else (y,x-len(keys))
            k,r=keys[i],names[j]
            direct.add(k)
            label=ref_label[r]
            counts[label]+=1
            if k in original:
                pair=(k,r) if forward else (r,k)
                seen.add(pair)
                old[label]+=1
                if pair not in previous or label not in ("pilot","fixed_examples"):
                    unexpected.append(pair)
    require(not unexpected, "Unexpected protected hit from immutable base: "+str(len(unexpected)))
    return dict(inventory=align.PIN,script_sha256=sha(__file__),finished=time.time(),
                receipts=evidence,edge_counts=dict(tally),protected_hits=dict(counts),
                raw_direct_candidates=len(direct),original_hits=dict(old),
                historical_pairs_seen=len(seen),historical_pairs_not_redetected=len(previous-seen),
                unexpected_original_hits=len(unexpected),no_model_scoring=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    with (AREA/"preaudit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if PREAUDIT.exists():
            result=read(PREAUDIT)
            require(result["script_sha256"]==sha(__file__) and result["inventory"]==align.PIN,
                    "Different preaudit already exists")
        else:
            while args.wait and not all((align.WORK/t/"done.json").exists() for t,*_ in align.jobs()):
                failed=[p.name for p in align.WORK.glob("*.state.json") if read(p)["status"]=="failed"]
                require(not failed,"Failed alignment: "+str(failed))
                time.sleep(20)
            result=validate()
            align.put(PREAUDIT,result)
        print({k:v for k,v in result.items() if k!="receipts"},flush=True)


if __name__=="__main__":
    main()
