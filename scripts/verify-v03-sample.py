"""Verify new UniRef representatives against the same UniProtKB release; reuse signed batches."""
import csv
import hashlib
import json
import os
import runpy
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
W=Path("runs/improve-v03/data/work")
B=runpy.run_path(str(ROOT/"scripts/build-v03-data.py"))
OLD=B["V2"]["VERIFIED"]
API=runpy.run_path(str(ROOT/"scripts/audit-uniref.py"))
READ=B["rows"]
SHA=B["sha"]


def run():
    source=W/"candidates"
    meta=json.loads((source/"summary.json").read_text())
    assert meta["release"]==API["RELEASE"]=="2026_04" and meta["compressed_sha256"]=="6051bf0f821f1680fe6a1173b5f0cb92cd9bc83b5246f5285d3f95e10ba7f8b8"
    assert all(SHA(source/name)==expected for name,expected in meta["output_sha256"].items())
    original=json.load(open(OLD/"summary.json"))
    assert SHA(OLD/"verified.tsv")==original["manifest_sha256"]
    known={r["cluster"] for r in READ(OLD/"verified.tsv")}
    table=READ(source/"candidates.tsv")
    assert known<=set(r["cluster"] for r in table)
    novel=[r for r in table if r["cluster"] not in known]
    split=[novel[i:i+96] for i in range(0,len(novel),96)]
    cache=W/"uniprot-cache"; cache.mkdir(exist_ok=True)
    def fetch(group):
        accessions=[r["candidate_accession"] for r in group]
        key=hashlib.sha256(",".join(accessions).encode()).hexdigest()
        with API["client"]() as client:
            for attempt in range(5):
                try:
                    return key,API["lookup"](client,accessions,cache/(key+".tsv"),cache=True)
                except Exception:
                    if attempt==4: raise
                    time.sleep(2**(attempt+1))
    fetched={}
    hashes={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(fetch,group):group for group in split}
        for idx,future in enumerate(as_completed(futures),1):
            key,subset=future.result()
            if fetched.keys() & subset.keys(): raise ValueError("Duplicated accessions returned by API")
            fetched.update(subset)
            hashes[key]=SHA(cache/(key+".tsv"))
            if idx%50==0 or idx==1: print("batches",idx,"/",len(split),flush=True)
    seen=set()
    oldmeta,oldseq,_=B["V2"]["verified_pool"]()
    seen.update(r["sha256"] for r in oldmeta.values())
    good=Counter();count=Counter()
    fpath=W/"representatives.tsv"
    cols=["cluster","accession","length","sha256","taxid","domain","length_bin"]
    tmp=fpath.with_suffix(".pending")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=cols,delimiter="\t",lineterminator="\n");writer.writeheader()
        for r in sorted(oldmeta.values(),key=lambda r:r["cluster"]):
            writer.writerow({k:r[k] for k in cols})
        for r in novel:
            key=r["candidate_accession"];item=fetched.get(key)
            if not item: status="unverified"
            elif r["representative_id"]!=item["Entry Name"]: status="rep_id_mismatch"
            elif r["length"]!=item["Length"] or r["sequence_sha256"]!=B["h"](item["Sequence"]): status="sequence_mismatch"
            elif item["Fragment"].strip(): status="fragment"
            elif not item["Organism (ID)"]: status="missing_taxid"
            elif r["sequence_sha256"] in seen: status="duplicate"
            else:
                status="verified"; seen.add(r["sequence_sha256"])
                label=B["V2"]["DOMAIN"](item)
                writer.writerow(dict(cluster=r["cluster"],accession=key,length=r["length"],sha256=r["sequence_sha256"],taxid=item["Organism (ID)"],domain=label,length_bin=r["length_bin"]))
                good[label]+=1
            count[status]+=1
    tmp.replace(fpath)
    report=dict(candidate_sha256=meta["output_sha256"],old_verification_sha256=original["manifest_sha256"],
                reused=len(known),novel_status=count,domains=good,representatives_sha256=SHA(fpath),new_batch_sha256=hashes)
    tmp=W/"verification.pending";tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n");tmp.replace(W/"verification.json")
    print(count,flush=True)


if __name__=="__main__": run()
