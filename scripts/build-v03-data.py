"""Build a blind holdout and nested residue-matched training inventory from pinned UniRef90."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
import os
import re
import runpy
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
V2 = runpy.run_path(str(ROOT / "scripts/build-confirmation-set.py"))
S = V2["SPLITTER"]
sha, read, rows, length_bin = V2["sha"], S["read_fasta"], V2["rows"], V2["length_bin"]
BASE = Path("runs/improve-v03/data")
WORK = BASE / "work"
OLD = V2["OLD"]
COLS = ["accession","length","sha256","cluster_id","split","domain","length_bin","representative_accession","taxid"]
SEED = 4303


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def history(meta):
    sets, ids, hashes, seq_files = V2["historical"](meta)
    root = V2["OUT"]
    previous = V2["load"](root/"freeze.json")
    path = root/"splits/test.fasta"
    assert sha(path) == previous["fasta_sha256"]
    path2 = root/"splits/manifest.tsv"
    assert sha(path2) == previous["manifest_sha256"]
    sets["confirmation_v02"] = read(path)
    seq_files.update({str(path):sha(path),str(path2):sha(path2)})
    src = root.parent/"fluorescence/sequences.tsv.gz"
    source = V2["load"](src.parent/"source.json")
    text = gzip.decompress(src.read_bytes())
    assert hashlib.sha256(text).hexdigest()==source["input_sha256"]
    sets["gfp_assay"] = {}
    for line in text.decode().splitlines():
        digest,seq = line.split("\t"); assert h(seq)==digest
        sets["gfp_assay"]["gfp_"+digest]=seq
    # Fixed public baseline checks were also previously scored.
    fixture = Path("vendor/progen/progen2/likelihood.py")
    log = Path("runs/baseline/official-likelihood.log")
    string_literals = [n.value for n in ast.walk(ast.parse(fixture.read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    fmt = re.compile(r"[12]?[ACDEFGHIKLMNPQRSTVWYUX]{50,}[12]?")
    sets["fixed_examples"] = {"example_"+h(seq):seq for item in string_literals+log.read_text().splitlines()
                            if fmt.fullmatch(item) for seq in (item.strip("12"),item.strip("12")[::-1])}
    for subset in sets.values():
        ids.update(subset)
        hashes.update(map(h,subset.values()))
    ids.update(r["representative_accession"] for r in rows(path2))
    seq_files.update({str(f):sha(f) for f in (fixture,log,src)})
    return sets,ids,hashes,seq_files


def merged(dicts):
    out={}
    for subset in dicts:
        for k,s in subset.items():
            if k in out and out[k]!=s:
                raise ValueError(f"Inconsistent sequence for {k}")
            out[k]=s
    return out


def screening(name, entries, candidate, excluded_sets, threads, workers, choose):
    work = WORK / (name+"-alignments")
    work.mkdir(parents=True,exist_ok=True)
    comps=S["Components"](candidate)
    union=merged(excluded_sets.values())
    search=S["Search"](str(V2["BINARY"].resolve()),entries,Path(tempfile.gettempdir()),threads,0)
    assert not (set(candidate)&set(union))
    checks=[]
    checksums={k:h(s) for k,s in entries.items()}
    def set_digest(ids):
        d=hashlib.sha256()
        for k in sorted(ids): d.update((k+" "+checksums[k]+"\n").encode())
        return d.hexdigest()
    def run(job):
        tag,q,t=job
        key=h(set_digest(q)+set_digest(t)+sha(V2["BINARY"])+sha(ROOT/"scripts/split-homology.py"))
        artifact=work/(tag+"-"+key[:16]+".json")
        if artifact.exists():
            record=json.loads(artifact.read_text())
            assert record["key"]==key
        else:
            hits=[(a,b) for a,b,_ in search.hits(tag,q,t)]
            audit=next(r for r in search.history if r["search"]==tag)
            record=dict(key=key,audit=audit,hits=hits)
            temp=artifact.with_suffix(".tmp")
            temp.write_text(json.dumps(record));temp.replace(artifact)
        print(tag,len(record["hits"]),flush=True)
        return tag,record
    def run_all(jobs):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for tag,rec in pool.map(run,jobs):
                checks.append(rec["audit"])
                yield tag,rec["hits"]
    blocked=set()
    for tag,hits in run_all([("candidate-self",candidate,candidate),("candidate-history",candidate,union),("history-candidate",union,candidate)]):
        for q,t in hits:
            if tag=="candidate-self": comps.merge(q,t)
            else: blocked.add(q if q in candidate else t)
    rounds=0
    while True:
        rounds+=1
        groups=defaultdict(list); denied={comps.root(k) for k in blocked}
        for k in candidate:
            g=comps.root(k)
            if g not in denied: groups[g].append(k)
        picked,strata=choose(groups)
        extra=set();nmerge=0
        jobs=[(f"{rounds:02}-selected-self",picked,picked)]
        for label,values in excluded_sets.items():
            jobs.extend([(f"{rounds:02}-to-{label}",picked,values),(f"{rounds:02}-from-{label}",values,picked)])
        for tag,hits in run_all(jobs):
            for q,t in hits:
                if tag.endswith("selected-self"): nmerge+=comps.merge(q,t)
                else: extra.add(q if q in candidate else t)
        if not extra and not nmerge: break
        blocked.update(extra)
    return picked,comps,dict(candidate_count=len(candidate),eligible_clusters=len(groups),blocked_cluster_count=len(denied),
                            eligible_sequences=sum(map(len,groups.values())),rounds=rounds,strata=strata,queries=checks)


def manifest_row(key, meta, cluster, split):
    r=meta[key]
    return dict(accession=key,length=int(r["length"]),sha256=r["sha256"],cluster_id=cluster,
                split=split,domain=r["domain"],length_bin=length_bin(int(r["length"])),
                representative_accession=r["accession"],taxid=r["taxid"])


def publish(name, partitions, rows_out, audit):
    out=BASE/name
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        stage=Path(tmp)/"stage";splitdir=stage/"splits";splitdir.mkdir(parents=True)
        for split,seqs in partitions.items():
            S["write_fasta"](splitdir/(split+".fasta"),seqs,seqs)
        with (splitdir/"manifest.tsv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=COLS,delimiter="\t",lineterminator="\n");w.writeheader()
            w.writerows(sorted(rows_out,key=lambda r:(r["split"],r["accession"])))
        assert len({r["accession"] for r in rows_out})==len(rows_out)
        for r in rows_out:
            seq=partitions[r["split"]][r["accession"]]
            assert h(seq)==r["sha256"] and len(seq)==int(r["length"])
        stage.joinpath("audit.json").write_text(json.dumps(audit,indent=2,sort_keys=True)+"\n")
        main="test" if name=="blind" else "train"
        loc=[r for r in rows_out if r["split"]==main]
        counts=dict(sequences=len(loc),clusters=len({r["cluster_id"] for r in loc}),residue_tokens=sum(int(r["length"]) for r in loc))
        counts["targets_including_eos"]=counts["residue_tokens"]+counts["sequences"]
        freeze=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,counts=counts,
                    manifest_sha256=sha(splitdir/"manifest.tsv"),fasta_sha256=sha(splitdir/(main+".fasta")),
                    fasta_sha256_by_split={k:sha(splitdir/(k+".fasta")) for k in partitions},
                    audit_sha256=sha(stage/"audit.json"),builder_sha256=sha(Path(__file__)),
                    mmseqs_sha256=sha(V2["BINARY"]),release="2026_04")
        stage.joinpath("freeze.json").write_text(json.dumps(freeze,indent=2,sort_keys=True)+"\n")
        os.rename(stage,out)
    print(name,freeze,flush=True)


def blind(threads,workers):
    meta,seqs,source=V2["verified_pool"]()
    exclusions,ids,hashes,files=history(meta)
    available={k for k,r in meta.items() if k not in ids and r["accession"] not in ids and r["sha256"] not in hashes}
    entries=merged([seqs,*exclusions.values()])
    def choose(groups):
        selected,strata=V2["select"](groups,meta,SEED,2000)
        assert len(selected)==2000
        return sorted(k for g in selected for k in groups[g]),strata
    picked,comps,audit=screening("blind",entries,available,exclusions,threads,workers,choose)
    audit.update(source=source,exclusion_sha256=files,seed=SEED)
    records=[manifest_row(k,meta,comps.root(k),"test") for k in picked]
    publish("blind",{"test":{k:entries[k] for k in picked}},records,audit)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["blind"]);p.add_argument("--threads",type=int,default=16);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();blind(a.threads,a.workers)
