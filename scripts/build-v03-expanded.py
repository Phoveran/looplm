"""Build a nested 99,150-sequence training corpus with matched per-stratum counts and exposure."""
import json
import runpy
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
B=runpy.run_path(str(ROOT/"scripts/build-v03-data.py"))
BASE,W,OLD=B["BASE"],B["WORK"],B["OLD"]
SHA,H=B["sha"],B["h"]
TARGET=25_066_200
TOL=125_331


def strata(r):
    return r["domain"],r["length_bin"]


def include_historical_edges(groups,fixed,manifest,forbidden):
    """Preserve previously detected old-train edges even if a new MMseqs context misses them."""
    components=B["S"]["Components"](groups)
    represented=set()
    prior_head={}
    for group,members in groups.items():
        for key in members:
            if key not in fixed: continue
            represented.add(key)
            label=manifest[key]["cluster_id"]
            if label in prior_head:
                components.merge(group,prior_head[label])
            else:
                prior_head[label]=group
    # An old cluster with even one member absent from the eligible groups touches a blocked
    # component. All newly proposed members connected through its remaining old members must go.
    denied=set()
    for key in fixed.keys()-represented:
        head=prior_head.get(manifest[key]["cluster_id"])
        if head is not None: denied.add(components.root(head))
    combined=defaultdict(list)
    for group,members in groups.items():
        head=components.root(group)
        if not forbidden.isdisjoint(members):
            denied.add(head)
        combined[head].extend(members)
    return {head:members for head,members in combined.items() if head not in denied}


def pick(groups,mandatory,meta):
    count=Counter(strata(meta[k]) for k in mandatory)
    remaining=Counter({cell:v*4 for cell,v in count.items()})
    all_new={g:[k for k in members if k not in mandatory] for g,members in groups.items()}
    prioritized=sorted(all_new,key=lambda g:(H("v03-add-seed4303:"+g),g))
    selected=set()
    for g in prioritized:
        added=all_new[g]
        if not added:continue
        used=Counter(strata(meta[k]) for k in added)
        if all(n<=remaining[c] for c,n in used.items()):
            selected.add(g)
            remaining.subtract(used)
            if not any(remaining.values()): break
    if any(remaining.values()): raise ValueError(f"Cannot meet strata exactly from clean whole components: {remaining}")
    def counts():
        added=sorted(k for g in selected for k in all_new[g])
        return added,sum(int(meta[k]["length"]) for k in (*mandatory,*added))
    added,total=counts()
    if abs(total-TARGET)>TOL:
        increase=total<TARGET
        singletons=defaultdict(list)
        for group in prioritized:
            if len(all_new[group])!=1 or len(groups[group])!=1: continue
            key=all_new[group][0]
            length=int(meta[key]["length"])
            included=group in selected
            rank=length if included==increase else -length
            singletons[strata(meta[key]),included].append((rank,group,length))
        # Each exchange changes the residue count by at most one bin width. The allowed
        # tolerance exceeds that amount, so exchanges move in one direction throughout.
        choices={cell:deque(sorted(items,key=lambda item:item[0])) for cell,items in singletons.items()}
        while abs(total-TARGET)>TOL:
            swaps=[]
            for c in count:
                if choices.get((c,True)) and choices.get((c,False)):
                    _,drop,l1=choices[c,True][0];_,take,l2=choices[c,False][0]
                    gain=(l2-l1)*(1 if increase else -1)
                    if gain>0: swaps.append((gain,drop,take,l2-l1,c))
            if not swaps: raise ValueError("Cannot match residue exposure with within-stratum singleton swaps")
            _,drop,take,diff,c=max(swaps)
            choices[c,True].popleft();choices[c,False].popleft()
            selected.remove(drop);selected.add(take);total+=diff
        added,total=counts()
    assert len(added)==79_320 and abs(total-TARGET)<=TOL
    return added,[dict(domain=c[0],length_bin=c[1],old=n,added=n*4,full=n*5) for c,n in sorted(count.items())]


def run(threads=48,workers=3):
    assert (BASE/"blind/freeze.json").is_file()
    qc=json.loads((W/"verification.json").read_text())
    assert SHA(W/"representatives.tsv")==qc["representatives_sha256"]
    meta={r["cluster"]:r for r in B["rows"](W/"representatives.tsv")}
    seqs=B["read"](W/"candidates/candidates.fasta")
    assert all(len(seqs[k])==int(r["length"]) and H(seqs[k])==r["sha256"] for k,r in meta.items())
    previous,oldids,oldhashes,files=B["history"](meta)
    fixed=previous.pop("train")
    assert len(fixed)==19_830 and sum(map(len,fixed.values()))==5_013_240
    blind=BASE/"blind"
    freeze=json.loads((blind/"freeze.json").read_text())
    assert SHA(blind/"splits/test.fasta")==freeze["fasta_sha256"] and SHA(blind/"splits/manifest.tsv")==freeze["manifest_sha256"]
    previous["blind_v03"]=B["read"](blind/"splits/test.fasta")
    for r in B["rows"](blind/"splits/manifest.tsv"):
        oldids.update([r["accession"],r["representative_accession"]]);oldhashes.add(r["sha256"])
    candidates={k for k,r in meta.items() if k not in oldids and r["accession"] not in oldids and r["sha256"] not in oldhashes}
    provenance=json.loads((W/"candidates/summary.json").read_text())
    baseline=Counter(strata(meta[k]) for k in fixed)
    available=defaultdict(list)
    for k in candidates:available[strata(meta[k])].append(k)
    original_manifest=B["rows"](OLD/"manifest.tsv")
    by_accession={r["accession"]:r for r in original_manifest}
    reject_path=W/"expanded-final-cross-hits.json"
    forbidden=set(json.loads(reject_path.read_text())) if reject_path.exists() else set()
    while True:
        eligible_members=set()

        def choose(groups):
            clean=include_historical_edges(groups,fixed,by_accession,forbidden)
            eligible_members.clear()
            eligible_members.update(k for members in clean.values() for k in members)
            return pick(clean,fixed,meta)

        for multiplier in (6,9,20):
            pool=set()
            for cell,n in sorted(baseline.items()):
                ranked=sorted(available[cell],key=lambda k:(H("v03-prefilter-seed4303:"+k),k))
                pool.update(ranked[:max(120,multiplier*n)])
            entries=B["merged"]([{k:seqs[k] for k in pool},fixed,*previous.values()])
            try:
                added,comp,audit=B["screening"](f"expanded-{multiplier}",entries,pool|set(fixed),previous,threads,workers,choose)
                break
            except ValueError as exc:
                if multiplier==20 or not str(exc).startswith(("Cannot meet strata","Cannot match residue")):raise
                print("Increasing the candidate budget:",exc,flush=True)
        frozen_train={**fixed,**{k:seqs[k] for k in added}}
        assert len(frozen_train)==99_150 and len({H(s) for s in frozen_train.values()})==99_150
        # Actual final files can produce additional heuristic hits compared to subsets.
        # For immutable v01 members retain and identify any pre-existing non-blind overlaps.
        ref_union=B["merged"](previous.values());assert set(frozen_train).isdisjoint(ref_union)
        # Preserve original labels when the current heuristic search misses a previously observed edge.
        heads={}
        for k in fixed:
            old=by_accession[k]["cluster_id"]
            if old in heads: comp.merge(k,heads[old])
            else: heads[old]=k
        legacy={}
        new_hits=set()
        with tempfile.TemporaryDirectory() as tmp:
            search=B["S"]["Search"](str(B["V2"]["BINARY"].resolve()),B["merged"]([frozen_train,ref_union]),Path(tmp),threads,0)
            jobs=[("train-self",frozen_train,frozen_train,True,None)]
            for label,refs in previous.items():
                jobs.append((label+"-forward",frozen_train,refs,True,label))
                jobs.append((label+"-reverse",refs,frozen_train,False,label))
            def check(job):
                tag,q,t,forward,label=job
                old=[]; new=set()
                for a,b,_ in search.hits("final-"+tag,q,t):
                    if label is None:
                        comp.merge(a,b)
                        continue
                    member=a if forward else b
                    if member not in fixed:
                        new.add(member)
                    elif label=="blind_v03":
                        raise ValueError(f"The frozen blind set conflicts with original train: {a} {b}")
                    else:
                        old.append((a,b))
                return tag,old,new
            with B["ThreadPoolExecutor"](max_workers=workers) as p:
                for tag,hits,additional in p.map(check,jobs):
                    new_hits.update(additional)
                    if tag!="train-self":
                        legacy[tag]=hits
                        print("final",tag,"legacy hits:",len(hits),flush=True)
            audit["final_queries"]=sorted(search.history,key=lambda r:r["search"])
        # Include prior blocked components, plus any hit only discovered in the actual final
        # FASTA. Reject every new member in such components, including indirect connections.
        blocked_members=set(fixed)-eligible_members
        for tag,pairs in legacy.items():
            index=0 if tag.endswith("-forward") else 1
            blocked_members.update(pair[index] for pair in pairs)
        blocked_heads={comp.root(k) for k in blocked_members|new_hits}
        new_hits.update(k for k in added if comp.root(k) in blocked_heads)
        if not new_hits:
            break
        if not forbidden.isdisjoint(new_hits):
            raise RuntimeError("A previously excluded final cross-hit was selected")
        forbidden.update(new_hits)
        tmp=reject_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(forbidden)));tmp.replace(reject_path)
        print("Reselect after expanded final audit:",len(new_hits),flush=True)
    # Every published cluster label names its lexicographically first published member.
    labels={}
    for k in sorted(frozen_train):
        labels.setdefault(comp.root(k),k)
    records=[B["manifest_row"](k,meta,labels[comp.root(k)],"train") for k in frozen_train]
    records.extend(B["manifest_row"](k,meta,by_accession[k]["cluster_id"],"validation") for k in previous["validation"])
    audit.update(release_sha256=provenance["compressed_sha256"],representative_evidence_sha256=SHA(W/"verification.json"),
                 expanded_builder_sha256=SHA(Path(__file__)),verification_builder_sha256=SHA(ROOT/"scripts/verify-v03-sample.py"),
                 blind_freeze_sha256=SHA(blind/"freeze.json"),protected_input_sha256=files,
                 existing_train_count=len(fixed),additional=len(added),expected_total_residues=TARGET,
                 final_legacy_cross_hits=legacy,final_rejected_new_members=sorted(forbidden),
                 selection_rule="Deterministic per-stratum pool, complete candidate components by seeded hash order; preserve original train and 5x its exact domain x length-bin counts. Within-stratum singleton exchanges only if needed to meet 0.5% residue tolerance.")
    B["publish"]("expanded",{"train":frozen_train,"validation":previous["validation"]},records,audit)
    subprocess.run([sys.executable,"-B","scripts/verify-v03-data.py","--receipt","blind","expanded"],
                   cwd=ROOT,check=True)


if __name__=="__main__":run()
