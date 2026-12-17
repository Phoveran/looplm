"""Build a provisional v04 panel after both prerequisite receipts. Never publish an accepted split here."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import time

import v04_scale_prealign as align
import v04_scale_preaudit as audit
from v04_scale_inventory import ROOT, WORK, INPUT, SCALE, OUT, POOL, BUDGET, require, check_inputs, sha, read, digest

PROPOSAL = WORK/"proposal-000"
STAGE = WORK/"selection-progress.json"
SEED = 4304
VERIFY = "c0cbab4069f3b1a250e3641df6a0121dc2cd17b2bfa19fcc51715f9e1e467ba5"
AUDITOR = "0c7acb20c636c074ddd494d41cd87ae933439dd0e524c8f684a55fb58a269cd0"
COLUMNS = ["accession","length","sha256","cluster_id","split","domain","length_bin","representative_accession","taxid"]


def progress(phase, **info):
    align.put(STAGE,dict(phase=phase,updated_at=time.time(),**info))
    print(phase,info,flush=True)


class Graph:
    """Index order follows the sorted FASTA. A smaller root always wins."""
    def __init__(self,valid):
        self.valid=valid
        self.parent=list(range(len(valid)))
        self.blocked=set()

    def root(self,a):
        p=self.parent
        while p[a]!=a:
            p[a]=p[p[a]]
            a=p[a]
        return a

    def merge(self,a,b):
        if not (self.valid[a] and self.valid[b]):
            return
        p=self.parent
        if p[a]==p[b]:
            return
        a,b=self.root(a),self.root(b)
        if a!=b:
            p[max(a,b)]=min(a,b)

    def deny(self,a):
        if self.valid[a]:
            self.blocked.add(a)

    def clean(self, fixed):
        denied={self.root(x) for x in self.blocked}
        groups=defaultdict(list)
        for i,ok in enumerate(self.valid):
            if ok and i not in fixed:
                head=self.root(i)
                if head not in denied:
                    groups[head].append(i)
        return groups,denied


def choose(groups,keys,cell,lengths,fixed,goal,target,tolerance,existing_heads=()):
    """Select intact groups by seeded SHA-256, adjusting only true singleton groups within a cell."""
    def priority(h):
        return hashlib.sha256(f"v04-add-seed{SEED}:{keys[h]}".encode()).digest(),keys[h]
    order=sorted(groups,key=priority)
    remaining=Counter(goal)
    selected=set()
    for h in order:
        members=groups[h]
        used=Counter(cell[i] for i in members)
        if all(n<=remaining[c] for c,n in used.items()):
            selected.add(h)
            remaining.subtract(used)
            if not any(remaining.values()):
                break
    require(not any(remaining.values()),"Insufficient clean whole components: "+repr(remaining))
    total=sum(lengths[i] for i in fixed)+sum(lengths[i] for h in selected for i in groups[h])
    exchanges=0
    if abs(total-target)>tolerance:
        sign=1 if total<target else -1
        choices=defaultdict(list)
        for h in order:
            if len(groups[h])!=1 or h in existing_heads:
                continue
            i=groups[h][0]
            inside=h in selected
            choices[cell[i],inside].append((sign*lengths[i] if inside else -sign*lengths[i],h))
        queues={k:deque(sorted(v,key=lambda t:t[0])) for k,v in choices.items()}
        while abs(total-target)>tolerance:
            swaps=[]
            for c in goal:
                remove=queues.get((c,True))
                insert=queues.get((c,False))
                if remove and insert:
                    a,h=remove[0]
                    b,j=insert[0]
                    gain=-a-b
                    if gain>0 and abs(total+sign*gain-target)<abs(total-target):
                        swaps.append((gain,h,j,c))
            require(swaps,"Cannot achieve the residue budget with within-cell singleton exchanges")
            gain,h,j,c=max(swaps)
            queues[c,True].popleft()
            queues[c,False].popleft()
            selected.remove(h)
            selected.add(j)
            total+=sign*gain
            exchanges+=1
    added={i for h in selected for i in groups[h]}
    require(added.isdisjoint(fixed) and Counter(cell[i] for i in added)==Counter(goal),"Incorrect nested quotas")
    require(total==sum(lengths[i] for i in added|fixed) and abs(total-target)<=tolerance,"Incorrect exposure")
    return added,total,exchanges


def evidence():
    inv=check_inputs()
    require(sha(INPUT/"inventory.json")==align.PIN and sha(align.__file__)==audit.ENGINE
            and sha(audit.__file__)==AUDITOR and sha("scripts/verify-v04-scale.py")==VERIFY,"Source pin mismatch")
    checked=read(audit.PREAUDIT)
    require(checked["inventory"]==align.PIN and checked["script_sha256"]==AUDITOR
            and checked["unexpected_original_hits"]==0 and checked["no_model_scoring"]
            and set(checked["receipts"])=={job[0] for job in align.jobs()},"Missing edge audit")
    verified=read(WORK/"verification.json")
    sample=read(POOL/"summary.json")
    require(verified["release"]==sample["release"]=="2026_04" and verified["script_sha256"]==VERIFY
            and verified["source_sha256"]==sample["compressed_sha256"]
            and verified["candidate_sha256"]==sample["output_sha256"]
            and verified["earlier_verified"]==208794 and verified["reused_candidates"]==220000
            and len(verified["new_batch_sha256"])==14375 and sum(verified["novel_status"].values())==1380000
            and verified["total_verified"]==208794+verified["novel_status"]["verified"]
            and sha(WORK/"representatives.tsv")==verified["representatives_sha256"],"Representative proof mismatch")
    return inv,checked,verified


def table(inv,verified,seqs,index,original):
    n=len(index)
    valid=bytearray(n)
    cell=[None]*n
    lengths=[0]*n
    taxids=[None]*n
    cells={(x["domain"],x["length_bin"]) for x in inv["cells"]}
    seen=set()
    excluded={r["cluster"] for r in audit.rows(INPUT/"excluded.tsv")}
    by_cell=Counter()
    for r in audit.rows(WORK/"representatives.tsv"):
        k=r["cluster"]
        require(k=="UniRef90_"+r["accession"] and r["sha256"] not in seen and r["taxid"], "Invalid representative")
        seen.add(r["sha256"])
        by_cell[r["domain"]+"/"+r["length_bin"]]+=1
        if k not in index:
            require(k in excluded,"Verified row missing from inventory")
            continue
        i=index[k]
        length=len(seqs[k])
        c=(r["domain"],r["length_bin"])
        require(not valid[i] and length==int(r["length"]) and digest(seqs[k])==r["sha256"]
                and c in cells and r["length_bin"]==("50-150" if length<=150 else "151-300" if length<=300 else "301-512"),
                "Invalid sequence or stratum")
        valid[i]=1
        cell[i]=c
        lengths[i]=length
        taxids[i]=r["taxid"]
    require(len(seen)==verified["total_verified"] and dict(by_cell)==verified["strata"],"Representative coverage")
    require(original.items()<=seqs.items() and all(valid[index[k]] for k in original),"Unverified original row")
    return valid,cell,lengths,taxids


def incorporate(graph,index,protected,pairs):
    for a,b in pairs:
        i,j=index.get(a),index.get(b)
        if i is not None and j is not None:
            graph.merge(i,j)
        elif i is not None and b in protected:
            graph.deny(i)
        elif j is not None and a in protected:
            graph.deny(j)


def historical(graph,index,protected):
    blind=read(OUT/"blind/audit.json")
    pins={}
    for filename,pin in blind["archived_alignments"].items():
        path=Path(filename)
        require(sha(path)==pin,"Changed v03 alignment archive")
        incorporate(graph,index,protected,read(path)["hits"])
        pins[filename]=pin
    for stage in blind["search_stages"]:
        for rec in stage["records"]:
            path=OUT/"blind-work"/stage["stage"]/(rec["report"]["search"]+".json")
            require(sha(path)==rec["receipt_sha256"],"Changed earlier blind alignment")
            incorporate(graph,index,protected,read(path)["hits"])
            pins[str(path)]=rec["receipt_sha256"]
    legacy=read(audit.ORIG/"audit.json")
    for pairs in legacy["final_legacy_cross_hits"].values():
        incorporate(graph,index,protected,pairs)
    return pins


def consume(graph,checked):
    n=len(graph.parent)
    for num,job in enumerate(align.jobs(),1):
        tag,direction,_,_=job
        folder=align.WORK/tag
        receipt=align.verify_receipt(job)
        require(checked["receipts"][tag]==dict(receipt=sha(folder/"done.json"),edges=receipt["edges_sha256"],
                pairs=receipt["report"]["qualifying_nonself_rows"]),"Preaudit edge mismatch")
        pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
        if direction=="pool-self":
            for i,j in pairs:
                graph.merge(i,j)
        else:
            for i,j in pairs:
                graph.deny(i if i<n else j)
        if num%8==0 or num==76:
            progress("merging",checked_shards=num)


def select():
    progress("checking_evidence")
    inv,checked,verified=evidence()
    plan=read(SCALE/"budget.json")
    original,refs=audit.references(inv)
    protected={k for group in refs.values() for k in group}
    seqs=align.fasta(INPUT/"pool.fasta",inv["pool"])
    keys=list(seqs)
    index={k:i for i,k in enumerate(keys)}
    valid,cell,lengths,taxids=table(inv,verified,seqs,index,original)
    fixed={index[k] for k in original}
    graph=Graph(valid)
    expected={(r["domain"],r["length_bin"]):r["original"] for r in inv["cells"]}
    goal={(r["domain"],r["length_bin"]):r["added"] for r in inv["cells"]}
    require(len(expected)==12 and Counter(cell[i] for i in fixed)==expected
            and all(goal[c]==7*expected[c] for c in expected),"Original cell membership changed")
    for row in audit.rows(audit.ORIG/"splits/manifest.tsv"):
        if row["split"]!="train":
            continue
        i,j=index[row["accession"]],index[row["cluster_id"]]
        require(i in fixed and j in fixed and cell[i]==(row["domain"],row["length_bin"])
                and taxids[i]==row["taxid"],"Original metadata changed")
        graph.merge(i,j)
    pins=historical(graph,index,protected)
    consume(graph,checked)
    groups,denied=graph.clean(fixed)
    available=Counter(cell[i] for members in groups.values() for i in members)
    quota=[dict(row,available=available[row["domain"],row["length_bin"]]) for row in inv["cells"]]
    progress("selecting",cells=quota,eligible_additions=sum(available.values()))
    target=plan["target_exposure"]
    require(target==200025424 and plan["exposure_tolerance_fraction"]==0.005,"Exposure definition changed")
    heads={graph.root(i) for i in fixed}
    added,total,swaps=choose(groups,keys,cell,lengths,fixed,goal,target,target//200,heads)
    chosen=sorted(fixed|added)
    require(len(fixed)==99150 and len(added)==694050 and len(chosen)==793200,"Incomplete proposal")
    labels={}
    for i in chosen:
        labels.setdefault(graph.root(i),keys[i])
    require(all(graph.root(i) not in denied for i in added),"Blocked component selected")
    progress("writing_proposal")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)/"panel"
        stage.mkdir()
        with (stage/"train.fasta").open("w") as fa, (stage/"manifest.tsv").open("w",newline="") as mf:
            w=csv.writer(mf,delimiter="\t",lineterminator="\n")
            w.writerow(COLUMNS)
            for i in chosen:
                k=keys[i]
                fa.write(">"+k+"\n"+seqs[k]+"\n")
                w.writerow([k,lengths[i],digest(seqs[k]),labels[graph.root(i)],"train",*cell[i],
                            k.removeprefix("UniRef90_"),taxids[i]])
        data=dict(status="provisional_pending_final_search",seed=SEED,script=sha(__file__),
                  release=verified["release"],budget=BUDGET,inventory=align.PIN,verification=sha(WORK/"verification.json"),
                  preaudit=sha(audit.PREAUDIT),historical=pins,verified_in_pool=sum(valid),
                  eligible_additions=sum(available.values()),denied_components=len(denied),strata=quota,
                  original=len(fixed),added=len(added),total=len(chosen),residues=total,exposure_target=target,
                  singleton_exchanges=swaps,clusters=len(labels),finished=time.time(),no_model_scoring=True,
                  outputs={p.name:sha(p) for p in stage.iterdir()})
        align.put(stage/"proposal.json",data)
        os.rename(stage,PROPOSAL)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    with (WORK/"selection.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if PROPOSAL.exists():
            info=read(PROPOSAL/"proposal.json")
            require(info["script"]==sha(__file__) and info["inventory"]==align.PIN and
                    all(sha(PROPOSAL/name)==pin for name,pin in info["outputs"].items()),"Existing proposal changed")
        else:
            if args.wait:
                progress("waiting_for_verified_representatives_and_preaudit")
                while not ((WORK/"verification.json").is_file() and audit.PREAUDIT.is_file()):
                    time.sleep(20)
            info=select()
        progress("proposed",rows=info["total"],residues=info["residues"],receipt=sha(PROPOSAL/"proposal.json"))


if __name__=="__main__":
    main()
