"""Audit the exact v04 panel, propagate hits to full components, and preserve each search round."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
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
import v04_scale_preaudit as audit
import v04_scale_recheck as check
import v04_scale_select as select
from v04_scale_inventory import ROOT, WORK, SCALE, INPUT, BINARY, BUDGET, read, require, sha, digest

FROZEN = SCALE/"expanded"
STATUS = WORK/"round-progress.json"
ENGINE = "0cfbc0967a3c955987616f5a9a14dcc1fa0212a4358b21e7424f74dc54fc2b89"
TARGET = 200025424


def paths(number):
    require(type(number) is int and number >= 0, "Bad round number")
    return WORK/f"proposal-{number:03d}", WORK/f"recheck-{number:03d}"


def bind(number):
    # The original search implementation remains pinned. Its paths are local to this process.
    panel,area=paths(number)
    check.PANEL,check.AREA,check.SHARDS=panel,area,area/"shards"
    return panel,area


def state(number,phase,**info):
    print(number,phase,info,flush=True)
    align.put(STATUS,dict(round=number,phase=phase,updated=time.time(),**info))


def verify_versions():
    require(sha(check.__file__)==ENGINE and sha(select.__file__)==check.SELECTOR
            and sha(audit.PREAUDIT)==check.PROOF and sha(SCALE/"budget.json")==BUDGET,
            "Changed selection or audit dependencies")


def inspect_proposal(number):
    panel,_=paths(number)
    p=read(panel/"proposal.json")
    require(p["status"]=="provisional_pending_final_search" and p["seed"]==select.SEED
            and p["release"]=="2026_04" and p["no_model_scoring"] and p["budget"]==BUDGET
            and p["inventory"]==align.PIN and p["preaudit"]==check.PROOF
            and p["verification"]==sha(WORK/"verification.json")
            and p["script"]==(check.SELECTOR if number==0 else sha(__file__))
            and (p["original"],p["added"],p["total"])==(99150,694050,793200)
            and abs(p["residues"]-TARGET)*200<=TARGET and p["exposure_target"]==TARGET,
            "Wrong panel provenance or budget")
    require(set(p["outputs"])=={"train.fasta","manifest.tsv"}
            and all(sha(panel/k)==v for k,v in p["outputs"].items()),"Changed proposed panel")
    if number:
        decision=paths(number-1)[1]/"decision.json"
        require(p["parent_decision"]==sha(decision) and read(decision)["action"]=="reselect",
                "Broken proposal lineage")
    return p,sha(panel/"proposal.json")


def check_endpoints(job,pairs,train,ref_names,ref_pos,fixed,legacy,lookup,graph):
    """Validate direction, shard, reference membership and exact original pair before union."""
    tag,label,direction,part,stride=job
    n=len(train)
    records=[]
    new=set()
    if direction=="self":
        for a,b in pairs:
            if not (0<=a<n and 0<=b<n and a!=b and a%stride==part):
                raise ValueError("Wrong self endpoint or query stride "+tag)
            graph.merge(lookup[a],lookup[b])
    else:
        require(direction in ("to","from"),"Bad direction")
        for a,b in pairs:
            i,j=(a,b-n) if direction=="to" else (b,a-n)
            require(0<=i<n and 0<=j<len(ref_names),"Out of range cross-hit "+tag)
            k,r=train[i],ref_names[j]
            require(r in ref_pos[label],"Wrong reference set "+tag)
            source=i if direction=="to" else ref_pos[label][r]
            require(source%stride==part,"Wrong reference stride "+tag)
            graph.deny(lookup[i])
            if k in fixed:
                pair=(k,r) if direction=="to" else (r,k)
                require(label in ("pilot","fixed_examples") and pair in legacy,
                        "Unrecognized direct hit on immutable train in "+tag)
                records.append(pair)
            else:
                new.add(k)
    return records,new


def affected(graph,selected,fixed):
    denied={graph.root(i) for i in graph.blocked}
    return {i for i in selected if i not in fixed and graph.root(i) in denied}


def record_once(path,data):
    if path.exists():
        require(read(path)==data,"Existing decision differs from replay")
    else:
        align.put(path,data)


class Inventory:
    def __init__(self):
        self.inv,checked,verified=select.evidence()
        self.orig,self.refs=audit.references(self.inv)
        self.ref_names=sorted(k for group in self.refs.values() for k in group)
        self.ref_pos={lab:{k:i for i,k in enumerate(sorted(group))} for lab,group in self.refs.items()}
        self.protected=align.fasta(INPUT/"protected.fasta",44705)
        self.seqs=align.fasta(INPUT/"pool.fasta",self.inv["pool"])
        self.keys=list(self.seqs)
        self.idx={k:i for i,k in enumerate(self.keys)}
        valid,self.cell,self.lengths,self.taxids=select.table(self.inv,verified,self.seqs,self.idx,self.orig)
        self.fixed={self.idx[k] for k in self.orig}
        self.goal={(r["domain"],r["length_bin"]):r["added"] for r in self.inv["cells"]}
        require(len(self.goal)==12 and sum(self.goal.values())==694050,"Unexpected stratum targets")
        self.graph=select.Graph(valid)
        self.validation=[]
        for row in audit.rows(audit.ORIG/"splits/manifest.tsv"):
            if row["split"]=="validation":
                self.validation.append(row)
                continue
            i,j=self.idx[row["accession"]],self.idx[row["cluster_id"]]
            require(i in self.fixed and j in self.fixed,"Bad base group")
            self.graph.merge(i,j)
        require(len(self.validation)==2479 and len(self.fixed)==99150,"Bad old split sizes")
        old=read(audit.ORIG/"audit.json")["final_legacy_cross_hits"]
        self.legacy={tuple(pair) for values in old.values() for pair in values}
        self.history=select.historical(self.graph,self.idx,set(self.ref_names))
        for job in align.jobs():
            tag,direction,_,_=job
            folder=align.WORK/tag
            rec=align.verify_receipt(job)
            require(checked["receipts"][tag]==dict(receipt=sha(folder/"done.json"),edges=rec["edges_sha256"],
                    pairs=rec["report"]["qualifying_nonself_rows"]),"Changed prescreen receipt")
            pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
            if direction=="pool-self":
                for a,b in pairs:
                    self.graph.merge(a,b)
            else:
                for a,b in pairs:
                    self.graph.deny(a if direction=="to-protected" else b)

    def choose(self):
        groups,denied=self.graph.clean(self.fixed)
        available=Counter(self.cell[i] for members in groups.values() for i in members)
        heads={self.graph.root(i) for i in self.fixed}
        added,total,swaps=select.choose(groups,self.keys,self.cell,self.lengths,self.fixed,
                                       self.goal,TARGET,TARGET//200,heads)
        require(len(added)==sum(self.goal.values()) and not affected(self.graph,added,self.fixed),"Invalid new members")
        cells=[dict(r,available=available[r["domain"],r["length_bin"]]) for r in self.inv["cells"]]
        return sorted(self.fixed|added),dict(residues=total,singleton_exchanges=swaps,strata=cells,
                                             denied_components=len(denied),eligible_additions=sum(available.values()))

    def labels(self,chosen):
        names={}
        for i in chosen:
            names.setdefault(self.graph.root(i),self.keys[i])
        return names

    def write(self,folder,chosen,include_validation):
        heads=self.labels(chosen)
        with (folder/"train.fasta").open("w") as fa,(folder/"manifest.tsv").open("w",newline="") as tab:
            w=csv.writer(tab,delimiter="\t",lineterminator="\n")
            w.writerow(select.COLUMNS)
            for i in chosen:
                k=self.keys[i]
                seq=self.seqs[k]
                fa.write(">"+k+"\n"+seq+"\n")
                w.writerow([k,self.lengths[i],digest(seq),heads[self.graph.root(i)],"train",
                            *self.cell[i],k.removeprefix("UniRef90_"),self.taxids[i]])
            if include_validation:
                for r in self.validation:
                    w.writerow([r[col] for col in select.COLUMNS])
        if include_validation:
            shutil.copyfile(audit.ORIG/"splits/validation.fasta",folder/"validation.fasta")
        return len(heads)

    def reselect(self,number,prior_decision):
        panel,_=paths(number)
        chosen,counts=self.choose()
        if panel.exists():
            data,_=inspect_proposal(number)
            require(data["parent_decision"]==prior_decision,"Changed parent decision")
            return chosen
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            stage=Path(tmp)/"panel"
            stage.mkdir()
            clusters=self.write(stage,chosen,False)
            info=dict(status="provisional_pending_final_search",release="2026_04",script=sha(__file__),
                      parent_decision=prior_decision,seed=select.SEED,budget=BUDGET,inventory=align.PIN,
                      verification=sha(WORK/"verification.json"),preaudit=check.PROOF,historical=self.history,
                      original=99150,added=694050,total=len(chosen),clusters=clusters,exposure_target=TARGET,
                      finished=time.time(),no_model_scoring=True,outputs={p.name:sha(p) for p in stage.iterdir()},**counts)
            align.put(stage/"proposal.json",info)
            os.rename(stage,panel)
        return chosen

    def review(self,number,expected):
        panel,area=bind(number)
        info,pin=inspect_proposal(number)
        require(info["historical"]==self.history,"Changed historical links")
        seqs=align.fasta(panel/"train.fasta",793200)
        train=list(seqs)
        lookup=[self.idx[k] for k in train]
        require(lookup==expected and all(self.seqs[k]==s for k,s in seqs.items()),"Selection replay mismatch")
        counts=check.validate_panel(info,self.inv,seqs,self.orig,self.protected)
        source=read(area/"source-check.json")
        require(source["proposal"]==pin and source["counts"]==counts and source["no_model_scoring"]
                and source["script"]==ENGINE,"Source check mismatch")
        before=self.labels(lookup)
        require(all(row["cluster_id"]==before[self.graph.root(self.idx[row["accession"]])]
                    for row in audit.rows(panel/"manifest.tsv")),"Wrong initial cluster membership")
        direct=set()
        legacy={}
        evidence={}
        for job in check.jobs():
            tag=job[0]
            path=area/"shards"/tag
            rec=check.receipt(job,pin)
            require(rec["no_model_scoring"],"Not a sequence-only receipt")
            pairs=align.PAIR.iter_unpack((path/"edges.bin").read_bytes())
            old,new=check_endpoints(job,pairs,train,self.ref_names,self.ref_pos,self.orig,
                                    self.legacy,lookup,self.graph)
            require(sorted(map(list,old))==sorted(rec["legacy"]) and sorted(new)==rec["new_hits"],
                    "Raw edges disagree with the job report "+tag)
            if old:
                legacy[tag]=list(map(list,old))
            direct.update(new)
            evidence[tag]=dict(receipt=sha(path/"done.json"),edges=rec["edges_sha256"],
                               rows=rec["report"]["qualifying_nonself_rows"])
        reject=affected(self.graph,lookup,self.fixed)
        rejected=sorted(self.keys[i] for i in reject)
        require(direct<=set(rejected),"Direct hit escaped cluster rejection")
        result=dict(round=number,proposal=pin,source=sha(area/"source-check.json"),script=sha(__file__),
                    audited_shards=evidence,legacy=legacy,direct=sorted(direct),rejected=rejected,
                    indirect_count=len(rejected)-len(direct),clusters_before=len(before),
                    clusters_after=len(self.labels(lookup)),action="reselect" if reject else "clean",
                    no_model_scoring=True)
        record_once(area/"decision.json",result)
        return result

    def freeze(self,number,chosen):
        info,pin=inspect_proposal(number)
        require(not affected(self.graph,chosen,self.fixed) and self.fixed<=set(chosen),"Contaminated proposal")
        require(read(paths(number)[1]/"decision.json")["action"]=="clean","No clean decision")
        with tempfile.TemporaryDirectory(dir=SCALE) as tmp:
            stage=Path(tmp)/"expanded"
            split=stage/"splits"
            split.mkdir(parents=True)
            clusters=self.write(split,chosen,True)
            hashes={part:sha(split/(part+".fasta")) for part in ("train","validation")}
            require(hashes["train"]==info["outputs"]["train.fasta"]
                    and hashes["validation"]==read(SCALE/"budget.json")["validation_sha256"],
                    "Frozen FASTA differs from the audited panel")
            trail=[sha(paths(i)[1]/"decision.json") for i in range(number+1)]
            proof=dict(round=number,decisions=trail,proposal=pin,inventory=align.PIN,preaudit=check.PROOF,
                       representatives=info["verification"],budget=BUDGET,original=99150,added=694050,
                       strata=info["strata"],exposure_target=TARGET,verified_new_cross_hits=0,
                       pending_independent_verification=True,no_model_scoring=True)
            align.put(stage/"audit.json",proof)
            lock=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),release="2026_04",seed=select.SEED,
                      status="frozen_pending_independent_verification",builder_sha256=sha(__file__),
                      mmseqs_sha256=sha(BINARY),audit_sha256=sha(stage/"audit.json"),
                      fasta_sha256_by_split=hashes,fasta_sha256=hashes["train"],manifest_sha256=sha(split/"manifest.tsv"),
                      counts=dict(sequences=len(chosen),clusters=clusters,residue_tokens=info["residues"],
                                  targets_including_eos=info["residues"]+len(chosen)))
            align.put(stage/"freeze.json",lock)
            os.rename(stage,FROZEN)


def wait_for(path,wait):
    if not wait:
        require(path.is_file(),"Missing dependency "+str(path))
    while not path.is_file():
        time.sleep(20)


def resolve(wait):
    with (WORK/"resolve.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if FROZEN.exists():
            require((FROZEN/"freeze.json").is_file(),"Incomplete frozen directory")
            return
        state(0,"waiting_for_proposal")
        wait_for(paths(0)[0]/"proposal.json",wait)
        state(0,"replaying_verified_graph")
        data=Inventory()
        expected,_=data.choose()
        number=0
        while True:
            panel,area=paths(number)
            state(number,"waiting_for_searches",proposal=sha(panel/"proposal.json"))
            for job in check.jobs():
                wait_for(area/"shards"/job[0]/"done.json",wait)
            state(number,"validating_edges")
            decision=data.review(number,expected)
            if decision["action"]=="clean":
                data.freeze(number,expected)
                state(number,"frozen_pending_independent_verification",freeze=sha(FROZEN/"freeze.json"))
                return
            state(number,"reselecting",rejected=len(decision["rejected"]))
            prior=set(expected)
            expected=data.reselect(number+1,sha(area/"decision.json"))
            require(set(expected)!=prior,"A contaminated proposal was repeated")
            number+=1


def run_next(number,threads,jobs):
    panel,area=bind(number)
    check.SHARDS.mkdir(parents=True,exist_ok=True)
    with (area/(align.HOST+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        slots=check.available_jobs(jobs,threads)
        while not slots:
            if all((check.SHARDS/job[0]/"done.json").is_file() for job in check.jobs()):
                return
            time.sleep(45)
            slots=check.available_jobs(jobs,threads)
        info,pin=inspect_proposal(number)
        inv,_,_=select.evidence()
        orig,refs=audit.references(inv)
        require(set(refs)==set(check.LABELS),"Missing reference group")
        seqs=align.fasta(panel/"train.fasta",793200)
        protected=align.fasta(INPUT/"protected.fasta",44705)
        with (area/"source.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            path=area/"source-check.json"
            if path.exists():
                source=read(path)
                require(source["proposal"]==pin and source["script"]==ENGINE
                        and source["coordinator"]==sha(__file__),"Inconsistent source")
            else:
                counts=check.validate_panel(info,inv,seqs,orig,protected)
                align.put(path,dict(proposal=pin,script=ENGINE,coordinator=sha(__file__),counts=counts,
                                    host=align.HOST,finished=time.time(),no_model_scoring=True))
        check.PANEL_ID,check.TRAIN,check.FIXED=pin,list(seqs),set(orig)
        check.REFS={k:sorted(v) for k,v in refs.items()}
        seqs.update(protected)
        check.INDEX={k:i for i,k in enumerate(seqs)}
        search=runpy.run_path("scripts/split-homology.py")["Search"]
        check.SEARCH=search(str(BINARY.resolve()),seqs,Path("/tmp"),threads,0)
        ctx=multiprocessing.get_context("fork")
        children=[ctx.Process(target=check.run,args=(threads,)) for _ in range(slots)]
        for child in children:
            child.start()
        for child in children:
            child.join()
        require(all(p.exitcode==0 for p in children),"Failed follow-up recheck")


def worker(wait,threads,jobs):
    require(0<threads<=64 and 0<jobs<=4 and threads*jobs<=192,"Invalid CPU allocation")
    with (WORK/(align.HOST+".followup.lock")).open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        number=1
        while not FROZEN.exists():
            panel,area=paths(number)
            if not (panel/"proposal.json").is_file():
                if not wait:
                    return
                time.sleep(30)
                continue
            if not (area/"decision.json").exists() and not all(
                    (area/"shards"/job[0]/"done.json").is_file() for job in check.jobs()):
                print("Checking replacement round",number,flush=True)
                run_next(number,threads,jobs)
            number+=1


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("resolve","worker","check"))
    p.add_argument("--wait",action="store_true")
    p.add_argument("--round",type=int,default=0)
    p.add_argument("--threads",type=int,default=40)
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    verify_versions()
    if args.mode=="resolve":
        try:
            resolve(args.wait)
        except BlockingIOError:
            raise
        except Exception:
            align.put(WORK/"resolve-error.json",dict(time=time.time(),error=traceback.format_exc()[-2000:]))
            raise
    elif args.mode=="worker":
        worker(args.wait,args.threads,args.jobs)
    else:
        panel,area=bind(args.round)
        if not (panel/"proposal.json").is_file():
            print("Pending proposal")
            return
        _,pin=inspect_proposal(args.round)
        done=[check.receipt(j,pin) for j in check.jobs() if (area/"shards"/j[0]/"done.json").is_file()]
        print("Round",args.round,"verified",len(done),"of",len(list(check.jobs())),
              "new direct members",len({k for r in done for k in r["new_hits"]}))


if __name__=="__main__":
    main()
