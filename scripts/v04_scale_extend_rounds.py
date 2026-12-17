"""Recheck each actual augmented panel using the original 36 searches and isolated receipts."""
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

import v04_scale_extend_select as supp
import v04_scale_rounds as base
import v04_scale_prealign as align
import v04_scale_preaudit as audit
import v04_scale_recheck as check
import v04_scale_select as select
from v04_scale_inventory import ROOT, WORK, SCALE, INPUT, BINARY, BUDGET, read, require, sha, digest

D=supp.D
SELECTOR="542547d7ecef27bea4e20b58aab1c811ff2e5f54b56dcff04023db5006d208c0"
FROZEN = D/"expanded"
STATUS = D/"round-progress.json"
ENGINE = "0cfbc0967a3c955987616f5a9a14dcc1fa0212a4358b21e7424f74dc54fc2b89"
TARGET = 200025424


def paths(number):
    require(type(number) is int and number >= 0, "Bad round number")
    return D/f"proposal-{number:03d}", D/f"recheck-{number:03d}"


def bind(number):
    # The original search implementation remains pinned. Its paths are local to this process.
    panel,area=paths(number)
    check.PANEL,check.AREA,check.SHARDS=panel,area,area/"shards"
    return panel,area


def state(number,phase,**info):
    print(number,phase,info,flush=True)
    align.put(STATUS,dict(round=number,phase=phase,updated=time.time(),**info))


def verify_versions():
    require(sha(supp.__file__)==SELECTOR and sha(base.__file__)==supp.BUILDER
            and sha(supp.ext.__file__)==supp.ENGINE and sha(check.__file__)==ENGINE and sha(select.__file__)==check.SELECTOR
            and sha(audit.PREAUDIT)==check.PROOF and sha(SCALE/"budget.json")==BUDGET,
            "Changed selection or audit dependencies")


def inspect_proposal(number):
    panel,_=paths(number)
    p=read(panel/"proposal.json")
    require(p["status"]=="provisional_pending_final_search" and p["seed"]==select.SEED
            and p["release"]=="2026_04" and p["no_model_scoring"] and p["budget"]==BUDGET
            and p["inventory"]==align.PIN and p["preaudit"]==check.PROOF
            and p["verification"]==sha(WORK/"verification.json")
            and p["script"]==(SELECTOR if number==0 else sha(__file__))
            and p["supplement"]==dict(plan=supp.ext.verify.PLAN,sample=sha(D/"sample/summary.json"),
                inventory=sha(supp.ext.EXTRA/"inventory.json"),verification=sha(D/"verification.json"),
                preaudit=sha(supp.PROOF),selector=SELECTOR,builder=supp.BUILDER)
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


check_endpoints=base.check_endpoints


affected=base.affected
record_once=base.record_once


def validate_panel(panel,info,inv,seqs,original,protected):
    require(len(seqs)==info["total"]==793200 and original.items()<=seqs.items() and len(original)==99150,
            "Missing original members")
    require(info["original"]==len(original) and info["added"]==694050, "Unexpected addition count")
    allowed={r["cluster"]:(r["accession"],r["sha256"],r["domain"],r["length_bin"],r["taxid"])
             for root in (WORK,D) for r in audit.rows(root/"representatives.tsv") if r["cluster"] in seqs}
    require(allowed.keys()==seqs.keys(),"Unverified proposal members")
    ids=set(protected)
    ids.update(k.removeprefix("UniRef90_") for k in protected)
    deny={digest(s) for s in protected.values()}
    seen=set()
    cells=Counter()
    heads=set()
    order=iter(seqs)
    count=total=0
    for r in audit.rows(panel/"manifest.tsv"):
        k=r["accession"]
        rep=r["representative_accession"]
        require(k==next(order,None) and r["split"]=="train" and k=="UniRef90_"+rep and k not in ids
                and rep not in ids and k in seqs, "Manifest ordering or ID overlap")
        h=digest(seqs[k])
        length=len(seqs[k])
        c=r["domain"],r["length_bin"]
        require(h==r["sha256"] and h not in seen and h not in deny and length==int(r["length"])
                and allowed[k]==(rep,h,*c,r["taxid"]), "Representative mismatch or sequence overlap")
        head=r["cluster_id"]
        require(head==k or head in heads,"Invalid component label")
        heads.add(head)
        seen.add(h)
        cells[c]+=1
        total+=length
        count+=1
    require(count==len(seqs) and total==info["residues"] and len(heads)==info["clusters"]
            and abs(total-200025424)*200<=200025424, "Proposal count or residue exposure mismatch")
    require(cells=={(r["domain"],r["length_bin"]):r["total"] for r in inv["cells"]},
            "Proposal stratum mismatch")
    return dict(sequences=count,clusters=len(heads),residues=total,original=len(original),
                new=count-len(original),strata=len(cells),exact_overlaps=0)


class Inventory(supp.Inventory):
    def reselect(self,number,prior_decision):
        panel,_=paths(number)
        chosen,counts=self.choose()
        if panel.exists():
            data,_=inspect_proposal(number)
            require(data["parent_decision"]==prior_decision,"Changed parent decision")
            return chosen
        with tempfile.TemporaryDirectory(dir=D) as tmp:
            stage=Path(tmp)/"panel"
            stage.mkdir()
            clusters=self.write(stage,chosen,False)
            info=dict(status="provisional_pending_final_search",release="2026_04",script=sha(__file__),
                      supplement=self.supplement,parent_decision=prior_decision,seed=select.SEED,budget=BUDGET,inventory=align.PIN,
                      verification=sha(WORK/"verification.json"),preaudit=check.PROOF,historical=self.history,
                      original=99150,added=694050,total=len(chosen),clusters=clusters,exposure_target=TARGET,
                      finished=time.time(),no_model_scoring=True,outputs={p.name:sha(p) for p in stage.iterdir()},**counts)
            align.put(stage/"proposal.json",info)
            os.rename(stage,panel)
        return chosen

    def review(self,number,expected):
        panel,area=bind(number)
        info,pin=inspect_proposal(number)
        require(info["historical"]==self.history and info["supplement"]==self.supplement,"Changed historical links")
        seqs=align.fasta(panel/"train.fasta",793200)
        train=list(seqs)
        lookup=[self.idx[k] for k in train]
        require(lookup==expected and all(self.seqs[k]==s for k,s in seqs.items()),"Selection replay mismatch")
        counts=validate_panel(panel,info,self.inv,seqs,self.orig,self.protected)
        source=read(area/"source-check.json")
        require(source["proposal"]==pin and source["counts"]==counts and source["no_model_scoring"]
                and source["script"]==ENGINE and source["coordinator"]==sha(__file__),"Source check mismatch")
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
            proof=dict(round=number,decisions=trail,supplement=self.supplement,proposal=pin,inventory=align.PIN,preaudit=check.PROOF,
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
    with (D/"resolve.lock").open("a") as f:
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
                require(supp.evidence()[3]==info["supplement"],"Unverified supplemental panel evidence")
                counts=validate_panel(panel,info,inv,seqs,orig,protected)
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
    require(0<threads<=40 and 0<jobs<=4 and threads*jobs<=160,"Invalid CPU allocation")
    with (D/(align.HOST+".followup.lock")).open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        number=0
        while not FROZEN.exists():
            panel,area=paths(number)
            if not (panel/"proposal.json").is_file():
                if not wait:
                    return
                time.sleep(30)
                continue
            if not (area/"decision.json").exists() and not all(
                    (area/"shards"/job[0]/"done.json").is_file() for job in check.jobs()):
                print("Checking supplemental round",number,flush=True)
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
            align.put(D/"resolve-error.json",dict(time=time.time(),error=traceback.format_exc()[-2000:]))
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
