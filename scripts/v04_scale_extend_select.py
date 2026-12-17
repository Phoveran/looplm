"""Merge the immutable v04 base and supplemental edge sets into one verified graph."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import tempfile
import time

import v04_scale_extend_align as ext
import v04_scale_rounds as rounds
import v04_scale_prealign as align
import v04_scale_select as select
import v04_scale_preaudit as audit
from v04_scale_extend import D,PREVIOUS,ROOT,WORK,SCALE,BUDGET,sha,read,put,require
from v04_scale_inventory import digest

PANEL=D/"proposal-000"
PROOF=ext.AREA/"preaudit.json"
BUILDER="f4ee99ad529e74b08139f4801639cd9c59ff0a184012b3999d3cae715a78cbef"
ENGINE="421d8c84a10d0c9d8f2789ddece42058c7ed1eaeba7536322415658b3b1dcf3b"


def progress(phase,**kwargs):
    put(D/"selection-progress.json",dict(phase=phase,updated_at=time.time(),**kwargs))
    print(phase,kwargs,flush=True)


def evidence():
    rounds.verify_versions()
    require(sha(rounds.__file__)==BUILDER and sha(ext.__file__)==ENGINE,"Changed graph implementation")
    ext.check_dependencies()
    x,pin=ext.inventory()
    r=read(D/"verification.json")
    a=read(PROOF)
    require(r["sample"]==x["sample"]==ext.verify.check_sample() and r["plan"]==x["plan"]==ext.verify.PLAN
            and r["prior"]==sha(WORK/"verification.json")==PREVIOUS and r["release"]=="2026_04"
            and r["batches"]==r["total_batches"]==len(r["new_batch_sha256"])==5000
            and r["processed"]==sum(r["novel_status"].values())==480000
            and sum(r["strata"].values())==r["novel_status"]["verified"]
            and r["representatives_sha256"]==sha(D/"representatives.tsv") and r["code"]==ext.VERIFIER
            and r["base_script"]==ext.verify.ORIGINAL and a["inventory"]==pin and a["script"]==ENGINE
            and a["no_model_scoring"] and set(a["receipts"])=={job[0] for job in ext.jobs()},
            "Incomplete or unrelated supplemental receipts")
    return x,r,a,dict(plan=ext.verify.PLAN,inventory=pin,sample=x["sample"],verification=sha(D/"verification.json"),
                      preaudit=sha(PROOF),selector=sha(__file__),builder=BUILDER)


def add_vertices(data,extra,metadata):
    """Remap the old forest into the globally sorted universe before using the original tie-breaks."""
    require(data.seqs.keys().isdisjoint(extra) and metadata.keys()<=extra.keys(),"Unexpected supplemental IDs")
    old,prior=data.keys,data.graph
    data.seqs.update(extra)
    keys=sorted(data.seqs)
    idx={k:i for i,k in enumerate(keys)}
    mapping=[idx[k] for k in old]+[idx[k] for k in extra]
    total=len(keys)
    require(len(mapping)==total and list(extra)==sorted(extra),"Candidate order mismatch")
    new=select.Graph(bytearray(total))
    cells,lengths,taxids=[None]*total,[0]*total,[None]*total
    for i,ok in enumerate(prior.valid):
        if ok:
            j=mapping[i]
            new.valid[j]=1
            cells[j],lengths[j],taxids[j]=data.cell[i],data.lengths[i],data.taxids[i]
    for i,ok in enumerate(prior.valid):
        if ok:
            new.merge(mapping[i],mapping[prior.root(i)])
    for i in prior.blocked:
        new.deny(mapping[i])
    for key,(cell,length,taxid) in metadata.items():
        j=idx[key]
        new.valid[j]=1
        cells[j],lengths[j],taxids[j]=cell,length,taxid
    data.fixed={mapping[i] for i in data.fixed}
    data.keys,data.idx,data.graph=keys,idx,new
    data.cell,data.lengths,data.taxids=cells,lengths,taxids
    return mapping


def verified_rows(extra,r):
    excluded={v["cluster"] for v in audit.rows(ext.EXTRA/"excluded.tsv")}
    require(excluded.isdisjoint(extra) and len(excluded)+len(extra)==480000,"Bad exact exclusion list")
    used={v["sha256"] for v in audit.rows(WORK/"representatives.tsv")}
    require(len(used)==1517613,"Duplicate base verification")
    metadata={}
    counts=Counter()
    for row in audit.rows(D/"representatives.tsv"):
        k=row["cluster"]
        length=int(row["length"])
        cell=row["domain"],row["length_bin"]
        require(k=="UniRef90_"+row["accession"] and row["sha256"] not in used and row["taxid"]
                and 151<=length<=512 and cell[1]==("151-300" if length<=300 else "301-512")
                and cell[0] in ("Archaea","Bacteria","Eukaryota","outside_three_or_unknown"),"Bad additional representative")
        used.add(row["sha256"])
        counts["/".join(cell)]+=1
        if k not in excluded:
            require(k in extra and k not in metadata and len(extra[k])==length and digest(extra[k])==row["sha256"],
                    "Unmatched verified candidate")
            metadata[k]=(cell,length,row["taxid"])
    require(dict(counts)==r["strata"],"Supplemental representative count mismatch")
    return metadata


def merge_shard(graph,mapping,job,pairs):
    _,a,b,_,_=job
    if a=="refs":
        for i,j in pairs:
            graph.deny(mapping[j])
    elif b=="refs":
        for i,j in pairs:
            graph.deny(mapping[i])
    else:
        for i,j in pairs:
            graph.merge(mapping[i],mapping[j])


class Inventory(rounds.Inventory):
    def __init__(self):
        x,r,a,self.supplement=evidence()
        super().__init__()
        extra=align.fasta(ext.EXTRA/"new.fasta",x["new"])
        meta=verified_rows(extra,r)
        mapping=add_vertices(self,extra,meta)
        require(select.historical(self.graph,self.idx,set(self.ref_names))==self.history,"Changed archived relationships")
        for job in ext.jobs():
            folder=ext.SHARDS/job[0]
            rec=ext.receipt(job,a["inventory"],x["new"],True,True)
            require(a["receipts"][job[0]]==dict(receipt=sha(folder/"done.json"),edges=rec["edges_sha256"],
                    pairs=rec["report"]["qualifying_nonself_rows"]),"Inconsistent incremental audit")
            pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
            merge_shard(self.graph,mapping,job,pairs)
        require(len(self.fixed)==99150 and all(self.graph.valid[i] for i in self.fixed),"Lost original member")
        for row in audit.rows(audit.ORIG/"splits/manifest.tsv"):
            if row["split"]=="train":
                i=self.idx[row["accession"]]
                require(i in self.fixed and self.cell[i]==(row["domain"],row["length_bin"])
                        and self.taxids[i]==row["taxid"],"Changed base metadata")


def propose():
    require(not PANEL.exists(),"Proposal already exists")
    progress("merging")
    data=Inventory()
    groups,_=data.graph.clean(data.fixed)
    available=Counter(data.cell[i] for g in groups.values() for i in g)
    del groups
    cells=[dict(r,available=available[r["domain"],r["length_bin"]]) for r in data.inv["cells"]]
    progress("selecting",cells=cells,eligible_additions=sum(available.values()))
    budget=read(SCALE/"budget.json")
    require(budget["target_exposure"]==rounds.TARGET and budget["exposure_tolerance_fraction"]==0.005,
            "Incorrect exposure plan")
    try:
        chosen,counts=data.choose()
    except ValueError as exc:
        progress("insufficient",cells=cells,eligible_additions=sum(available.values()),reason=str(exc))
        raise
    require(len(chosen)==793200 and counts["strata"]==cells,"Subset or stratum mismatch")
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        stage=Path(tmp)/"panel"
        stage.mkdir()
        clusters=data.write(stage,chosen,False)
        receipt=dict(status="provisional_pending_final_search",script=sha(__file__),release="2026_04",
                     seed=select.SEED,budget=BUDGET,inventory=align.PIN,verification=PREVIOUS,
                     preaudit=rounds.check.PROOF,supplement=data.supplement,historical=data.history,
                     original=99150,added=694050,total=len(chosen),clusters=clusters,exposure_target=rounds.TARGET,
                     verified_in_pool=sum(data.graph.valid),finished=time.time(),no_model_scoring=True,
                     outputs={p.name:sha(p) for p in stage.iterdir()},**counts)
        put(stage/"proposal.json",receipt)
        os.rename(stage,PANEL)
    progress("provisional",proposal=sha(PANEL/"proposal.json"),total=len(chosen),residues=counts["residues"])


if __name__=="__main__":
    os.chdir(ROOT)
    p=argparse.ArgumentParser()
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    with (D/"selection.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while args.wait and not (PROOF.is_file() and (D/"verification.json").is_file()):
            time.sleep(20)
        propose()
