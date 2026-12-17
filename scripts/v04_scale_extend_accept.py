"""Recompute membership and connected-component isolation from raw edge files on a second node."""
import argparse
from collections import Counter
import csv
import fcntl
import os
from pathlib import Path
import time

import v04_scale_extend_rounds as rounds
import v04_scale_extend_align as ext
import v04_scale_accept as prior
import itertools
import v04_scale_prealign as align
import v04_scale_recheck as check
import v04_scale_preaudit as audit
import v04_scale_select as select
from v04_scale_inventory import ROOT, INPUT, WORK, SCALE, BINARY, BUDGET, sha, digest, read, require

D=rounds.D
RECEIPT=D/"expanded.accepted.json"
BUILDER="2aec8dbf4d9b78fcbfac7ed363506584cebbda3606eea449e009b1c6d2f669be"


from v04_scale_accept import Forest,independent_edges


def scan_final(round_no,forest,indices,ref_list,ref_by_name,immutable,legacy,pin):
    panel,area=rounds.bind(round_no)
    info,panel_hash=rounds.inspect_proposal(round_no)
    require(sha(area/"decision.json")==pin,"Changed decision")
    decision=read(area/"decision.json")
    require(decision["round"]==round_no and decision["proposal"]==panel_hash
            and decision["script"]==BUILDER and decision["no_model_scoring"]
            and sha(area/"source-check.json")==decision["source"],"Changed round lineage")
    keys=list(align.fasta(panel/"train.fasta",793200))
    ids=[indices[k] for k in keys]
    require(all(forest.valid[i] for i in ids) and immutable<=set(ids),"Invalid round members")
    old=[]
    direct=set()
    for job in check.jobs():
        name,group,direction,shard,step=job
        rec=check.receipt(job,panel_hash)
        folder=area/"shards"/name
        require(sha(folder/"done.json")==decision["audited_shards"][name]["receipt"]
                and rec["edges_sha256"]==decision["audited_shards"][name]["edges"]
                and rec["script"]==rounds.ENGINE and rec["no_model_scoring"],"Changed recheck")
        pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
        if direction=="self":
            for a,b in pairs:
                if not (a<len(ids) and b<len(ids) and a!=b and a%step==shard):
                    raise ValueError("Bad self edge")
                forest.join(ids[a],ids[b])
        else:
            ref_ranks=ref_by_name[group]
            for a,b in pairs:
                i,r=(a,b-len(ids)) if direction=="to" else (b,a-len(ids))
                require(i<len(ids) and 0<=r<len(ref_list),"Bad reference edge")
                ref=ref_list[r]
                require(ref in ref_ranks and (i if direction=="to" else ref_ranks[ref])%step==shard,
                        "Wrong direction, group or query range")
                forest.excluded.add(ids[i])
                if ids[i] in immutable:
                    pair=(keys[i],ref) if direction=="to" else (ref,keys[i])
                    require(group in ("pilot","fixed_examples") and pair in legacy,"Unknown legacy hit")
                    old.append(pair)
                else:
                    direct.add(keys[i])
    denied=forest.hits(ids,immutable)
    rejected={k for k,i in zip(keys,ids) if i in denied}
    require(sorted(rejected)==decision["rejected"] and sorted(direct)==decision["direct"]
            and sorted(old)==sorted(tuple(x) for group in decision["legacy"].values() for x in group)
            and decision["action"]==("reselect" if rejected else "clean"),"Independent component audit differs")
    return dict(proposal=panel_hash,direct=len(direct),rejected=len(rejected),prior_pairs=len(old),
                fasta_sha256=info["outputs"]["train.fasta"])


def verify():
    rounds.verify_versions()
    require(sha(prior.__file__)=="e21148cd88fa6e2930eca2d7be6d350a1845dd8167c275278f2ce1179d8d5292","Changed independent forest implementation")
    x,r,preaudit,supplement=rounds.supp.evidence()
    base=rounds.FROZEN
    splits=base/"splits"
    lock=read(base/"freeze.json")
    proof=read(base/"audit.json")
    require(lock["builder_sha256"]==sha(rounds.__file__)==BUILDER and lock["release"]=="2026_04"
            and lock["mmseqs_sha256"]==sha(BINARY) and lock["audit_sha256"]==sha(base/"audit.json")
            and proof["budget"]==BUDGET and proof["preaudit"]==check.PROOF and proof["inventory"]==align.PIN
            and proof["supplement"]==supplement and proof["representatives"]==sha(WORK/"verification.json") and proof["no_model_scoring"]
            and proof["round"]+1==len(proof["decisions"]),"Bad freeze evidence")
    require(sha(splits/"manifest.tsv")==lock["manifest_sha256"]
            and sha(splits/"train.fasta")==lock["fasta_sha256_by_split"]["train"]==lock["fasta_sha256"]
            and sha(splits/"validation.fasta")==lock["fasta_sha256_by_split"]["validation"]==
            read(SCALE/"budget.json")["validation_sha256"],"Frozen file mismatch")
    inv,checked,verified=select.evidence()
    original,refs=audit.references(inv)
    protected=align.fasta(INPUT/"protected.fasta",44705)
    ref_list=list(protected)
    ref_by_name={k:{x:i for i,x in enumerate(sorted(v))} for k,v in refs.items()}
    pool=align.fasta(INPUT/"pool.fasta",inv["pool"])
    extra=align.fasta(ext.EXTRA/"new.fasta",x["new"])
    require(extra.keys().isdisjoint(pool) and extra.keys().isdisjoint(protected),"Duplicate supplemental ID")
    pool.update(extra)
    indices={k:i for i,k in enumerate(pool)}
    train=align.fasta(splits/"train.fasta",793200)
    require(original.items()<=train.items() and train.items()<=pool.items() and train.keys().isdisjoint(protected),
            "Missing base row, invalid sequence or exact overlap")
    immutable={indices[k] for k in original}
    valid=bytearray(len(pool))
    attrs={}
    for r in itertools.chain(audit.rows(WORK/"representatives.tsv"),audit.rows(D/"representatives.tsv")):
        k=r["cluster"]
        if k in indices:
            i=indices[k]
            require(not valid[i] and k=="UniRef90_"+r["accession"] and digest(pool[k])==r["sha256"]
                    and len(pool[k])==int(r["length"]),"Invalid verified vertex")
            valid[i]=1
        if k in train:
            attrs[k]=(r["domain"],r["length_bin"],r["taxid"],r["accession"])
    require(attrs.keys()==train.keys(),"Unverified train member")
    forest=Forest(valid)
    old_rows=[]
    targets=Counter()
    for row in audit.rows(audit.ORIG/"splits/manifest.tsv"):
        if row["split"]=="train":
            forest.join(indices[row["accession"]],indices[row["cluster_id"]])
            targets[row["domain"],row["length_bin"]]+=8
        else:
            old_rows.append(row)
    old=read(audit.ORIG/"audit.json")["final_legacy_cross_hits"]
    legacy={tuple(pair) for group in old.values() for pair in group}
    independent_edges(forest,indices,protected,legacy)
    blind=read(select.OUT/"blind/audit.json")
    files=dict(blind["archived_alignments"])
    for stage in blind["search_stages"]:
        for rec in stage["records"]:
            p=select.OUT/"blind-work"/stage["stage"]/(rec["report"]["search"]+".json")
            files[str(p)]=rec["receipt_sha256"]
    for name,pin in files.items():
        require(sha(name)==pin,"Changed historic edges")
        independent_edges(forest,indices,protected,read(Path(name))["hits"])
    for job in align.jobs():
        tag,direction,_,_=job
        folder=align.WORK/tag
        rec=align.verify_receipt(job)
        require(rec["edges_sha256"]==checked["receipts"][tag]["edges"]
                and sha(folder/"done.json")==checked["receipts"][tag]["receipt"],"Changed prealignment")
        pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
        if direction=="pool-self":
            for a,b in pairs:
                forest.join(a,b)
        else:
            forest.excluded.update(a if direction=="to-protected" else b for a,b in pairs)
    for job in ext.jobs():
        tag,left,right,part,stride=job
        folder=ext.SHARDS/tag
        rec=ext.receipt(job,supplement["inventory"],x["new"],True,True)
        require(preaudit["receipts"][tag]==dict(receipt=sha(folder/"done.json"),edges=rec["edges_sha256"],
                pairs=rec["report"]["qualifying_nonself_rows"]),"Changed supplemental edge file")
        pairs=align.PAIR.iter_unpack((folder/"edges.bin").read_bytes())
        if left=="refs":
            forest.excluded.update(b for _,b in pairs)
        elif right=="refs":
            forest.excluded.update(a for a,_ in pairs)
        else:
            for a,b in pairs:
                forest.join(a,b)
    history=[]
    for no,pin in enumerate(proof["decisions"]):
        history.append(scan_final(no,forest,indices,ref_list,ref_by_name,immutable,legacy,pin))
    require(all(item["rejected"] for item in history[:-1]) and not history[-1]["rejected"]
            and history[-1]["fasta_sha256"]==lock["fasta_sha256"] and history[-1]["proposal"]==proof["proposal"],
            "No valid clean terminal search")
    chosen={indices[k] for k in train}
    require(not forest.hits(chosen,immutable),"Selected member is linked to protected data")
    chosen_additions={forest.root(i) for i in chosen-immutable}
    require(not any(ok and i not in chosen and forest.root(i) in chosen_additions for i,ok in enumerate(valid)),
            "Partial selection of a candidate component")
    seen=set()
    denied={digest(s) for s in protected.values()}
    aliases={k.removeprefix("UniRef90_") for k in protected}
    heads={}
    order=iter(train)
    val=[]
    counts=Counter()
    residues=0
    for row in audit.rows(splits/"manifest.tsv"):
        if row["split"]=="validation":
            val.append(row)
            continue
        k=row["accession"]
        require(row["split"]=="train" and k==next(order,None),"Train manifest order mismatch")
        head=heads.setdefault(forest.root(indices[k]),k)
        seq=train[k]
        h=digest(seq)
        require(h==row["sha256"] and h not in denied and h not in seen and head==row["cluster_id"]
                and len(seq)==int(row["length"]) and row["representative_accession"] not in aliases
                and attrs[k]==(row["domain"],row["length_bin"],row["taxid"],row["representative_accession"]),
                "Invalid frozen membership or exact overlap")
        residues+=len(seq)
        seen.add(h)
        counts[row["domain"],row["length_bin"]]+=1
    require(counts==targets and len(counts)==12 and len(seen)==793200 and len(immutable)==99150
            and val==old_rows and len(val)==2479 and abs(residues-200025424)*200<=200025424
            and lock["counts"]==dict(sequences=793200,clusters=len(heads),residue_tokens=residues,
                                     targets_including_eos=residues+793200),"Final coverage or exposure differs")
    return dict(status="accepted",host=align.HOST,verified=time.time(),verifier=sha(__file__),
                freeze_sha256=sha(base/"freeze.json"),supplement=supplement,counts=lock["counts"],strata=12,original=99150,
                added=694050,validation_sequences=len(val),release=verified["release"],rounds=history,
                exposure_delta=(residues-200025424)/200025424,new_cross_hits=0,exact_overlaps=0,no_model_scoring=True)


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    with (D/"independent.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.wait:
            print("Waiting for the separately frozen data files",flush=True)
            while not (rounds.FROZEN/"freeze.json").exists():
                time.sleep(30)
        result=verify()
        if RECEIPT.exists():
            prior=read(RECEIPT)
            for key in set(result)-{"host","verified"}:
                require(prior[key]==result[key],"Acceptance replay changed")
        else:
            align.put(RECEIPT,result)
        print("Verified",result["counts"],"new cross hits",result["new_cross_hits"],flush=True)


if __name__=="__main__":
    main()
