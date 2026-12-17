"""Build one immutable CPU token index after the separate v04 data acceptance. No GPU work."""
import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time

from v04_scale_inventory import ROOT, OUT, SCALE, BUDGET, BINARY, sha, read, require
from v04_scale_prealign import put
import v04_scale_extend_accept as acceptance
import v04_scale_protocol as protocol

D=acceptance.D
FROZEN=acceptance.rounds.FROZEN
SPLITS=FROZEN/"splits"
ADMISSION=acceptance.RECEIPT
VERIFIER="92f600f16d7aae17647af362a052f7832b89e99edae6971a796245a91d62b0e3"
PROTOCOL="fc9c685fdf678880a5f006698f1d8b1436d1254fa06f1b82724691d080edbe07"
SCREEN=OUT/"screen"
INPUT_SHA="c43e9a6b2e81443333c9a768634f0cf54d93e8604cecb054aea8cf7f5076c5ce"
TOKENIZER=Path("vendor/progen/progen2/tokenizer.json")
OLD=Path("runs/improve-v03/cache/expanded")
PACK=SCALE/"packed"
PARTS=("ids.npy","offsets.npy","base-index.npy","tokens.tsv")
STATUS=SCALE/"pack-progress.json"


def check_counts(a,f,audit):
    c=f["counts"]
    n=c["residue_tokens"]
    require(a["status"]=="accepted" and a["release"]==f["release"]=="2026_04"
            and a["verifier"]==VERIFIER and f["builder_sha256"]==acceptance.BUILDER
            and a["no_model_scoring"] and audit["no_model_scoring"] and a["counts"]==c
            and a["new_cross_hits"]==a["exact_overlaps"]==audit["verified_new_cross_hits"]==0
            and a["original"]==audit["original"]==99150 and a["added"]==audit["added"]==694050
            and a["validation_sequences"]==2479 and a["strata"]==12 and audit["budget"]==BUDGET
            and c["sequences"]==793200 and 0<c["clusters"]<=793200 and c["targets_including_eos"]==n+793200
            and audit["exposure_target"]==protocol.TARGET and abs(n-protocol.TARGET)*200<=protocol.TARGET
            and audit["supplement"]==a["supplement"] and len(a["rounds"])==len(audit["decisions"])==audit["round"]+1
            and a["rounds"][-1]["rejected"]==0 and a["rounds"][-1]["direct"]==0
            and a["rounds"][-1]["proposal"]==audit["proposal"],"Incomplete independent acceptance")
    return n


def metadata():
    require(sha(SCALE/"budget.json")==BUDGET and sha(protocol.PANEL)==PROTOCOL
            and sha(protocol.__file__)==read(protocol.PANEL)["script"] and sha(acceptance.__file__)==VERIFIER
            and sha(acceptance.rounds.__file__)==acceptance.BUILDER and sha(SCREEN/"inputs.json")==INPUT_SHA
            and sha(OUT/"screen/final-audit.json")==protocol.STAGE2,"Unrecognized protocol or verifier")
    return read(SCREEN/"inputs.json")


def accepted():
    """Do not touch training data or teacher files unless the independent release is present."""
    meta=metadata()
    require(ADMISSION.is_file(),"Awaiting independent data acceptance")
    a=read(ADMISSION)
    f=read(FROZEN/"freeze.json")
    audit=read(FROZEN/"audit.json")
    n=check_counts(a,f,audit)
    require(sha(FROZEN/"freeze.json")==a["freeze_sha256"] and sha(FROZEN/"audit.json")==f["audit_sha256"]
            and f["mmseqs_sha256"]==sha(BINARY) and a["supplement"]["plan"]==sha(D/"plan.json")
            and a["supplement"]["verification"]==sha(D/"verification.json")
            and a["supplement"]["preaudit"]==sha(D/"prealign/preaudit.json")
            and a["supplement"]["inventory"]==sha(D/"prealign/inputs/inventory.json")
            and a["supplement"]["sample"]==sha(D/"sample/summary.json"),"Changed acceptance chain")
    for i,pin in enumerate(audit["decisions"]):
        panel,area=acceptance.rounds.paths(i)
        require(sha(area/"decision.json")==pin and sha(panel/"proposal.json")==a["rounds"][i]["proposal"]
                and read(area/"decision.json")["action"]==("clean" if i==audit["round"] else "reselect"),
                "Changed decision history")
    require(sha(SPLITS/"train.fasta")==f["fasta_sha256"]==f["fasta_sha256_by_split"]["train"]
            ==a["rounds"][-1]["fasta_sha256"] and sha(SPLITS/"manifest.tsv")==f["manifest_sha256"]
            and sha(SPLITS/"validation.fasta")==f["fasta_sha256_by_split"]["validation"]
            ==read(SCALE/"budget.json")["validation_sha256"],"Changed split files")
    require(sha(TOKENIZER)==meta["teacher_source"]["tokenizer"]
            and sha(OLD/"cache.json")==meta["teacher_cache"] and sha(SCREEN/"tokens.npz")==meta["tokens_sha256"]
            and sha("progen_loop/distillation.py")==meta["sha256"]["progen_loop/distillation.py"],
            "Changed tokenizer or original cache")
    return n,dict(acceptance=sha(ADMISSION),freeze=a["freeze_sha256"],manifest=f["manifest_sha256"],
                  train_fasta=f["fasta_sha256"],validation=f["fasta_sha256_by_split"]["validation"],
                  teacher_cache=meta["teacher_cache"],tokenizer=meta["teacher_source"]["tokenizer"],
                  old_tokens=meta["tokens_sha256"],protocol=PROTOCOL,budget=BUDGET)


def pairs(fasta,manifest):
    """The signed writer publishes a two-line FASTA in the same order as the train manifest."""
    previous=""
    with fasta.open() as fa,manifest.open(newline="") as mf:
        for row in csv.DictReader(mf,delimiter="\t"):
            if row["split"]=="validation":
                continue
            name=row["accession"]
            require(row["split"]=="train" and name>previous and fa.readline().rstrip()==">"+name,
                    "Mismatched or duplicate manifest rows")
            seq=fa.readline().rstrip()
            require(50<=len(seq)<=512 and len(seq)==int(row["length"])
                    and hashlib.sha256(seq.encode()).hexdigest()==row["sha256"],"Changed sequence")
            previous=name
            yield name,seq
        require(fa.read(1)=="","Unindexed FASTA member")


def encode_rows(rows,tokenizer,base,old_ids,old_offsets,ids,offsets,prior,writer,bos,eos,token_sha,on_progress):
    n=pos=used=0
    offsets[0]=0
    for i,(name,seq) in enumerate(rows):
        require(i<len(prior),"Too many rows")
        row=tokenizer.encode("1"+seq+"2").ids
        length=len(seq)
        require(len(row)==length+2 and row[0]==bos and row[-1]==eos
                and all(0<x<32 and x not in (bos,eos) for x in row[1:-1]),"Token or target offset mismatch")
        fp=token_sha(row)
        prior[i]=-1
        if name in base:
            j,fingerprint,size=base.pop(name)
            require(fp==fingerprint and length==size and
                    list(old_ids[old_offsets[j]:old_offsets[j+1]])==row,"Old teacher prefix or target mismatch")
            prior[i]=j
            used+=length
        require(pos+len(row)<=len(ids),"More tokens than accepted")
        ids[pos:pos+len(row)]=row
        pos+=len(row)
        offsets[i+1]=pos
        writer.writerow([name,fp,length,int(prior[i])])
        n+=1
        if n%25000==0:
            on_progress(n,pos-2*n,used)
    require(not base and n==len(prior) and pos==len(ids)==offsets[-1],"Incomplete token index")
    return n,pos-2*n,used


def pack():
    n,pins=accepted()
    meta=metadata()
    import numpy as np
    from tokenizers import Tokenizer
    sys.path.insert(0,str(ROOT))
    from progen_loop.distillation import TeacherCache,token_sha
    teacher=TeacherCache(OLD,source=meta["teacher_source"])
    require(teacher.identity==pins["teacher_cache"] and len(teacher.rows)==99150 and len(teacher.arrays)==16
            and all(a.shape[1]==32 for a in teacher.arrays),"Wrong teacher inventory")
    base={name:(i,fp,length) for i,(name,fp,_,_,length) in enumerate(teacher.rows)}
    require(len(base)==99150,"Duplicate teacher entry")
    tok=Tokenizer.from_file(str(TOKENIZER))
    bos,eos=tok.encode("1").ids[0],tok.encode("2").ids[0]
    require(bos!=eos==meta["eos"],"Unexpected delimiters")
    start=time.time()
    def progress(count,residues,reused):
        put(STATUS,dict(processed=count,residues=residues,matched_positions=reused,source=pins,
                        script=sha(__file__),started=start,updated=time.time()))
        print("Indexed",count,"residues",residues,"verified original positions",reused,flush=True)
    with tempfile.TemporaryDirectory(dir=SCALE) as tmp:
        stage=Path(tmp)/"packed"
        stage.mkdir()
        def array(name,size,dtype):
            return np.lib.format.open_memmap(stage/name,mode="w+",dtype=dtype,shape=(size,))
        ids=array("ids.npy",n+2*793200,"<i4")
        offsets=array("offsets.npy",793201,"<i8")
        prior=array("base-index.npy",793200,"<i4")
        with (stage/"tokens.tsv").open("w",newline="") as fd,np.load(SCREEN/"tokens.npz",allow_pickle=False) as old:
            writer=csv.writer(fd,delimiter="\t",lineterminator="\n")
            writer.writerow(["accession","token_sha256","residues","prior_row"])
            counts=encode_rows(pairs(SPLITS/"train.fasta",SPLITS/"manifest.tsv"),tok,base,old["train"],
                               old["train_offsets"],ids,offsets,prior,writer,bos,eos,token_sha,progress)
        require(counts==(793200,n,25003178) and np.array_equal(np.sort(prior[prior>=0]),np.arange(99150))
                and int((prior<0).sum())==694050,"Original set is not nested exactly once")
        for x in (ids,offsets,prior):
            x.flush()
        require(accepted()==(n,pins),"Upstream changed while indexing")
        result=dict(source=pins,script=sha(__file__),sequences=793200,residues=n,bos=bos,eos=eos,
                    original=99150,verified_teacher_positions=25003178,additional=694050,new_positions=n-25003178,
                    outputs={k:sha(stage/k) for k in PARTS},started=start,finished=time.time(),no_model_scoring=True)
        put(stage/"inputs.json",result)
        os.rename(stage,PACK)
        print("Verified token positions",counts,flush=True)


def check():
    n,pins=accepted()
    x=read(PACK/"inputs.json")
    require(x["source"]==pins and x["script"]==sha(__file__) and x["residues"]==n and x["sequences"]==793200
            and x["verified_teacher_positions"]==25003178 and x["additional"]==694050 and x["original"]==99150
            and x["new_positions"]==n-25003178 and set(x["outputs"])==set(PARTS)
            and all(sha(PACK/k)==v for k,v in x["outputs"].items()),"Token index failed recheck")
    return x


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser()
    p.add_argument("--wait",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    metadata()
    if args.check and not ADMISSION.exists():
        print("Awaiting independent data acceptance. No real input packing.")
        return
    with (SCALE/"pack.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while args.wait and not ADMISSION.exists():
            time.sleep(20)
        if not args.check and not PACK.exists():
            pack()
        print("Checked input index",check()["sequences"],flush=True)


if __name__=="__main__":
    main()
