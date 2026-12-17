"""Replay v03 statistics on the already-open v02 evaluation. Never reads the v03 blind set."""
import csv
import gzip
import argparse
import os
import sys
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"runs/eval-size-v02"
SCRIPTS=ROOT/"scripts"


def first_test():
    models=[];raw={};labels={}
    for name,old in (("small","progen2-small"),("medium","progen2-medium")):
        models.append(dict(name=name,group=name,seed=None,k=1));labels[name]=old
    for group,schedule,k in (("single","fixed1",1),("double","fixed2",2),("double.k1","fixed2",1)):
        for seed in (42,43,44):
            name=f"{group}.{seed}"
            models.append(dict(name=name,group=group,seed=seed,k=k));labels[name]=f"{schedule}-{seed}-e10-k{k}"
    for name,old in labels.items():
        raw[name]=json.loads((OLD/f"confirmation/scores/{old}.json").read_text())
    stats=runpy.run_path(str(SCRIPTS/"final-v03-statistics.py"))
    sel=dict(candidate="double",single="single",double="double")
    res=stats["sequence_stats"](OLD/"confirmation/splits/manifest.tsv",raw,models,sel)
    assert (res["clusters"],res["sequences"],res["residues"])==(2000,2052,486828)
    aliased={**labels,"single":"fixed1-k1","double":"fixed2-k2","double.k1":"fixed2-k1"}
    reference=list(csv.DictReader((OLD/"statistics/confirmation/paired.tsv").open(),delimiter="\t"))
    comparisons=0
    for row in res["contrasts"]:
        hit=next((r for r in reference if r["candidate"]==aliased[row["candidate"]] and r["reference"]==aliased[row["reference"]]),None)
        if not hit: continue
        np.testing.assert_allclose([row["estimate"],row["ci95_low"],row["ci95_high"]],
                                   [float(hit[k]) for k in ("delta_nll","ci95_low","ci95_high")],rtol=0,atol=1e-11)
        comparisons+=1
    assert comparisons>=23
    def gap_check(r):
        return np.isclose(r["estimate"],r["ci95_low"]) and np.isclose(r["estimate"],r["ci95_high"])
    assert gap_check(res["gap_recovery"]["medium"]) and gap_check(res["gap_recovery"]["small"])
    assert abs(res["gap_recovery"]["single"]["estimate"]-.026729)<.00002
    gfp=OLD/"fluorescence";scores={}
    for name,old in labels.items():
        merged={}
        for part in range(16):
            if name in ("small","medium"):
                data=json.loads((gfp/f"shards/{old}-{part:02d}.json").read_bytes())
            else:
                data=json.loads(gzip.decompress((gfp/f"loop/shards/{old}-{part:02d}.json.gz").read_bytes()))
            merged.update(data["scores"])
        scores[name]=merged
    import hashlib
    assays=json.loads(gzip.decompress((gfp/"test.json.gz").read_bytes()))
    ids=[hashlib.sha256(r["primary"].encode()).hexdigest() for r in assays]
    with gzip.open(gfp/"author-binary/labels.tsv.gz","rt") as stream:
        rows=list(csv.DictReader(stream,delimiter="\t"))
    result=stats["gfp_stats"](scores,{"spearman":(ids,[np.asarray(r["log_fluorescence"]).item() for r in assays]),
                                  "auc":([r["sha256"] for r in rows],[int(r["binary"]) for r in rows])},models,sel)
    historical=list(csv.DictReader((gfp/"loop/paired.tsv").open(),delimiter="\t"))
    aliased.update({"double":"fixed2-mean-k2","double.k1":"fixed2-mean-k1","single":"fixed1-mean-k1"})
    restored=0
    for endpoint,record in result.items():
        for row in record["contrasts"]:
            hit=next((r for r in historical if r["metric"]==endpoint and r["candidate"]==aliased[row["candidate"]] and r["reference"]==aliased[row["reference"]]),None)
            if not hit: continue
            np.testing.assert_allclose([row[k] for k in ("estimate","ci95_low","ci95_high")],
                                       [float(hit[k]) for k in ("estimate","ci95_low","ci95_high")],rtol=0,atol=2e-12)
            restored+=1
    assert restored>=52
    result=dict(nll_paired_replays=comparisons,gfp_paired_replays=restored,
                clusters=res["clusters"],sequences=res["sequences"],residues=res["residues"],
                smallest_depth_gap=res["gap_recovery"]["single"],medium_minus_small=next(x for x in res["contrasts"] if x["candidate"]=="medium" and x["reference"]=="small"),
                data="publicly evaluated v02 confirmation and GFP; v03 blind not read")
    return result


def gpu_test():
    """Use a previously measured adapter on v02 samples only."""
    os.chdir(ROOT)
    q=runpy.run_path(str(SCRIPTS/"evaluate-formal-queue.py"))
    for index,uid in q["idle_devices"]().items():
        with q["claim"](q["OUT"]/"locks"/f"device-{uid}.lock") as held:
            if held is None or q["idle_devices"]().get(index)!=uid:
                continue
            os.environ.update(CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
            import torch
            from tokenizers import Tokenizer
            sys.path.insert(0,str(ROOT))
            from progen_loop.__main__ import read_split
            runner=runpy.run_path(str(SCRIPTS/"final-eval-v03.py"))
            row=dict(name="double.42",group="double",seed=42,k=2,config="runs/formal-matrix-v01/config.yaml",
                     base="vendor/progen/progen2/checkpoints/progen2-small",adapter="runs/fixed2/42/checkpoints/epoch-10.pt")
            paths=[row["config"],row["base"]+"/config.json",row["base"]+"/pytorch_model.bin",row["adapter"]]
            lock={"inputs":{f:runner["digest"](ROOT/f) for f in paths}}
            net=runner["load_model"](row,lock,torch)
            tok=Tokenizer.from_file(str(runner["VENDOR"]/"tokenizer.json"))
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            inp=read_split(OLD/"confirmation/splits","test",tok)[:8]
            small=runner["score_blind"](row,net,inp,torch,tok.encode("2").ids[0])
            old=json.loads((OLD/"confirmation/scores/fixed2-42-e10-k2.json").read_bytes())
            validate={r["accession"]:r["loss_sum"]/r["residues"] for r in old["sequences"]}
            seq_error=max(abs(r["loss_sum"]/r["residues"]-validate[r["accession"]]) for r in small["sequences"])
            records=[line.split("\t") for line in gzip.decompress((OLD/"fluorescence/sequences.tsv.gz").read_bytes()).decode().splitlines()][::16][:6]
            gfp=runner["score_gfp"](row,net,records,tok,torch)
            old=json.loads(gzip.decompress((OLD/"fluorescence/loop/shards/fixed2-42-e10-k2-00.json.gz").read_bytes()))
            gfp_error=max(abs(value-old["scores"][name]) for name,value in gfp.items())
            assert seq_error<2e-5 and gfp_error<2e-5
            return dict(gpu=uid,sequence_rows=len(inp),gfp_rows=len(records),seq_nll_max_abs=seq_error,gfp_max_abs=gfp_error)
    raise RuntimeError("No idle device; retry when free")


def report_replay():
    """Exercise the actual report builder with only released v02 fingerprints and measurements."""
    runner=runpy.run_path(str(SCRIPTS/"final-eval-v03.py"))
    report=runner["report"]
    write=runner["write_json"]
    cost=json.loads((OLD/"cost-abba.json").read_bytes())
    old_cost=json.loads((ROOT/"runs/formal-matrix-v01/decode-cost.json").read_bytes())["results"]
    pin="v02-report-replay"
    families=("original-ce-core-fixed1","original-ce-core-fixed2")
    selection=dict(candidate=families[1],single=families[0],double=families[1],
                   groups={families[0]:dict(k=1),families[1]:dict(k=2)})
    models=[];blocks={}
    with TemporaryDirectory(dir=ROOT/"runs/improve-v03/acceptance") as tmp:
        out=Path(tmp)
        for name in ("small","medium",*families):
            official=name in ("small","medium")
            for seed in ([None] if official else (42,43,44)):
                for k in range(1,2 if official else selection["groups"][name]["k"]+1):
                    group=name if official or k==selection["groups"][name]["k"] else name+".k1"
                    key=name if official else f"{group}.{seed}"
                    schedule=None if official else name.rsplit("-",1)[1]
                    old="progen2-"+name if official else f"{schedule}-{seed}-e10-k{k}"
                    row=dict(name=key,group=group,seed=seed,k=k,adapter=(None if official else old))
                    models.append(row)
                    source=json.loads((OLD/f"confirmation/scores/{old}.json").read_bytes())
                    write(out/f"scores/{key}.json",dict(source,pin=pin,model=key,k=k))
                    if official:
                        blocks[key]=[r["metrics"] for r in cost["blocks"] if r["model"]==old]
                    else:
                        scores={}
                        for i in range(16):
                            shard=OLD/f"fluorescence/loop/shards/{old}-{i:02d}.json.gz"
                            scores.update(json.loads(gzip.decompress(shard.read_bytes()))["scores"])
                        write(out/f"gfp/{key}.json.gz",dict(pin=pin,model=key,k=k,scores=scores),compressed=True)
                        previous=old_cost[f"{schedule}-{seed}-epoch10-k{k}"]["metrics"]
                        blocks[key]=[previous,previous]
        write(out/"cost.json",dict(pin=pin,host="historical fixture",gpu="A800",uuid="previously public",
                                   blocks=blocks))
        fixture=dict(models=models,selection=selection,training_cost=dict(teacher_cache_gpu_hours={},
                     optimizer_gpu_hours={},unnecessary_finished_checkpoint_startup_gpu_hours=0.,
                     validation_starts_before_checkpoint_visible=0,validation_start_failure_gpu_hours=0.,
                     duplicate_validation_completions=0,duplicate_validation_gpu_hours_lower_bound=0.))
        with patch.dict(report.__globals__,OUT=out,BLIND=OLD/"confirmation",verify_lock=lambda *args,**kw:fixture), \
                patch.object(report.__globals__["subprocess"],"run") as completed_validation:
            report(pin)
            completed_validation.assert_called_once()
        results=json.loads((out/"results.json").read_text())
        tsv=list(csv.DictReader((out/"models.tsv").read_text().splitlines(),delimiter="\t"))
        md=(out/"REPORT.md").read_text()
        assert len(tsv)==len(models)==11 and results["pin"]==pin
        assert "../validation-summary.tsv" in md and "16 个 token" in md
        return dict(historical_models=len(tsv),registered_seed_families=2,paired_blind=len(results["blind"]["contrasts"]),
                    historical_clusters=results["blind"]["clusters"],gfp_assays=results["gfp"]["spearman"]["n"],
                    verified_outputs=["REPORT.md","models.tsv","results.json"],inputs="already-open v02 only")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--report-replay",action="store_true")
    args=p.parse_args()
    print(json.dumps(report_replay() if args.report_replay else gpu_test() if args.gpu else first_test()))
