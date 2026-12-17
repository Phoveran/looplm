"""Lock a validation-selected panel, then run one resumable blind evaluation per panel."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import socket
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"runs/improve-v03/final"
BLIND=ROOT/"runs/improve-v03/data/blind"
BLIND_FREEZE_SHA256="720b5310fb3a0dd7f93594c97d124226abcc01f5f6d578deec05949c5d83ae9d"
GFP=ROOT/"runs/eval-size-v02/fluorescence"
VENDOR=ROOT/"vendor/progen/progen2"
SMALL=VENDOR/"checkpoints/progen2-small"
MEDIUM=ROOT/"assets/checkpoints/progen2-medium"
FORMAL=ROOT/"runs/formal-matrix-v01/config.yaml"
SEEDS=("42","43","44")
SCRIPT=Path(__file__).resolve()


def digest(path):
    obj=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            obj.update(chunk)
    return obj.hexdigest()


def checked(path,expected):
    actual=digest(path)
    if actual!=expected:
        raise ValueError(f"Fingerprint mismatch: {path}")
    return actual


def write_json(path,value,*,once=False,compressed=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.pending")
    data=(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n").encode()
    partial.write_bytes(gzip.compress(data,mtime=0) if compressed else data)
    try:
        if once:
            os.link(partial,path)
        else:
            partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_bytes())


def source_path(name):
    item=(ROOT/name).resolve()
    if not item.is_relative_to(ROOT):
        raise ValueError(f"Expected path inside workspace: {name}")
    return item


def experiment_cost(pin):
    root = OUT.parent
    teachers = {}
    training = {}
    for metadata in sorted((root / "cache").glob("*/cache.json")):
        pin(metadata)
        teachers[metadata.parent.name] = float(read(metadata)["gpu_hours"])
    for task in sorted((root / "control/tasks").glob("train-*.json")):
        pin(task)
        entry = read(task)
        folder = source_path(entry["run_dir"])
        logs = [folder / "steps.jsonl", *sorted(folder.glob("steps-before-first-checkpoint-*.jsonl"))]
        seconds = 0.
        for log in logs:
            pin(log)
            with log.open() as stream:
                for line in stream:
                    if line.endswith("\n"):
                        seconds += json.loads(line)["step_seconds"]
        training[entry["key"]] = seconds / 3600
    duplicate_audit=root/"acceptance/ownership-test/results.json"
    pin(duplicate_audit)
    duplicates=read(duplicate_audit)
    duplicate_count=0
    for log in sorted((root/"logs").glob("val-*.log")):
        pin(log)
        completions=0
        for line in log.read_text().splitlines():
            if line.startswith("{"):
                try:
                    event=json.loads(line)
                except ValueError:
                    continue
                if "output" in event and "nll" in event:
                    completions+=1
        duplicate_count+=max(0,completions-1)
    if duplicate_count<duplicates["extra_successes"]:
        raise ValueError("Validation logs do not reconstruct the recorded duplicate completions")
    host_evidence=root/"acceptance/training-hosts.json"
    pin(host_evidence)
    pin(root/"acceptance/training-device-corroboration.json")
    origins=read(host_evidence)["training"]
    visibility_receipt=root/"acceptance/validation-checkpoint-visibility.json"
    pin(visibility_receipt)
    visibility=read(visibility_receipt)
    return dict(teacher_cache_gpu_hours=teachers, optimizer_gpu_hours=training,
                validation_starts_before_checkpoint_visible=len(visibility["incident"]),
                validation_start_failure_gpu_hours=visibility["failed_gpu_hours"],
                unnecessary_finished_checkpoint_startup_gpu_hours=sum(r.get("unnecessary_startup_gpu_hours",0.) for r in origins.values()),
                duplicate_validation_completions=duplicate_count,
                duplicate_validation_gpu_hours_lower_bound=duplicates["known_extra_gpu_hours"],
                optimizer_scope="logged optimizer step times across all v03 runs; includes preserved failed-start logs, excludes data preparation, loading, checkpoints and validation")


def lock_selection():
    import yaml
    selection=read(OUT/"selection.json")
    directory=source_path(selection["blind_dir"])
    if directory!=BLIND/"splits":
        raise ValueError("Blind split must be the independently frozen v03 split")
    checked(BLIND/"freeze.json",BLIND_FREEZE_SHA256)
    blind_freeze=read(BLIND/"freeze.json")
    manifest=directory/"manifest.tsv"
    fasta=directory/"test.fasta"
    inputs={}
    def pin(path,expected=None):
        path=Path(path)
        key=str(path.relative_to(ROOT))
        value=inputs.get(key)
        if value is None:
            value=inputs[key]=digest(path)
        if expected is not None and value!=expected:
            raise ValueError(f"Fingerprint mismatch: {path}")
        return value
    pin(manifest,selection["blind_manifest_sha256"])
    pin(fasta,selection["blind_fasta_sha256"])
    pin(OUT.parent/"protocol.json",selection["design_sha256"])
    for name,expected in read(OUT.parent/"protocol.json")["inputs"].items():
        pin(source_path(name),expected)
    admission=OUT.parent/"data/expanded.accepted.json"
    admitted=read(admission)
    pin(admission);pin(OUT.parent/"control/decisions/expanded-admission.json")
    pin(OUT.parent/"data/expanded/freeze.json",admitted["expanded_freeze_sha256"])
    pin(BLIND/"freeze.json",admitted["blind_freeze_sha256"])
    pin(SCRIPT.with_name("verify-v03-data.py"),admitted["verifier_sha256"])
    for record in sorted((OUT.parent/"validation").glob("*/*/*.json")):
        pin(record)
    pin(manifest,blind_freeze["manifest_sha256"]);pin(fasta,blind_freeze["fasta_sha256"])
    pin(BLIND/"audit.json",blind_freeze["audit_sha256"]);pin(BLIND/"freeze.json",BLIND_FREEZE_SHA256)
    for path in [OUT/"selection.json",FORMAL,VENDOR/"tokenizer.json",SCRIPT,SCRIPT.with_name("final-v03-statistics.py"),
                 ROOT/"runs/formal-matrix-v01/decode-cost.json",ROOT/"runs/eval-size-v02/protocol.json",
                 SCRIPT.with_name("report-loop-gfp.py"),SCRIPT.with_name("evaluate-formal-queue.py"),
                 SCRIPT.with_name("report-v03-validation.py"),SCRIPT.with_name("v03_task_claim.py"),
                 SCRIPT.with_name("benchmark-decode.py"),SCRIPT.with_name("export_reference.py"),
                 ROOT/"progen_loop/model.py",ROOT/"progen_loop/metrics.py",ROOT/"progen_loop/__main__.py",
                 GFP/"sequences.tsv.gz",GFP/"source.json",GFP/"author-binary/labels.tsv.gz",GFP/"test.json.gz",
                 GFP/"result.json",GFP/"author-auc.json"]:
        pin(path)
    registry=read(ROOT/"runs/eval-size-v02/protocol.json")["models"]
    official={r["model"]:r for r in registry if r["schedule"] is None}
    groups=selection["groups"]
    if selection["candidate"] not in groups or groups[selection["single"]]["k"]!=1:
        raise ValueError("Expected selected candidate and a single-step reference")
    if selection.get("double") and groups[selection["double"]]["k"]!=2:
        raise ValueError("Double-step reference must use k=2")
    models=[]
    for name,folder in (("small",SMALL),("medium",MEDIUM)):
        base="progen2-"+name
        models.append(dict(name=name,group=name,seed=None,k=1,config=str(FORMAL.relative_to(ROOT)),
                           base=str(folder.relative_to(ROOT)),adapter=None))
        pin(folder/"pytorch_model.bin",official[base]["base_sha256"]);pin(folder/"config.json")
    for filename,expected in read(GFP/"result.json")["shard_sha256"].items():
        pin(GFP/"shards"/filename,expected)
    for group,entry in groups.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*",group) or group in {"small","medium"}:
            raise ValueError(f"Invalid family name: {group}")
        if entry["k"] not in (1,2) or set(entry["seeds"])!=set(SEEDS):
            raise ValueError(f"Invalid seed/depth panel: {group}")
        for seed,weights in sorted(entry["seeds"].items()):
            adapter,config=source_path(weights["adapter"]),source_path(weights["config"])
            pin(adapter,weights["adapter_sha256"]);pin(config,weights.get("config_sha256"))
            cfg=yaml.safe_load(config.read_text())
            if source_path(cfg["checkpoint"])!=SMALL or source_path(cfg["tokenizer"])!=VENDOR/"tokenizer.json" or source_path(cfg["upstream"])!=VENDOR:
                raise ValueError("Final student backbone and tokenizer must correspond to ProGen2-small")
            for k in range(1,entry["k"]+1):
                family=group if k==entry["k"] else group+".k1"
                models.append(dict(name=f"{family}.{seed}",group=family,seed=int(seed),k=k,base=str(SMALL.relative_to(ROOT)),
                                   config=str(config.relative_to(ROOT)),adapter=str(adapter.relative_to(ROOT))))
    # Reuse exactly the same authorization on restart. A changed selection may never replace it.
    lock=OUT/"freeze.json"
    training_cost=experiment_cost(pin)
    payload=dict(selection=selection,inputs=inputs,models=models,training_cost=training_cost,
                 bootstrap=dict(unit="homology cluster for sequence NLL; assayed sequence for GFP",seed=42,draws=2000),
                 milestone=.10)
    if lock.exists():
        existing=read(lock)
        if any(existing.get(k)!=v for k,v in payload.items()):
            raise ValueError("The authorized blind panel was already locked with different inputs")
    else:
        payload["frozen_utc"]=datetime.now(timezone.utc).isoformat()
        write_json(lock,payload,once=True)
    print(digest(lock),flush=True)


def verify_lock(pin,all_inputs=False):
    if not re.fullmatch(r"[0-9a-f]{64}",pin or ""):
        raise ValueError("Supply the SHA-256 returned by lock")
    checked(OUT/"freeze.json",pin)
    data=read(OUT/"freeze.json")
    for filename,expected in data["inputs"].items():
        if all_inputs or Path(filename).suffix==".py" or filename.endswith(("selection.json","tokenizer.json")) or filename.startswith("runs/improve-v03/data/blind/"):
            checked(source_path(filename),expected)
    return data


def load_model(row,lock,torch):
    import yaml
    from export_reference import ProGenForCausalLM
    from progen_loop.model import ProGenLoop
    folder=source_path(row["base"])
    for file in (folder/"config.json",folder/"pytorch_model.bin"):
        checked(file,lock["inputs"][str(file.relative_to(ROOT))])
    net=ProGenForCausalLM.from_pretrained(folder,local_files_only=True)
    if row["adapter"]:
        config=source_path(row["config"])
        checked(config,lock["inputs"][row["config"]])
        net=ProGenLoop(net,**(yaml.safe_load(config.read_text()).get("lora") or {}))
        adapter=source_path(row["adapter"])
        checked(adapter,lock["inputs"][row["adapter"]])
        weights=torch.load(adapter,map_location="cpu",weights_only=True)["adapter"]
        params={name:p for name,p in net.named_parameters() if p.requires_grad}
        if params.keys()!=weights.keys():
            raise ValueError("Adapter parameter names differ")
        with torch.no_grad():
            for name,p in params.items():
                if p.shape!=weights[name].shape or p.dtype!=weights[name].dtype:
                    raise ValueError(f"Adapter parameter mismatch: {name}")
                p.copy_(weights[name])
    return net.float().cuda().eval()


def score_blind(row,net,records,torch,eos):
    from progen_loop.metrics import causal_token_metrics,EvaluationTotals
    from torch.nn.utils.rnn import pad_sequence
    kwargs={"k":row["k"]} if row["adapter"] else {}
    totals=EvaluationTotals()
    sequences=[]
    with torch.inference_mode():
        for start in range(0,len(records),4):
            batch=records[start:start+4]
            labels=pad_sequence([torch.tensor(s[2]) for s in batch],batch_first=True,padding_value=-100).cuda()
            mask=labels.ne(-100)
            logits=net(labels.masked_fill(~mask,0),attention_mask=mask,use_cache=False,**kwargs).logits
            metrics=causal_token_metrics(logits,labels,eos_id=eos)
            totals.update(metrics)
            for (accession,cluster,ids),loss in zip(batch,metrics.residue_loss_sums.tolist()):
                sequences.append(dict(accession=accession,cluster_id=cluster,residues=len(ids)-2,loss_sum=loss))
    return dict(metrics=totals.summary(),sequences=sequences)


def score_gfp(row,net,records,tok,torch):
    by_len=defaultdict(list)
    for identity,seq in records:
        by_len[len(seq)].append((identity,seq))
    scores={}
    with torch.inference_mode():
        for rows in by_len.values():
            for start in range(0,len(rows),16):
                batch=rows[start:start+16]
                both=[]
                for reverse in (False,True):
                    tokens=tok.encode_batch(["2"+s[::-1] if reverse else "1"+s for _,s in batch])
                    ids=torch.tensor([t.ids for t in tokens],device="cuda")
                    target=ids[:,1:]-5
                    if target.min()<0 or target.max()>=25:
                        raise ValueError("GFP token outside fixed alphabet")
                    logits=net(ids[:,:-1],k=row["k"],use_cache=False).logits[:,:,5:30]
                    both.append(logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).mean(1).flatten())
                scores.update(zip((key for key,_ in batch),((both[0]+both[1])/2).cpu().tolist()))
    return scores


def benchmark(lock,pin,torch,tok,uuid):
    old=read(ROOT/"runs/formal-matrix-v01/decode-cost.json")["protocol"]
    ids=tok.encode("1"+"ACDEFGHIKLMNPQRSTVWY"*8).ids[:144]
    if hashlib.sha256(bytes(ids)).hexdigest()!=old["token_ids_sha256"]:
        raise ValueError("Changed benchmark tokens")
    measure=runpy.run_path(str(SCRIPT.with_name("benchmark-decode.py")))["measure"]
    prefix=torch.tensor([ids[:128]],device="cuda")
    continuation=torch.tensor([ids[128:]],device="cuda").split(1,dim=1)
    blocks=defaultdict(list)
    # A forward model sweep followed by its reverse gives every model two equal blocks.
    for row in lock["models"]+lock["models"][::-1]:
        net=load_model(row,lock,torch)
        options={"k":row["k"]} if row["adapter"] else {}
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            result=measure(lambda *a,**kw:net(*a,**kw,**options),prefix,continuation,10,30)
        blocks[row["name"]].append(result)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    return dict(pin=pin,uuid=uuid,gpu=torch.cuda.get_device_name(),host=socket.gethostname(),torch=str(torch.__version__),
                token_sha256=old["token_ids_sha256"],precision="FP32 weights, BF16 autocast",warmup=10,repeats=30,blocks=blocks)


def run_worker(index,pin):
    lock=verify_lock(pin)
    queue=runpy.run_path(str(SCRIPT.with_name("evaluate-formal-queue.py")))
    own=runpy.run_path(str(SCRIPT.with_name("v03_task_claim.py")))["owns_task"]
    host=socket.gethostname().split(".")[0]
    uuid=queue["idle_devices"]().get(index)
    if not uuid:
        return
    with queue["claim"](queue["OUT"]/"locks"/f"device-{uuid}.lock") as device:
        if device is None or queue["idle_devices"]().get(index)!=uuid:
            return
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
        import torch
        from tokenizers import Tokenizer
        from progen_loop.__main__ import read_split
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        tok=Tokenizer.from_file(str(VENDOR/"tokenizer.json"))
        records=read_split(BLIND/"splits","test",tok)
        raw=gzip.decompress((GFP/"sequences.tsv.gz").read_bytes())
        if hashlib.sha256(raw).hexdigest()!=read(GFP/"source.json")["input_sha256"]:
            raise ValueError("Frozen GFP scoring inputs changed")
        gfp_records=[line.split("\t") for line in raw.decode().splitlines()]
        cost=OUT/"cost.json"
        with queue["claim"](OUT/"locks/cost.lock") as task:
            if task is not None and not cost.exists() and own(OUT,"cost",host):
                write_json(cost,benchmark(lock,pin,torch,tok,uuid),once=True)
        for row in lock["models"]:
            name=row["name"]
            blind=OUT/"scores"/(name+".json")
            gfp=OUT/"gfp"/(name+".json.gz")
            with queue["claim"](OUT/"locks"/(name+".lock")) as task:
                if task is None or (blind.exists() and (gfp.exists() or not row["adapter"])):
                    continue
                if not own(OUT,name,host):
                    continue
                model=load_model(row,lock,torch)
                provenance=dict(pin=pin,model=name,uuid=uuid,host=socket.gethostname(),gpu=torch.cuda.get_device_name(),
                                precision="FP32; TF32 off",base=row["base"],adapter=row["adapter"],k=row["k"],seed=row["seed"])
                if not blind.exists():
                    t=time.monotonic()
                    data=score_blind(row,model,records,torch,tok.encode("2").ids[0])
                    write_json(blind,dict(**provenance,seconds=time.monotonic()-t,**data),once=True)
                if row["adapter"] and not gfp.exists():
                    t=time.monotonic()
                    data=score_gfp(row,model,gfp_records,tok,torch)
                    write_json(gfp,dict(**provenance,seconds=time.monotonic()-t,scores=data),compressed=True,once=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Verified worker completed {name}",flush=True)


def report(pin):
    import numpy as np
    lock=verify_lock(pin,all_inputs=True)
    subprocess.run([sys.executable,"-B",str(SCRIPT.with_name("report-v03-validation.py"))],check=True)
    models,selection=lock["models"],lock["selection"]
    raw={}
    gfp={}
    raw_hashes={}
    for row in models:
        name=row["name"]
        file=OUT/"scores"/(name+".json")
        raw_hashes[str(file.relative_to(ROOT))]=digest(file)
        raw[name]=read(file)
        if (raw[name]["pin"],raw[name]["model"],raw[name]["k"])!=(pin,name,row["k"]):
            raise ValueError("Blind score does not match locked panel")
        if row["adapter"]:
            file=OUT/"gfp"/(name+".json.gz")
            raw_hashes[str(file.relative_to(ROOT))]=digest(file)
            score=json.loads(gzip.decompress(file.read_bytes()))
            if (score["pin"],score["model"],score["k"])!=(pin,name,row["k"]):
                raise ValueError("GFP score does not match locked panel")
            gfp[name]=score["scores"]
        else:
            by_id={}
            for part in range(16):
                previous=read(GFP/"shards"/f"progen2-{name}-{part:02d}.json")
                if by_id.keys() & previous["scores"].keys():
                    raise ValueError("Duplicate official GFP IDs")
                by_id.update(previous["scores"])
            gfp[name]=by_id
    assay=json.loads(gzip.decompress((GFP/"test.json.gz").read_bytes()))
    full_ids=[hashlib.sha256(r["primary"].encode()).hexdigest() for r in assay]
    with gzip.open(GFP/"author-binary/labels.tsv.gz","rt") as f:
        binary=list(csv.DictReader(f,delimiter="\t"))
    labels={"spearman":(full_ids,[np.asarray(r["log_fluorescence"]).item() for r in assay]),
            "auc":([r["sha256"] for r in binary],[int(r["binary"]) for r in binary])}
    if (len(set(full_ids)),len(full_ids),len(set(labels["auc"][0])),len(binary),sum(labels["auc"][1]))!=(27217,27217,25517,25517,8506):
        raise ValueError("Incorrect GFP denominator or class prevalence")
    for scores in gfp.values():
        if set(scores)!=set(full_ids): raise ValueError("GFP panel mismatch")
    stats=runpy.run_path(str(SCRIPT.with_name("final-v03-statistics.py")))
    seq=stats["sequence_stats"](BLIND/"splits/manifest.tsv",raw,models,selection)
    func=stats["gfp_stats"](gfp,labels,models,selection)
    for endpoint,reference in (("spearman",GFP/"result.json"),("auc",GFP/"author-auc.json")):
        for name in ("small","medium"):
            reproduc=func[endpoint]["measures"][name]
            oracle=read(reference)["metrics"]["progen2-"+name]
            np.testing.assert_allclose([reproduc["estimate"],reproduc["ci95_low"],reproduc["ci95_high"]],
                                       [oracle["estimate"],*oracle["ci95"]],atol=2e-12,rtol=0)
    cost=read(OUT/"cost.json")
    if cost["pin"]!=pin or set(cost["blocks"])!=set(raw):
        raise ValueError("Cost panel mismatch")
    latency={}
    for name,blocks in cost["blocks"].items():
        if len(blocks)!=2: raise ValueError("Missing measurement block")
        latency[name]={k:statistics.mean(b[k] for b in blocks) for k in blocks[0]}
        latency[name]["peak_allocated_mib"]=max(b["peak_allocated_mib"] for b in blocks)
    for group in {m["group"] for m in models if m["seed"] is not None}:
        members=[latency[m["name"]] for m in models if m["group"]==group]
        latency[group]={k:statistics.mean(b[k] for b in members) for k in members[0]}
        latency[group]["peak_allocated_mib"]=max(b["peak_allocated_mib"] for b in members)
    cand=selection["candidate"];single=selection["single"]
    gap=seq["gap_recovery"][cand]
    delay="decode_ms_per_token_p50"
    deploy=cand
    justification="按验证集锁定的候选方案。"
    if cand!=single and selection["groups"][cand]["k"]==2:
        pair=next(x for x in seq["contrasts"] if x["candidate"]==cand and x["reference"]==single)
        depth=next(x for x in seq["contrasts"] if x["candidate"]==cand and x["reference"]==cand+".k1")
        if (pair["ci95_high"]>=0 or depth["ci95_high"]>=0) and latency[cand][delay]>latency[single][delay]:
            deploy=single
            justification="双步候选耗时更长；与最强单步及同权重改变深度两项比较未同时检测到改善。"
    if deploy!=single and latency[deploy][delay]>=latency["medium"][delay] and latency[single][delay]<latency["medium"][delay]:
        deploy=single
        justification="在预先锁定的两个学生中，单步达到了快于 medium 的延迟要求。"
    advantage=latency[deploy][delay]<latency["medium"][delay]
    recommendation=deploy if advantage else None
    if not advantage:
        justification+=" 本次测速没有支持所选学生相对 medium 的速度优势。"
    reference_speed={}
    for group in dict.fromkeys([cand,deploy]):
        measured=latency[group][delay]
        reference_speed[group]=dict(p50_ms_increase_vs_small=measured-latency["small"][delay],
                p50_percent_increase_vs_small=100*(measured/latency["small"][delay]-1),
                p50_speedup_vs_medium=latency["medium"][delay]/measured)
    findings=dict(primary=cand,engineering_milestone=gap["estimate"] is not None and gap["estimate"]>=0.1,
                  statistically_supported=gap["ci95_low"] is not None and gap["ci95_low"]>=0.1,
                  deployment_student=recommendation,rationale=justification,student_faster_than_medium=advantage,
                  latency_vs_official_baselines=reference_speed)
    raw_hashes["cost.json"]=digest(OUT/"cost.json")
    write_json(OUT/"results.json",dict(pin=pin,blind=seq,gfp=func,cost=latency,training_cost=lock["training_cost"],
                                      findings=findings,raw_sha256=raw_hashes))
    table=[]
    for model in models:
        name=model["name"]
        profile=latency[name]
        table.append(dict(model=name,seed=model["seed"],group=model["group"],k=model["k"],**seq["per_model"][name],
                          gap=seq["gap_recovery"][name]["estimate"],spearman=func["spearman"]["measures"][name]["estimate"],
                          auc=func["auc"]["measures"][name]["estimate"],**profile))
    dest=OUT/"models.tsv";tmp=dest.with_name("."+dest.name+f".{os.getpid()}.pending")
    with tmp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader();writer.writerows(table)
    tmp.replace(dest)
    def interval(entry,percent=False):
        if entry["estimate"] is None: return "分母不支持解释"
        prec=100 if percent else 1
        suffix="%" if percent else ""
        fmt=lambda v:f"{v*prec:.4f}{suffix}"
        if entry["ci95_low"] is None: return fmt(entry["estimate"])+"（区间不稳定）"
        return f"{fmt(entry['estimate'])} [{fmt(entry['ci95_low'])}, {fmt(entry['ci95_high'])}]"
    size_effect=next(row for row in seq["contrasts"] if row["candidate"]=="medium" and row["reference"]=="small")
    text=["# 第三轮独立盲测","",
          f"预先锁定的候选为 {cand}。盲测共有 {seq['sequences']:,} 条序列、{seq['clusters']:,} 个同源簇和 {seq['residues']:,} 个真实残基。候选追回 small 与 medium 的 NLL 差距的 {interval(gap,True)}。",
          "这套测试称为 ProGen-Loop v03 项目盲测。序列按同源簇与本项目先前使用的数据隔离。其与官方模型原始预训练样本的逐条重合情况仍未知。",
          f"同一批天然序列上，官方 medium 减 small 的残基 NLL 为 {interval(size_effect)}。负值表示 medium 预测更准。",
          f"工程里程碑{'达到' if findings['engineering_milestone'] else '未达到'}。区间下界{'支持' if findings['statistically_supported'] else '未支持'}追回至少 10%。",
          "", "| 组 | 残基 NLL [95% CI] | PPL | GFP ρ [95% CI] | GFP AUC [95% CI] | 预填充 token/s | 每轮 16 token 的平均延迟 p50 / p95 (ms/token) | 峰值分配显存 (MiB) |",
          "|---|---|---:|---|---|---:|---:|---:|"]
    for group in dict.fromkeys(m["group"] for m in models):
        c=latency[group]
        text.append(f"| {group} | {interval(seq['measures'][group])} | {np.exp(seq['measures'][group]['estimate']):.3f} | {interval(func['spearman']['measures'][group])} | {interval(func['auc']['measures'][group])} | {c['prefill_tokens_per_s']:.0f} | {c[delay]:.2f} / {c['decode_ms_per_token_p95']:.2f} | {c['peak_allocated_mib']:.1f} |")
    text.extend(["","## 双步与单步",""])
    for row in seq["contrasts"]:
        a,b=row["candidate"],row["reference"]
        if a not in (cand,selection.get("double")) or b not in (single,a+".k1",a.removesuffix("-fixed2")+"-fixed1"): continue
        text.append(f"- {a} 减 {b} 的残基 NLL 差为 {interval(row)}，中位每 token 延迟差为 {latency[a][delay]-latency[b][delay]:+.2f} ms。")
    costs=lock["training_cost"]
    text+=["",f"部署建议为 {recommendation or '暂不采用学生模型'}。{justification}"]
    for group,ratios in reference_speed.items():
        text.append(f"{group} 的 p50 相对官方 small 变化 {ratios['p50_ms_increase_vs_small']:+.2f} ms/token（{ratios['p50_percent_increase_vs_small']:+.1f}%），按 p50 计算速度为官方 medium 的 {ratios['p50_speedup_vs_medium']:.2f} 倍。")
    text += [
           "",f"教师缓存合计 {sum(costs['teacher_cache_gpu_hours'].values()):.3f} GPU 小时。所有本轮学生的训练日志累计 {sum(costs['optimizer_gpu_hours'].values()):.3f} GPU 小时，按优化步骤计时。各项明细见 results.json。测速使用 {cost['host']} 的 {cost['gpu']}，设备 UUID 为 {cost['uuid']}。",
           "每轮先预填充 128 个 token，再记录接下来 16 个 token 的总解码耗时除以 16，单位为 ms/token。每批预热 10 轮、计时 30 轮，分别取这 30 个均值的 p50 和 p95。两批按模型顺序正向和反向交错测量，取对应分位数与吞吐的算术平均。组延迟再对三个 seed 取平均。峰值显存取两批及组内各 seed 的最大实测值。",
           f"早期跨机验证曾重复完成 {costs['duplicate_validation_completions']} 次，已查明额外耗用至少 {costs['duplicate_validation_gpu_hours_lower_bound']:.4f} GPU 小时。这部分属于验证成本，另列于学生训练和教师缓存之外。",
           f"另有 {costs['validation_starts_before_checkpoint_visible']} 次验证在 checkpoint 对执行节点可见前启动，首次失败合计 {costs['validation_start_failure_gpu_hours']:.5f} GPU 小时。这部分已计入运行监测的失败尝试耗时，重试后的有效验证各计一次。",
           f"另有 {costs['unnecessary_finished_checkpoint_startup_gpu_hours']:.5f} GPU 小时用于加载已经训练完成的 checkpoint。这次启动新增优化步数为零。",
           "","天然序列按同源簇配对重抽 2,000 次。组成绩取三个已训练 seed 的均值，在每次重抽中固定这三个 seed。因此区间反映更换测试样本的波动。GFP 对同一批实测序列配对重抽，27,217 条用于连续荧光排序、25,517 条用于作者原始二元标签。","",
           "[逐 seed 数据及完整测速](models.tsv) · [每个 seed 的最佳与最终验证成绩、实际残基曝光量](../validation-summary.tsv) · [全部配对效应、区间与输入指纹](results.json) · [锁定清单](freeze.json)"]
    target=OUT/"REPORT.md";tmp=target.with_name(f".report.{os.getpid()}.pending")
    tmp.write_text("\n".join(text)+"\n");tmp.replace(target)


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("lock")
    for name in ("run","worker","report"):
        action=sub.add_parser(name);action.add_argument("--pin",required=True)
        if name=="worker": action.add_argument("--device",required=True,type=int)
    args=p.parse_args()
    if args.action=="lock":
        lock_selection()
    elif args.action=="worker":
        run_worker(args.device,args.pin)
    elif args.action=="report":
        report(args.pin)
    else:
        verify_lock(args.pin,all_inputs=True)
        queue=runpy.run_path(str(SCRIPT.with_name("evaluate-formal-queue.py")))
        children=[subprocess.Popen([sys.executable,"-Bu",str(SCRIPT),"worker","--device",str(i),"--pin",args.pin]) for i in queue["idle_devices"]()]
        codes=[c.wait() for c in children]
        if any(codes): raise SystemExit(f"Worker failure: {codes}")


if __name__=="__main__":
    main()
