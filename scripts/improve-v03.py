"""Dispatch, validate, and advance the frozen ProGen-Loop v03 experiment on the shared workspace."""
import argparse
import csv
import hashlib
import json
import math
import os
import runpy
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from progen_loop.loss_board import canonical_run_name, default_logdir, format_entry
os.chdir(ROOT)
OUT = Path("runs/improve-v03")
CONTROL = OUT/"control"
TASKS = CONTROL/"tasks"
LOGS = OUT/"logs"
BASE = Path("runs/formal-matrix-v01/config.yaml")
OLD = Path("runs/eval-size-v02/statistics/training/validation-best.tsv")
SEEDS = (42,43,44)
HOST = socket.gethostname().split(".")[0]
QUEUE = runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
PROTOCOL = "9888e06ba3b59bd3e72c4500acab656a04b096e75b70442244287f5e12ffee3a"


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stamp(path):
    st=path.stat()
    return st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


@lru_cache(maxsize=4096)
def stable_digest(path,version):
    return digest(path)


def fingerprint(path):
    return stable_digest(path,stamp(path))


def checked_digest(path,expected):
    if fingerprint(path)!=expected:
        raise ValueError(f"Frozen fingerprint differs: {path}")
    return expected


def frozen_inputs():
    path=OUT/"protocol.json"
    checked_digest(path,PROTOCOL)
    protocol=load(path)
    for category in ("inputs","original_input_sha256"):
        for name,expected in protocol[category].items():
            checked_digest(Path(name),expected)
    return protocol


@lru_cache(maxsize=32)
def configured_split(config,version):
    return Path(yaml.safe_load(config.read_text())["split_dir"])


@lru_cache(maxsize=8)
def validation_set(directory,manifest_sha,fasta_sha):
    # Raw model outputs carry IDs, lengths and clusters. Bind each to the
    # sequence bytes by verifying its independently frozen FASTA and manifest.
    checked_digest(directory/"manifest.tsv",manifest_sha)
    checked_digest(directory/"validation.fasta",fasta_sha)
    expected={}
    with (directory/"manifest.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            if row["split"]!="validation":
                continue
            name=row["accession"]
            if name in expected:
                raise ValueError(f"Duplicate validation accession in {directory}: {name}")
            expected[name]=(row["cluster_id"],int(row["length"]),row["sha256"])
    observed=set()
    for record in (directory/"validation.fasta").read_text().split(">")[1:]:
        head,*lines=record.splitlines()
        name=head.split()[0]
        seq="".join(lines).encode()
        if (name in observed or name not in expected or
                (len(seq),hashlib.sha256(seq).hexdigest())!=expected[name][1:]):
            raise ValueError(f"Validation sequence differs from manifest in {directory}: {name}")
        observed.add(name)
    if observed!=expected.keys() or len(observed)!=2479 or sum(v[1] for v in expected.values())!=619581:
        raise ValueError(f"Incomplete validation membership: {directory}")
    membership=hashlib.sha256(json.dumps(sorted(expected.items()),separators=(",",":")).encode()).hexdigest()
    return expected,membership


def validation_identity(directory):
    protocol=frozen_inputs()
    original=configured_split(BASE,stamp(BASE))
    pins=protocol["original_input_sha256"]
    orig_manifest=pins[str(original/"manifest.tsv")]
    orig_fasta=pins[str(original/"validation.fasta")]
    expected,membership=validation_set(original,orig_manifest,orig_fasta)
    if directory==original:
        return expected,membership,orig_manifest
    if directory!=OUT/"data/expanded/splits":
        raise ValueError(f"Unregistered validation split: {directory}")
    freeze=load(directory.parent/"freeze.json")
    manifest_sha=checked_digest(directory/"manifest.tsv",freeze["manifest_sha256"])
    fasta_sha=checked_digest(directory/"validation.fasta",freeze["fasta_sha256_by_split"]["validation"])
    checked_digest(directory.parent/"audit.json",freeze["audit_sha256"])
    observed,expanded_membership=validation_set(directory,manifest_sha,fasta_sha)
    if expanded_membership!=membership or observed!=expected:
        raise ValueError("Expanded validation membership differs from original (accession, cluster, length or SHA-256)")
    return expected,membership,manifest_sha


@lru_cache(maxsize=4096)
def validate_score_file(path,version,manifest_sha,membership,config,config_sha,ck,ck_sha,epoch,k,historical):
    expected,_,_=validation_identity(configured_split(config,stamp(config)))
    raw=load(path)
    stats=raw["metrics"]
    rows=raw["sequences"]
    if (raw["split"]!="validation" or raw["manifest_sha256"]!=manifest_sha or raw["k"]!=k
            or raw["adapter"]!=str(ck) or len(rows)!=len(expected)
            or stats["eos_tokens"]!=len(rows) or stats["residue_tokens"]!=619581):
        raise ValueError(f"Validation identity/count mismatch: {path}")
    seen=set()
    for row in rows:
        name=row["accession"]
        if (name in seen or name not in expected or (row["cluster_id"],row["residues"])!=expected[name][:2]
                or not math.isfinite(row["loss_sum"])):
            raise ValueError(f"Validation per-sequence mismatch: {path} {name}")
        seen.add(name)
    nll=stats["residue_nll"]
    if not math.isclose(math.fsum(r["loss_sum"] for r in rows)/stats["residue_tokens"],nll,abs_tol=1e-8,rel_tol=0.):
        raise ValueError(f"Validation NLL reconstruction failed: {path}")
    row=dict(epoch=epoch,selected_step=620*epoch,validation_residue_nll=nll,
             adapter=str(ck),adapter_sha256=ck_sha,config=str(config),config_sha256=config_sha)
    if historical:
        if raw["execution"]["checkpoint_sha256"]!=ck_sha:
            raise ValueError(f"Legacy validation checkpoint mismatch: {path}")
    elif (raw.get("shard_index"),raw.get("shard_count"),raw.get("parameter_dtype"))!=(0,1,"torch.float32") or raw["v03"]!=row:
        raise ValueError(f"Validation checkpoint, configuration or shard mismatch: {path}")
    return dict(**row,source=str(path),source_sha256=fingerprint(path),
                validation_membership_sha256=membership,manifest_sha256=manifest_sha,k=k)


def checked_validation(path,config,ck,epoch,k,historical=False):
    _,membership,manifest_sha=validation_identity(configured_split(config,stamp(config)))
    return validate_score_file(path,stamp(path),manifest_sha,membership,config,fingerprint(config),
                               ck,fingerprint(ck),epoch,k,historical)


def save(path, value, *, immutable=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.is_file():
        if load(path)!=value:
            raise ValueError(f"Frozen file differs: {path}")
        return
    tmp=path.with_name(f".{path.name}.{HOST}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def layout(data, objective, places, schedule):
    return f"{data}-{objective}-{places}-{schedule}"


def family_config(family):
    data, objective, places, schedule = family.split("-")
    assert data in ("original","expanded") and objective in ("ce","kd")
    assert places in ("core","wide") and schedule in ("fixed1","fixed2")
    group=family.rsplit("-",1)[0]
    file=OUT/"configs"/(group+".yaml")
    cfg=yaml.safe_load(BASE.read_text())
    cfg["runs"]=str(OUT/"students"/group)
    if data=="expanded":
        cfg["split_dir"]=str(OUT/"data/expanded/splits")
        cfg["training"].update(epochs=2,segment_size=19830)
    if objective=="kd":
        cfg["distillation"]={"cache":str(OUT/"cache"/data),"temperature":2.,"weight":.5}
    if places=="wide":
        cfg["lora"]={"layers":[4,5,6,7],"rank":4,"alpha":8}
    save(file,cfg,immutable=True)  # JSON is valid YAML; atomic and unambiguous.
    return file,cfg


def required_depth(family):
    return int(family[-1])


def ordinary(family):
    return family.startswith("original-ce-core-")


def training_dir(family,seed):
    group,schedule=family.rsplit("-",1)
    return (Path("runs") if ordinary(family) else OUT/"students"/group)/schedule/str(seed)


def adapter(family,seed,epoch):
    return training_dir(family,seed)/"checkpoints"/f"epoch-{epoch:02d}.pt"


def val_dir(family,seed):
    return OUT/"validation"/family/str(seed)


@lru_cache(maxsize=1)
def history():
    with OLD.open() as f:
        return {(r["schedule"],int(r["seed"]),int(r["k"])):r for r in csv.DictReader(f,delimiter="\t")}


def chosen(family,seed):
    k=required_depth(family)
    schedule=family.split("-")[-1]
    if ordinary(family):
        row=history()[schedule,seed,k]
        epoch=int(row["best_epoch"])
        ck=adapter(family,seed,epoch)
        historical=Path("runs/formal-eval-v01/results/validation")
        source=historical/f"{schedule}-{seed}-e{epoch:02d}-k{k}.json"
        verified=checked_validation(source,BASE,ck,epoch,k,historical=True)
        if (verified["adapter_sha256"]!=row["best_checkpoint_sha256"] or
                verified["validation_residue_nll"]!=float(row["best_validation_nll"])):
            raise ValueError(f"Historical winning checkpoint no longer matches its validation record: {source}")
        if k==2:
            same=historical/f"{schedule}-{seed}-e{epoch:02d}-k1.json"
            control=checked_validation(same,BASE,ck,epoch,1,historical=True)
            save(val_dir(family,seed)/"same-checkpoint-k1.json",control,immutable=True)
        return dict(verified,final_validation_residue_nll=float(row["final_validation_nll"]))
    dest=val_dir(family,seed)/"chosen.json"
    if not dest.exists():
        return None
    selected=load(dest)
    cfg=Path(selected["config"])
    rows=[checked_validation(scored(family,seed,e),cfg,adapter(family,seed,e),e,k) for e in range(1,11)]
    expected=min(rows,key=lambda r:(r["validation_residue_nll"],r["epoch"]))
    if (any(selected[key]!=expected[key] for key in ("epoch","selected_step","validation_residue_nll",
            "adapter","adapter_sha256","config","config_sha256"))
            or selected["validation_curve"]!=[r["validation_residue_nll"] for r in rows]
            or selected["final_validation_residue_nll"]!=rows[-1]["validation_residue_nll"]):
        raise ValueError(f"Selected checkpoint does not match the ten verified validation scores: {dest}")
    return selected


def family_mean(family):
    return mean(chosen(family,s)["validation_residue_nll"] for s in SEEDS)


def best_full(options):
    full=[f for f in dict.fromkeys(options) if all(chosen(f,s) for s in SEEDS)]
    return min(full,key=lambda f:(family_mean(f),required_depth(f),f))


def materialize_task(key,job):
    path=TASKS/(key+".json")
    # A single coordinator emits tasks; immutable contents allow deterministic restarts.
    if not path.exists():
        save(path,dict(key=key,**job),immutable=True)


def file_ready(path):
    return path.is_file() and path.stat().st_size>0


def expanded_admitted():
    root=OUT/"data"
    receipt=root/"expanded.accepted.json"
    files={"expanded_freeze_sha256":root/"expanded/freeze.json",
           "blind_freeze_sha256":root/"blind/freeze.json",
           "verifier_sha256":ROOT/"scripts/verify-v03-data.py"}
    if not all(file_ready(p) for p in (receipt,*files.values())):
        return False
    try:
        attested=load(receipt)
        verified={key:checked_digest(path,attested[key]) for key,path in files.items()}
        decision("expanded-admission",dict(verified,receipt_sha256=fingerprint(receipt)))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        issue=CONTROL/"expanded-admission-error.json"
        problem={"error":str(exc),"receipt_sha256":fingerprint(receipt)}
        if not issue.exists() or load(issue)!=problem:
            save(issue,problem)
            print(now(),"expanded_data_audit",str(exc),flush=True)
        return False
    return True


def scored(family,seed,epoch):
    return val_dir(family,seed)/f"segment-{epoch:02d}.json"


def request_matched_depth(family,seed,winner,config):
    if required_depth(family)!=2:
        return
    epoch=winner["epoch"]
    output=val_dir(family,seed)/"same-checkpoint-k1.json"
    materialize_task(f"val-pair-{family}-{seed}",dict(kind="val",family=family,seed=seed,k=1,epoch=epoch,
        config=str(config),config_sha256=digest(config),adapter=winner["adapter"],output=str(output)))


def request(family,seeds):
    if ordinary(family):
        return
    cfg,_=family_config(family)
    for seed in seeds:
        run=training_dir(family,seed)
        schedule=family.split("-")[-1]
        output=run/"checkpoints/epoch-10.pt"
        materialize_task(f"train-{family}-{seed}",dict(kind="train",family=family,seed=seed,config=str(cfg),
            config_sha256=digest(cfg),schedule=schedule,output=str(output),run_dir=str(run)))
        for epoch in range(1,11):
            ck=adapter(family,seed,epoch)
            if file_ready(ck):
                materialize_task(f"val-{family}-{seed}-{epoch:02d}",dict(kind="val",family=family,seed=seed,
                    config=str(cfg),config_sha256=digest(cfg),k=required_depth(family),adapter=str(ck),epoch=epoch,
                    output=str(scored(family,seed,epoch))))
            if file_ready(scored(family,seed,epoch)):
                checked_validation(scored(family,seed,epoch),cfg,ck,epoch,required_depth(family))
        dest=val_dir(family,seed)/"chosen.json"
        if dest.exists():
            request_matched_depth(family,seed,chosen(family,seed),cfg)
            continue
        if not all(file_ready(scored(family,seed,e)) for e in range(1,11)):
            continue
        rows=[checked_validation(scored(family,seed,e),cfg,adapter(family,seed,e),e,required_depth(family)) for e in range(1,11)]
        winner=min(rows,key=lambda r:(r["validation_residue_nll"],r["epoch"]))
        save(dest,dict(winner,final_validation_residue_nll=rows[-1]["validation_residue_nll"],
             validation_curve=[r["validation_residue_nll"] for r in rows]),immutable=True)
        request_matched_depth(family,seed,winner,cfg)


def decision(name,parameters):
    save(CONTROL/"decisions"/f"{name}.json",parameters,immutable=True)


def replacement(family, *, data=None,places=None,schedule=None):
    a,b,c,d=family.split("-")
    return layout(data or a,b,places or c,schedule or d)


def set_stage(stage, **fields):
    status=CONTROL/"stage.json"
    data=dict(stage=stage,**fields)
    if not status.exists() or load(status)!=data:
        save(status,data)
        print(now(),stage,flush=True)


def lock_selection(candidate,single,double):
    for path in TASKS.glob("val-pair-*.json"):
        job=load(path)
        if not file_ready(Path(job["output"])):
            set_stage("matched_double_depth_validation")
            return
        checked_validation(Path(job["output"]),Path(job["config"]),Path(job["adapter"]),job["epoch"],1)
    blind=OUT/"data/blind/splits"
    if not file_ready(blind.parent/"freeze.json"):
        set_stage("awaiting_blind_freeze")
        return
    groups={}
    additional=[replacement(f,schedule="fixed1") for f in (candidate,double) if required_depth(f)==2]
    for f in dict.fromkeys([candidate,single,double,"original-ce-core-fixed1"]+additional):
        family_seeds={}
        for seed in SEEDS:
            row=chosen(f,seed)
            assert row and digest(Path(row["adapter"]))==row["adapter_sha256"]
            family_seeds[str(seed)]={k:row[k] for k in ("config","adapter","adapter_sha256","selected_step","validation_residue_nll")}
            family_seeds[str(seed)]["config_sha256"]=digest(Path(row["config"]))
        groups[f]=dict(k=required_depth(f),seeds=family_seeds)
    pick=dict(candidate=candidate,single=single,double=double,groups=groups,blind_dir=str(blind),
         blind_manifest_sha256=digest(blind/"manifest.tsv"),blind_fasta_sha256=digest(blind/"test.fasta"),
         design_sha256=PROTOCOL)
    save(OUT/"final/selection.json",pick,immutable=True)
    set_stage("selection_frozen",candidate=candidate,single=single,double=double)


def advance():
    if digest(OUT/"protocol.json")!=PROTOCOL:
        raise ValueError("Experiment protocol changed")
    preflight=OUT/"preflight.json"
    if not file_ready(preflight) or load(preflight).get("passed") is not True or not file_ready(OUT/"cache/original/cache.json"):
        set_stage("teacher_cache_and_preflight")
        return
    checked_digest(OUT/"cache/original/cache.json",load(preflight)["cache_sha256"])
    defaults=[layout("original","ce","core",s) for s in ("fixed1","fixed2")]
    kd=[replacement(f).replace("-ce-","-kd-") for f in defaults]
    for family in kd:
        request(family,[42])
    if any(chosen(f,42) is None for f in kd):
        set_stage("distillation_seed42")
        return
    evidence=[chosen(f,42)["validation_residue_nll"]-chosen(b,42)["validation_residue_nll"] for f,b in zip(kd,defaults)]
    promote=min(evidence)<0
    decision("distillation-pilot",dict(families=kd,seed=42,delta_vs_ce=evidence,promote_both=promote))
    objects=defaults.copy()
    if promote:
        for f in kd:
            request(f,SEEDS)
        if any(chosen(f,s) is None for f in kd for s in SEEDS):
            set_stage("distillation_repeat",families=kd)
            return
        objects+=kd
    first=best_full(objects)
    decision("original-winner",dict(winner=first,means={f:family_mean(f) for f in objects}))
    expanded=replacement(first,data="expanded")
    cfg,_=family_config(expanded)
    if not expanded_admitted():
        set_stage("expanded_data_audit",winner=first)
        return
    if "-kd-" in expanded and not file_ready(OUT/"cache/expanded/cache.json"):
        set_stage("expanded_teacher_cache",config=str(cfg))
        return
    # Single-depth training matched to every progressing double family is needed for attribution.
    current_winner=first
    for stage,challenger,reference in (("expanded",expanded,first),("wide",None,None)):
        if stage=="wide":
            if family_mean(current_winner)<=2.29671:
                decision("wide-gate",dict(triggered=False,reference=current_winner,validation_mean=family_mean(current_winner)))
                break
            reference=current_winner
            challenger=replacement(reference,places="wide")
            decision("wide-gate",dict(triggered=True,reference=reference,validation_mean=family_mean(reference)))
        request(challenger,[42])
        if not chosen(challenger,42):
            set_stage(stage+"_seed42",family=challenger)
            return
        delta=chosen(challenger,42)["validation_residue_nll"]-chosen(reference,42)["validation_residue_nll"]
        decision(stage+"-pilot",dict(family=challenger,reference=reference,delta=delta,promote=delta<0))
        if delta<0:
            progress=[challenger]
            if required_depth(challenger)==2:
                progress.append(replacement(challenger,schedule="fixed1"))
            for f in progress:
                request(f,SEEDS)
            if any(chosen(f,s) is None for f in progress for s in SEEDS):
                set_stage(stage+"_repeat",families=progress)
                return
            objects.extend(progress)
        current_winner=best_full(objects)
    single=best_full(f for f in objects if required_depth(f)==1)
    double=best_full(f for f in objects if required_depth(f)==2)
    lock_selection(current_winner,single,double)


def train_or_validate(job,gpu,index,task_lock,device_lock):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
             TOKENIZERS_PARALLELISM="false",PYTHONNOUSERSITE="1")
    cfg=Path(job["config"])
    if digest(cfg)!=job["config_sha256"]:
        raise ValueError(f"Changed config: {cfg}")
    key,kind=job["key"],job["kind"]
    output=Path(job["output"])
    log=LOGS/(key+".log")
    pending=output.with_suffix(f".{HOST}.{os.getpid()}.pending")
    cmd=[sys.executable,"-Bu","-m","progen_loop","train" if kind=="train" else "evaluate","--config",str(cfg)]
    if kind=="train":
        cmd+=["--schedule",job["schedule"],"--seed",str(job["seed"])]
        ck=sorted((Path(job["run_dir"])/"checkpoints").glob("epoch-*.pt"))
        if ck:
            cmd+=["--resume-from",str(ck[-1])]
        elif (Path(job["run_dir"])/"steps.jsonl").exists():
            # A worker can die before its first completed segment. Keep the
            # partial log for accounting and replay the original seed/order.
            previous=Path(job["run_dir"])/"steps.jsonl"
            previous.rename(previous.with_name(f"steps-before-first-checkpoint-{time.time_ns()}.jsonl"))
    else:
        cmd+=["--split","validation","--adapter",job["adapter"],"--k",str(job["k"]),"--output",str(pending)]
    begin=time.time()
    running=CONTROL/"attempts"/(key+".json")
    old=load(running) if running.exists() else {}
    fields=dict(key=key,host=HOST,gpu_uuid=gpu,index=index,command=cmd,start_utc=now(),attempt=old.get("attempt",0)+1)
    if kind=="train":
        tb_run=canonical_run_name(Path(job["run_dir"]))
        tb_logdir=str(default_logdir())
        fields.update(tensorboard_run=tb_run,tensorboard_logdir=tb_logdir)
        print(now(),key,format_entry(tb_run,tb_logdir),flush=True)
    save(running,dict(fields,status="running"))
    try:
        with log.open("a") as stream:
            subprocess.run(cmd,env=env,check=True,stdout=stream,stderr=subprocess.STDOUT,
                           pass_fds=(task_lock.fileno(),device_lock.fileno()))
        if kind=="val":
            raw=load(pending)
            stats=raw["metrics"]
            if (raw["k"]!=job["k"] or raw["adapter"]!=job["adapter"] or len(raw["sequences"])!=2479 or
                    stats["residue_tokens"]!=619581 or raw["split"]!="validation" or raw["parameter_dtype"]!="torch.float32"):
                raise ValueError(f"Validation identity/count mismatch: {key}")
            raw["v03"]=dict(epoch=job["epoch"],selected_step=620*job["epoch"],
                            validation_residue_nll=stats["residue_nll"],adapter=job["adapter"],
                            adapter_sha256=digest(Path(job["adapter"])),config=str(cfg),config_sha256=job["config_sha256"])
            save(output,raw)
            pending.unlink()
        if not file_ready(output):
            raise RuntimeError(f"Missing job output: {output}")
        save(running,dict(fields,status="completed",seconds=time.time()-begin,finished_utc=now()))
    except Exception as error:
        save(running,dict(fields,status="failed",seconds=time.time()-begin,finished_utc=now(),error=str(error),
                          retry_after=time.time()+min(300,20*fields["attempt"])))
        raise


def worker_once(index,uid):
    with QUEUE["claim"](QUEUE["OUT"]/"locks"/f"device-{uid}.lock") as device:
        if device is None:
            return
        for path in sorted(TASKS.glob("*.json"),key=lambda p:(not p.name.startswith("train-"),p.name)):
            job=load(path)
            if file_ready(Path(job["output"])):
                continue
            with QUEUE["claim"](CONTROL/"locks"/(job["key"]+".lock")) as task:
                if task is None or file_ready(Path(job["output"])):
                    continue
                # A task can reach this NFS client before its checkpoint does.
                if job["kind"]=="val" and not file_ready(Path(job["adapter"])):
                    continue
                attempt=CONTROL/"attempts"/(job["key"]+".json")
                if attempt.exists() and load(attempt).get("retry_after",0)>time.time():
                    continue
                if QUEUE["idle_devices"]().get(index)!=uid:
                    return
                owns_task=runpy.run_path(str(ROOT/"scripts/v03_task_claim.py"))["owns_task"]
                if not owns_task(CONTROL,job["key"],HOST):
                    continue
                try:
                    train_or_validate(job,uid,index,task,device)
                except Exception as exc:
                    print(now(),job["key"],repr(exc),flush=True)
                return


def work():
    with QUEUE["claim"](CONTROL/"locks"/f"worker-{HOST}.lock") as lock:
        if lock is None:
            return
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures={}
            while not (OUT/"final/selection.json").exists():
                for i in list(futures):
                    if futures[i].done():
                        futures.pop(i).result()
                if any(not file_ready(Path(load(p)["output"])) for p in TASKS.glob("*.json")):
                    for i,u in QUEUE["idle_devices"]().items():
                        if i not in futures:
                            futures[i]=pool.submit(worker_once,i,u)
                time.sleep(12)


def coordinator():
    with QUEUE["claim"](CONTROL/"locks/coordinator.lock") as lock:
        if lock is None:
            return
        frozen_inputs()
        child=None
        retry_at=0
        while not (OUT/"final/selection.json").exists():
            advance()
            state=load(CONTROL/"stage.json")
            if state["stage"]=="expanded_teacher_cache" and (not child or child.poll() is not None) and time.time()>=retry_at:
                with (LOGS/"expanded-teacher.log").open("a") as stream:
                    child=subprocess.Popen([sys.executable,"-Bu","scripts/cache-v03-teacher.py","--config",state["config"],
                         "--output",str(OUT/"cache/expanded"),"--reuse",str(OUT/"cache/original")],
                         stdout=stream,stderr=subprocess.STDOUT)
                retry_at=time.time()+60
            time.sleep(12)


def status():
    stage=CONTROL/"stage.json"
    report=dict(time_utc=now(),stage=load(stage) if stage.exists() else None,training=[],validation_completed=0)
    for d in sorted((CONTROL/"attempts").glob("*.json")):
        a=load(d)
        if a["key"].startswith("train-"):
            j=load(TASKS/(a["key"]+".json"))
            log=Path(j["run_dir"])/"steps.jsonl"
            last=0; costs=0.
            if log.exists():
                with log.open() as stream:
                    for line in stream:
                        if line.endswith("\n"):
                            v=json.loads(line);last=v["global_step"];costs+=v["step_seconds"]
            report["training"].append(dict(job=a["key"],status=a["status"],step=last,optimizer_gpu_hours=costs/3600,
                                           tensorboard_run=canonical_run_name(Path(j["run_dir"])),
                                           tensorboard_logdir=str(default_logdir())))
        elif a["status"]=="completed":
            report["validation_completed"]+=1
    print(json.dumps(report,indent=2))


def audit_validation():
    frozen=frozen_inputs()
    originals={}
    current={}
    for seed in SEEDS:
        family="original-ce-core-fixed2"
        original=chosen(family,seed)
        control=load(val_dir(family,seed)/"same-checkpoint-k1.json")
        originals[str(seed)]={k:control[k] for k in ("epoch","adapter_sha256","source","source_sha256",
                             "validation_membership_sha256","validation_residue_nll")}
        originals[str(seed)]["same_checkpoint_k2_nll"]=original["validation_residue_nll"]
    for path in sorted((OUT/"validation").glob("*/*/segment-*.json")):
        family,seed=path.parent.parent.name,int(path.parent.name)
        raw=load(path)["v03"]
        ck=adapter(family,seed,raw["epoch"])
        cfg=Path(raw["config"])
        k=required_depth(family)
        checked=checked_validation(path,cfg,ck,raw["epoch"],k)
        current[str(path)]={k:checked[k] for k in ("source_sha256","manifest_sha256","validation_membership_sha256")}
    record=dict(checked_utc=now(),original_inputs=len(frozen["original_input_sha256"]),
                sequences=2479,residues=619581,historical_k1=originals,verified_segments=current)
    if current:
        folder=OUT/"acceptance"
        folder.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            corrupt=Path(temp)/"same_counts_wrong_cluster.json"
            modified=load(path)
            modified["sequences"][0]["cluster_id"]+=".invalid"
            save(corrupt,modified)
            try:
                checked_validation(corrupt,cfg,ck,raw["epoch"],k)
            except ValueError as error:
                if "per-sequence mismatch" not in str(error):
                    raise
                record["same_counts_wrong_cluster_rejected"]=True
            else:
                raise ValueError("A changed cluster with unchanged aggregate counts passed")
    save(OUT/"acceptance/validation-identity.json",record)
    print(json.dumps(record))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("advance","coordinator","worker","status","audit-validation"))
    args=p.parse_args()
    for d in (TASKS,LOGS,CONTROL/"locks",CONTROL/"attempts"):
        d.mkdir(parents=True,exist_ok=True)
    {"advance":advance,"coordinator":coordinator,"worker":work,"status":status,"audit-validation":audit_validation}[args.action]()
