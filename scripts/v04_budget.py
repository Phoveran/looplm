"""Freeze the common v04 screen budget using real measurements. No GPU use."""
import hashlib
import json
import math
from pathlib import Path
import os
import time
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
OUT = Path("runs/improve-v04/screen")
OLD = Path("runs/improve-v03")
TIMING = OUT/"timing"
INPUT_SHA = "c43e9a6b2e81443333c9a768634f0cf54d93e8604cecb054aea8cf7f5076c5ce"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def history(k, pins):
    """Independently match each old update and snapshot against the same v03 sampler and schedule."""
    import torch
    import numpy as np
    from progen_loop.training import _lr_multiplier
    name = f"fixed{k}"
    train = OLD/"students/expanded-kd-wide"/name/"42"
    scores = OLD/"validation"/("expanded-kd-wide-"+name)/"42"
    cfg_path = OLD/"configs/expanded-kd-wide.yaml"
    cfg = read(cfg_path)
    run = read(train/"run.json")
    frozen = read(OLD/"final/freeze.json")["inputs"]
    key = "|".join(pins[p] for p in (cfg["checkpoint"]+"/pytorch_model.bin",cfg["tokenizer"],
                                     cfg["split_dir"]+"/manifest.tsv",cfg["split_dir"]+"/train.fasta"))
    key += "|"+json.dumps(cfg["lora"],sort_keys=True)
    assert run == dict(base_and_data=key,training=dict(cfg["training"],seed=42,schedule=name),
                       pad_id=0,distillation=dict(weight=.5,temperature=2.,
                       cache_sha256=pins[cfg["distillation"]["cache"]+"/cache.json"]))
    key_digest = hashlib.sha256(json.dumps(run,sort_keys=True).encode()).hexdigest()
    logs = [json.loads(line) for line in (train/"steps.jsonl").read_text().splitlines()]
    assert len(logs)==6200
    with np.load(OUT/"tokens.npz",allow_pickle=False) as pack:
        lengths = np.diff(pack["train_offsets"])-2
    sampler = torch.Generator().manual_seed(42)
    records = []
    for i in range(10):
        if i%5==0:
            order = torch.randperm(99150,generator=sampler)
        start = (i%5)*19830
        for j in range(620):
            step = i*620+j
            row = logs[step]
            end = min(start+(j+1)*32,start+19830)
            batch = order[start+j*32:end]
            assert (row["global_step"],row["next_sample"],row["k_train"],row["epoch"],row["segment"]) == (
                step+1,end,k,1+i//5,i+1)
            assert row["residue_tokens"] == int(lengths[batch.numpy()].sum()) and row["sequences"] == len(batch)
            assert row["learning_rate"] == 1.e-4*_lr_multiplier(step,310,6200)
            assert math.isfinite(row["objective_mean"])
        snapshot = train/"checkpoints"/f"epoch-{i+1:02d}.pt"
        file = scores/f"segment-{i+1:02d}.json"
        assert digest(file)==frozen[str(file)]
        report = read(file)
        v = report["v03"]
        assert v["selected_step"]==(i+1)*620 and report["k"]==k and report["split"]=="validation"
        assert report["manifest_sha256"]==pins[cfg["split_dir"]+"/manifest.tsv"]
        assert v["adapter"]==str(snapshot) and digest(snapshot)==v["adapter_sha256"]
        assert v["config_sha256"]==pins[str(cfg_path)]
        ck = torch.load(snapshot,map_location="cpu",weights_only=True)
        assert ck["run_key"]==key_digest and torch.equal(ck["cursor"]["order"],order)
        assert torch.equal(ck["sampler"],sampler.get_state()) and ck["cursor"]["global_step"]==(i+1)*620
        assert sum(p.numel() for p in ck["adapter"].values())==1313793
        assert len(ck["optimizer_names"])==1 and set(ck["optimizer_names"][0])==set(ck["adapter"])
        m = report["metrics"]
        assert m["residue_tokens"]==619581 and m["eos_tokens"]==2479 and len(report["sequences"])==2479
        assert m["residue_nll"]==v["validation_residue_nll"]
        records.append(dict(step=(i+1)*620,checkpoint=str(snapshot),sha256=v["adapter_sha256"],
                            validation=str(file),validation_sha256=frozen[str(file)],residue_nll=m["residue_nll"],
                            training_nll=m["training_nll"],ppl=m["ppl"]))
    return dict(source=str(train),steps_sha256=digest(train/"steps.jsonl"),verified_steps=len(logs),
                best=min(records,key=lambda r:(r["residue_nll"],r["step"])),snapshots=records)


def main():
    assert not (OUT/"budget.json").exists()
    stage = runpy.run_path("scripts/v04_stage1.py")
    jobs = {}
    pins = read(OUT/"inputs.json")
    assert digest(OUT/"inputs.json")==INPUT_SHA and digest(OUT/"tokens.npz")==pins["tokens_sha256"]
    for path,pin in pins["sha256"].items():
        assert digest(path)==pin, path
    timings = {}
    for job,specs in stage["JOBS"].items():
        path = TIMING/(job+".json")
        run = read(path)
        assert run["status"]=="passed" and run["inputs_sha256"]==INPUT_SHA
        assert all(digest(p)==h for p,h in run["code"].items())
        timings[job] = digest(path)
        for spec,row in zip(specs,run["rows"],strict=True):
            w,k,full,kd = spec
            assert spec == tuple(row[x] for x in ("w","k","full","kd"))
            assert row["checkpoint_restart_exact"] and row["backbone_changed"]==full
            assert row["trainable"]==(152462369 if full else 1313793)
            assert row["backbone_grad"]==(151148576 if full else 0)
            assert row["adapter_grad"]==(262144 if k==1 else 1313793)
            name = ("full-" if full else "frozen-")+("kd" if kd else "ce")+f"-w{w}-k{k}"
            jobs[name]=dict(w=w,k=k,full=full,kd=kd,step_seconds=row["step_seconds"],
                            validation_seconds=row["validation_160_seconds"]*620/40,
                            save_seconds=row["save_seconds"],order=row["order_digest"],
                            initial_adapter=row["adapter_before"],initial_base=row["backbone_before"],
                            timed_residues=row["timed_residues"])
    assert len(jobs)==16
    for field in ("order","initial_adapter","initial_base","timed_residues"):
        assert len({job[field] for job in jobs.values()})==1, field
    s1 = .8775991046863298 + sum(read(p)["gpu_hours"] for p in TIMING.glob("*.attempt.json"))
    assert s1<=8
    # Reserve measured initialization and checkpoint I/O, scaling validation by its 620 microbatches.
    for name,j in jobs.items():
        j["fixed_seconds"] = 90 + 10*(j["validation_seconds"]+max(j["save_seconds"], 8 if j["full"] else 1))
    step_cost = sum(j["step_seconds"] for j in jobs.values())
    fixed = sum(j["fixed_seconds"] for j in jobs.values())
    steps = min(6200,10*math.floor((48*3600-fixed)/step_cost/10))
    assert 0<steps<=6200
    full_cost = (fixed+6200*step_cost)/3600
    reused = {}
    if steps==6200:
        for k in [1,2]:
            reused[f"frozen-kd-w2-k{k}"] = history(k,pins["sha256"])
    for name,j in jobs.items():
        j["projected_seconds"] = 0 if name in reused else j["fixed_seconds"] + steps*j["step_seconds"]
    cost = sum(j["projected_seconds"] for j in jobs.values())
    assert 0<cost<=48*3600
    for j in jobs.values():
        j["max_seconds"] = math.floor((48*3600-16*15)*j["projected_seconds"]/cost)
    report=dict(timestamp=time.time(),inputs_sha256=INPUT_SHA,stage1_hours=s1,stage2_hours_cap=48,
                all16_at_6200_hours=full_cost,planned_new_hours=cost/3600,steps=steps,seed=42,
                validation_steps=[steps//10*i for i in range(1,11)],jobs=jobs,reused=reused,timing_sha256=timings,
                code={p:digest(p) for p in ("scripts/v04_runtime.py","scripts/v04_stage1.py",
                      "scripts/v04_budget.py","scripts/evaluate-formal-queue.py","progen_loop/resume.py")})
    stage["write"](OUT/"budget.json",report)
    print("Budget",steps,"steps,",len(jobs)-len(reused),"new,",len(reused),"verified existing.",
          "Stage 1",s1,"all 16",full_cost,"planned new",cost/3600,"GPU hours.",digest(OUT/"budget.json"))


if __name__=="__main__":
    main()
