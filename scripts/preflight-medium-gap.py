"""Verify the fixed teacher cache, production CE parity, KD masking, and restart before formal runs."""
import json
import os
import runpy
import socket
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/improve-v03"


def verify(gpu):
    import sys
    import torch
    import yaml
    import numpy as np
    from tokenizers import Tokenizer
    from export_reference import UPSTREAM, ProGenForCausalLM
    sys.path.insert(0,str(ROOT))
    from progen_loop.__main__ import read_split
    from progen_loop.model import ProGenLoop
    from progen_loop.training import train, TrainingConfig
    from progen_loop.distillation import TeacherCache, kd_loss_sum, sha

    cfg=yaml.safe_load((ROOT/"runs/formal-matrix-v01/config.yaml").read_text())
    split=ROOT/cfg["split_dir"]
    tok=Tokenizer.from_file(str(ROOT/cfg["tokenizer"]))
    records=read_split(split,"train",tok)
    data=[x[2] for x in records]
    teacher=TeacherCache(OUT/"cache/original",records,{"manifest":sha(split/"manifest.tsv"),
                         "tokenizer":sha(ROOT/cfg["tokenizer"]),"train_fasta":sha(split/"train.fasta")})
    paths=[ROOT/cfg["checkpoint"]/"pytorch_model.bin",ROOT/cfg["tokenizer"],split/"manifest.tsv",split/"train.fasta"]
    key="|".join(sha(p) for p in paths)
    base=torch.device("cuda")
    def factory():
        model=ProGenForCausalLM.from_pretrained(ROOT/cfg["checkpoint"],local_files_only=True)
        return ProGenLoop(model)

    def logs(d):
        return [json.loads(line) for line in (d/"steps.jsonl").read_text().splitlines()]
    fields=("global_step","next_sample","k_train","sequences","target_tokens","residue_tokens","learning_rate","loss_sum","epoch")
    probes=[]
    kd_probes=[]
    conf=TrainingConfig(schedule="fixed1",seed=42,**cfg["training"])
    with tempfile.TemporaryDirectory(prefix="preflight-",dir=OUT) as tmp:
        t=Path(tmp)
        ce=t/"ce"; full=t/"full"; resumed=t/"resumed"
        args=dict(config=conf,run_key=key,device=base,pad_id=0)
        train(factory,data,run_dir=ce,stop_after_steps=2,**args)
        reference=logs(ROOT/"runs/fixed1/42")[:2]
        for baseline,new in zip(reference,logs(ce),strict=True):
            for name in fields:
                if new[name]!=baseline[name]:
                    raise ValueError(f"CE replay diverges at {new['global_step']}: {name} {new[name]} vs {baseline[name]}")
            probes.append({k:new[k] for k in fields})
        train(factory,data,run_dir=full,stop_after_steps=3,teacher=teacher,**args)
        train(factory,data,run_dir=resumed,stop_after_steps=2,teacher=teacher,**args)
        train(factory,data,run_dir=resumed,stop_after_steps=3,teacher=teacher,
              resume_from=resumed/"checkpoints/interrupted.pt",**args)
        for orig,new in zip(logs(full),logs(resumed),strict=True):
            for name in (*fields,"residue_kl_sum","objective_mean"):
                if orig[name]!=new[name]:
                    raise ValueError(f"KD replay diverges: {name}")
            kd_probes.append({k:new[k] for k in (*fields,"residue_kl_sum","objective_mean")})
        states=[torch.load(d/"checkpoints/interrupted.pt",map_location="cpu",weights_only=True) for d in (full,resumed)]
        for name,val in states[0]["adapter"].items():
            assert torch.equal(val,states[1]["adapter"][name])
        for section in ("scheduler","cursor"):
            for name,val in states[0][section].items():
                other=states[1][section][name]
                assert torch.equal(val,other) if isinstance(val,torch.Tensor) else val==other
        assert torch.equal(states[0]["sampler"],states[1]["sampler"])

        # A pass of 12 records consists of two segments of six. Four optimizer steps/pass.
        class MiniTeacher:
            identity="fixed-real-probes"
            def __getitem__(self,i):
                return teacher[i]
        tiny=TrainingConfig(schedule="fixed2",epochs=2,seed=42,microbatch=2,accumulation=2,segment_size=6)
        args=dict(config=tiny,run_key=key,device=base,pad_id=0,teacher=MiniTeacher())
        b=t/"segment"; c=t/"segment-resume"
        train(factory,data[:12],run_dir=b,**args)
        train(factory,data[:12],run_dir=c,stop_after_steps=2,**args)
        train(factory,data[:12],run_dir=c,resume_from=c/"checkpoints/epoch-01.pt",**args)
        ll=logs(b)
        for row,y in zip(ll,logs(c),strict=True):
            assert all(row[k]==y[k] for k in (*fields,"residue_kl_sum","objective_mean","segment"))
        assert [v["sequences"] for v in ll]==[4,2,4,2]*2
        assert [v["segment"] for v in ll]==[1,1,2,2,3,3,4,4]
        assert sum(v["residue_tokens"] for v in ll)==2*sum(len(ids)-2 for ids in data[:12])

    # Test masking independently of the language model and caching implementation.
    torch.manual_seed(42)
    x=torch.randn(2,5,32,requires_grad=True)
    y=torch.randn(5,32)
    d=kd_loss_sum(x,[3,2],y,2.)
    s=torch.stack([x[0,0],x[0,1],x[0,2],x[1,0],x[1,1]])
    p=(y.double()/2).softmax(-1)
    direct=(p*(p.log()-(s.double()/2).log_softmax(-1))).sum()
    torch.testing.assert_close(d.double(),direct,atol=2e-6,rtol=1e-5)
    d.backward()
    assert not x.grad[0,3:].any() and not x.grad[1,2:].any()
    def count(**lora):
        m=ProGenLoop(ProGenForCausalLM.from_pretrained(ROOT/cfg["checkpoint"],local_files_only=True),**lora)
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    normal=count()
    wide=count(layers=[4,5,6,7],rank=4,alpha=8)
    assert normal==wide
    parts=[json.loads((OUT/"cache/original"/f"shard-{i:02d}.json").read_text()) for i in range(16)]
    evidence=dict(passed=True,host=socket.gethostname(),gpu_uuid=gpu,cache_sha256=teacher.identity,
                  code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),
                       ROOT/"progen_loop/__main__.py",ROOT/"progen_loop/training.py",ROOT/"progen_loop/model.py",
                       ROOT/"progen_loop/distillation.py",ROOT/"scripts/cache-v03-teacher.py"]},
                  teacher_sequences=len(records),teacher_residues=sum(len(ids)-2 for ids in data),
                  online_max_abs=max(max(p["probes_max_abs"]) for p in parts),online_probes=3*len(parts),
                  ce_steps=probes,kd_resume=kd_probes,segment_resume=True,kl_direct_abs_error=abs(d.item()-direct.item()),
                  parameter_count_normal=normal,parameter_count_wide=wide)
    path=OUT/"preflight.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    temp.replace(path)
    return path


if __name__=="__main__":
    os.chdir(ROOT)
    q=runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
    for i,uid in q["idle_devices"]().items():
        with q["claim"](q["OUT"]/"locks"/f"device-{uid}.lock") as lock:
            if lock is None or q["idle_devices"]().get(i)!=uid:
                continue
            os.environ.update(CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
            print(verify(uid),flush=True)
            break
    else:
        raise SystemExit("No idle GPU")
