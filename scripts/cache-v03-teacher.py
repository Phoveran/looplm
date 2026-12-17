"""Create range-ordered FP32 training-only teacher caches on idle, locked A800 devices."""
import argparse
import hashlib
import json
import os
import runpy
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from progen_loop.distillation import TeacherCache, sha, token_sha

QUEUE = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
TEACHER = ROOT / "assets/checkpoints/progen2-medium"
PARTS = 16


def atomic(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False)+"\n")
    os.replace(tmp, path)


def sources(cfg):
    split = ROOT / cfg["split_dir"]
    files = {"teacher":TEACHER/"pytorch_model.bin","teacher_config":TEACHER/"config.json",
             "tokenizer":ROOT/cfg["tokenizer"],"train_fasta":split/"train.fasta","manifest":split/"manifest.tsv"}
    src = {name:sha(file) for name,file in files.items()}
    official = json.loads((ROOT/"runs/model-size-loss/official-checkpoint.json").read_text())["files_sha256"]
    if src["teacher"] != official["pytorch_model.bin"] or src["teacher_config"] != official["config.json"]:
        raise ValueError("Official teacher fingerprints differ")
    return src


def worker(args, gpu):
    import torch
    from tokenizers import Tokenizer
    from torch.nn.utils.rnn import pad_sequence
    from progen_loop.__main__ import read_split
    from export_reference import ProGenForCausalLM
    src = sources(args.cfg)
    tokenizer = Tokenizer.from_file(str(ROOT / args.cfg["tokenizer"]))
    records = read_split(ROOT / args.cfg["split_dir"],"train",tokenizer)
    prior = TeacherCache(args.reuse) if args.reuse else None
    if prior and any(prior.source[k]!=src[k] for k in ("teacher","teacher_config","tokenizer")):
        raise ValueError("Cannot reuse logits from another teacher/tokenizer")
    lookup = {(row[0],row[1]):i for i,row in enumerate(prior.rows)} if prior else {}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    for part in range(PARTS):
        base = f"shard-{part:02d}"
        header = args.output / (base+".json")
        with QUEUE["claim"](args.output/"locks"/(base+".lock")) as job:
            if job is None or header.exists():
                continue
            group = records[len(records)*part//PARTS:len(records)*(part+1)//PARTS]
            if not group:
                raise ValueError("Too few train records for cache sharding")
            started = time.monotonic()
            if model is None:
                model = ProGenForCausalLM.from_pretrained(TEACHER,local_files_only=True).float().cuda().eval()
            vocab = model.lm_head.out_features
            total = sum(len(ids)-2 for _,_,ids in group)
            tmp = args.output / (base+".pending.npy")
            arr = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(total,vocab))
            offsets = [0]
            index = []
            computed = []
            for i,(name,_,ids) in enumerate(group):
                fp = token_sha(ids)
                length = len(ids)-2
                start = offsets[-1]
                offsets.append(start+length)
                index.append([name,fp,length])
                if (name,fp) in lookup:
                    arr[start:start+length] = prior[lookup[name,fp]]
                else:
                    computed.append(i)
            computed.sort(key=lambda i:len(group[i][2]))
            with torch.inference_mode():
                for start in range(0,len(computed),16):
                    ix = computed[start:start+16]
                    padded = pad_sequence([torch.tensor(group[i][2][:-1]) for i in ix],batch_first=True,padding_value=0).cuda()
                    logits = model(padded,attention_mask=padded.ne(0),use_cache=False).logits.float().cpu().numpy()
                    for i,row in zip(ix,logits):
                        arr[offsets[i]:offsets[i+1]] = row[:offsets[i+1]-offsets[i]]
                probes = sorted({0,len(group)//2,len(group)-1})
                errors = []
                for i in probes:
                    # Single-sequence full input (incl. EOS). Only logits preceding residues are compared.
                    ids = torch.tensor([group[i][2]],device="cuda")
                    ref = model(ids,use_cache=False).logits[0,:ids.shape[1]-2].float().cpu().numpy()
                    err = float(np.max(np.abs(ref-arr[offsets[i]:offsets[i+1]])))
                    if not np.isfinite(err) or err > 0.001:
                        raise ValueError(f"Teacher prefix cache validation failed: {err}")
                    errors.append(err)
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite teacher logits")
            arr.flush()
            del arr
            dest = args.output / (base+".npy")
            os.replace(tmp,dest)
            atomic(header,dict(source=src,array=dest.name,sha256=sha(dest),records=index,residues=total,
                               vocab=vocab,host=socket.gethostname(),gpu_uuid=gpu,
                               seconds=time.monotonic()-started,computed=len(computed),probes_max_abs=errors))
            print(base,len(group),f"{time.monotonic()-started:.1f}s",flush=True)


def finalize(args):
    src=sources(args.cfg)
    headers=[args.output/f"shard-{i:02d}.json" for i in range(PARTS)]
    parts=[json.loads(p.read_text()) for p in headers]
    if any(p["source"]!=src or p["vocab"]!=parts[0]["vocab"] or sha(args.output/p["array"])!=p["sha256"] for p in parts):
        raise ValueError("Cache inputs changed or cache is corrupt")
    meta=dict(source=src,sequences=sum(len(p["records"]) for p in parts),residues=sum(p["residues"] for p in parts),
              vocab=parts[0]["vocab"],dtype="float32",semantics="row t = full raw logits at input t, predicts true residue t+1, no EOS",
              shards=[dict(file=h.name,sha256=sha(h)) for h in headers],
              scored_sequences=sum(p["computed"] for p in parts),gpu_hours=sum(p["seconds"] for p in parts)/3600)
    atomic(args.output/"cache.json",meta)
    print(meta["sequences"],meta["residues"],meta["gpu_hours"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--device",type=int)
    args=parser.parse_args()
    os.chdir(ROOT)
    args.cfg=yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    if args.device is not None:
        gpu=QUEUE["idle_devices"]().get(args.device)
        if gpu:
            with QUEUE["claim"](QUEUE["OUT"]/"locks"/f"device-{gpu}.lock") as lock:
                if lock is not None and QUEUE["idle_devices"]().get(args.device)==gpu:
                    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
                    worker(args,gpu)
    else:
        processes=[subprocess.Popen([sys.executable,"-Bu",__file__,*sys.argv[1:],"--device",str(i)]) for i in QUEUE["idle_devices"]()]
        if any(code for code in [p.wait() for p in processes]):
            raise SystemExit("Some cache workers failed")
        finalize(args)
