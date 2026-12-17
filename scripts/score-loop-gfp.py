"""Score the frozen Loop matrix on the published GFP test sequences with both reading directions."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GFP = ROOT / "runs/eval-size-v02/fluorescence"
OUT = GFP / "loop"
PARTS, BATCH = 16, 16
PIN = "6ad08d61a5be05648bb126044512f9dc0490bcae9917fad249c71e4356b6a118"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_adapter(model, row, torch):
    path = ROOT / "runs" / row["schedule"] / str(row["seed"]) / "checkpoints/epoch-10.pt"
    if sha(path) != row["checkpoint_sha256"]:
        raise ValueError(f"Adapter hash mismatch: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if state["adapter"].keys() != params.keys() or state["cursor"]["epoch"] != 9:
        raise ValueError(f"Invalid adapter: {path}")
    with torch.no_grad():
        for name,p in params.items():
            saved = state["adapter"][name]
            if saved.shape != p.shape or saved.dtype != p.dtype:
                raise ValueError(f"Unexpected parameter: {name}")
            p.copy_(saved)


def run(index):
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT))
    queue = runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
    uid = queue["idle_devices"]().get(index)
    if not uid:
        return
    with queue["claim"](queue["OUT"]/"locks"/f"device-{uid}.lock") as device:
        if device is None or queue["idle_devices"]().get(index) != uid:
            return
        os.environ.update(CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
        import torch
        from tokenizers import Tokenizer
        from export_reference import ProGenForCausalLM, UPSTREAM
        from progen_loop.model import ProGenLoop
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.device_count() == 1
        assert sha(OUT/"protocol.json") == PIN
        protocol = json.loads((OUT/"protocol.json").read_text())
        source = gzip.decompress((GFP/"sequences.tsv.gz").read_bytes())
        assert hashlib.sha256(source).hexdigest() == protocol["input_sha256"]
        records = [line.split("\t") for line in source.decode().splitlines()]
        assert len(records) == len(set(i for i,_ in records)) == protocol["metrics"]["spearman"]["records"]
        assert all(hashlib.sha256(s.encode()).hexdigest()==i for i,s in records)
        basepath = UPSTREAM/"checkpoints/progen2-small"
        tokpath = UPSTREAM/"tokenizer.json"
        old = json.loads((ROOT/"runs/formal-matrix-v01/plan.json").read_text())
        base,tokenizer_sha = sha(basepath/"pytorch_model.bin"), sha(tokpath)
        assert tokenizer_sha == old["inputs_sha256"][str(tokpath.relative_to(ROOT))]
        model_code = sha(ROOT/"progen_loop/model.py")
        assert model_code == old["code_sha256"]["progen_loop/model.py"]
        tok = Tokenizer.from_file(str(tokpath))
        runner = sha(Path(__file__))
        rows = [r for r in protocol["models"] if r["schedule"] and r["k_eval"]==1]
        assert len(rows)==9 and all(r["base_sha256"]==base for r in rows)
        full_registry = {r["name"]:r for r in protocol["models"]}
        (OUT/"shards").mkdir(exist_ok=True)
        model = None
        loaded = None
        for row in rows:
            names = {k:row["name"][:-1]+str(k) for k in (1,2)}
            assert all(full_registry[n]["checkpoint_sha256"]==row["checkpoint_sha256"] for n in names.values())
            for part in range(PARTS):
                paths = {k:OUT/"shards"/f"{n}-{part:02d}.json.gz" for k,n in names.items()}
                if all(p.exists() for p in paths.values()):
                    continue
                with queue["claim"](OUT/"locks"/f"{names[1]}-{part:02d}.lock") as job:
                    if job is None or all(p.exists() for p in paths.values()):
                        continue
                    if model is None:
                        backbone = ProGenForCausalLM.from_pretrained(basepath,local_files_only=True)
                        model = ProGenLoop(backbone).float().eval().cuda()
                    if loaded != row["checkpoint_sha256"]:
                        load_adapter(model,row,torch)
                        loaded = row["checkpoint_sha256"]
                    selected = records[part::PARTS]
                    results = {k:{} for k in names}
                    check = {k:0. for k in names}
                    started = time.time()
                    with torch.inference_mode():
                        for length in sorted(set(len(s) for _,s in selected)):
                            by_len = [(i,s) for i,s in selected if len(s)==length]
                            for start in range(0,len(by_len),BATCH):
                                batch = by_len[start:start+BATCH]
                                pair = {k:[] for k in names}
                                for reverse in (False,True):
                                    texts = ["2"+s[::-1] if reverse else "1"+s for _,s in batch]
                                    token = torch.tensor([t.ids for t in tok.encode_batch(texts)],device="cuda")
                                    target = token[:,1:]-5
                                    assert token.shape==(len(batch),length+1)
                                    assert target.amin()>=0 and target.amax()<25
                                    for k in names:
                                        logits = model(token[:,:-1],k=k,use_cache=False).logits[:,:,5:30]
                                        per_sample = logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).mean(1).flatten()
                                        if part==0 and start==0:
                                            # Independent, single-sequence teacher-forced CE includes the final input,
                                            # removes its last logit after the call, and targets only measured residues.
                                            ref = model(token[:1],k=k,use_cache=False).logits[0,:-1,5:30]
                                            ref_score = -torch.nn.functional.cross_entropy(ref,target[0])
                                            check[k] = max(check[k],abs((ref_score-per_sample[0]).item()))
                                            assert check[k]<1e-4
                                        pair[k].append(per_sample)
                                for k in names:
                                    values = ((pair[k][0]+pair[k][1])/2).cpu().tolist()
                                    results[k].update(zip((i for i,_ in batch),values))
                    elapsed=time.time()-started
                    for k in names:
                        assert len(results[k])==len(selected) and all(math.isfinite(v) for v in results[k].values())
                        data=dict(model=names[k],schedule=row["schedule"],seed=row["seed"],epoch=10,k_eval=k,
                                  shard=part,total_shards=PARTS,batch=BATCH,base_sha256=base,checkpoint_sha256=loaded,
                                  config_sha256=sha(basepath/"config.json"),tokenizer_sha256=tokenizer_sha,
                                  model_code_sha256=model_code,script_sha256=runner,protocol_sha256=PIN,
                                  test_sha256=protocol["test_sha256"],gpu_uuid=uid,gpu=torch.cuda.get_device_name(),
                                  host=socket.gethostname(),precision="FP32; TF32 off",started_unix=started,
                                  pair_seconds=elapsed,parity_max_abs=check[k] if part==0 else None,scores=results[k])
                        dest=paths[k]
                        tmp=dest.with_suffix(".pending")
                        tmp.write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode(),compresslevel=3,mtime=0))
                        tmp.replace(dest)
                    print(socket.gethostname(),index,names[1],part,len(selected),round(elapsed,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",type=int)
    args=parser.parse_args()
    if args.device is not None:
        run(args.device)
    else:
        os.chdir(ROOT)
        queue=runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
        devices=queue["idle_devices"]()
        workers=[subprocess.Popen([sys.executable,"-Bu",__file__,"--device",str(i)]) for i in devices]
        status=[worker.wait() for worker in workers]
        if any(status):
            raise SystemExit(f"Worker failures: {status}")
