"""Score only the fixed published GFP fluorescence test split, using both ProGen2 directions."""
import argparse
import gc
import gzip
import hashlib
import json
import os
import runpy
import socket
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/eval-size-v02/fluorescence"
PARTS = 16
BATCH = 16
TEST_SHA = "54880bbf5007a2fcdcd4c512a595183a938b8f0ef03e4a254554b09aa865c7b4"


def run(index):
    os.chdir(ROOT)
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    gpu = queue["idle_devices"]().get(index)
    if not gpu:
        return
    with queue["claim"](queue["OUT"] / "locks" / f"device-{gpu}.lock") as lock:
        if lock is None or queue["idle_devices"]().get(index) != gpu:
            return
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false")
        import torch
        from tokenizers import Tokenizer
        from export_reference import ProGenForCausalLM, UPSTREAM
        digest = runpy.run_path(str(ROOT / "scripts/benchmark-formal-cost.py"))["digest"]
        manifest = json.loads((OUT/"source.json").read_text())
        data = gzip.decompress((OUT/"sequences.tsv.gz").read_bytes())
        assert manifest["test_sha256"] == TEST_SHA and manifest["input_sha256"] == hashlib.sha256(data).hexdigest()
        assert manifest["protocol_sha256"] == digest(OUT.parent/"protocol.json")
        records = [s.split("\t") for s in data.decode().splitlines()]
        assert len(records) == manifest["unique_sequences"] == len({i for i, _ in records})
        assert all(hashlib.sha256(s.encode()).hexdigest() == i for i, s in records)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tokpath = UPSTREAM/"tokenizer.json"
        tok = Tokenizer.from_file(str(tokpath))
        registry = {r["model"]:r for r in json.loads((OUT.parent/"protocol.json").read_text())["models"] if r["schedule"] is None}
        (OUT/"shards").mkdir(exist_ok=True)
        for name in ("progen2-medium","progen2-small"):
            folder = (ROOT/"assets" if name.endswith("medium") else UPSTREAM)/"checkpoints"/name
            model = None
            for part in range(PARTS):
                dest = OUT/"shards"/f"{name}-{part:02d}.json"
                with queue["claim"](OUT/"locks"/(dest.stem+".lock")) as job:
                    if job is None or dest.exists():
                        continue
                    if model is None:
                        assert digest(folder/"pytorch_model.bin") == registry[name]["base_sha256"]
                        model = ProGenForCausalLM.from_pretrained(folder,local_files_only=True).float().cuda().eval()
                    started = time.time()
                    groups = defaultdict(list)
                    for identity, seq in records[part::PARTS]:
                        groups[len(seq)].append((identity,seq))
                    scores = {}
                    with torch.inference_mode():
                        for length, group in sorted(groups.items()):
                            for start in range(0,len(group),BATCH):
                                batch = group[start:start+BATCH]
                                pair = []
                                for reverse in (False,True):
                                    texts = ["2"+s[::-1] if reverse else "1"+s for _,s in batch]
                                    tokens = torch.tensor([t.ids for t in tok.encode_batch(texts)],device="cuda")
                                    assert tokens.shape == (len(batch),1+length)
                                    targets = tokens[:,1:]-5
                                    assert targets.amin() >= 0 and targets.amax() < 25
                                    logits = model(tokens[:,:-1],use_cache=False).logits[:,:,5:30]
                                    log_probs = logits.log_softmax(-1).gather(-1,targets.unsqueeze(-1)).squeeze(-1)
                                    pair.append(log_probs.mean(-1))
                                scores.update(zip([i for i,_ in batch],((pair[0]+pair[1])/2).tolist()))
                    meta = dict(model=name,shard=part,total_shards=PARTS,batch=BATCH,base_sha256=registry[name]["base_sha256"],
                                config_sha256=digest(folder/"config.json"),tokenizer_sha256=digest(tokpath),script_sha256=digest(Path(__file__)),
                                test_sha256=TEST_SHA,protocol_sha256=manifest["protocol_sha256"],host=socket.gethostname(),
                                gpu_uuid=gpu,gpu=torch.cuda.get_device_name(),precision="FP32; TF32 off",
                                started_unix=started,scoring_seconds=time.time()-started, scores=scores)
                    tmp = dest.with_suffix(".partial")
                    tmp.write_text(json.dumps(meta,allow_nan=False)+"\n")
                    tmp.replace(dest)
                    print(name,part,len(scores),round(meta["scoring_seconds"],2),flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",type=int,required=True)
    run(parser.parse_args().device)
