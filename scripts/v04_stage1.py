"""Stage 1 only. Real-data timing, gradient and restart checks. No retained model."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = Path("runs/improve-v04/screen/timing")
FROZEN = {f"w{w}-k{k}": [(w,k,False,True)] for w,ks in
          [(2,(1,2,3,4,8)), (4,(2,4,8)), (6,(2,4,8))] for k in ks}
JOBS = {**FROZEN, "full-kd": [(2,k,True,True) for k in (1,2,4,8)], "full-ce": [(2,2,True,False)]}


def write(path, info):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def trial(spec, loaded):
    from v04_runtime import (torch, build, advance, fingerprint, TrainingCursor, validate, ProGenLoop)
    from progen_loop.resume import save_checkpoint, restore_checkpoint
    w,k,full,kd = spec
    cfg, data, eos, teacher = loaded
    key = "timing-" + str(spec)
    state, tc, original, adapters = build(cfg, w, full, 6200, 42, key)
    model = state["model"]
    base_hash = fingerprint(original)
    adapter_hash = fingerprint(adapters)
    order = torch.randperm(len(data["train"]), generator=state["sampler"])
    cursor = TrainingCursor(0,0,0,order)
    result = dict(w=w,k=k,full=full,kd=kd,backbone_before=base_hash,adapter_before=adapter_hash,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    def gradients(*_):
        result["backbone_grad"] = sum(p.numel() for _,p in original if p.grad is not None)
        result["adapter_grad"] = sum(p.numel() for _,p in adapters if p.grad is not None)
    handle = state["optimizer"].register_step_pre_hook(gradients)
    first = advance(state,cursor,tc,data["train"],teacher,k)
    handle.remove()
    result["backbone_changed"] = fingerprint(original) != base_hash
    assert result["backbone_changed"] == full and bool(result["backbone_grad"]) == full
    assert result["adapter_grad"] > 0 and fingerprint(adapters) != adapter_hash
    with tempfile.TemporaryDirectory(prefix="v04-restart-") as folder:
        path = Path(folder) / "restart.pt"
        begin = time.monotonic()
        save_checkpoint(path,cursor=cursor,**state)
        result.update(checkpoint_bytes=path.stat().st_size, save_seconds=time.monotonic()-begin)
        actual = advance(state,cursor,tc,data["train"],teacher,k)
        expected = fingerprint(model.named_parameters())
        restored, _, _, _ = build(cfg,w,full,6200,42,key)
        resume = restore_checkpoint(path,**restored)
        assert (resume.global_step,resume.next_sample)==(1,32) and torch.equal(resume.order,order)
        replay = advance(restored,resume,tc,data["train"],teacher,k)
        for field in ("learning_rate","loss_sum","objective_mean","sample_sha256","residue_tokens"):
            assert replay.get(field) == actual.get(field), field
        assert fingerprint(restored["model"].named_parameters()) == expected
        assert restored["scheduler"].get_last_lr() == state["scheduler"].get_last_lr()
        del restored
        result["checkpoint_restart_exact"] = True
    steps = [advance(state,cursor,tc,data["train"],teacher,k) for _ in range(8)]
    seconds = sum(row["step_seconds"] for row in steps)
    tokens = sum(row["residue_tokens"] for row in steps)
    result.update(warmup_seconds=first["step_seconds"], timed_residues=tokens, timed_steps=len(steps),
                  step_seconds=seconds/len(steps), gpu_hours_per_million=seconds*1e6/tokens/3600,
                  peak_allocated_mib=max(r["peak_allocated_bytes"] for r in steps)/2**20,
                  order_digest=hashlib.sha256(order.numpy().tobytes()).hexdigest())
    model.eval()
    with torch.inference_mode():
        ids = data["train"][order[0].item()][:24].unsqueeze(0).cuda()
        ref = ProGenLoop.forward(model,ids,k=1,use_cache=False).logits
        for model.width in (2,4,6):
            torch.testing.assert_close(model(ids,k=1).logits,ref,atol=0,rtol=0)
        model.width = w
        ref = model(ids,k=k).logits
        if w == 2:
            torch.testing.assert_close(ref,ProGenLoop.forward(model,ids,k=k,use_cache=False).logits,atol=0,rtol=0)
        past = model(ids[:,:-1],k=k,use_cache=True).past_key_values
        assert len(past)==12+(k-1)*w
        predicted = model(ids[:,-1:],k=k,past_key_values=past,use_cache=True).logits
        torch.testing.assert_close(predicted,ref[:,-1:],atol=1e-4,rtol=1e-4)
    validate(model,k,data["validation"][:8],eos)
    val = validate(model,k,data["validation"][:160],eos)
    result.update(validation_160_seconds=val["seconds"], validation_residues=val["residues"])
    return result


def run(job,preferred):
    queue = runpy.run_path("scripts/evaluate-formal-queue.py")
    claim = queue["claim"]
    OUT.mkdir(parents=True,exist_ok=True)
    target = OUT / (job + ".json")
    with claim(OUT / (job + ".lock")) as task:
        if task is None or target.exists():
            return
        attempts = len(list(OUT.glob(f"{job}.*.attempt.json")))
        if attempts >= 2:
            raise RuntimeError("Two attempts already used")
        devices = queue["idle_devices"]()
        for index in sorted(devices,key=lambda i:(i-preferred)%8):
            uid = devices[index]
            with claim(queue["OUT"] / "locks" / f"device-{uid}.lock") as device:
                if device is None or queue["idle_devices"]().get(index) != uid:
                    continue
                path = OUT / f"{job}.{attempts+1}.attempt.json"
                record = dict(job=job,host=socket.gethostname(),index=index,uuid=uid,pid=os.getpid(),
                              start=time.time(),status="running",rows=[],
                              code={p:queue["file_sha"](Path(p)) for p in ("scripts/v04_stage1.py","scripts/v04_runtime.py")})
                write(path,record)
                def expired(*_):
                    raise TimeoutError("Stage 1 worker time cap")
                signal.signal(signal.SIGALRM,expired)
                signal.alarm(1500 if job=="full-kd" else 780)
                try:
                    os.environ.update(CUDA_VISIBLE_DEVICES=uid, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
                    from v04_runtime import torch, load_data, INPUT_SHA
                    torch.use_deterministic_algorithms(True)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    loaded = load_data(job != "full-ce")
                    record.update(inputs_sha256=INPUT_SHA,torch=torch.__version__,gpu=torch.cuda.get_device_name())
                    for spec in JOBS[job]:
                        row = trial(spec,loaded)
                        record["rows"].append(row)
                        write(path,record)
                        print(job, spec, row["step_seconds"], row["checkpoint_restart_exact"],flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                    record["status"] = "passed"
                except BaseException:
                    record.update(status="failed",error=traceback.format_exc())
                    raise
                finally:
                    signal.alarm(0)
                    record["end"] = time.time()
                    record["gpu_hours"] = (record["end"] - record["start"]) / 3600
                    write(path,record)
                write(target,record)
                return
    raise SystemExit("No idle A800")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",choices=JOBS)
    parser.add_argument("--preferred",type=int,default=0)
    args = parser.parse_args()
    run(args.job,args.preferred)
