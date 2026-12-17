"""Read-only stage 2 training audit. Select A and B only after all 160 validations."""
from pathlib import Path
import hashlib
import json
import math
import statistics
from datetime import datetime, timedelta, timezone
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("runs/improve-v04/screen")
BUDGET = "fc12e7e0c7bd09aa7ed91e7748043d6b82f415c0732d2cd23b9e7e3ff6adc7a5"


def read(file):
    return json.loads(file.read_bytes())


def verify(condition,message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def select(rows):
    if len(rows)!=16 or not all(r["complete"] for r in rows.values()):
        return None
    a = [name for name,r in rows.items() if not r["full"] and r["k"]>=2]
    b = [name for name,r in rows.items() if r["k"]>=2 and
         (r["full"] or name=="frozen-kd-w2-k2")]
    verify(len(a)==10 and len(b)==5,"Unexpected candidate sets")
    def rank_a(name):
        r = rows[name]
        return (r["best"]["residue_nll"],r["validation_seconds"],r["w"],r["k"])
    def rank_b(name):
        r = rows[name]
        return (r["best"]["residue_nll"],r["k"],r["full"],r["kd"])
    return {"A":min(a,key=rank_a),"B":min(b,key=rank_b),
            "strongest_full_loop":min([n for n in b if rows[n]["full"]],key=rank_b)}


def report():
    os.chdir(ROOT)
    verify(digest(OUT/"budget.json")==BUDGET,"Unrecognized budget")
    b = read(OUT/"budget.json")
    rows = {}
    order = {}
    for name,j in b["jobs"].items():
        info = {k:j[k] for k in ("w","k","full","kd","validation_seconds")}
        rows[name] = info
        if name in b["reused"]:
            old = b["reused"][name]
            points = old["snapshots"]
            info.update(source="v03",steps=old["verified_steps"],complete=True)
        else:
            run = OUT/"runs"/name
            attempts = [read(p) for p in run.glob("train.*.attempt.json")]
            if attempts:
                latest = max(attempts,key=lambda r:r["start"])
                info.update(host=latest["host"],index=latest["index"],status=latest["status"])
            log = run/"steps.jsonl"
            lines = []
            if log.exists():
                with log.open("rb") as stream:
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        i = len(lines)+1
                        verify(row["global_step"]==i<=b["steps"] and row["k_train"]==j["k"],name+" step")
                        identity = (row["sample_sha256"],row["residue_tokens"],row["learning_rate"])
                        verify(order.setdefault(i,identity)==identity,name+" batch mismatch at "+str(i))
                        verify(("residue_kl_sum" in row)==j["kd"] and math.isfinite(row["training_nll"]),
                               name+" objective mismatch")
                        if j["full"]:
                            verify(math.isclose(row["backbone_lr"],row["learning_rate"]/10),name+" backbone lr")
                        else:
                            verify(row["backbone_lr"]==0,name+" unfrozen")
                        lines.append(row)
            info.update(source="v04",steps=len(lines),residues=sum(r["residue_tokens"] for r in lines))
            if lines:
                window = lines[-100:]
                info.update(recent_seconds_per_step=statistics.mean(r["step_seconds"] for r in window),
                            recent_train_nll=sum(r["loss_sum"] for r in window)/sum(r["target_tokens"] for r in window))
            points = []
            for step in b["validation_steps"]:
                path = run/f"validation-{step:05d}.json"
                if not path.exists():
                    continue
                row = read(path)
                ck = run/f"step-{step:05d}.pt"
                verify(row["budget_sha256"]==BUDGET and row["step"]==step<=len(lines) and
                       row["w"]==j["w"] and row["k"]==j["k"] and row["sequences"]==2479 and
                       row["residues"]==619581 and row["checkpoint"]==str(ck) and ck.stat().st_size>0,
                       name+" validation mismatch")
                verify(math.isclose(math.exp(row["residue_nll"]),row["ppl"]),name+" PPL mismatch")
                points.append(row)
            info["complete"] = len(points)==10 and (run/"trained.json").is_file() and (run/"chosen.json").is_file()
            if info["complete"]:
                verify(len(lines)==6200 and info["residues"]==50006356 and
                       read(run/"trained.json")["steps_sha256"]==digest(log),name+" final exposure")
        info.update(validations=len(points),curve=[(p["step"],p["residue_nll"]) for p in points])
        if points:
            best = min(points,key=lambda p:(p["residue_nll"],p["step"]))
            info.update(best=best,latest=points[-1])
            if info["complete"] and info["source"]=="v04":
                verify(read(run/"chosen.json")["best"]==best,name+" selection mismatch")
        if info["complete"]:
            verify([p["step"] for p in points]==b["validation_steps"],name+" validation grid")
    decision = select(rows)
    if decision:
        for name,info in rows.items():
            best = info["best"]
            verify(digest(Path(best["checkpoint"]))==best["sha256"],name+" selected checkpoint changed")
    new = [r for r in rows.values() if r["source"]=="v04"]
    return dict(observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                budget_sha256=BUDGET,steps=sum(r["steps"] for r in new),shared_steps=min(r["steps"] for r in new),
                new_validations=sum(r["validations"] for r in new),reused_validations=20,
                stages_ab=decision,rows=rows)


if __name__=="__main__":
    print(json.dumps(report(),indent=2,allow_nan=False))
