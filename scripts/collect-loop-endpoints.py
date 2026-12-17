"""Join frozen per-seed sequence, cluster-paired and same-device inference results."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/eval-size-v02"
DEST=OUT/"loop"


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream,delimiter="\t"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    cost={r["model"]:r for r in read(OUT/"quality-cost.tsv")}
    times=json.loads((ROOT/"runs/formal-matrix-v01/decode-cost.json").read_text())
    abba=json.loads((OUT/"cost-abba.json").read_text())
    assert all(times["protocol"][k]==v for k,v in abba["protocol"].items())
    register=json.loads((OUT/"protocol.json").read_text())
    freeze=json.loads((OUT/"confirmation/freeze.json").read_text())
    freeze_time=datetime.fromisoformat(freeze["frozen_utc"]).timestamp()
    names=["historical","confirmation"]
    rows=[]
    starts=[]
    for data in names:
        stats=OUT/"statistics"/data
        baselines={r["model"]:r for r in read(stats/"models.tsv")}
        pair={(r["candidate"],r["reference"]):r for r in read(stats/"paired.tsv")}
        for m in (r for r in register["models"] if r["schedule"]):
            schedule,seed,k=m["schedule"],m["seed"],m["k_eval"]
            name=f"{schedule}-{seed}-e10-k{k}"
            item=baselines[name]; measured=cost[name]
            rawpath=ROOT/item["raw_file"]
            assert sha(rawpath)==item["raw_sha256"]
            raw=json.loads(rawpath.read_text())
            total=sum(s["residues"] for s in raw["sequences"])
            nll=sum(s["loss_sum"] for s in raw["sequences"])/total
            assert total==int(item["residues"]) and math.isclose(nll,float(item["residue_nll"]),abs_tol=1e-10)
            assert math.isclose(math.exp(nll),float(item["residue_ppl"]),abs_tol=1e-10)
            assert item["checkpoint_sha256"]==measured["checkpoint_sha256"]==m["checkpoint_sha256"]
            physical=times["results"][f"{schedule}-{seed}-epoch10-k{k}"]
            assert physical["checkpoint_sha256"]==m["checkpoint_sha256"]
            for key,value in physical["metrics"].items():
                assert math.isclose(value,float(measured[key]),abs_tol=1e-10)
            if data=="confirmation":
                assert freeze["models_sha256"][f"runs/{schedule}/{seed}/checkpoints/epoch-10.pt"]==m["checkpoint_sha256"]
                assert raw["manifest_sha256"]==freeze["manifest_sha256"]
                assert raw["execution"]["started_unix"]>=freeze_time
                starts.append(raw["execution"]["started_unix"])
            row=dict(split=data,model=name,schedule=schedule,seed=seed,k=k,clusters=item["clusters"],
                     sequences=item["sequences"],residues=total,nll=item["residue_nll"],ppl=item["residue_ppl"])
            for key,ref in (("vs_small","progen2-small"),("vs_medium","progen2-medium")):
                s=pair[name,ref]
                row.update({f"{key}_{c}":s[c] for c in ("delta_nll","ci95_low","ci95_high")})
            depth=pair[f"{schedule}-{seed}-e10-k2",f"{schedule}-{seed}-e10-k1"]
            row.update({f"k2_minus_k1_{c}":depth[c] for c in ("delta_nll","ci95_low","ci95_high")})
            row["gap_closed_fraction"]=item["gap_closed"]
            row.update({c:measured[c] for c in ("prefill_tokens_per_s","decode_ms_per_token_p50",
                                                 "decode_ms_per_token_p95","peak_allocated_mib")})
            rows.append(row)
    assert len(rows)==36 and len(starts)==18
    with (DEST/"sequence-cost-by-seed.tsv").open("w",newline="") as stream:
        t=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        t.writeheader();t.writerows(rows)
    audit=dict(loop_configurations=18,split_model_rows=len(rows),freeze_utc=freeze["frozen_utc"],
               first_loop_confirmation_scoring_utc=datetime.fromtimestamp(min(starts),timezone.utc).isoformat(),
               bootstrap_draws=2000,seed=42,cost_device=abba["protocol"]["gpu_uuid"],
               cost_protocol=abba["protocol"],raw_archive_sha256=sha(OUT/"raw-scores.tar.gz"))
    (DEST/"sequence-cost-audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
