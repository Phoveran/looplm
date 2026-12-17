"""Prefetch only distant batches from the pinned public lookup queue. Never select or score a row."""
import concurrent.futures as futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
VFILE = ROOT/"scripts/verify-v04-scale.py"
LIMIT = 256
LOCAL = threading.local()


def setup():
    os.chdir(ROOT)
    if hashlib.sha256(VFILE.read_bytes()).hexdigest() != "c0cbab4069f3b1a250e3641df6a0121dc2cd17b2bfa19fcc51715f9e1e467ba5":
        raise ValueError("Unexpected representative verifier")
    v = runpy.run_path(str(VFILE))
    for path in (Path("scripts/audit-uniref.py"),v["BASE"]/"budget.json",v["OLD"]/"candidates/candidates.tsv"):
        v["require"](v["digest"](path)==v["PINS"][path], "Unpinned input")
    meta = v["load"](v["POOL"]/"summary.json")
    v["require"](v["digest"](v["POOL"]/"summary.json")=="54a2bb6962271ccaa14292104302d43c4fb7d7583435efa55b0a526aebb6f567"
                 and v["digest"](v["POOL"]/"candidates.tsv")==meta["output_sha256"]["candidates.tsv"], "Sample changed")
    return v,runpy.run_path("scripts/audit-uniref.py")


def active(v,idx):
    w = v["WORK"]
    if (w/"verification.json").exists():
        return False
    pid = int((w/"verify.pid").read_text())
    cmd = Path("/proc")/str(pid)/"cmdline"
    if not cmd.exists() or b"scripts/verify-v04-scale.py" not in cmd.read_bytes():
        return False
    stat = v["load"](w/"representatives-progress.json")
    return idx > stat["batches"]+LIMIT and time.time()-stat["updated_at"] < 600


def fetch(v,api,idx,ids):
    import requests
    key = v["sha"](",".join(ids))
    path = v["CACHE"]/(key+".tsv")
    evidence = path.with_suffix(".json")
    if path.exists() or evidence.exists():
        api["lookup"](None,ids,path,cache=True)
        return False
    if not active(v,idx):
        return False
    if not hasattr(LOCAL,"session"):
        LOCAL.session = requests.Session()
    with tempfile.TemporaryDirectory(dir=v["WORK"]) as tmp:
        saved = Path(tmp)/path.name
        data = api["lookup"](LOCAL.session,ids,saved)
        proof = v["load"](saved.with_suffix(".json"))
        fields = {"Entry","Entry Name","Organism (ID)","Taxonomic lineage (Ids)","Fragment","Length","Sequence"}
        v["require"](proof["release"]=="2026_04" and set(data) <= set(ids)
                     and (proof["total_results"] is None or int(proof["total_results"]) == len(data))
                     and len(data)==sum(1 for _ in v["rows"](saved))
                     and all(fields <= item.keys() for item in data.values()),
                     "Invalid public lookup response")
        v["require"](api["lookup"](None,ids,saved,cache=True)==data, "Offline check failed")
        if not active(v,idx):
            return False
        # Publish only fully checked pairs far ahead of the primary reader. Never overwrite its files.
        os.link(saved,path)
        os.link(saved.with_suffix(".json"),evidence)
        v["require"](api["lookup"](None,ids,path,cache=True)==data, "Published cache mismatch")
        return True


def run(v,api):
    w = v["WORK"]
    inventory = [tuple(item["candidate_accession"] for item in batch) for batch in v["novel_batches"]()]
    v["require"](len(inventory)==14375 and all(len(ids)==96 for ids in inventory), "Batch boundary mismatch")
    began = time.time()
    done = 0
    pending = {}
    idx = len(inventory)
    def report(state):
        v["publish"](w/"prefetch-progress.json",dict(status=state,started=began,updated_at=time.time(),
                     published_this_run=done,next_reverse_index=idx,
                     source="Official UniProtKB 2026_04. Cache only, not verified representatives."))
        print(state,"published",done,"next",idx,flush=True)
    report("running")
    try:
        with futures.ThreadPoolExecutor(max_workers=3) as pool:
            while active(v,idx) or pending:
                if len(pending)<3 and active(v,idx):
                    pending[pool.submit(fetch,v,api,idx,inventory[idx-1])] = idx
                    idx -= 1
                    time.sleep(1.0)
                if not pending:
                    break
                finished,_ = futures.wait(pending,timeout=1 if len(pending)==3 else 0,
                                           return_when=futures.FIRST_COMPLETED)
                for job in finished:
                    pending.pop(job)
                    if job.result():
                        done += 1
                        if done<=3 or done%25==0:
                            report("running")
        report("stopped")
    except Exception:
        report("error")
        raise


if __name__=="__main__":
    verifier,api = setup()
    with (verifier["WORK"]/"prefetch.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(verifier,api)
