"""Pull the v03 evidence files from dgx3 until the final report is verified."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v03"
REMOTE = "/workspace/wuy/loop_transformer/runs/improve-v03"
SSH = ["/usr/bin/ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
       "-o","ConnectTimeout=15","-o","ServerAliveInterval=15","-o","ServerAliveCountMax=3"]
INCLUDE = (
    "/STATUS.md", "/status.json", "/validation-summary.tsv", "/preflight.json", "/protocol.json",
    "/control/", "/control/stage.json", "/control/decisions/", "/control/decisions/*.json",
    "/configs/", "/configs/*.yaml", "/final-supervisors/", "/final-supervisors/*.json",
    "/cache/", "/cache/original/", "/cache/expanded/", "/cache/*/cache.json",
    "/data/", "/data/blind/", "/data/expanded/", "/data/*/freeze.json", "/data/*/audit.json",
    "/acceptance/", "/acceptance/ownership-test/", "/acceptance/ownership-test/results.json",
    "/validation/", "/validation/*/", "/validation/*/*/", "/validation/*/*/chosen.json",
    "/final/", "/final/REPORT.md", "/final/models.tsv", "/final/results.json",
    "/final/selection.json", "/final/freeze.json", "/final/cost.json", "/final/scores/",
    "/final/scores/*.json", "/final/gfp/", "/final/gfp/*.json.gz",
)
FINAL_FILES = ("REPORT.md","models.tsv","results.json","selection.json","freeze.json","cost.json")


def atomic(path, data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_final():
    final = OUT/"final"
    if not all((final/name).is_file() for name in FINAL_FILES):
        return None
    results=json.loads((final/"results.json").read_text())
    if results["pin"]!=sha(final/"freeze.json"):
        raise ValueError("Freeze checksum differs from the result pin")
    for name, expected in results["raw_sha256"].items():
        parts=Path(name).parts
        if name=="cost.json":
            source=final/name
        elif (len(parts)==5 and parts[:3]==("runs","improve-v03","final")
              and parts[3] in ("gfp","scores")):
            source=ROOT/name
        else:
            raise ValueError(f"Unexpected raw score path: {name}")
        if sha(source)!=expected:
            raise ValueError(f"Raw score checksum mismatch: {name}")
    reply=subprocess.run(SSH+["dgx3","cd "+REMOTE+"/final && sha256sum -- "+" ".join(FINAL_FILES)],
                         check=True,capture_output=True,text=True,timeout=90)
    hashes={name:digest for digest,name in (line.split() for line in reply.stdout.splitlines())}
    if hashes!={name:sha(final/name) for name in FINAL_FILES}:
        raise ValueError("Local and remote final summary checksums differ")
    return dict(remote_sha256=hashes,raw_score_files_verified=len(results["raw_sha256"]),pin=results["pin"])


def tick():
    cmd=["/usr/bin/rsync","-rt","--timeout=100","-e"," ".join(SSH)]
    cmd += ["--include="+pattern for pattern in INCLUDE]
    cmd += ["--exclude=*","dgx3:"+REMOTE+"/",str(OUT)+"/"]
    subprocess.run(cmd,check=True,timeout=600)
    status=json.loads((OUT/"status.json").read_text())
    if status["beijing_time"] not in (OUT/"STATUS.md").read_text():
        raise ValueError("Source refreshed during transfer; retrying both status files")
    return status["beijing_time"],check_final() if status.get("final",{}).get("complete") else None


def beijing():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--once",action="store_true")
    once=args.parse_args().once
    OUT.mkdir(parents=True,exist_ok=True)
    # A one-project observer, with no login service or startup entry.
    path=OUT/"local-mirror.json"
    with (OUT/"local-mirror.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        state=dict(pid=os.getpid(),started_beijing=beijing(),source="dgx3:"+REMOTE,interval_seconds=90,
                   source_status_beijing=None,successful_pulls=0)
        while True:
            try:
                source_time,final=tick()
                state.update(last_success_beijing=beijing(),source_status_beijing=source_time,
                             successful_pulls=state["successful_pulls"]+1,state="verified" if final else "watching")
                state.pop("last_error",None)
                if final:
                    atomic(OUT/"final/local-verification.json",dict(verified_beijing=beijing(),**final))
                atomic(path,state)
                if final or once:
                    return
            except Exception as error:
                state.update(state="retrying",last_error=str(error),last_attempt_beijing=beijing())
                atomic(path,state)
                if once:
                    raise
            time.sleep(state["interval_seconds"])


if __name__=="__main__":
    main()
