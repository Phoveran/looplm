"""Wait for the immutable validation selection on shared storage, then finish the registered panel."""
import fcntl
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
FINAL=ROOT/"runs/improve-v03/final"
RUNNER=ROOT/"scripts/final-eval-v03.py"
SUP=ROOT/"runs/improve-v03/final-supervisors"
HOST=socket.gethostname().split(".")[0]
LOCK=runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))["claim"]


def publish(state,**detail):
    dest=SUP/(HOST+".json")
    body=dict(host=HOST,pid=os.getpid(),state=state,last_check_unix=time.time(),**detail)
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body,ensure_ascii=False)+"\n")
    tmp.replace(dest)


def all_scores(panel):
    return (FINAL/"cost.json").is_file() and all(
        (FINAL/"scores"/(m["name"]+".json")).is_file() and
        (not m["adapter"] or (FINAL/"gfp"/(m["name"]+".json.gz")).is_file())
        for m in panel["models"])


def tick():
    # No dataset access before the training controller has published selection.json.
    if not (FINAL/"selection.json").is_file():
        publish("waiting_for_validation_selection")
        return False
    if not (FINAL/"freeze.json").is_file():
        with LOCK(SUP/"authorize.lock") as held:
            if held is None:
                publish("waiting_for_authorization")
                return False
            if not (FINAL/"freeze.json").is_file():
                publish("validating_final_panel")
                subprocess.run([sys.executable,"-Bu",str(RUNNER),"lock"],check=True)
    api=runpy.run_path(str(RUNNER))
    pin=api["digest"](FINAL/"freeze.json")
    panel=api["verify_lock"](pin)
    if (FINAL/"REPORT.md").is_file() and (FINAL/"models.tsv").is_file() and (FINAL/"results.json").is_file():
        if api["read"](FINAL/"results.json")["pin"]!=pin:
            raise ValueError("Final report pin does not match authorization")
        publish("complete",pin=pin,report=str(FINAL/"REPORT.md"))
        return True
    if all_scores(panel):
        with LOCK(SUP/"report.lock") as held:
            if held is not None and not (FINAL/"REPORT.md").exists():
                publish("reporting",pin=pin)
                subprocess.run([sys.executable,"-Bu",str(RUNNER),"report","--pin",pin],check=True)
        return False
    queue=runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
    if not queue["idle_devices"]():
        publish("waiting_for_idle_gpu",pin=pin)
        return False
    publish("scoring",pin=pin)
    subprocess.run([sys.executable,"-Bu",str(RUNNER),"run","--pin",pin],check=True)
    return False


def main():
    os.chdir(ROOT)
    SUP.mkdir(parents=True,exist_ok=True)
    with (SUP/(HOST+".lock")).open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Final supervisor already active on",HOST,flush=True)
            return
        print(time.strftime("%Y-%m-%dT%H:%M:%S%z"),"start",HOST,os.getpid(),flush=True)
        while True:
            try:
                if tick():
                    print("Final report complete",flush=True)
                    return
                time.sleep(30)
            except Exception as exc:
                publish("retrying",error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                time.sleep(60)


if __name__=="__main__":
    main()
