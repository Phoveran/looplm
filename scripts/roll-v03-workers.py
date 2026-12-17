"""Replace a specific v03 worker only in an idle interval between completed tasks."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/improve-v03"
HOST = socket.gethostname().split(".")[0]
ARGS = [".envs/progen-loop-repro-dgx4/bin/python", "-Bu", "scripts/improve-v03.py", "worker"]


def idle(proc):
    for threads in (proc / "task").glob("*/children"):
        try:
            if threads.read_text().strip():
                return False
        except FileNotFoundError:
            continue
    for handle in (proc / "fd").iterdir():
        try:
            name = Path(os.readlink(handle))
        except FileNotFoundError:
            continue
        if name.parent == RUN / "control/locks" and name.name != f"worker-{HOST}.lock":
            return False
        if name.name.startswith("device-") and name.suffix == ".lock":
            return False
    return True


def roll(pid):
    os.chdir(ROOT)
    proc = Path("/proc") / str(pid)
    started = (proc / "stat").read_text().split()[21]
    while proc.exists():
        args = list(map(os.fsdecode, (proc / "cmdline").read_bytes().split(b"\0")[:-1]))
        if args != ARGS or (proc / "cwd").resolve() != ROOT or (proc / "stat").read_text().split()[21] != started:
            raise ValueError("Worker identity changed before handover")
        if not idle(proc):
            time.sleep(2)
            continue
        # Quiesce the idle parent to close the check/fork race, recheck every
        # thread and open task lock, then replace only after receipts are closed.
        os.kill(pid, signal.SIGSTOP)
        replaced = False
        try:
            for _ in range(50):
                threads = list((proc / "task").glob("*/stat"))
                if threads and all(f.read_text().split()[2] in ("T", "t") for f in threads):
                    break
                time.sleep(.005)
            else:
                continue
            if not idle(proc):
                continue
            os.kill(pid, signal.SIGTERM)
            replaced = True
        finally:
            os.kill(pid, signal.SIGCONT)
        if replaced:
            break
    else:
        raise RuntimeError("Original worker exited independently before handover")
    for _ in range(100):
        if not proc.exists() or (proc / "stat").read_text().split()[2] == "Z":
            break
        time.sleep(.1)
    else:
        raise RuntimeError("Old worker did not exit")
    log = RUN / "logs" / f"{HOST}-worker.log"
    with log.open("ab") as stream:
        child = subprocess.Popen(ARGS, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1)
    if child.poll() is not None:
        raise RuntimeError(f"Replacement worker stopped ({child.returncode})")
    evidence = dict(host=HOST, previous_pid=pid, worker_pid=child.pid, watcher_pid=os.getpid(),
                    transitioned_unix=time.time(), children_and_task_locks_at_handover=0)
    report = RUN / "acceptance" / f"worker-roll-{HOST}.json"
    if report.exists():
        report = report.with_name(f"worker-roll-{HOST}-{pid}.json")
    tmp = report.with_suffix(f".{child.pid}.tmp")
    tmp.write_text(json.dumps(evidence)+"\n")
    tmp.replace(report)
    print(json.dumps(evidence), flush=True)


def drain(pid,watcher):
    """Hold idle project scheduling slots until the old worker exits or its watcher disappears."""
    os.chdir(ROOT)
    proc=Path("/proc")/str(pid)
    rolling=Path("/proc")/str(watcher)
    if (proc/"cwd").resolve()!=ROOT or (rolling/"cwd").resolve()!=ROOT:
        raise RuntimeError("Expected both processes in this workspace")
    if (proc/"cmdline").read_bytes().split(b"\0")[:-1]!=[os.fsencode(a) for a in ARGS]:
        raise RuntimeError("Unexpected old worker command")
    watcher_args=(rolling/"cmdline").read_bytes().split(b"\0")[:-1]
    if watcher_args[-3:]!=[b"scripts/roll-v03-workers.py",b"--pid",str(pid).encode()]:
        raise RuntimeError("Unexpected handover watcher command")
    queue=runpy.run_path(str(ROOT/"scripts/evaluate-formal-queue.py"))
    started=time.time()
    process_ids={p:(p/"stat").read_text().split()[21] for p in (proc,rolling)}
    held=set()
    with ExitStack() as locks:
        while time.time()-started<7200 and all(p.exists() for p in process_ids):
            try:
                if any((p/"stat").read_text().split()[21]!=birth or
                       (p/"stat").read_text().split()[2]=="Z" for p,birth in process_ids.items()):
                    break
            except FileNotFoundError:
                break
            for uid in set(queue["idle_devices"]().values())-held:
                with ExitStack() as attempt:
                    handle=attempt.enter_context(queue["claim"](queue["OUT"]/"locks"/f"device-{uid}.lock"))
                    if handle is not None:
                        held.add(uid)
                        locks.enter_context(attempt.pop_all())
            time.sleep(2)
    evidence=dict(host=HOST,pid=os.getpid(),old_worker=pid,watcher=watcher,started_unix=started,
                  released_unix=time.time(),devices=sorted(held))
    report=RUN/"acceptance"/f"worker-drain-{HOST}.json"
    report.write_text(json.dumps(evidence)+"\n")
    print(json.dumps(evidence),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--drain-until-watcher",type=int)
    args=parser.parse_args()
    if args.drain_until_watcher:
        drain(args.pid,args.drain_until_watcher)
    else:
        roll(args.pid)
