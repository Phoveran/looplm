"""Run only outstanding v04 validation roles after the single documented NFS incident."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import v04_review_audit as audit
from v04_scale_inventory import read, require, sha

incident, ledger, worker, train = audit.incident, audit.ledger, audit.worker, audit.train
HERE = ledger.DIR / "recovery"
HOST = socket.gethostname().split(".")[0]
HOSTS = ("dgx4", "dgx8")
QUEUE = train.screen.QUEUE


class ValidationLedger(ledger.Ledger):
    """Same lock, history, immutable decision and finish method. No training or automatic retries."""
    def begin(self, role, device, uuid, run_key):
        with self.locked() as state:
            history = state["history"]
            require(role not in history and not role.endswith("/train"), "Only unleased checks")
            cap = incident.allowance(self.plan, role, history)
            require(15 <= cap <= 300, "Insufficient validation budget")
            require(not any(r["status"] == "running" and r["uuid"] == uuid
                            for rows in history.values() for r in rows), "Already using device")
            lease = dict(role=role, name=self.names[role.split("/")[0]], run_key=run_key, attempt=1,
                         uuid=uuid, index=device, host=HOST, pid=os.getpid(), allowed_seconds=cap,
                         status="running", start=time.time(), exception_sha256=sha(incident.path()),
                         recovery_sha256=sha(__file__), accounting_sha256=sha(incident.__file__))
            history[role] = [lease]
        return lease


def admitted():
    require(HOST in HOSTS and sha(worker.__file__) == audit.WORKER and
            sha(ledger.__file__) == audit.LEDGER, "Incorrect host or changed dependencies")
    book = ledger.admitted()
    history = book.snapshot()["history"]
    require(incident.recognized(history) and incident.verified(book, history) == read(incident.path()),
            "Missing approved evidence")
    return ValidationLedger(ledger.DIR, book.plan, book.names, book.pin)


def tasks(book, host):
    slots = ledger.capacity.reservations(book.plan)
    return [r for r in slots if not r.endswith("/train") and
            HOSTS[(book.plan["slots"][r.split("/")[0]]["seed"] + int(r.startswith("B-"))) % 2] == host]


def pending(book, role, history):
    if role in history or role == incident.ROLE:
        return False
    code, action = role.split("/")
    folder = worker.RUNS / book.names[code]
    if action == "eval-k1":
        sources = [code+"/train"] + [code+f"/val-{s:05d}" for s in train.GRID]
        return (not (folder/"eval-k1.json").exists() and (folder/"chosen.json").is_file()
                and all(history.get(k) and history[k][-1]["status"] == "passed" for k in sources))
    step = int(action[4:])
    ck = train.snapshot(folder, step)
    log = folder / f"validation-{step:05d}.log"
    # The old process must have exited at the budget check, before taking a lease.
    return (ck.is_file() and not train.score_path(folder, step).exists() and log.is_file()
            and log.read_text().rstrip().endswith("ValueError: Lease duration exceeds limit"))


def execute(book, role):
    require(role in tasks(book, HOST), "Wrong host or non-validation role")
    code, action = role.split("/")
    name = book.names[code]
    panel = read(worker.review.PANEL)
    single = action == "eval-k1"
    step = 0 if single else int(action[4:])
    j, expected = worker.role_for(book, panel, name, step, single)
    identity = worker.ident(name, j, book.pin)
    folder = worker.RUNS / name
    done = folder / "eval-k1.json" if single else train.score_path(folder, step)
    with train.screen.claim(folder / (action+".lock")) as owned:
        if owned is None or not pending(book, role, book.snapshot()["history"]):
            return
        require(role == expected and read(folder/"identity.json") == identity, "Changed validation identity")
        best = worker.selected(book, panel, name, j, identity) if single else None
        if not single:
            # Read on CPU before taking a device. The frozen scorer hashes it again before and after.
            sha(train.snapshot(folder, step))
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                          TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        def work(_):
            if single:
                worker.same_weight(folder, j, identity, best)
            else:
                train.validate(folder, j, identity, step)
            require(read(done)["run_key"] == identity["run_key"], "Changed validation result")
        for i, uid in sorted(QUEUE["idle_devices"]().items()):
            with train.screen.claim(QUEUE["OUT"]/"locks"/f"device-{uid}.lock") as device:
                if device is None or QUEUE["idle_devices"]().get(i) != uid:
                    continue
                require(sha(worker.review.PANEL) == book.pin and not done.exists(), "Decision or score changed")
                return worker.on_device(book, role, i, uid, identity["run_key"], work)


def watch(book):
    roles = tasks(book, HOST)
    with train.screen.claim(HERE / (HOST+".lock")) as lock:
        require(lock is not None, "Recovery monitor already active")
        start = time.time()
        live, failed = {}, {}
        while True:
            history = book.snapshot()["history"]
            require(incident.recognized(history), "Changed approval evidence")
            for role, proc in list(live.items()):
                if proc.poll() is not None:
                    if proc.returncode:
                        failed[role] = proc.returncode
                    del live[role]
            missing = [r for r in roles if r != incident.ROLE and
                       (not history.get(r) or history[r][-1]["status"] != "passed")]
            ready = [r for r in missing if r not in live and r not in failed and pending(book, r, history)]
            if ready:
                for role in ready[:min(len(QUEUE["idle_devices"]()), max(0, 3-len(live)))]:
                    with (HERE / (role.replace("/", "-")+".log")).open("a") as log:
                        live[role] = subprocess.Popen([sys.executable, "-Bu", str(Path(__file__).resolve()),
                            "--role", role], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True)
                    print("dispatch", HOST, role, live[role].pid, flush=True)
            done = not missing and not live
            train.publish(HERE / (HOST+".json"), dict(host=HOST, pid=os.getpid(), observed=time.time(),
                state="complete" if done else "inspect" if failed else "monitoring", pending=len(missing),
                active={r:p.pid for r,p in live.items()}, failed=failed, script=sha(__file__)))
            if done:
                return
            require(time.time()-start < 12*3600, "Recovery monitoring window expired")
            time.sleep(12)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--role")
    g.add_argument("--watch", action="store_true")
    g.add_argument("--check", action="store_true")
    args = p.parse_args()
    book = admitted()
    if args.watch:
        watch(book)
    elif args.role:
        execute(book, args.role)
    else:
        h = book.snapshot()["history"]
        print(HOST, {r:incident.allowance(book.plan, r, h) for r in tasks(book, HOST) if pending(book,r,h)})
