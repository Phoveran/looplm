"""Resume the v03 split build with one writer per workspace and a final independent check."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/improve-v03/data"
WORK = DATA / "work"
SOURCE = "data/raw/uniref90/2026_04/uniref90.fasta.gz"
SOURCE_SHA = "6051bf0f821f1680fe6a1173b5f0cb92cd9bc83b5246f5285d3f95e10ba7f8b8"


def wait_for(pid, expected_command):
    """Allow an earlier manually launched job to finish, accounting for PID reuse."""
    if pid is None:
        return
    cmdline = Path(f"/proc/{pid}/cmdline")
    while True:
        try:
            current_command = cmdline.read_bytes()
        except FileNotFoundError:
            return
        if expected_command.encode() not in current_command:
            return
        time.sleep(15)


def run(stage, command, receipt, *, recertify=False):
    for attempt in range(3):
        if receipt.exists() and not recertify:
            return
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log = WORK / f"{stage}-{now}.log"
        print(f"Running {stage}, attempt {attempt + 1}; see {log}", flush=True)
        with log.open("w") as stream:
            status = subprocess.run([sys.executable, "-Bu", *command], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if receipt.exists() and (status.returncode == 0 or not recertify):
            return
        if attempt < 2:
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"{stage} failed; last log: {log}")


def main(args):
    WORK.mkdir(parents=True, exist_ok=True)
    wait_for(args.predecessor_pid, "scripts/run-v03-data.py")
    with (WORK / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blind = DATA / "blind/freeze.json"
        run("blind", ["scripts/build-v03-data.py", "blind"], blind)
        subprocess.run([sys.executable, "-B", "scripts/verify-v03-data.py", "blind"], cwd=ROOT, check=True)
        sample = WORK / "candidates"
        if not (sample / "summary.json").exists():
            wait_for(args.sample_pid, "scripts/sample-uniref.py")
        run("sample", ["scripts/sample-uniref.py", "--fasta", SOURCE, "--out", str(sample),
                       "--target", "220000", "--seed", "42", "--expected-sha256", SOURCE_SHA], sample / "summary.json")
        expanded = DATA / "expanded/freeze.json"
        if not expanded.exists():
            wait_for(args.build_pid, "scripts/build-v03-expanded.py")
        run("representatives", ["scripts/verify-v03-sample.py"], WORK / "verification.json")
        run("expanded", ["scripts/build-v03-expanded.py"], expanded)
        run("acceptance", ["scripts/verify-v03-data.py", "--receipt", "blind", "expanded"],
            DATA / "expanded.accepted.json", recertify=True)
        print("Completed both v03 splits and independent verification", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-pid", type=int)
    parser.add_argument("--build-pid", type=int)
    parser.add_argument("--predecessor-pid", type=int)
    main(parser.parse_args())
