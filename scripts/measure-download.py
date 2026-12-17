"""Measure newly retained bytes of the UniRef transfer over consecutive windows."""

import argparse
import json
import time
from pathlib import Path

from datetime import datetime, timezone


def retained(directory):
    archive = directory / "uniref90.fasta.gz"
    if archive.exists():
        return archive.stat().st_size
    return sum(path.stat().st_size for path in (directory / ".parts").glob("*.part"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.interval, args.windows) <= 0:
        parser.error("interval and windows must be positive")
    pid_file = args.directory / "download.pid"
    pid = int(pid_file.read_text())
    size = retained(args.directory)
    last = time.monotonic()
    for _ in range(args.windows):
        time.sleep(args.interval)
        new_size = retained(args.directory)
        now = time.monotonic()
        same_process = (pid == int(pid_file.read_text()) and Path(f"/proc/{pid}").exists())
        record = {
            "utc": datetime.now(timezone.utc).isoformat(), "pid": pid, "pid_stable": same_process,
            "seconds": now - last, "bytes_before": size, "bytes_after": new_size,
            "bytes_per_second": (new_size - size) / (now - last),
        }
        line = json.dumps(record)
        print(line, flush=True)
        if args.output:
            with args.output.open("a") as stream:
                stream.write(line + "\n")
        if not same_process:
            break
        last, size = now, new_size


if __name__ == "__main__":
    main()
