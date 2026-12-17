"""Measure the same eleven synthetic geometry checks serially on one idle A800."""
import argparse
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmark-v04-geometry.py"
M = runpy.run_path(str(BENCH))
ROOT, PAR = M["ROOT"], M["OUT"]
SER = PAR / "serial-reference"
publish, digest = M["publish"], M["digest"]
LIMIT = 1050  # Hard cap including process startup, teardown and inter-job checks.


def read(path):
    return json.loads(path.read_text())


def one(job, gpu, index):
    record = dict(job=job, host=socket.gethostname(), uuid=gpu, index=index, pid=os.getpid(),
                  start=time.time(), status="running", script_sha256=digest(BENCH),
                  source_sha256={src: digest(ROOT / src) for src in (
                      "progen_loop/model.py", "progen_loop/training.py", "scripts/evaluate-formal-queue.py")})
    publish(SER / "current.json", record)
    print("START", job, record["start"], flush=True)
    M["benchmark"](record)
    record.update(end=time.time(), status="passed")
    record["gpu_hours"] = (record["end"] - record["start"]) / 3600
    publish(SER / (job + ".json"), record)
    publish(SER / "current.json", record)
    print("PASS", job, record["end"] - record["start"], flush=True)


def launch():
    queue = runpy.run_path(str(HERE / "evaluate-formal-queue.py"))
    with queue["claim"](SER / "serial.lock") as task:
        if task is None or (SER / "run.json").exists():
            raise SystemExit("Serial control already exists")
        for index, gpu in queue["idle_devices"]().items():
            with queue["claim"](queue["OUT"] / "locks" / f"device-{gpu}.lock") as device:
                if device is None or queue["idle_devices"]().get(index) != gpu:
                    continue
                started = time.monotonic()
                run = dict(start=time.time(), uuid=gpu, host=socket.gethostname(), index=index,
                           status="running", process_intervals=[], cap_seconds=LIMIT,
                           serial_script_sha256=digest(Path(__file__)), benchmark_sha256=digest(BENCH))
                publish(SER / "run.json", run)
                print("RESERVED", gpu, index, flush=True)
                try:
                    for job in M["JOBS"]:
                        # No new task starts if another user has taken the physical device.
                        for retry in range(4):
                            if queue["idle_devices"]().get(index) == gpu:
                                break
                            time.sleep(1)
                        else:
                            raise RuntimeError("Reserved device is no longer idle")
                        remaining = LIMIT - (time.monotonic() - started)
                        if remaining < 5:
                            raise TimeoutError("Serial GPU budget exhausted")
                        proc_start = time.time()
                        subprocess.run([sys.executable, "-B", "-u", __file__, "child", job, gpu, str(index)],
                                       timeout=min(remaining, M["TIMEOUT"]), check=True,
                                       pass_fds=(device.fileno(), task.fileno()))
                        run["process_intervals"].append([job, proc_start, time.time()])
                        publish(SER / "run.json", run)
                    run["status"] = "passed"
                finally:
                    if run["status"] == "running":
                        run["status"] = "stopped"
                    run["end"] = time.time()
                    run["reservation_seconds"] = time.monotonic() - started
                    run["gpu_hours"] = run["reservation_seconds"] / 3600
                    publish(SER / "run.json", run)
                return
    raise SystemExit("No idle device available")


def summarize():
    run = read(SER / "run.json")
    assert run["status"] == "passed" and run["gpu_hours"] <= 0.3
    assert run["benchmark_sha256"] == digest(BENCH)
    parallel, serial = [], []
    fields = ("job", "script_sha256", "source_sha256", "input_sha256", "dummy_sha256", "w", "k",
              "precision", "microbatch", "accumulation", "block_trace", "cache_layers", "timed_tokens",
              "backbone_before", "backbone_after", "adapter_before", "status", "gradient_parameters")
    for job in M["JOBS"]:
        p = read(PAR / (job + ".json"))
        s = read(SER / (job + ".json"))
        assert all(p[f] == s[f] for f in fields) and s["status"] == "passed"
        assert len(s["step_seconds"]) == len(p["step_seconds"]) == M["STEPS"]
        assert s["uuid"] == run["uuid"] and s["host"] == run["host"]
        assert not serial or serial[-1]["end"] <= s["start"]
        parallel.append(p)
        serial.append(s)

    def wall(rows, lo, hi):
        return max(r[hi] for r in rows) - min(r[lo] for r in rows)

    p_wall, s_wall = (wall(rows, "start", "end") for rows in (parallel, serial))
    s_time = sum(r["elapsed_steps"] for r in serial)
    p_time = wall(parallel, "timed_start", "timed_end")
    summary = dict(conditions=len(serial), same_fixture_and_geometry=True, gpu_uuid=run["uuid"],
                   host=run["host"], gpu_hours=run["gpu_hours"], serial_reservation_seconds=run["reservation_seconds"],
                   parallel_wall_seconds=p_wall, serial_wall_seconds=s_wall, measured_speedup=s_wall / p_wall,
                   serial_step_seconds_sum=s_time, parallel_step_interval_seconds=p_time,
                   equal_updated_state_hashes=sum(a["adapter_after"] == b["adapter_after"]
                                                   for a, b in zip(parallel, serial)),
                   boundary="First benchmark start before imports to last benchmark completion after checks. "
                            "One fresh process per condition. Includes gaps between consecutive jobs.",
                   limitations="Different A800s and hosts. Filesystem cache and background load were not controlled. "
                               "This comparison applies only to these synthetic checks.",
                   serial_sha256={job: digest(SER / f"{job}.json") for job in M["JOBS"]})
    publish(SER / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.chdir(ROOT)
    SER.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["launch", "summarize", "child"])
    parser.add_argument("args", nargs="*")
    opts = parser.parse_args()
    if opts.mode == "launch":
        launch()
    elif opts.mode == "summarize":
        summarize()
    else:
        one(opts.args[0], opts.args[1], int(opts.args[2]))
