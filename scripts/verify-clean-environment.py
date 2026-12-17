"""Verify the installed prefix, then replay the baseline, tests, and one real training step."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import runpy
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def check_versions(prefix):
    if Path(sys.prefix).resolve() != prefix:
        raise ValueError(f"Unexpected interpreter prefix: {sys.prefix}")
    versions = {}
    for line in (ROOT / "runs/baseline/requirements-linux-x86_64-py311-cu126.txt").read_text().splitlines():
        name, expected = line.split("==")
        dist = metadata.distribution(name)
        if dist.version != expected or not Path(dist.locate_file("")).resolve().is_relative_to(prefix):
            raise ValueError(f"Version or location mismatch for {name}")
        versions[name] = dist.version
    return versions


def run_checks(root, env, gpu):
    def python(*args):
        return subprocess.check_output([sys.executable, "-B", *args], cwd=root, env=env,
                                       stderr=subprocess.STDOUT, text=True).strip()

    baseline = json.loads(python("-m", "progen_loop", "baseline", "--config",
                                 "runs/formal-matrix-v01/config.yaml").splitlines()[-1])
    if not baseline["reference_match"]:
        raise ValueError("Baseline reference logits differ")
    tests = python("-m", "pytest", "-q", "-ra", "-p", "no:cacheprovider", "tests")
    if " skipped" in tests.splitlines()[-1]:
        raise ValueError(f"Skipped integration tests: {tests}")
    # The parent holds the project's GPU lock for this subprocess.
    code = ("import json,runpy,sys; check=runpy.run_path('scripts/check-formal-resume.py');"
            "print(json.dumps(check['replay'](sys.argv[1])))")
    step = json.loads(python("-c", code, gpu).splitlines()[-1])
    if not step["all_fields_match_exactly"] or step["loss_sum_delta"] != 0:
        raise ValueError("Restored formal step differs from original training")
    return baseline, tests, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    versions = check_versions(args.prefix.resolve())
    archive = args.archive.resolve()
    restore = runpy.run_path(str(ROOT / "scripts/verify-report-archive.py"))["restore"]
    queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        digest, _ = restore(archive, work)
        # Use the pinned upstream and original run as immutable inputs in the restored project.
        for name in ("vendor/progen", "runs/curriculum/42"):
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(ROOT / name, target_is_directory=True)
        for index, gpu in queue["idle_devices"]().items():
            with queue["claim"](queue["OUT"] / "locks" / f"device-{gpu}.lock") as lock:
                if lock is None or queue["idle_devices"]().get(index) != gpu:
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONNOUSERSITE="1",
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
                           MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
                env.pop("PYTHONPATH", None)
                env.pop("PYTHONHOME", None)
                baseline, tests, step = run_checks(work, env, gpu)
                break
        else:
            raise RuntimeError("No idle A800 available")
    report = {"host": socket.gethostname(), "python": platform.python_version(), "prefix": sys.prefix,
              "locked_versions": versions, "archive_sha256": digest, "gpu_uuid": gpu,
              "restored_project_baseline": baseline, "tests": tests, "resume_step": step}
    with NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as temp:
        json.dump(report, temp, indent=2)
        temp.write("\n")
    os.replace(temp.name, out)
    print(f"{len(versions)} locked versions; {tests.splitlines()[-1]}; step {step['actual_replay']['global_step']}")


if __name__ == "__main__":
    main()
