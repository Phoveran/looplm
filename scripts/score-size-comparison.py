"""Score frozen ProGen2 weights on the formal splits using idle A800s and shared locks."""
import argparse
import csv
import json
import math
import os
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
queue = runpy.run_path(str(ROOT / "scripts/evaluate-formal-queue.py"))
CONFIG, HOST = queue["CONFIG"], queue["HOST"]
claim, file_sha, idle_devices = queue["claim"], queue["file_sha"], queue["idle_devices"]
atomic_json = queue["atomic_json"]
OUT = Path("runs/model-size-loss")
SMALL = "progen2-small"


@dataclass(frozen=True)
class Job:
    split: str
    name: str
    depth: int = 1
    checkpoint: Optional[Path] = None  # Trained adapter, if any.
    shard_index: int = 0
    shard_count: int = 1

    @property
    def complete_output(self):
        return OUT / "scores" / self.split / (self.name + ".json")

    @property
    def output(self):
        if self.shard_count == 1:
            return self.complete_output
        return OUT / "shards" / self.split / self.name / str(self.shard_count) / f"part-{self.shard_index}.json"

    @property
    def key(self):
        full = f"{self.split}-{self.name}"
        return full if self.shard_count == 1 else f"{full}-{self.shard_index}-of-{self.shard_count}"


def jobs_for(model, shards=1):
    if model != SMALL:
        if shards > 1:
            return [Job(split, model, shard_index=i, shard_count=shards)
                    for split in ("validation", "train") for i in range(shards)]
        return [Job(split, model) for split in ("train", "validation")]
    jobs = [Job("train", SMALL)]
    for schedule in ("fixed1", "fixed2", "curriculum"):
        for seed in (42, 43, 44):
            adapter = Path("runs") / schedule / str(seed) / "checkpoints/epoch-10.pt"
            jobs.extend(Job("train", f"{schedule}-{seed}-e10-k{k}", k, adapter) for k in (1, 2))
    return jobs


def shard_members(fasta, expected, batch_size, shard_count):
    parts = [{} for _ in range(shard_count)]
    order = []
    with fasta.open() as stream:
        for row in stream:
            if row.startswith(">"):
                name = row[1:].split()[0]
                parts[(len(order) // batch_size) % shard_count][name] = expected[name]
                order.append(name)
    if len(order) != len(expected) or set(order) != expected.keys() or not all(parts):
        raise ValueError(f"Unexpected FASTA membership or empty shard for {fasta}")
    return order, parts


def read_evidence(model, checkpoint, jobs):
    import yaml

    frozen = json.loads((CONFIG.parent / "plan.json").read_text())
    if file_sha(CONFIG) != frozen["config_sha256"]:
        raise ValueError("Formal configuration differs from the launch plan")
    pins = frozen["inputs_sha256"]
    if any(file_sha(Path(p)) != sha for p, sha in pins.items()):
        raise ValueError("Formal weights, tokenizer or splits differ from the launch plan")
    config = yaml.safe_load(CONFIG.read_text())
    directory = Path(config["split_dir"])
    manifest = directory / "manifest.tsv"
    evidence = json.loads((directory.parent / "check/summary.json").read_text())
    if evidence["split_manifest_sha256"] != pins[str(manifest)]:
        raise ValueError("Split evidence differs from the frozen manifest")
    base = checkpoint or Path(config["checkpoint"])
    weight_files = [p for p in (base / "pytorch_model.bin", base / "model.safetensors") if p.is_file()]
    if len(weight_files) != 1:
        raise ValueError(f"Expected one unambiguous supported weights file in {base}")
    weight = weight_files[0]
    base_sha = pins[str(weight)] if model == SMALL else file_sha(weight)
    expected = {job.split: {} for job in jobs}
    with manifest.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["split"] in expected:
                expected[row["split"]][row["accession"]] = (row["cluster_id"], int(row["length"]))
    evidence.update(model=model, base=base.resolve(), base_sha256=base_sha, expected=expected,
                    adapter_sha={p: file_sha(p) for p in {job.checkpoint for job in jobs} if p},
                    small_parameters=json.loads(Path("runs/baseline/reference.json").read_text())["parameters"])
    if jobs[0].shard_count > 1:
        evidence["partitions"] = {
            split: shard_members(directory / (split + ".fasta"), members,
                                 config["training"]["microbatch"], jobs[0].shard_count)
            for split, members in expected.items()
        }
    return evidence


def verify(report, job, evidence):
    if (report.get("shard_index", 0), report.get("shard_count", 1)) != (job.shard_index, job.shard_count):
        raise ValueError(f"Incorrect shard in {job.output}")
    expected = evidence["expected"][job.split]
    counts = evidence["split_counts"]
    if job.shard_count > 1:
        expected = evidence["partitions"][job.split][1][job.shard_index]
        counts = {job.split: {"sequences": len(expected), "residue_tokens": sum(n for _, n in expected.values())}}
    queue["verify"](report, job, dict(evidence, split_counts=counts))
    metrics = report["metrics"]
    execution = report["execution"]
    model = evidence["model"]
    checkpoint_sha = evidence["adapter_sha"].get(job.checkpoint, evidence["base_sha256"])
    if (execution["model"] != model or execution["checkpoint_sha256"] != checkpoint_sha
            or execution["base_sha256"] != evidence["base_sha256"]
            or Path(report["checkpoint"]).resolve() != evidence["base"]
            or report["parameter_dtype"] != "torch.float32"):
        raise ValueError(f"Checkpoint or precision mismatch in {job.output}")
    small = evidence["small_parameters"]
    count = report["parameter_count"]
    if not isinstance(count, int) or (count != small if model == SMALL and job.checkpoint is None else count <= small):
        raise ValueError(f"Unexpected parameter count {count} in {job.output}")
    seen = set()
    residue_sum = 0.0
    for row in report["sequences"]:
        acc, loss = row["accession"], row["loss_sum"]
        if (acc in seen or expected.get(acc) != (row["cluster_id"], row["residues"])
                or not math.isfinite(loss) or loss < 0):
            raise ValueError(f"Invalid sequence score for {acc} in {job.output}")
        seen.add(acc)
        residue_sum += loss
    n, eos = metrics["residue_tokens"], metrics["eos_tokens"]
    eos_nll = metrics["eos_nll"]
    if (seen != expected.keys() or metrics["training_tokens"] != n + eos
            or not math.isfinite(eos_nll) or eos_nll < 0
            or not math.isclose(residue_sum / n, metrics["residue_nll"], rel_tol=1e-8)
            or not math.isclose((residue_sum + eos * eos_nll) / (n + eos), metrics["training_nll"], rel_tol=1e-8)):
        raise ValueError(f"Incomplete split or inconsistent NLL in {job.output}")


def combine_metrics(parts):
    residues = sum(m["residue_tokens"] for m in parts)
    eos = sum(m["eos_tokens"] for m in parts)
    residue_loss = math.fsum(m["residue_nll"] * m["residue_tokens"] for m in parts)
    eos_loss = math.fsum(m["eos_nll"] * m["eos_tokens"] for m in parts)
    matches = sum(round(m["top1_accuracy"] * m["residue_tokens"]) for m in parts)
    metrics = dict(residue_tokens=residues, eos_tokens=eos, training_tokens=residues + eos,
                   residue_nll=residue_loss / residues, eos_nll=eos_loss / eos,
                   training_nll=(residue_loss + eos_loss) / (residues + eos),
                   ppl=math.exp(residue_loss / residues), top1_accuracy=matches / residues)
    for name in ("by_length", "by_residue_position"):
        buckets = {}
        for part in parts:
            for bucket, row in part[name].items():
                count, loss = buckets.get(bucket, (0, 0.0))
                tokens = row["tokens"]
                buckets[bucket] = (count + tokens, loss + (row["nll"] * tokens if tokens else 0))
        metrics[name] = {key: {"tokens": n, "nll": loss / n if n else None} for key, (n, loss) in buckets.items()}
    return metrics


def merge_if_ready(job, evidence):
    if job.shard_count == 1 or job.complete_output.exists():
        return
    shards = [replace(job, shard_index=i) for i in range(job.shard_count)]
    if not all(part.output.is_file() for part in shards):
        return
    full = replace(job, shard_count=1, shard_index=0)
    with claim(OUT / "locks" / (full.key + ".lock")) as merger:
        if merger is None or full.output.exists():
            return
        reports = []
        for part in shards:
            report = json.loads(part.output.read_bytes())
            verify(report, part, evidence)
            reports.append(report)
        if len({r["parameter_count"] for r in reports}) != 1:
            raise ValueError(f"Inconsistent parameter counts for {full.key}")
        # Each verified shard contains exactly its disjoint expected set of accessions.
        rows = {row["accession"]: row for r in reports for row in r["sequences"]}
        merged = dict(reports[0], shard_count=1, shard_index=0,
                      sequences=[rows[acc] for acc in evidence["partitions"][job.split][0]],
                      metrics=combine_metrics([r["metrics"] for r in reports]))
        runs = [r["execution"] for r in reports]
        start = min(run["started_unix"] for run in runs)
        end = max(run["started_unix"] + run["seconds"] for run in runs)
        merged["execution"] = dict(runs[0], host=sorted({run["host"] for run in runs}),
                                   gpu_uuid=sorted({run["gpu_uuid"] for run in runs}), started_unix=start,
                                   seconds=end-start, gpu_seconds=sum(run["seconds"] for run in runs),
                                   shard_count=len(shards), shards=runs)
        verify(merged, full, evidence)
        full.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(full.output, merged)
        print(f"merged {full.key} from {len(shards)} shards", flush=True)


def score(job, gpu, evidence, locks):
    path = job.output
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{HOST}.{os.getpid()}.pending")
    cmd = [sys.executable, "-B", "-u", "-m", "progen_loop", "evaluate", "--config", str(CONFIG),
           "--split", job.split, "--k", str(job.depth), "--output", str(part)]
    if job.shard_count > 1:
        cmd.extend(["--shard-index", str(job.shard_index), "--shard-count", str(job.shard_count)])
    if job.checkpoint:
        cmd.extend(["--adapter", str(job.checkpoint)])
    elif evidence["model"] != SMALL:
        cmd.extend(["--checkpoint", str(evidence["base"])])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false")
    key = job.key
    started = time.time()
    print(f"start {key} {gpu}", flush=True)
    try:
        with (OUT / "logs" / (key + ".log")).open("a") as stream:
            subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           pass_fds=tuple(handle.fileno() for handle in locks))
        report = json.loads(part.read_bytes())
        base_sha = evidence["base_sha256"]
        report["execution"] = dict(model=evidence["model"], host=HOST, gpu_uuid=gpu, started_unix=started,
                                   seconds=time.time() - started, base_sha256=base_sha,
                                   checkpoint_sha256=evidence["adapter_sha"].get(job.checkpoint, base_sha))
        verify(report, job, evidence)
        atomic_json(path, report)
        print(f"complete {key} training_nll={report['metrics']['training_nll']:.6f}", flush=True)
    finally:
        part.unlink(missing_ok=True)


def worker(index, gpu, jobs, evidence, retry):
    failures = []
    with claim(queue["OUT"] / "locks" / f"device-{gpu}.lock") as device:
        if device is None:
            return failures
        for job in jobs:
            key = job.key
            failure = OUT / "failures" / (key + ".json")
            with claim(OUT / "locks" / (key + ".lock")) as task:
                if task is None or job.output.exists() or job.complete_output.exists():
                    continue
                if failure.exists() and not retry:
                    failures.append(key)
                    continue
                if idle_devices().get(index) != gpu:
                    time.sleep(2)
                    if idle_devices().get(index) != gpu:
                        print(f"{gpu} occupied; released", flush=True)
                        break
                try:
                    score(job, gpu, evidence, (device, task))
                    failure.unlink(missing_ok=True)
                except Exception as error:
                    failures.append(key)
                    atomic_json(failure, dict(host=HOST, gpu_uuid=gpu, error=str(error), time=time.time()))
                    print(f"failed {key}: {error}", file=sys.stderr, flush=True)
            merge_if_ready(job, evidence)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=SMALL,
                        choices=(SMALL, "progen2-medium", "progen2-base", "progen2-large", "progen2-xlarge"))
    parser.add_argument("--checkpoint", type=Path, help="Directory containing the larger frozen model")
    parser.add_argument("--gpus", help="Comma-separated permitted local device indices")
    parser.add_argument("--shards", type=int, default=1, help="Partition each larger-model split by microbatch")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if (args.model != SMALL) != (args.checkpoint is not None):
        parser.error("Specify --checkpoint exactly when scoring a larger model")
    if args.shards < 1 or (args.model == SMALL and args.shards != 1):
        parser.error("Use a positive --shards count; the small model uses one GPU per condition")
    os.chdir(ROOT)
    jobs = jobs_for(args.model, args.shards)
    evidence = read_evidence(args.model, args.checkpoint, jobs)
    for folder in ("logs", "failures"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    pending = []
    full_jobs = {replace(job, shard_count=1, shard_index=0) for job in jobs}
    complete = set()
    for job in full_jobs:
        if job.output.exists():
            verify(json.loads(job.output.read_bytes()), job, evidence)
            complete.add(job.output)
    for job in jobs:
        if job.complete_output in complete:
            continue
        if job.output.exists():
            verify(json.loads(job.output.read_bytes()), job, evidence)
        else:
            pending.append(job)
    if not pending:
        for job in jobs:
            merge_if_ready(job, evidence)
        print(f"Verified all {len(jobs)} existing scores")
        return
    devices = idle_devices()
    if args.gpus is not None:
        allowed = {int(value) for value in args.gpus.split(",")}
        devices = {index: gpu for index, gpu in devices.items() if index in allowed}
    print(f"{HOST}: {len(pending)} pending, idle devices {list(devices)}", flush=True)
    if devices:
        with ThreadPoolExecutor(len(devices)) as pool:
            workers = [pool.submit(worker, index, gpu, pending, evidence, args.retry_failed)
                       for index, gpu in devices.items()]
            failures = {key for result in workers for key in result.result()}
        if failures:
            raise SystemExit(f"Inspect {OUT}/failures then use --retry-failed: {sorted(failures)}")
    # A concurrent peer can publish the last part while this host's final worker exits.
    for job in jobs:
        merge_if_ready(job, evidence)


if __name__ == "__main__":
    main()
