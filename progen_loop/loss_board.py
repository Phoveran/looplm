"""Write optimizer-step losses and validation metrics to unified TensorBoard logs."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGDIR = ROOT / "runs" / "tensorboard"
ENV_LOGDIR = "PROGEN_TENSORBOARD_LOGDIR"
DEFAULT_TB_URL = "http://127.0.0.1:6006"
DEFAULT_SSH_TUNNEL = "ssh -N -L 6006:127.0.0.1:6006 dgx3"

_EVENT_TS_RE = re.compile(r"^events\.out\.tfevents\.(\d+)\.")
_SEED_SUFFIX_RE = re.compile(r"^(.*)-s(\d+)$")


def default_logdir():
    override = os.environ.get(ENV_LOGDIR)
    return Path(override).expanduser() if override else DEFAULT_LOGDIR


def canonical_run_name(run_dir):
    """Map a project run directory to a stable TensorBoard run name by scheme and seed."""
    path = Path(run_dir)
    runs_root = (ROOT / "runs").resolve()
    try:
        rel = path.resolve().relative_to(runs_root)
    except ValueError:
        return path.name or "run"
    parts = rel.parts
    if not parts:
        return "run"
    if len(parts) == 2 and parts[0] in {"fixed1", "fixed2", "curriculum"} and parts[1].isdigit():
        return f"v01/{parts[0]}/seed{parts[1]}"
    if len(parts) == 5 and parts[0] == "improve-v03" and parts[1] == "students":
        group, schedule, seed = parts[2], parts[3], parts[4]
        seed_label = f"seed{seed}" if seed.isdigit() else seed
        return f"v03/{group}-{schedule}/{seed_label}"
    if len(parts) == 4 and parts[0] == "improve-v04" and parts[1] == "screen" and parts[2] == "runs":
        match = _SEED_SUFFIX_RE.match(parts[3])
        if match:
            return f"v04/screen/{match.group(1)}/seed{match.group(2)}"
        return f"v04/screen/{parts[3]}/seed42"
    if len(parts) == 4 and parts[0] == "improve-v04" and parts[1] == "scale" and parts[2] == "runs":
        match = _SEED_SUFFIX_RE.match(parts[3])
        if match:
            return f"v04/scale/{match.group(1)}/seed{match.group(2)}"
        return f"v04/scale/{parts[3]}"
    if (
        len(parts) == 5
        and parts[0] == "improve-v04"
        and parts[1] == "scale"
        and parts[2] == "review"
        and parts[3] == "runs"
    ):
        match = _SEED_SUFFIX_RE.match(parts[4])
        if match:
            return f"v04/review/{match.group(1)}/seed{match.group(2)}"
        return f"v04/review/{parts[4]}"
    if len(parts) >= 2 and parts[-1].isdigit():
        return "/".join((*parts[:-1], f"seed{parts[-1]}"))
    match = _SEED_SUFFIX_RE.match(parts[-1])
    if match:
        return "/".join((*parts[:-1], match.group(1), f"seed{match.group(2)}"))
    return "/".join(parts)


def resolve_log_dir(run_dir, *, logdir=None, run_name=None):
    """Resolve (tb_dir, run_name, unified_root) for a training or validation run.

    Runs inside `<ROOT>/runs` write directly into the unified shared logdir
    (`<ROOT>/runs/tensorboard/<run_name>`) so all DGX nodes on NFS stay synced.
    External/temp directories stay isolated under `<run_dir>/tensorboard` unless
    `logdir`, `run_name`, or `PROGEN_TENSORBOARD_LOGDIR` is explicitly provided.
    """
    path = Path(run_dir)
    env_override = os.environ.get(ENV_LOGDIR)
    runs_root = (ROOT / "runs").resolve()
    try:
        path.resolve().relative_to(runs_root)
        inside_project_runs = True
    except ValueError:
        inside_project_runs = False

    if logdir is not None:
        unified_root = Path(logdir)
        resolved_name = run_name or canonical_run_name(path)
        tb_dir = unified_root / resolved_name
    elif env_override:
        unified_root = Path(env_override).expanduser()
        resolved_name = run_name or canonical_run_name(path)
        tb_dir = unified_root / resolved_name
    elif run_name is not None:
        unified_root = DEFAULT_LOGDIR
        resolved_name = run_name
        tb_dir = unified_root / resolved_name
    elif inside_project_runs:
        unified_root = DEFAULT_LOGDIR
        resolved_name = canonical_run_name(path)
        tb_dir = unified_root / resolved_name
    else:
        tb_dir = path / "tensorboard"
        resolved_name = path.name or "run"
        unified_root = tb_dir.parent
    return tb_dir, resolved_name, unified_root


def _ensure_run_symlink(run_dir, tb_dir):
    """Create `<run_dir>/tensorboard -> tb_dir` when writing to unified logdir."""
    run_path = Path(run_dir)
    link = run_path / "tensorboard"
    if not run_path.is_dir() or link.resolve() == tb_dir.resolve():
        return
    if link.is_symlink():
        if os.readlink(link) == str(tb_dir):
            return
        link.unlink()
    elif link.exists():
        return
    try:
        link.symlink_to(tb_dir)
    except OSError:
        pass


def _max_event_timestamp(tb_dir):
    latest = None
    if not tb_dir.is_dir():
        return None
    for entry in tb_dir.iterdir():
        match = _EVENT_TS_RE.match(entry.name)
        if match:
            ts = int(match.group(1))
            latest = ts if latest is None else max(latest, ts)
    return latest


def _ensure_monotonic_event_clock(tb_dir):
    """Ensure resumed event filenames sort strictly after prior event files."""
    latest = _max_event_timestamp(tb_dir)
    if latest is None:
        return
    now = time.time()
    if int(now) <= latest:
        time.sleep(max(0.05, (latest + 1.05) - now))


def format_entry(run_name, logdir=None, *, url=DEFAULT_TB_URL, ssh_tunnel=DEFAULT_SSH_TUNNEL):
    root = Path(logdir) if logdir is not None else default_logdir()
    return f"tensorboard_run={run_name} logdir={root} url={url} tunnel='{ssh_tunnel}'"


def sync_to_logdir(source_tb_dir, destination_tb_dir):
    """Atomically sync event files from a local TensorBoard dir into a unified logdir."""
    src = Path(source_tb_dir)
    dst = Path(destination_tb_dir)
    if not src.is_dir() or src.resolve() == dst.resolve():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in sorted(src.glob("events.out.tfevents.*")):
        target = dst / item.name
        if target.exists() and target.stat().st_size == item.stat().st_size:
            continue
        tmp = dst / f".{item.name}.{os.getpid()}.tmp"
        shutil.copy2(item, tmp)
        os.replace(tmp, target)
        copied += 1
    return copied


class BoardWriter:
    """Thin wrapper around SummaryWriter with unified pathing and live flushing."""

    def __init__(
        self,
        run_dir,
        *,
        resume_step=None,
        logdir=None,
        run_name=None,
        flush_secs=10,
        flush_every=10,
        max_queue=30,
        filename_suffix="",
    ):
        from torch.utils.tensorboard import SummaryWriter

        self.run_dir = Path(run_dir)
        self.log_dir, self.run_name, self.unified_root = resolve_log_dir(
            self.run_dir, logdir=logdir, run_name=run_name
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        _ensure_run_symlink(self.run_dir, self.log_dir)
        if resume_step is not None:
            _ensure_monotonic_event_clock(self.log_dir)
        self.resume_step = resume_step
        self.flush_every = max(1, int(flush_every))
        self._written = 0
        self._writer = SummaryWriter(
            log_dir=str(self.log_dir),
            purge_step=None if resume_step is None else resume_step + 1,
            max_queue=max_queue,
            flush_secs=flush_secs,
            filename_suffix=filename_suffix,
        )

    def add_scalar(self, tag, value, step, walltime=None):
        self._writer.add_scalar(tag, float(value), int(step), walltime=walltime)

    def maybe_flush(self, force=False):
        self._written += 1
        if force or self._written == 1 or self._written % self.flush_every == 0:
            self._writer.flush()

    def flush(self):
        self._writer.flush()

    def close(self):
        self._writer.flush()
        self._writer.close()

    def banner(self):
        return format_entry(self.run_name, self.unified_root)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def open_writer(
    run_dir,
    *,
    resume_step=None,
    logdir=None,
    run_name=None,
    flush_secs=10,
    flush_every=10,
    max_queue=30,
    filename_suffix="",
):
    return BoardWriter(
        run_dir,
        resume_step=resume_step,
        logdir=logdir,
        run_name=run_name,
        flush_secs=flush_secs,
        flush_every=flush_every,
        max_queue=max_queue,
        filename_suffix=filename_suffix,
    )


def log_step(writer, record, *, walltime=None):
    step = int(record["global_step"])
    cross_entropy = float(record["loss_sum"]) / float(record["target_tokens"])
    objective = float(record.get("objective_mean", cross_entropy))
    wt = walltime if walltime is not None else record.get("finished_at")
    writer.add_scalar("train/cross_entropy", cross_entropy, step, walltime=wt)
    writer.add_scalar("train/objective", objective, step, walltime=wt)
    if "learning_rate" in record and record["learning_rate"] is not None:
        writer.add_scalar("train/learning_rate", float(record["learning_rate"]), step, walltime=wt)
    if hasattr(writer, "maybe_flush"):
        writer.maybe_flush()


def log_validation(
    run_dir,
    *,
    step,
    residue_nll,
    residue_ppl=None,
    loss_with_eos=None,
    extra=None,
    logdir=None,
    run_name=None,
    walltime=None,
):
    """Write validation metrics at the matching optimizer step without purging train events."""
    step = int(step)
    nll = float(residue_nll)
    ppl = float(residue_ppl) if residue_ppl is not None else math.exp(nll)
    with open_writer(
        run_dir,
        resume_step=None,
        logdir=logdir,
        run_name=run_name,
        flush_secs=2,
        flush_every=1,
        filename_suffix=".val",
    ) as writer:
        writer.add_scalar("val/residue_nll", nll, step, walltime=walltime)
        writer.add_scalar("val/residue_ppl", ppl, step, walltime=walltime)
        if loss_with_eos is not None:
            writer.add_scalar("val/loss_with_eos", float(loss_with_eos), step, walltime=walltime)
        if extra:
            for tag, value in extra.items():
                if value is not None:
                    writer.add_scalar(tag, float(value), step, walltime=walltime)
        writer.flush()
        return writer.run_name, writer.log_dir


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_v01_validations(runs_root):
    summary = runs_root / "formal-eval-v01" / "summary.json"
    if not summary.is_file():
        return {}
    data = json.loads(summary.read_text())
    by_run = {}
    for row in data.get("validation_curve", []):
        schedule = row.get("schedule")
        seed = row.get("seed")
        epoch = row.get("epoch")
        if schedule not in {"fixed1", "fixed2", "curriculum"} or seed is None or epoch is None:
            continue
        key = (schedule, int(seed))
        step = int(epoch) * 620
        by_run.setdefault(key, {}).setdefault(step, {})[int(row["k_eval"])] = row
    result = {}
    for (schedule, seed), step_map in by_run.items():
        entries = []
        for step in sorted(step_map):
            epoch = step // 620
            expected_k = 1 if schedule == "fixed1" or (schedule == "curriculum" and epoch <= 2) else 2
            per_k = step_map[step]
            primary = per_k.get(expected_k)
            if primary is None:
                continue
            extra = {}
            for k_val, row in sorted(per_k.items()):
                extra[f"val/residue_nll_k{k_val}"] = row["residue_nll"]
            entries.append(
                dict(
                    step=step,
                    residue_nll=primary["residue_nll"],
                    residue_ppl=primary.get("ppl"),
                    loss_with_eos=None,
                    extra=extra,
                )
            )
        result[(schedule, seed)] = entries
    return result


def _discover_run_validations(run_dir, runs_root, v01_val_map):
    rel = run_dir.resolve().relative_to(runs_root.resolve())
    parts = rel.parts
    # v01 formal
    if len(parts) == 2 and parts[0] in {"fixed1", "fixed2", "curriculum"} and parts[1].isdigit():
        return v01_val_map.get((parts[0], int(parts[1])), [])
    # v03 students
    if len(parts) == 5 and parts[0] == "improve-v03" and parts[1] == "students":
        group, schedule, seed = parts[2], parts[3], parts[4]
        family = f"{group}-{schedule}"
        val_dir = runs_root / "improve-v03" / "validation" / family / seed
        entries = []
        if val_dir.is_dir():
            for seg in sorted(val_dir.glob("segment-*.json")):
                raw = json.loads(seg.read_text())
                v03 = raw.get("v03", {})
                metrics = raw.get("metrics", {})
                step = v03.get("selected_step")
                nll = v03.get("validation_residue_nll", metrics.get("residue_nll"))
                if step is not None and nll is not None:
                    entries.append(
                        dict(
                            step=int(step),
                            residue_nll=float(nll),
                            residue_ppl=metrics.get("ppl"),
                            loss_with_eos=metrics.get("training_nll"),
                            extra={},
                        )
                    )
        return sorted(entries, key=lambda item: item["step"])
    # v04 screen / scale / review
    entries = []
    for val_file in sorted(run_dir.glob("validation-*.json")):
        raw = json.loads(val_file.read_text())
        if "step" in raw and "residue_nll" in raw:
            entries.append(
                dict(
                    step=int(raw["step"]),
                    residue_nll=float(raw["residue_nll"]),
                    residue_ppl=raw.get("ppl"),
                    loss_with_eos=raw.get("training_nll"),
                    extra={},
                )
            )
    return sorted(entries, key=lambda item: item["step"])


def _export_single_run(task):
    log_path, source, destination, overwrite, include_validations, v01_val_map = task
    run_dir = log_path.parent
    runs_root = (ROOT / "runs").resolve()
    if run_dir.resolve().is_relative_to(runs_root):
        run_name = canonical_run_name(run_dir)
    else:
        run_name = str(run_dir.resolve().relative_to(source))
    tb_dir = destination / run_name
    if tb_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Destination run already exists: {tb_dir}")
        shutil.rmtree(tb_dir)
    steps_seen = []
    with open_writer(
        run_dir,
        logdir=destination,
        run_name=run_name,
        flush_secs=120,
        flush_every=100000,
        max_queue=100000,
    ) as writer:
        with log_path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                steps_seen.append(int(record["global_step"]))
                log_step(writer, record)
        val_entries = _discover_run_validations(run_dir, source, v01_val_map) if include_validations else []
        for entry in val_entries:
            step = int(entry["step"])
            nll = float(entry["residue_nll"])
            ppl = float(entry["residue_ppl"]) if entry["residue_ppl"] is not None else math.exp(nll)
            writer.add_scalar("val/residue_nll", nll, step)
            writer.add_scalar("val/residue_ppl", ppl, step)
            if entry["loss_with_eos"] is not None:
                writer.add_scalar("val/loss_with_eos", float(entry["loss_with_eos"]), step)
            for tag, value in entry["extra"].items():
                if value is not None:
                    writer.add_scalar(tag, float(value), step)
        writer.flush()
    return dict(
        run_name=run_name,
        source_steps=str(log_path.relative_to(ROOT)) if log_path.is_relative_to(ROOT) else str(log_path),
        steps_sha256=_sha256(log_path),
        step_count=len(steps_seen),
        first_step=steps_seen[0] if steps_seen else None,
        last_step=steps_seen[-1] if steps_seen else None,
        contiguous=(steps_seen == list(range(1, len(steps_seen) + 1))),
        validation_points=len(val_entries),
        validation_steps=[e["step"] for e in val_entries],
        tb_dir=str(tb_dir.relative_to(ROOT)) if tb_dir.is_relative_to(ROOT) else str(tb_dir),
    )


def backfill_runs(source, destination, *, overwrite=False, include_validations=True, workers=1):
    """Export all `steps.jsonl` (and matched validation scores) under `source` into `destination`."""
    from concurrent.futures import ProcessPoolExecutor

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    logs = sorted(source.rglob("steps.jsonl"))
    # Exclude anything already inside the destination directory.
    logs = [p for p in logs if not p.resolve().is_relative_to(destination)]
    if not logs:
        raise FileNotFoundError(f"No steps.jsonl files found under {source}")
    destination.mkdir(parents=True, exist_ok=True)
    v01_val_map = _load_v01_validations(source) if include_validations else {}
    tasks = [(log_path, source, destination, overwrite, include_validations, v01_val_map) for log_path in logs]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            manifest = list(pool.map(_export_single_run, tasks))
    else:
        manifest = [_export_single_run(task) for task in tasks]
    summary = dict(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        source=str(source),
        destination=str(destination),
        run_count=len(manifest),
        runs=manifest,
    )
    (destination / "backfill-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Backfill or inspect TensorBoard loss curves.")
    parser.add_argument("source", type=Path, help="Directory tree containing steps.jsonl")
    parser.add_argument("destination", type=Path, help="Unified TensorBoard output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing run event directories")
    parser.add_argument("--no-validations", action="store_true", help="Skip historical validation curves")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for backfill")
    args = parser.parse_args()
    summary = backfill_runs(
        args.source,
        args.destination,
        overwrite=args.overwrite,
        include_validations=not args.no_validations,
        workers=max(1, args.workers),
    )
    print(f"Exported {summary['run_count']} runs to {args.destination}")


if __name__ == "__main__":
    main()
