"""Read the nine training logs and checkpoint files using the Python standard library."""

import argparse
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progen_loop.loss_board import canonical_run_name, default_logdir, format_entry


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def check_final_checkpoint(path):
    # torch.save writes an archive atomically. Check its contents without loading pickle.
    with ZipFile(path) as archive:
        names = archive.namelist()
        if not any(name.endswith("/data.pkl") for name in names) or archive.testzip() is not None:
            raise ValueError("invalid final checkpoint archive")


def read_status(directory, epochs, steps_per_epoch):
    steps = 0
    seconds = 0.0
    residues = 0
    loss = None
    tail_pending = False
    log = directory / "steps.jsonl"
    if log.is_file():
        with log.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    tail_pending = True
                    break
                row = json.loads(line)
                if row["global_step"] != steps + 1 or row["epoch"] != 1 + steps // steps_per_epoch:
                    raise ValueError(f"step or epoch mismatch at line {steps + 1}")
                duration, count, targets = row["step_seconds"], row["residue_tokens"], row["target_tokens"]
                loss = row["loss_sum"] / targets
                if not (math.isfinite(duration) and duration >= 0 and isinstance(count, int)
                        and 0 < count <= targets and math.isfinite(loss) and loss >= 0):
                    raise ValueError(f"invalid timing or token counts at step {steps + 1}")
                steps += 1
                seconds += duration
                residues += count

    total = epochs * steps_per_epoch
    final = directory / "checkpoints" / f"epoch-{epochs:02d}.pt"
    if steps > total or (final.exists() and steps != total):
        raise ValueError("step count disagrees with expected training length or checkpoint")
    if tail_pending:
        state = "incomplete_tail"
    elif steps == total and final.is_file():
        check_final_checkpoint(final)
        state = "complete"
    elif steps == total:
        state = "awaiting_checkpoint"
    elif steps:
        state = "partial_progress"
    elif directory.exists():
        state = "awaiting_first_step"
    else:
        state = "not_started"
    return state, steps, seconds, residues, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--steps-per-epoch", type=positive_int, default=620)
    args = parser.parse_args()
    if not args.runs.is_dir():
        parser.error(f"Missing runs directory: {args.runs}")
    total = args.epochs * args.steps_per_epoch
    tb_logdir = default_logdir()
    print(f"# TensorBoard: {format_entry('<run>', tb_logdir)}")
    print("schedule\tseed\tstatus\tsteps\tlatest_loss/target\tstep_seconds_total\tresidues_total\ttensorboard_run")
    errors = False
    for schedule in ("fixed1", "fixed2", "curriculum"):
        for seed in (42, 43, 44):
            run_dir = args.runs / schedule / str(seed)
            tb_run = canonical_run_name(run_dir)
            try:
                state, step, sec, residues, loss = read_status(
                    run_dir, args.epochs, args.steps_per_epoch
                )
                print(schedule, seed, state, f"{step}/{total}", "-" if loss is None else f"{loss:.5f}",
                      f"{sec:.2f}", residues, tb_run, sep="\t")
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError, BadZipFile) as error:
                print(schedule, seed, f"error ({error})", "-", "-", "-", "-", tb_run, sep="\t")
                errors = True
    return int(errors)


if __name__ == "__main__":
    raise SystemExit(main())
