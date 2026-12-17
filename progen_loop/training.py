"""Train a single ProGen-Loop schedule on complete, pre-tokenized sequences."""

import atexit
import fcntl
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .distillation import kd_loss_sum
from .metrics import causal_loss_sum
from .resume import TrainingCursor, restore_checkpoint, save_checkpoint

_MANAGED_RUN = False
_EXTERNAL_BOARD = None


def _sync_external_validations(state):
    """Log any newly materialized validation-*.json files in an external v04/v05 run."""
    run_dir = state["run_dir"]
    seen = state["val_steps"]
    writer = state["writer"]
    for val_file in sorted(run_dir.glob("validation-*.json")):
        try:
            raw = json.loads(val_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        step = raw.get("step")
        nll = raw.get("residue_nll")
        if step is None or nll is None:
            continue
        step = int(step)
        if step in seen:
            continue
        ppl = raw.get("ppl")
        writer.add_scalar("val/residue_nll", float(nll), step)
        writer.add_scalar("val/residue_ppl", float(ppl) if ppl is not None else math.exp(float(nll)), step)
        if raw.get("training_nll") is not None:
            writer.add_scalar("val/loss_with_eos", float(raw["training_nll"]), step)
        seen.add(step)
        writer.flush()


def _close_external_board():
    global _EXTERNAL_BOARD
    state = _EXTERNAL_BOARD
    _EXTERNAL_BOARD = None
    if state is None:
        return
    try:
        _sync_external_validations(state)
    except Exception:
        pass
    try:
        state["writer"].close()
    except Exception:
        pass


atexit.register(_close_external_board)


@dataclass(frozen=True)
class TrainingConfig:
    schedule: str
    seed: int = 42
    epochs: int = 10
    microbatch: int = 4
    accumulation: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    warmup_fraction: float = 0.05
    bf16: bool = True
    segment_size: int | None = None

    def __post_init__(self):
        if self.segment_size is not None and (type(self.segment_size) is not int or self.segment_size <= 0):
            raise ValueError("segment_size must be a positive integer")
        if self.schedule not in {"fixed1", "fixed2", "curriculum"}:
            raise ValueError(f"Unknown schedule: {self.schedule}")
        if min(self.epochs, self.microbatch, self.accumulation) < 1:
            raise ValueError("epochs, microbatch and accumulation must be positive")
        if not 0 <= self.warmup_fraction < 1 or self.lr <= 0 or self.clip_norm <= 0:
            raise ValueError("Invalid warmup fraction, learning rate or clipping threshold")

    def depth(self, epoch):
        """Training depth for a zero-based epoch."""
        return 1 if self.schedule == "fixed1" or (self.schedule == "curriculum" and epoch < 2) else 2


def _lr_multiplier(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return (1.0 + math.cos(math.pi * min(progress, 1.0))) / 2.0


def _train_step(model, optimizer, scheduler, sequences, indices, config, depth, pad_id, device, *, teacher=None,
                temperature=2.0, weight=0.5):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    samples = [sequences[i] for i in indices]
    targets = sum(len(seq) - 1 for seq in samples)
    loss_sum = torch.zeros((), device=device)
    kl_sum = torch.zeros((), device=device) if teacher is not None else None
    lr = optimizer.param_groups[0]["lr"]
    for offset in range(0, len(samples), config.microbatch):
        batch = samples[offset:offset + config.microbatch]
        inputs = pad_sequence(batch, batch_first=True, padding_value=pad_id).to(device)
        # Build labels independently of PAD's numeric ID. Some tokenizers alias special tokens.
        labels = pad_sequence(batch, batch_first=True, padding_value=-100).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config.bf16):
            logits = model(inputs, k=depth, use_cache=False, attention_mask=labels.ne(-100)).logits
        summed, _ = causal_loss_sum(logits, labels)
        objective = summed / targets
        if teacher is not None:
            teacher_batch = [teacher[i] for i in indices[offset:offset + len(batch)]]
            full_logits = torch.from_numpy(np.concatenate(teacher_batch)).to(device)
            lengths = [len(seq) - 2 for seq in batch]
            divergence = kd_loss_sum(logits, lengths, full_logits, temperature)
            objective = (1 - weight) * objective + weight * temperature**2 * divergence / (targets - len(samples))
            kl_sum += divergence.detach()
        objective.backward()
        loss_sum += summed.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    record = {} if teacher is None else {"residue_kl_sum": kl_sum.item(),
        "objective_mean": (1-weight)*loss_sum.item()/targets + weight*temperature**2*kl_sum.item()/(targets-len(samples))}
    result = {**record,
        "k_train": depth, "learning_rate": lr, "sequences": len(samples),
        "residue_tokens": targets - len(samples), "target_tokens": targets,
        "loss_sum": loss_sum.item(), "step_seconds": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    if _EXTERNAL_BOARD is not None and not _MANAGED_RUN:
        from progen_loop.loss_board import log_step
        _EXTERNAL_BOARD["step"] += 1
        log_step(_EXTERNAL_BOARD["writer"], {**result, "global_step": _EXTERNAL_BOARD["step"]})
        if _EXTERNAL_BOARD["step"] % 10 == 0:
            _sync_external_validations(_EXTERNAL_BOARD)
    return result


def _rewind_log(log_path, global_step):
    """Remove steps beyond the checkpoint, including an interrupted final write."""
    global _EXTERNAL_BOARD
    log_path = Path(log_path)
    if log_path.exists():
        with log_path.open("rb+") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n") or json.loads(line)["global_step"] > global_step:
                    stream.truncate(offset)
                    break
    if not _MANAGED_RUN:
        _close_external_board()
        try:
            from progen_loop.loss_board import open_writer, resolve_log_dir
            run_dir = log_path.parent
            tb_dir, _, _ = resolve_log_dir(run_dir)
            has_prior_events = tb_dir.is_dir() and any(tb_dir.glob("events.out.tfevents.*"))
            resume_step = int(global_step) if (global_step > 0 or has_prior_events) else None
            writer = open_writer(run_dir, resume_step=resume_step)
            print(writer.banner(), flush=True)
            _EXTERNAL_BOARD = {
                "writer": writer,
                "step": int(global_step),
                "run_dir": run_dir,
                "val_steps": set(),
            }
            _sync_external_validations(_EXTERNAL_BOARD)
        except ModuleNotFoundError:
            _EXTERNAL_BOARD = None


def train(model_factory, sequences, *, config, run_dir, run_key, device, pad_id,
          resume_from=None, stop_after_steps=None, teacher=None, temperature=2.0, weight=0.5,
          tensorboard_logdir=None, tensorboard_run=None):
    """Return completion status, global step, and the path to the last checkpoint.

    model_factory() constructs the model after seeding. sequences contains CPU
    token IDs including BOS/EOS. run_key identifies the frozen model, tokenizer
    and ordered data manifest. stop_after_steps is an absolute optimizer step.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".training.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run directory already in use: {run_dir}") from error
        return _run(model_factory, sequences, config, run_dir, run_key, torch.device(device),
                    pad_id, resume_from, stop_after_steps, teacher, temperature, weight,
                    tensorboard_logdir, tensorboard_run)


def _run(model_factory, sequences, config, run_dir, run_key, device, pad_id, resume_from, stop_after_steps,
         teacher, temperature, weight, tensorboard_logdir, tensorboard_run):
    global _MANAGED_RUN
    _close_external_board()
    previous_managed = _MANAGED_RUN
    _MANAGED_RUN = True
    try:
        return _run_impl(model_factory, sequences, config, run_dir, run_key, device, pad_id, resume_from,
                         stop_after_steps, teacher, temperature, weight, tensorboard_logdir, tensorboard_run)
    finally:
        _MANAGED_RUN = previous_managed


def _run_impl(model_factory, sequences, config, run_dir, run_key, device, pad_id, resume_from, stop_after_steps,
              teacher, temperature, weight, tensorboard_logdir, tensorboard_run):
    sequences = [torch.as_tensor(seq, dtype=torch.long, device="cpu") for seq in sequences]
    if not sequences or any(seq.ndim != 1 or len(seq) < 3 for seq in sequences):
        raise ValueError("Each sequence needs BOS, at least one residue and EOS")
    if not run_key or (stop_after_steps is not None and stop_after_steps < 1):
        raise ValueError("A run key and a positive stop step are required")
    identity = {"base_and_data": run_key, "training": asdict(config), "pad_id": pad_id}
    if config.segment_size is None:
        del identity["training"]["segment_size"]  # Preserve historical CE checkpoint identities.
    if teacher is not None:
        if not 0 < weight <= 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid distillation weight or softmax temperature")
        identity["distillation"] = {"cache_sha256": teacher.identity, "temperature": temperature, "weight": weight}
    identity_path = run_dir / "run.json"
    if identity_path.is_file() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Run directory belongs to a different dataset, model or configuration")
    if config.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected CUDA device does not support BF16")
    log_path = run_dir / "steps.jsonl"
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    if resume_from is None and (log_path.exists() or any(checkpoints.glob("*.pt"))):
        raise FileExistsError(f"Select a new run directory or resume a checkpoint in {run_dir}")

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = model_factory().to(device=device, dtype=torch.float32).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    effective_batch = config.microbatch * config.accumulation
    segment_size = config.segment_size or len(sequences)
    if len(sequences) % segment_size:
        raise ValueError("Training segments must partition the shuffled pass equally")
    segments_per_epoch = len(sequences) // segment_size
    steps_per_epoch = segments_per_epoch * math.ceil(segment_size / effective_batch)
    total = config.epochs * steps_per_epoch
    warmup = math.ceil(config.warmup_fraction * total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _lr_multiplier(step, warmup, total))
    sampler = torch.Generator().manual_seed(config.seed)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    components = dict(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, run_key=key)
    cursor = TrainingCursor(0, 0, 0, torch.randperm(len(sequences), generator=sampler))
    last_checkpoint = None
    if resume_from is not None:
        cursor = restore_checkpoint(resume_from, **components)
        if len(cursor.order) != len(sequences):
            raise ValueError("Resume checkpoint sample count differs")
        last_checkpoint = Path(resume_from)
        _rewind_log(log_path, cursor.global_step)
    if not identity_path.exists():
        temporary = identity_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2) + "\n")
        temporary.replace(identity_path)

    from progen_loop.loss_board import log_step, open_writer, resolve_log_dir
    tb_dir, _, _ = resolve_log_dir(run_dir, logdir=tensorboard_logdir, run_name=tensorboard_run)
    has_prior_events = tb_dir.is_dir() and any(tb_dir.glob("events.out.tfevents.*"))
    resume_step = cursor.global_step if (resume_from is not None or has_prior_events) else None

    with open_writer(
        run_dir,
        resume_step=resume_step,
        logdir=tensorboard_logdir,
        run_name=tensorboard_run,
    ) as writer, log_path.open("a", buffering=1) as log:
        print(writer.banner(), flush=True)
        while cursor.global_step < total and (stop_after_steps is None or cursor.global_step < stop_after_steps):
            if cursor.next_sample == len(sequences):
                cursor.epoch += 1
                cursor.next_sample = 0
                cursor.order = torch.randperm(len(sequences), generator=sampler)
                if config.schedule == "curriculum" and cursor.epoch == 2:
                    # epoch-02.pt holds the pre-switch state. Save the next epoch order as well.
                    save_checkpoint(checkpoints / "switch-after.pt", cursor=cursor, **components)
            segment = cursor.next_sample // segment_size
            segment_end = (segment + 1) * segment_size
            indices = cursor.order[cursor.next_sample:min(cursor.next_sample + effective_batch, segment_end)].tolist()
            record = _train_step(model, optimizer, scheduler, sequences, indices, config,
                                 config.depth(cursor.epoch), pad_id, device, teacher=teacher,
                                 temperature=temperature, weight=weight)
            cursor.global_step += 1
            cursor.next_sample += len(indices)
            record.update(epoch=cursor.epoch + 1, global_step=cursor.global_step, next_sample=cursor.next_sample)
            if config.segment_size is not None:
                record["segment"] = cursor.epoch * segments_per_epoch + segment + 1
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log_step(writer, record)
            if cursor.next_sample == segment_end:
                snapshot = cursor.epoch * segments_per_epoch + segment + 1
                last_checkpoint = checkpoints / f"epoch-{snapshot:02d}.pt"
                save_checkpoint(last_checkpoint, cursor=cursor, **components)
                writer.flush()
            elif cursor.global_step == stop_after_steps:
                last_checkpoint = checkpoints / "interrupted.pt"
                save_checkpoint(last_checkpoint, cursor=cursor, **components)
                writer.flush()
        tb_meta = {
            "tensorboard_run": writer.run_name,
            "tensorboard_logdir": str(writer.unified_root),
            "tensorboard_dir": str(writer.log_dir),
        }
    return {"completed": cursor.global_step == total, "global_step": cursor.global_step,
            "checkpoint": str(last_checkpoint), **tb_meta}
