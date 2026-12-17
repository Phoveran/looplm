"""Single-GPU adapter checkpoints at completed optimizer-step boundaries."""

import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class TrainingCursor:
    """Zero-based epoch and next sample index in that epoch's saved permutation."""

    epoch: int
    global_step: int
    next_sample: int
    order: torch.Tensor


def _optimizer_names(model, optimizer):
    names = {id(param): name for name, param in model.named_parameters()}
    return [[names[id(param)] for param in group["params"]] for group in optimizer.param_groups]


def _cuda_device(model):
    devices = {p.device for p in model.parameters() if p.is_cuda}
    if len(devices) > 1:
        raise ValueError("This checkpoint format supports a single training GPU")
    return next(iter(devices), None)


def _rng_state(model):
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    device = _cuda_device(model)
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": None if device is None else torch.cuda.get_rng_state(device),
    }


def _validate_cursor(cursor):
    if cursor.epoch < 0 or cursor.global_step < 0:
        raise ValueError("Training epoch and optimizer step must be non-negative")
    if cursor.order.dtype != torch.long or cursor.order.ndim != 1:
        raise ValueError("Expected a one-dimensional integer sample order")
    if not 0 <= cursor.next_sample <= cursor.order.numel():
        raise ValueError("Sample cursor is outside its epoch")


def save_checkpoint(path, *, model, optimizer, scheduler, cursor, sampler, run_key):
    """Save after optimizer.step(), scheduler.step() and zero_grad(set_to_none=True).

    sampler is the CPU torch.Generator used for shuffled sample order. run_key
    identifies the base weights, manifest, seed and training schedule. Across a
    curriculum switch the key identifies the full schedule, including both depths.
    """
    _validate_cursor(cursor)
    if not run_key:
        raise ValueError("A run key identifying the base weights, data and config is required")
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if any(p.grad is not None for p in trainable.values()):
        raise ValueError("Checkpoint after the optimizer step and clearing gradients")
    state = {
        "format_version": 1,
        "run_key": run_key,
        "adapter": {name: p.detach().cpu() for name, p in trainable.items()},
        "optimizer": optimizer.state_dict(),
        "optimizer_names": _optimizer_names(model, optimizer),
        "scheduler": scheduler.state_dict(),
        "cursor": asdict(cursor),
        "sampler": sampler.get_state(),
        "rng": _rng_state(model),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def restore_checkpoint(path, *, model, optimizer, scheduler, sampler, run_key):
    """Restore into fresh objects built with the given run's frozen weights/config.

    Call after construction but before constructing any randomized input for
    the next update. The cursor counts only samples in completed updates.
    """
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["format_version"] != 1 or state["run_key"] != run_key:
        raise ValueError("Checkpoint format or run key does not match")
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != state["adapter"].keys():
        raise ValueError("Checkpoint trainable parameter names differ")
    if state["optimizer_names"] != _optimizer_names(model, optimizer):
        raise ValueError("Optimizer parameter groups or parameter ordering differ")
    for name, p in trainable.items():
        saved = state["adapter"][name]
        if p.shape != saved.shape or p.dtype != saved.dtype:
            raise ValueError(f"Checkpoint parameter shape or dtype differs for {name}")
    cursor = TrainingCursor(**state["cursor"])
    _validate_cursor(cursor)
    device = _cuda_device(model)
    rng = state["rng"]
    if (device is None) != (rng["cuda"] is None):
        raise ValueError("Checkpoint and destination disagree on training with CUDA")

    with torch.no_grad():
        for name, p in trainable.items():
            p.copy_(state["adapter"][name])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    optimizer.zero_grad(set_to_none=True)
    sampler.set_state(state["sampler"])
    random.setstate(rng["python"])
    algorithm, keys, position, has_gauss, cached = rng["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(rng["torch"])
    if device is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)
    return cursor
