"""Exercise real optimizer updates, including lazy AdamW moments at k=2."""

import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from progen_loop.resume import TrainingCursor, restore_checkpoint, save_checkpoint


class TinyAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Embedding(32, 4)
        self.frozen.requires_grad_(False)
        self.delta = nn.Linear(4, 32)
        self.dropout = nn.Dropout(0.2)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, batch, k):
        logits = self.delta(self.dropout(self.frozen(batch)))
        return logits if k == 1 else logits * (1 + self.beta)


def make_run(backend):
    torch.manual_seed(42)
    if backend == "cuda-progen":
        root = Path(__file__).resolve().parents[1]
        upstream = root / "vendor" / "progen" / "progen2"
        if not (upstream / "checkpoints/progen2-small/config.json").is_file() or not torch.cuda.is_available():
            pytest.skip("Reference checkpoint and CUDA are required for this integration test")
        sys.path.insert(0, str(upstream))
        from models.progen.modeling_progen import ProGenForCausalLM
        from progen_loop.model import ProGenLoop

        backbone = ProGenForCausalLM.from_pretrained(upstream / "checkpoints/progen2-small", local_files_only=True)
        model = ProGenLoop(backbone).cuda()
    else:
        model = TinyAdapter()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1 + 0.1 * step))
    return dict(
        model=model.train(), optimizer=optimizer, scheduler=scheduler,
        sampler=torch.Generator().manual_seed(76), run_key="resume-test-fixture-seed42",
    )


def update(run, dataset, cursor):
    model = run["model"]
    optimizer = run["optimizer"]
    if cursor.next_sample == cursor.order.numel():
        cursor.epoch += 1
        cursor.next_sample = 0
        cursor.order = torch.randperm(len(dataset), generator=run["sampler"])
    k = 1 if cursor.epoch < 2 else 2
    lr = optimizer.param_groups[0]["lr"]
    indices = cursor.order[cursor.next_sample:cursor.next_sample + 2]
    # Two microbatches form an optimizer step.
    losses = []
    for idx in indices:
        ids = dataset[idx:idx + 1].to(model.beta.device)
        if isinstance(model, TinyAdapter):
            logits = model(ids, k)
        else:
            logits = model(ids, k=k, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        (loss / len(indices)).backward()
        losses.append(loss.item())
    optimizer.step()
    run["scheduler"].step()
    optimizer.zero_grad(set_to_none=True)
    cursor.global_step += 1
    cursor.next_sample += len(indices)
    return k, indices.tolist(), lr, losses


def snapshot(model):
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


@pytest.mark.parametrize("backend", ["cpu", "cuda-progen"])
def test_curriculum_step_resume(backend, tmp_path):
    run = make_run(backend)
    generator = torch.Generator().manual_seed(62)
    dataset = torch.randint(5, 25, (4, 9), generator=generator)
    cursor = TrainingCursor(0, 0, 0, torch.randperm(len(dataset), generator=run["sampler"]))
    # The fourth optimizer step finishes epoch 2. Restart before the first k=2 update.
    for _ in range(4):
        assert update(run, dataset, cursor)[0] == 1
    assert run["model"].beta not in run["optimizer"].state
    path = tmp_path / "switch.pt"
    save_checkpoint(path, cursor=cursor, **run)
    expected_random = (random.random(), np.random.random(), torch.rand(1).item())
    expected_step = update(run, dataset, cursor)
    assert expected_step[0] == 2
    assert run["model"].beta in run["optimizer"].state
    expected_parameters = snapshot(run["model"])
    del run

    restart = make_run(backend)
    restored = restore_checkpoint(path, **restart)
    assert (restored.epoch, restored.global_step, restored.next_sample) == (1, 4, 4)
    assert restart["model"].beta not in restart["optimizer"].state
    assert expected_random == (random.random(), np.random.random(), torch.rand(1).item())
    assert update(restart, dataset, restored) == expected_step
    for name, param in snapshot(restart["model"]).items():
        torch.testing.assert_close(param, expected_parameters[name], rtol=0, atol=0)

    # A post-switch checkpoint resumes in the middle of the same permutation.
    save_checkpoint(path, cursor=restored, **restart)
    expected_step = update(restart, dataset, restored)
    expected_parameters = snapshot(restart["model"])
    del restart
    restart = make_run(backend)
    restored = restore_checkpoint(path, **restart)
    assert restart["model"].beta in restart["optimizer"].state
    assert update(restart, dataset, restored) == expected_step
    for name, param in snapshot(restart["model"]).items():
        torch.testing.assert_close(param, expected_parameters[name], rtol=0, atol=0)


def test_reject_partial_update_and_unrelated_run(tmp_path):
    run = make_run("cpu")
    cursor = TrainingCursor(0, 0, 0, torch.arange(2))
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, cursor=cursor, **run)
    saved = path.read_bytes()
    run["model"].beta.backward()
    with pytest.raises(ValueError, match="clearing gradients"):
        save_checkpoint(path, cursor=cursor, **run)
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="run key"):
        restore_checkpoint(path, **{**run, "run_key": "other-run"})
