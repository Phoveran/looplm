"""Isolated optimizer tests. No production manifest or formal run directory is used."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from progen_loop.training import TrainingConfig, _train_step, train


DATA = [[3, 5, 4], [3, 7, 12, 4], [3, 6, 10, 11, 4], [3, 15, 4], [3, 8, 7, 4]]


class Fixture(nn.Module):
    def __init__(self, stochastic=True):
        super().__init__()
        self.projection = nn.Embedding(16, 16)
        self.projection.requires_grad_(False)
        self.delta = nn.Parameter(torch.randn(16, 16) / 10)
        self.beta = nn.Parameter(torch.tensor(0.1))
        self.drop = nn.Dropout(0.2 if stochastic else 0.0)

    def forward(self, ids, *, k, use_cache, attention_mask):
        logits = self.drop(self.projection(ids) + self.delta[ids])
        return SimpleNamespace(logits=logits if k == 1 else logits * (1 + self.beta))


def read_log(path):
    return [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]


def test_schedule_and_initialization(tmp_path):
    runs = []
    for name, depths in (("fixed1", [1] * 10), ("fixed2", [2] * 10), ("curriculum", [1] * 2 + [2] * 8)):
        config = TrainingConfig(schedule=name, bf16=False)
        assert [config.depth(i) for i in range(10)] == depths
        inputs = []
        starts = []

        def factory():
            model = Fixture()
            starts.append(model.delta.detach().clone())
            model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].tolist()))
            return model

        run_dir = tmp_path / name
        train(factory, DATA, config=config, run_dir=run_dir, run_key="synthetic", device="cpu", pad_id=0,
              stop_after_steps=1)
        runs.append((inputs, starts[0]))
    assert runs[0][0] == runs[1][0] == runs[2][0]
    assert torch.equal(runs[0][1], runs[1][1]) and torch.equal(runs[0][1], runs[2][1])


def test_token_weighted_update_matches_independent_logsoftmax():
    torch.manual_seed(3)
    model = Fixture(stochastic=False)
    clone = Fixture(stochastic=False)
    clone.load_state_dict(model.state_dict())
    lr = 0.008
    config = TrainingConfig(schedule="fixed1", microbatch=1, accumulation=8, bf16=False, clip_norm=1e4)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
    seqs = [torch.tensor(row, dtype=torch.long) for row in DATA]
    record = _train_step(model, opt, scheduler, seqs, list(range(len(seqs))), config, 1, 0, torch.device("cpu"))
    independent = []
    for ids in seqs:
        logits = clone(ids[None], k=1, use_cache=False, attention_mask=torch.ones_like(ids[None])).logits[0]
        independent.extend(-F.log_softmax(logits[:-1], dim=-1).gather(-1, ids[1:, None]).flatten())
    losses = torch.stack(independent)
    losses.mean().backward()
    assert record["residue_tokens"] == sum(len(row) - 2 for row in DATA)
    assert record["target_tokens"] == len(losses)
    assert record["loss_sum"] == pytest.approx(losses.sum().item())
    torch.testing.assert_close(model.delta, clone.delta - lr * clone.delta.grad, rtol=1e-6, atol=1e-7)


def test_training_loop_resume(tmp_path):
    common = dict(config=TrainingConfig(schedule="curriculum", epochs=3, microbatch=1, accumulation=2, bf16=False),
                  run_key="synthetic", pad_id=0, device="cpu")
    expected = train(Fixture, DATA, run_dir=tmp_path / "whole", **common)
    split = tmp_path / "split"
    stopped = train(Fixture, DATA, run_dir=split, stop_after_steps=7, **common)
    assert not stopped["completed"]
    # Simulate a later log record whose corresponding optimizer step was not checkpointed.
    with (split / "steps.jsonl").open("a") as log:
        log.write('{"global_step": 8}\n{"global_s')
    result = train(Fixture, DATA, run_dir=split, resume_from=stopped["checkpoint"], **common)
    assert result["completed"] and result["global_step"] == expected["global_step"] == 9
    assert (split / "checkpoints/switch-after.pt").exists()
    before = torch.load(split / "checkpoints/epoch-02.pt", weights_only=True)
    after = torch.load(split / "checkpoints/switch-after.pt", weights_only=True)
    assert before["cursor"]["global_step"] == after["cursor"]["global_step"] == 6
    assert before["cursor"]["next_sample"] == 5 and after["cursor"]["next_sample"] == 0
    for name in before["adapter"]:
        assert torch.equal(before["adapter"][name], after["adapter"][name])
    state = torch.load(result["checkpoint"], weights_only=True)
    expected_state = torch.load(expected["checkpoint"], weights_only=True)
    assert state["cursor"]["next_sample"] == expected_state["cursor"]["next_sample"] == len(DATA)
    for name, parameter in state["adapter"].items():
        assert torch.equal(parameter, expected_state["adapter"][name])
    rows = read_log(split)
    for row, ref in zip(rows, read_log(tmp_path / "whole"), strict=True):
        for key in ("k_train", "learning_rate", "target_tokens", "loss_sum", "global_step", "next_sample"):
            assert row[key] == ref[key]
    assert [row["k_train"] for row in rows] == [1] * 6 + [2] * 3
    assert sum(row["target_tokens"] for row in rows) == 3 * sum(len(row) - 1 for row in DATA)


def test_official_model_one_bf16_step(tmp_path):
    upstream = Path(__file__).resolve().parents[1] / "vendor" / "progen" / "progen2"
    if not torch.cuda.is_available() or not (upstream / "checkpoints/progen2-small/config.json").exists():
        pytest.skip("Integration test requires the reference checkpoint and CUDA")
    sys.path.insert(0, str(upstream))
    from models.progen.modeling_progen import ProGenForCausalLM
    from progen_loop.model import ProGenLoop

    def factory():
        backbone = ProGenForCausalLM.from_pretrained(upstream / "checkpoints/progen2-small", local_files_only=True)
        return ProGenLoop(backbone)

    result = train(factory, DATA, config=TrainingConfig(schedule="fixed2", microbatch=2, accumulation=2),
                   run_dir=tmp_path, run_key="synthetic-smoke", device="cuda", pad_id=0, stop_after_steps=1)
    state = torch.load(result["checkpoint"], weights_only=True)
    assert all(param.dtype == torch.float32 for param in state["adapter"].values())
    assert read_log(tmp_path)[0]["peak_allocated_bytes"] > 0
