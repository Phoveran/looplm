"""Tests for unified TensorBoard logging, resume deduplication, and historical backfill."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from progen_loop import loss_board
from progen_loop.training import TrainingConfig, train

DATA = [[3, 5, 4], [3, 7, 12, 4], [3, 6, 10, 11, 4], [3, 15, 4], [3, 8, 7, 4]]


class TinyFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Embedding(16, 16)
        self.projection.requires_grad_(False)
        self.delta = nn.Parameter(torch.randn(16, 16) / 10)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, ids, *, k, use_cache, attention_mask):
        logits = self.projection(ids) + self.delta[ids]
        return SimpleNamespace(logits=logits if k == 1 else logits * (1 + self.beta))


def _read_scalars(tb_dir, tag):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    return [(e.step, e.value) for e in ea.Scalars(tag)]


def test_canonical_run_names():
    root = loss_board.ROOT / "runs"
    assert loss_board.canonical_run_name(root / "fixed1" / "42") == "v01/fixed1/seed42"
    assert loss_board.canonical_run_name(root / "curriculum" / "44") == "v01/curriculum/seed44"
    assert (
        loss_board.canonical_run_name(root / "improve-v03" / "students" / "expanded-kd-wide" / "fixed2" / "42")
        == "v03/expanded-kd-wide-fixed2/seed42"
    )
    assert (
        loss_board.canonical_run_name(root / "improve-v04" / "screen" / "runs" / "frozen-kd-w2-k4")
        == "v04/screen/frozen-kd-w2-k4/seed42"
    )
    assert (
        loss_board.canonical_run_name(root / "improve-v04" / "scale" / "runs" / "A-expanded-kd-s42")
        == "v04/scale/A-expanded-kd/seed42"
    )
    assert (
        loss_board.canonical_run_name(root / "improve-v04" / "scale" / "review" / "runs" / "B-expanded-kd-k2-s44")
        == "v04/review/B-expanded-kd-k2/seed44"
    )
    assert loss_board.canonical_run_name(root / "v05" / "w4-k2" / "42") == "v05/w4-k2/seed42"


def test_resolve_log_dir_modes(tmp_path, monkeypatch):
    monkeypatch.delenv(loss_board.ENV_LOGDIR, raising=False)
    tb_dir, run_name, unified = loss_board.resolve_log_dir(tmp_path / "external_run")
    assert tb_dir == tmp_path / "external_run" / "tensorboard"
    assert run_name == "external_run"

    proj_run = loss_board.ROOT / "runs" / "fixed1" / "42"
    tb_dir, run_name, unified = loss_board.resolve_log_dir(proj_run)
    assert unified == loss_board.DEFAULT_LOGDIR
    assert run_name == "v01/fixed1/seed42"
    assert tb_dir == loss_board.DEFAULT_LOGDIR / "v01/fixed1/seed42"

    override = tmp_path / "custom_tb"
    monkeypatch.setenv(loss_board.ENV_LOGDIR, str(override))
    tb_dir, run_name, unified = loss_board.resolve_log_dir(proj_run)
    assert unified == override
    assert tb_dir == override / "v01/fixed1/seed42"


def test_short_run_resume_dedup_and_validation(tmp_path):
    pytest.importorskip("tensorboard")
    tb_root = tmp_path / "unified_tb"
    run_dir = tmp_path / "run_demo"
    common = dict(
        config=TrainingConfig(schedule="fixed2", epochs=3, microbatch=1, accumulation=2, bf16=False),
        run_key="tb-resume-test",
        pad_id=0,
        device="cpu",
        tensorboard_logdir=tb_root,
        tensorboard_run="test/short-resume/seed42",
    )

    # 1. Short run: stop at step 5 (creates interrupted.pt at step 5)
    first = train(TinyFixture, DATA, run_dir=run_dir, stop_after_steps=5, **common)
    assert first["global_step"] == 5
    assert first["tensorboard_run"] == "test/short-resume/seed42"
    tb_dir = Path(first["tensorboard_dir"])
    assert tb_dir == tb_root / "test/short-resume/seed42"

    # Log a validation point at step 3 before resuming
    loss_board.log_validation(
        run_dir,
        step=3,
        residue_nll=2.40,
        loss_with_eos=2.45,
        logdir=tb_root,
        run_name="test/short-resume/seed42",
    )

    # Simulate 2 post-checkpoint rolled-back steps (6, 7) written before a crash
    with loss_board.open_writer(run_dir, logdir=tb_root, run_name="test/short-resume/seed42") as extra_w:
        loss_board.log_step(extra_w, {"global_step": 6, "loss_sum": 99.0, "target_tokens": 10})
        loss_board.log_step(extra_w, {"global_step": 7, "loss_sum": 99.0, "target_tokens": 10})
    with (run_dir / "steps.jsonl").open("a") as f:
        f.write('{"global_step": 6, "loss_sum": 99.0, "target_tokens": 10}\n{"global_')

    # 2. Resume from step 5 checkpoint to completion (step 9)
    resumed = train(TinyFixture, DATA, run_dir=run_dir, resume_from=first["checkpoint"], **common)
    assert resumed["completed"] and resumed["global_step"] == 9

    # Log final validation point at step 9
    loss_board.log_validation(
        run_dir,
        step=9,
        residue_nll=2.30,
        loss_with_eos=2.34,
        logdir=tb_root,
        run_name="test/short-resume/seed42",
    )

    ce_points = _read_scalars(tb_dir, "train/cross_entropy")
    obj_points = _read_scalars(tb_dir, "train/objective")
    val_nll = _read_scalars(tb_dir, "val/residue_nll")
    val_ppl = _read_scalars(tb_dir, "val/residue_ppl")

    steps = [s for s, _ in ce_points]
    assert steps == list(range(1, 10)), f"Duplicate or missing steps: {steps}"
    assert [s for s, _ in obj_points] == list(range(1, 10))
    # Ensure step 6 came from the real resumed run, not the simulated 9.9 crash loss
    assert ce_points[5][1] < 9.0
    assert val_nll == [(3, pytest.approx(2.40, rel=1e-5)), (9, pytest.approx(2.30, rel=1e-5))]
    assert val_ppl == [
        (3, pytest.approx(math.exp(2.40), rel=1e-5)),
        (9, pytest.approx(math.exp(2.30), rel=1e-5)),
    ]


def test_backfill_and_sync(tmp_path):
    pytest.importorskip("tensorboard")
    src = tmp_path / "src_runs"
    dst = tmp_path / "tb_out"
    run_a = src / "expA" / "42"
    run_a.mkdir(parents=True)
    rows = [
        {"global_step": 1, "loss_sum": 25.0, "target_tokens": 10, "objective_mean": 2.4, "learning_rate": 1e-4},
        {"global_step": 2, "loss_sum": 23.0, "target_tokens": 10, "objective_mean": 2.2, "learning_rate": 1e-4},
    ]
    (run_a / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (run_a / "validation-00002.json").write_text(
        json.dumps({"step": 2, "residue_nll": 2.31, "ppl": math.exp(2.31), "training_nll": 2.35})
    )

    summary = loss_board.backfill_runs(src, dst, overwrite=True, workers=1)
    assert summary["run_count"] == 1
    assert summary["runs"][0]["step_count"] == 2
    assert summary["runs"][0]["validation_points"] == 1
    tb_run_dir = dst / summary["runs"][0]["run_name"]
    assert _read_scalars(tb_run_dir, "train/cross_entropy") == [
        (1, pytest.approx(2.5)),
        (2, pytest.approx(2.3)),
    ]
    assert _read_scalars(tb_run_dir, "train/objective") == [
        (1, pytest.approx(2.4)),
        (2, pytest.approx(2.2)),
    ]
    assert _read_scalars(tb_run_dir, "val/residue_nll") == [(2, pytest.approx(2.31))]

    # Cross-node / out-of-NFS sync test
    mirror = tmp_path / "mirror_tb" / "expA" / "42"
    copied = loss_board.sync_to_logdir(tb_run_dir, mirror)
    assert copied >= 1
    assert _read_scalars(mirror, "train/cross_entropy") == [
        (1, pytest.approx(2.5)),
        (2, pytest.approx(2.3)),
    ]
    assert loss_board.sync_to_logdir(tb_run_dir, mirror) == 0


def test_external_v04_style_hook_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("tensorboard")
    from progen_loop.training import _close_external_board, _rewind_log, _train_step

    tb_root = tmp_path / "unified_tb"
    monkeypatch.setenv(loss_board.ENV_LOGDIR, str(tb_root))
    run_dir = tmp_path / "v04_like_run"
    run_dir.mkdir()
    log_path = run_dir / "steps.jsonl"
    seqs = [torch.tensor(row, dtype=torch.long) for row in DATA]
    cfg = TrainingConfig(schedule="fixed2", microbatch=2, accumulation=2, bf16=False)

    torch.manual_seed(42)
    model = TinyFixture()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    # First session: 4 steps, then simulate crash after step 2 checkpoint
    _rewind_log(log_path, 0)
    for step in range(1, 5):
        row = _train_step(model, opt, sched, seqs, [0, 1, 2], cfg, 2, 0, torch.device("cpu"))
        log_path.open("a").write(json.dumps({**row, "global_step": step}) + "\n")
    _close_external_board()

    # Resume from step 2 and run steps 3..5 + drop an async validation json at step 5
    _rewind_log(log_path, 2)
    for step in range(3, 6):
        row = _train_step(model, opt, sched, seqs, [0, 1, 2], cfg, 2, 0, torch.device("cpu"))
        log_path.open("a").write(json.dumps({**row, "global_step": step}) + "\n")
    (run_dir / "validation-00005.json").write_text(
        json.dumps({"step": 5, "residue_nll": 2.33, "ppl": math.exp(2.33), "training_nll": 2.37})
    )
    _close_external_board()

    tb_dir, _, _ = loss_board.resolve_log_dir(run_dir)
    ce = _read_scalars(tb_dir, "train/cross_entropy")
    val = _read_scalars(tb_dir, "val/residue_nll")
    assert [s for s, _ in ce] == [1, 2, 3, 4, 5]
    assert val == [(5, pytest.approx(2.33, rel=1e-5))]

