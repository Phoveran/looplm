import math

import pytest
import torch

from progen_loop.metrics import EvaluationTotals, causal_loss_sum, causal_token_metrics


def test_variable_length_against_independent_log_softmax():
    # BOS A C EOS PAD and BOS D EOS PAD PAD. The last sequence uses a masked BOS.
    labels = torch.tensor([[0, 1, 2, 4, -100], [-100, 3, 4, -100, -100]])
    raw = torch.randn(2, 5, 5, generator=torch.Generator().manual_seed(42))
    logits = raw.bfloat16().requires_grad_()
    lp = logits.detach().double().log_softmax(-1)
    residues = [-lp[0, 0, 1].item(), -lp[0, 1, 2].item(), -lp[1, 0, 3].item()]
    ends = [-lp[0, 2, 4].item(), -lp[1, 1, 4].item()]
    expected_accuracy = sum([
        lp[0, 0].argmax().item() == 1,
        lp[0, 1].argmax().item() == 2,
        lp[1, 0].argmax().item() == 3,
    ]) / 3

    batch = causal_token_metrics(logits, labels, eos_id=4)
    loss_sum, count = causal_loss_sum(logits, labels)
    assert loss_sum.dtype == batch.training_loss.dtype == torch.float32
    assert loss_sum.item() == pytest.approx(sum(residues + ends))
    assert count.item() == batch.target_count.item() == 5
    assert batch.training_loss.item() == pytest.approx(sum(residues + ends) / 5)
    batch.training_loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, 3:]) == 0
    assert torch.count_nonzero(logits.grad[1, 2:]) == 0
    assert batch.residue_counts.tolist() == [2, 1]
    assert batch.residue_loss_sums.tolist() == pytest.approx([sum(residues[:2]), residues[2]])

    # Two differently padded batches must aggregate to the same corpus result.
    combined, separate = EvaluationTotals(), EvaluationTotals()
    combined.update(batch)
    for index, length in [(0, 4), (1, 3)]:
        separate.update(causal_token_metrics(
            logits[index:index + 1, :length], labels[index:index + 1, :length], eos_id=4
        ))
    result = separate.summary()
    assert combined.summary() == result
    assert result["residue_tokens"] == 3
    assert result["eos_tokens"] == 2
    assert result["residue_nll"] == pytest.approx(sum(residues) / 3)
    assert result["eos_nll"] == pytest.approx(sum(ends) / 2)
    assert result["top1_accuracy"] == expected_accuracy
    assert result["ppl"] == pytest.approx(math.exp(sum(residues) / 3))
    assert result["by_residue_position"][1]["nll"] == pytest.approx((residues[0] + residues[2]) / 2)
    assert result["by_residue_position"][2]["nll"] == pytest.approx(residues[1])
    assert set(result["by_residue_position"]) == {1, 2}


def test_length_bins_include_both_endpoints_and_use_residue_counts():
    lengths = [50, 150, 151, 300, 301, 512]
    labels = torch.full((len(lengths), 514), -100)
    for index, length in enumerate(lengths):
        labels[index, 0] = 0
        labels[index, 1:length + 1] = 1
        labels[index, length + 1] = 2
    metrics = EvaluationTotals()
    metrics.update(causal_token_metrics(torch.zeros(*labels.shape, 3), labels, eos_id=2))
    results = metrics.summary()
    for key, expected_count in [("50-150", 200), ("151-300", 451), ("301-512", 813)]:
        assert results["by_length"][key]["tokens"] == expected_count
        assert results["by_length"][key]["nll"] == pytest.approx(math.log(3))
    assert results["by_residue_position"][512]["tokens"] == 1
    assert 513 not in results["by_residue_position"]


def test_empty_totals_keep_missing_metrics_explicit():
    metrics = EvaluationTotals()
    batch = causal_token_metrics(torch.zeros(1, 3, 3), torch.full((1, 3), -100), eos_id=2)
    metrics.update(batch)
    assert metrics.summary()["residue_nll"] is None
    assert metrics.summary()["ppl"] is None
    with pytest.raises(ValueError, match="at least one target"):
        _ = batch.training_loss
