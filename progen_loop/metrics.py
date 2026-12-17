"""Next-token metrics for complete, right-padded protein sequences."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


def _shifted_scores(logits, labels):
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or labels.shape[1] < 2:
        raise ValueError("Expected logits [B,L,V] and matching labels [B,L] with L >= 2")
    return logits[:, :-1], labels[:, 1:]


def causal_loss_sum(logits, labels):
    """Return differentiable FP32 training loss sum and count (residues plus EOS).

    Divide the accumulated sum by the total target count across microbatches.
    Labels have the same token positions as the input, with padding set to -100.
    """
    scores, targets = _shifted_scores(logits, labels)
    loss_sum = F.cross_entropy(
        scores.reshape(-1, scores.size(-1)).float(),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss_sum, targets.ne(-100).sum()


@dataclass
class CausalTokenMetrics:
    token_nll: torch.Tensor
    residue_mask: torch.Tensor
    eos_mask: torch.Tensor
    correct: torch.Tensor

    @property
    def loss_sum(self):
        return self.token_nll.sum()

    @property
    def target_count(self):
        return (self.residue_mask | self.eos_mask).sum()

    @property
    def training_loss(self):
        count = self.target_count
        if count.item() == 0:
            raise ValueError("Training loss requires at least one target")
        return self.loss_sum / count

    @property
    def residue_counts(self):
        return self.residue_mask.sum(dim=1)

    @property
    def residue_loss_sums(self):
        """One sum per sequence for accession- or cluster-level aggregation."""
        return (self.token_nll * self.residue_mask).sum(dim=1, dtype=torch.float64)


def causal_token_metrics(logits, labels, *, eos_id):
    """Score each residue and EOS from its preceding token.

    Each unpadded input is [BOS, residues..., EOS]. Either BOS or -100 may
    occupy the first label position. Padding labels must be -100.
    """
    scores, targets = _shifted_scores(logits, labels)
    token_nll = F.cross_entropy(
        scores.reshape(-1, scores.size(-1)).float(),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)
    eos_mask = targets.eq(eos_id)
    residue_mask = targets.ne(-100) & ~eos_mask
    return CausalTokenMetrics(token_nll, residue_mask, eos_mask, scores.argmax(-1).eq(targets))


def _mean(total, count):
    return total / count if count else None


def _perplexity(nll):
    if nll is None:
        return None
    try:
        return math.exp(nll)
    except OverflowError:
        return math.inf


class EvaluationTotals:
    """Token-weighted sums across batches with different sizes and padding."""

    length_ranges = ((50, 150), (151, 300), (301, 512))

    def __init__(self):
        self.residue_nll_sum = 0.0
        self.residue_count = 0
        self.eos_nll_sum = 0.0
        self.eos_count = 0
        self.correct_residues = 0
        self.length_sums = [0.0] * len(self.length_ranges)
        self.length_counts = [0] * len(self.length_ranges)
        self.position_sums = torch.zeros(0, dtype=torch.float64)
        self.position_counts = torch.zeros(0, dtype=torch.int64)

    @torch.no_grad()
    def update(self, batch):
        nll = batch.token_nll.detach().to(device="cpu", dtype=torch.float64)
        residues = batch.residue_mask.cpu()
        eos = batch.eos_mask.cpu()
        lengths = residues.sum(dim=1)
        residue_losses = nll * residues
        per_sequence_sum = residue_losses.sum(dim=1)
        self.residue_nll_sum += per_sequence_sum.sum().item()
        self.residue_count += lengths.sum().item()
        self.eos_nll_sum += nll[eos].sum().item()
        self.eos_count += eos.sum().item()
        self.correct_residues += (batch.correct.cpu() & residues).sum().item()

        for index, (low, high) in enumerate(self.length_ranges):
            selected = (lengths >= low) & (lengths <= high)
            self.length_sums[index] += per_sequence_sum[selected].sum().item()
            self.length_counts[index] += lengths[selected].sum().item()

        width = nll.shape[1]
        extra = width - len(self.position_sums)
        if extra > 0:
            self.position_sums = F.pad(self.position_sums, (0, extra))
            self.position_counts = F.pad(self.position_counts, (0, extra))
        self.position_sums[:width] += residue_losses.sum(dim=0)
        self.position_counts[:width] += residues.sum(dim=0)

    def summary(self):
        nll = _mean(self.residue_nll_sum, self.residue_count)
        return {
            "residue_tokens": self.residue_count,
            "residue_nll": nll,
            "ppl": _perplexity(nll),
            "top1_accuracy": _mean(self.correct_residues, self.residue_count),
            "eos_tokens": self.eos_count,
            "eos_nll": _mean(self.eos_nll_sum, self.eos_count),
            "training_tokens": self.residue_count + self.eos_count,
            "training_nll": _mean(
                self.residue_nll_sum + self.eos_nll_sum, self.residue_count + self.eos_count
            ),
            "by_length": {
                f"{low}-{high}": {"tokens": count, "nll": _mean(total, count)}
                for (low, high), count, total in zip(
                    self.length_ranges, self.length_counts, self.length_sums
                )
            },
            "by_residue_position": {
                index: {"tokens": count, "nll": total / count}
                for index, (total, count) in enumerate(
                    zip(self.position_sums.tolist(), self.position_counts.tolist()), start=1
                )
                if count
            },
        }
