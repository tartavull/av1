from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RunningMetrics:
    digit_correct: int = 0
    digit_total: int = 0
    sequence_correct: int = 0
    sequence_total: int = 0
    nll_sum: float = 0.0
    nll_count: int = 0


def update_running_metrics(
    running: RunningMetrics,
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="mean",
    )

    with torch.no_grad():
        predictions = logits.argmax(dim=-1)
        running.digit_correct += int(predictions.eq(targets).sum().item())
        running.digit_total += int(targets.numel())

        sequence_matches = predictions.eq(targets).all(dim=1)
        running.sequence_correct += int(sequence_matches.sum().item())
        running.sequence_total += int(targets.shape[0])

        nll_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        running.nll_sum += float(nll_sum.item())
        running.nll_count += int(targets.numel())

    return loss


def finalize_running_metrics(running: RunningMetrics) -> dict:
    digit_acc = running.digit_correct / max(1, running.digit_total)
    sequence_acc = running.sequence_correct / max(1, running.sequence_total)
    nll = running.nll_sum / max(1, running.nll_count)

    return {
        "digit_acc": digit_acc,
        "sequence_acc": sequence_acc,
        "nll": nll,
    }
