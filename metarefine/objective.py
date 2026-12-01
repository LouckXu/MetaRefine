"""Joint regression and ranking objective on the refinement score scale."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def sample_training_pairs(labels: np.ndarray, completed_updates: int = 0,
                          device: str | torch.device = "cpu") -> tuple[Tensor, Tensor]:
    """65,536 candidates; first <=16,384 valid occurrences; repeated pairs allowed."""
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) < 50 or not np.isfinite(y).all():
        raise ValueError("Pair sampling requires at least 50 finite training labels.")
    rng = np.random.default_rng(620 + completed_updates)
    members = np.arange(len(y), dtype=np.int64)
    i = rng.choice(members, 65536)
    j = rng.choice(members, 65536)
    valid = (i != j) & (np.abs(y[i] - y[j]) >= .25)
    i, j = i[valid][:16384], j[valid][:16384]
    if len(i) < 16:
        raise ValueError("Fewer than 16 valid training pairs; the label scale must support ranking.")
    return torch.as_tensor(i, device=device), torch.as_tensor(j, device=device)


def joint_regression_ranking_loss(predictions: Tensor, labels: Tensor,
                                  corrections: Tensor,
                                  pairs: tuple[Tensor, Tensor]) -> Tensor:
    """Huber/.2 + .05 smooth-absolute + .5 correlation + .05 pair + .005 residual."""
    centered_pred = predictions - predictions.mean()
    centered_label = labels - labels.mean()
    denominator = (centered_pred.square().sum() * centered_label.square().sum()).sqrt().clamp_min(1e-8)
    correlation = (centered_pred * centered_label).sum() / denominator
    i, j = pairs
    target = ((labels[i] - labels[j]) / .5).sigmoid()
    pair_loss = F.binary_cross_entropy_with_logits((predictions[i] - predictions[j]) / .5, target)
    regression = F.huber_loss(predictions, labels, delta=.2) / .2
    smooth_absolute = ((predictions - labels).square() + .02**2).sqrt().mean()
    return (regression + .5 * (1 - correlation) + .05 * smooth_absolute
            + .05 * pair_loss + .005 * corrections.square().mean())
