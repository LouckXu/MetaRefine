"""Train only the MetaRefine residual heads from frozen, cached features."""

import random

import numpy as np
import torch

from .model import UnboundedResidualHead, MetaRefine, joint_input
from .objective import joint_regression_ranking_loss, sample_training_pairs


def fit_refinement(visual_features: np.ndarray, original_hw: np.ndarray,
                   original_scores: np.ndarray, labels: np.ndarray, *,
                   score_scale: float = 1.0, score_offset: float = 0.0,
                   seeds: tuple[int, ...] = (42, 17, 2026), updates: int = 85,
                   device: str | torch.device = "cpu") -> MetaRefine:
    """Fit on TRAINING arrays only and return the final heads in evaluation mode.

    All regression/correlation terms use the full training batch. This function
    has no validation/test input and does not select checkpoints using them.
    Supply CPU NumPy arrays. For cached tensors, use detach().cpu().numpy().
    The default recipe matches the manuscript; overrides are for explicit
    controlled studies or small execution checks, not reported-result claims.
    """
    if not seeds or len(set(seeds)) != len(seeds) or updates < 1:
        raise ValueError("Use distinct initialization seeds and positive updates.")
    raw = joint_input(visual_features, original_hw, original_scores,
                      score_scale=score_scale, score_offset=score_offset)
    labels = np.asarray(labels)
    if labels.shape != (len(raw),) or not np.isfinite(labels).all():
        raise ValueError("Expected one finite training label per image.")
    y_array = (score_scale * labels + score_offset).astype(np.float32)
    base_array = (score_scale * np.asarray(original_scores) + score_offset).astype(np.float32)
    model = MetaRefine(raw.shape[1], len(seeds), score_scale=score_scale, score_offset=score_offset)
    model.normalization.fit(raw)
    model.to(device)
    x = model.normalization(torch.from_numpy(raw).to(device))
    y = torch.from_numpy(y_array).to(device)
    base = torch.from_numpy(base_array).to(device)
    for index, seed in enumerate(seeds):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        head = UnboundedResidualHead(raw.shape[1]).to(device)
        model.heads[index] = head
        # Check initial identity while preserving the training-mode dropout draw.
        with torch.no_grad():
            assert torch.count_nonzero(head(x[:8])).item() == 0
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.02)
        pairs = sample_training_pairs(y_array, device=device)
        for completed_updates in range(updates):
            if completed_updates and completed_updates % 20 == 0:
                pairs = sample_training_pairs(y_array, completed_updates, device=device)
            head.train()
            delta = head(x)
            loss = joint_regression_ranking_loss(base + delta, y, delta, pairs)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite refinement training objective.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
    return model.eval()
