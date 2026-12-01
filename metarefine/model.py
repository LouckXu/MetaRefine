"""Multi-level aggregation, geometric context, and unbounded residual refinement.

Inputs are obtained from one unchanged forward of a frozen assessment model.
Model-specific feature extraction and original scoring are caller responsibilities.
"""

from collections.abc import Sequence
from os import PathLike

import numpy as np
import torch
from torch import Tensor, nn


def spatial_average_pool(feature_map: Tensor) -> Tensor:
    """Pool [N, C, H, W] to [N, C] without learned parameters."""
    if feature_map.ndim != 4:
        raise ValueError("Expected a feature map of shape [N, C, H, W].")
    return feature_map.mean(dim=(2, 3))


def token_average_pool(tokens: Tensor, *, prefix_tokens: int = 0) -> Tensor:
    """Pool [N, L, C]; explicitly specify any excluded prefix tokens.

    A class-token vector can separately be passed to aggregate_visual_features.
    Token selection, frozen normalization/projection, and view aggregation must
    follow the chosen assessment model's feature-extraction specification.
    """
    if tokens.ndim != 3 or not 0 <= prefix_tokens < tokens.shape[1]:
        raise ValueError("Expected [N, L, C] and a valid prefix-token count.")
    return tokens[:, prefix_tokens:].mean(dim=1)


def aggregate_visual_features(final_representation: Tensor,
                              intermediate_vectors: Sequence[Tensor]) -> Tensor:
    """v = Concat(v_out, pi_1(h_1), ...), preserving the supplied order."""
    vectors = [final_representation, *intermediate_vectors]
    if any(v.ndim != 2 for v in vectors):
        raise ValueError("Supply pooled image-level vectors of shape [N, C].")
    if any(v.shape[0] != vectors[0].shape[0] for v in vectors):
        raise ValueError("All representations must describe the same images.")
    return torch.cat(vectors, dim=1)


def geometric_context(original_hw: np.ndarray) -> np.ndarray:
    """m = [log(H W), log(W/H)] from image sizes BEFORE preprocessing."""
    hw = np.asarray(original_hw, dtype=np.float64)
    if hw.ndim != 2 or hw.shape[1] != 2 or not np.isfinite(hw).all() or (hw <= 0).any():
        raise ValueError("original_hw must contain finite positive [height, width] rows.")
    return np.stack([np.log(hw[:, 0] * hw[:, 1]), np.log(hw[:, 1] / hw[:, 0])], axis=1)


def joint_input(visual_features: np.ndarray, original_hw: np.ndarray,
                original_scores: np.ndarray, *, score_scale: float = 1.0,
                score_offset: float = 0.0) -> np.ndarray:
    """u = Concat(v, m, q0); q0 = a*s0+b. Return FP32 cached inputs.

    a and b are fixed score conventions, never fitted to evaluation labels.
    Original score dtype is retained during the affine map before concatenation.
    """
    if not np.isfinite([score_scale, score_offset]).all() or score_scale <= 0:
        raise ValueError("The fixed score map requires finite a > 0 and finite b.")
    v, s0 = np.asarray(visual_features, dtype=np.float32), np.asarray(original_scores)
    m = geometric_context(original_hw)
    if v.ndim != 2 or s0.shape != (len(v),) or len(m) != len(v):
        raise ValueError("Expected features [N, C], original_hw [N, 2], scores [N].")
    q0 = score_scale * s0 + score_offset
    u = np.concatenate([v, m, q0[:, None]], axis=1).astype(np.float32)
    if not np.isfinite(u).all():
        raise ValueError("Joint inputs must be finite.")
    return u


class TrainInputNormalization(nn.Module):
    """Train-only FP64 moments; FP32 statistics; std floor .01; clip [-10,10]."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("std", torch.ones(input_dim, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, training_joint_inputs: np.ndarray) -> None:
        x = np.asarray(training_joint_inputs, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.mean.numel() or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Training inputs must be a nonempty finite [N, D] array.")
        total = np.zeros(x.shape[1], dtype=np.float64)
        squares = total.copy()
        for begin in range(0, len(x), 512):
            chunk = x[begin:begin + 512].astype(np.float64)
            total += chunk.sum(axis=0)
            squares += (chunk * chunk).sum(axis=0)
        mean = total / len(x)
        std = np.sqrt(np.maximum(squares / len(x) - mean * mean, 0)).clip(.01)
        self.mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.std.copy_(torch.from_numpy(std.astype(np.float32)))
        self.fitted.fill_(True)

    def forward(self, joint_inputs: Tensor) -> Tensor:
        if not bool(self.fitted):
            raise RuntimeError("Fit normalization on the refinement training set first.")
        return ((joint_inputs.float() - self.mean) / self.std).clamp(-10, 10)


class UnboundedResidualHead(nn.Module):
    """delta(z) = gamma*(w^T SiLU(Wz+b)+c), with training-time dropout."""

    def __init__(self, input_dim: int, hidden_width: int = 64,
                 dropout: float = .5, output_scale: float = .375):
        super().__init__()
        if input_dim < 1 or hidden_width < 1 or output_scale <= 0:
            raise ValueError("Dimensions and output_scale must be positive.")
        self.output_scale = output_scale
        self.trunk = nn.Sequential(nn.Linear(input_dim, hidden_width), nn.SiLU(), nn.Dropout(dropout))
        self.output = nn.Linear(hidden_width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, normalized_inputs: Tensor) -> Tensor:
        return self.output_scale * self.output(self.trunk(normalized_inputs)).squeeze(-1)


class MetaRefine(nn.Module):
    """K independent heads sharing one fixed input normalization.

    forward accepts cached joint inputs and original evaluation-scale scores.
    No base model is registered or trained here. Call eval() for inference.
    """

    def __init__(self, input_dim: int, num_heads: int = 3, *,
                 score_scale: float = 1.0, score_offset: float = 0.0):
        super().__init__()
        if input_dim < 4 or num_heads < 1 or score_scale <= 0 or not np.isfinite([score_scale, score_offset]).all():
            raise ValueError("Invalid dimensions, head count, or fixed score map.")
        self.normalization = TrainInputNormalization(input_dim)
        self.heads = nn.ModuleList([UnboundedResidualHead(input_dim) for _ in range(num_heads)])
        self.register_buffer("score_scale", torch.tensor(score_scale, dtype=torch.float64))
        self.register_buffer("score_offset", torch.tensor(score_offset, dtype=torch.float64))

    def per_head_corrections(self, joint_inputs: Tensor) -> Tensor:
        """Return [K, N] unbounded corrections on the refinement score scale."""
        z = self.normalization(joint_inputs.detach())
        return torch.stack([head(z) for head in self.heads], dim=0)

    def forward(self, joint_inputs: Tensor, original_scores: Tensor) -> Tensor:
        """Return unclipped FP64 evaluation-scale scores, shape [N]."""
        if original_scores.ndim != 1 or len(original_scores) != len(joint_inputs):
            raise ValueError("original_scores must have shape [N].")
        corrections = self.per_head_corrections(joint_inputs).double() / self.score_scale
        return original_scores.detach().double() + corrections.mean(dim=0)

    @torch.no_grad()
    def predict(self, visual_features: np.ndarray | Tensor,
                original_hw: np.ndarray | Tensor,
                original_scores: np.ndarray | Tensor) -> Tensor:
        """Refine cached image-level inputs using this model's saved score map.

        Accept NumPy arrays or tensors shaped [N,C], [N,2], and [N]. Inputs
        are detached and moved to the model's device. Return an FP64 tensor
        on that device, in the original evaluation score scale. This method
        switches the residual heads to evaluation mode and leaves them there.
        """
        self.eval()
        device = self.score_scale.device
        features = torch.as_tensor(visual_features, device=device).detach().float()
        hw = torch.as_tensor(original_hw, device=device).detach().double()
        scores = torch.as_tensor(original_scores, device=device).detach()
        if features.ndim != 2 or hw.shape != (len(features), 2) or scores.shape != (len(features),):
            raise ValueError("Expected features [N,C], original_hw [N,2], and original_scores [N].")
        if features.shape[1] + 3 != self.normalization.mean.numel():
            raise ValueError("Feature dimension does not match the fitted model.")
        if not torch.isfinite(hw).all() or not (hw > 0).all():
            raise ValueError("Image heights and widths must be finite and positive.")
        if not torch.isfinite(features).all() or not torch.isfinite(scores).all():
            raise ValueError("Features and original scores must be finite.")
        geometry = torch.stack((torch.log(hw[:, 0] * hw[:, 1]),
                                torch.log(hw[:, 1] / hw[:, 0])), dim=1)
        # Retain floating score precision during the fixed affine map.
        if not scores.is_floating_point():
            scores = scores.double()
        mapped_scores = scores * self.score_scale.to(scores.dtype) + self.score_offset.to(scores.dtype)
        inputs = torch.cat((features, geometry, mapped_scores[:, None]), dim=1).float()
        if not torch.isfinite(inputs).all():
            raise ValueError("Mapped joint inputs must be finite in FP32.")
        return self(inputs, scores)

    def save(self, path: str | PathLike[str]) -> None:
        """Save the fixed architecture metadata, heads, statistics, and score map.

        The parent directory must exist. Only CPU tensors and basic metadata
        are serialized; no original assessment model or input data is stored.
        """
        torch.save({
            "format_version": 1,
            "input_dim": self.normalization.mean.numel(),
            "num_heads": len(self.heads),
            "state_dict": {name: value.detach().cpu() for name, value in self.state_dict().items()},
        }, path)

    @classmethod
    def load(cls, path: str | PathLike[str], *,
             device: str | torch.device = "cpu") -> "MetaRefine":
        """Load a save() checkpoint on the selected device in evaluation mode."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported MetaRefine checkpoint format.")
        model = cls(checkpoint["input_dim"], checkpoint["num_heads"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return model.to(device).eval()

    def added_cost(self) -> dict[str, int]:
        """Added parameters and dense-head MACs only, not end-to-end FLOPs."""
        return {
            "parameters": sum(p.numel() for p in self.heads.parameters()),
            "dense_head_macs_per_image": sum(
                layer.in_features * layer.out_features
                for layer in self.heads.modules() if isinstance(layer, nn.Linear)
            ),
        }
