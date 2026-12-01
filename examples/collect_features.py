"""Feature-hook helper for one-call, single-view PyTorch assessment models.

Choose readout/intermediate modules and pooling explicitly for your baseline.
Models with multiple views, repeated modules or batch context need their own
image-level aggregation inside the original evaluation pipeline.
"""

import torch
from torch import Tensor

from metarefine import aggregate_visual_features


def collect_batch(assessor, model_inputs, original_hw, feature_specs, score_selector):
    """Return NumPy (features, original_hw, original_scores) in image order.

    feature_specs is an ordered sequence of (module_name, output_to_vector).
    Put the final readout representation first. Each selector returns [N,C].
    score_selector converts the original model output to evaluation scores [N].
    model_inputs must already use the model's normal preprocessing and device.
    This helper sets the supplied assessor to eval and freezes its parameters.
    """
    if not feature_specs:
        raise ValueError("Select the final representation and optional intermediate layers.")
    modules = dict(assessor.named_modules())
    for name, _ in feature_specs:
        if name not in modules:
            raise ValueError(f"Unknown feature module: {name}")
    captured = [[] for _ in feature_specs]
    handles = []
    assessor.eval().requires_grad_(False)
    try:
        for index, (name, selector) in enumerate(feature_specs):
            def hook(module, inputs, output, index=index, selector=selector):
                vector = selector(output)
                if not isinstance(vector, Tensor) or vector.ndim != 2:
                    raise ValueError("Feature selectors must return [N,C] tensors.")
                captured[index].append(vector.detach().clone())
            handles.append(modules[name].register_forward_hook(hook))
        with torch.no_grad():
            if isinstance(model_inputs, dict):
                output = assessor(**model_inputs)
            elif isinstance(model_inputs, tuple):
                output = assessor(*model_inputs)
            else:
                output = assessor(model_inputs)
            scores = score_selector(output)
        if not isinstance(scores, Tensor) or scores.ndim != 1:
            raise ValueError("score_selector must return evaluation scores [N].")
        if any(len(values) != 1 for values in captured):
            raise ValueError("Each selected module must run once; use baseline-specific view aggregation otherwise.")
        vectors = [values[0] for values in captured]
        features = aggregate_visual_features(vectors[0], vectors[1:])
        hw = torch.as_tensor(original_hw)
        if hw.shape != (len(scores), 2) or len(features) != len(scores):
            raise ValueError("Expected one feature vector, size pair and score per image.")
        return (features.float().cpu().numpy(), hw.detach().cpu().numpy(),
                scores.detach().double().cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
