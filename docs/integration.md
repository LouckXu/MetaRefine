# Integrating MetaRefine into an existing evaluator

[← README](../README.md)

MetaRefine takes **frozen image-level visual features, original image dimensions,
and original scores**. It returns refined scores on the same evaluation scale.
You keep the existing assessment model and add a small refiner after its scoring
step. Each baseline/target-dataset configuration needs its own trained refiner.

## 1. Keep the baseline's scoring computation

```python
assessor.eval()
assessor.requires_grad_(False)
```

Keep the full original evaluator: input normalization, resizing/cropping, crop or
viewport selection, auxiliary models, score conversions, and any fixed batch
context. Collect scores and features during the same original computation.
Record `(height, width)` **before** preprocessing; for a PIL image, use
`(image.height, image.width)`. The geometry is `log(H*W), log(W/H)`, so portrait
and landscape images have different signed log aspect ratios.

## 2. Choose the image-level representations

Concatenate the final readout representation first, followed by selected
intermediate vectors in a fixed order. Supply the resulting `[N,C]` array as
`visual_features`. MetaRefine appends geometry and the mapped score internally;
do not append them to `visual_features` yourself.

| Frozen output | Pooling helper / selection |
|:--|:--|
| CNN feature map `[N,C,H,W]` | `spatial_average_pool` → `[N,C]` |
| Token sequence `[N,L,C]` | `token_average_pool`, with explicit `prefix_tokens` |
| Class token | Select `tokens[:,0]` if that is the baseline's readout |
| Already pooled features `[N,C]` | Use directly |
| Several image-level vectors | `aggregate_visual_features(final, intermediates)` |

Preserve the baseline's frozen normalization/projection layers and original view
aggregation. Layer names, token choices, and the final readout differ between
models; there is no universal set of three hooks. The paper's model-specific
feature choices are described in Appendix B.5–B.6.

### A forward-hook example

`examples/collect_features.py` provides a small helper for models whose selected
modules each run once per batch. For a **ResNet-style assessor** exposing
`avgpool`, `layer2`, and `layer3`, with scalar output `[N,1]`:

```python
from examples.collect_features import collect_batch
from metarefine import spatial_average_pool

# Inspect your own model before choosing modules:
# print(dict(assessor.named_modules()).keys())
feature_specs = [
    ("avgpool", lambda output: output.flatten(1)),  # final readout first
    ("layer2", spatial_average_pool),
    ("layer3", spatial_average_pool),
]

features, hw, scores = collect_batch(
    assessor,
    model_inputs=preprocessed_images,   # your original inputs, on the model device
    original_hw=original_hw,            # [N,2], collected before preprocessing
    feature_specs=feature_specs,
    score_selector=lambda output: output.squeeze(-1),
)
```

Adapt the module names, selectors, and score conversion to your evaluator.
For dictionary outputs, the score selector might read a score field; tuple or
dictionary inputs are passed as positional or keyword arguments respectively.
Hooks are removed after every call, including when an error occurs.

**Multiple crops, scales, viewports, or contextual batches:** integrate feature
collection inside the existing evaluator instead of changing how it is called.
Aggregate to one feature vector and one original score for each original image
using the baseline's fixed rules. The simple hook helper rejects repeated module
calls rather than silently mixing different views. Preserve original image order
and align every row with its label and original dimensions.

## 3. Cache the training partition

The public training interface accepts NumPy arrays:

| Array | Shape | Meaning |
|:--|:--|:--|
| `features` | `[N,C]` | Pooled frozen features, final representation first |
| `original_hw` | `[N,2]` | Positive original `[height,width]` |
| `original_scores` | `[N]` | Baseline scores on the evaluation scale |
| `labels` | `[N]` | Training ground-truth scores on the same evaluation scale |

```python
import numpy as np

np.savez_compressed(
    "train.npz",
    features=train_features.astype(np.float32),
    original_hw=train_hw,
    original_scores=train_scores,
    labels=train_labels,
)
```

Build validation/test caches separately, omitting `labels` when using the
prediction command. Preserve existing dataset/content partitions. Fitting uses
training labels and training normalization statistics only. The default pair
sampler needs at least 50 training images and 16 valid pairs separated by at
least 0.25 on the refinement score scale.

## 4. Train and save the residual heads

```python
from metarefine import fit_refinement

refiner = fit_refinement(
    train_features, train_hw, train_scores, train_labels,
    score_scale=1.0,
    score_offset=0.0,
    device="cpu",
)
refiner.save("refiner.pt")
```

The defaults match the paper: three independent heads, 85 full-batch updates per
head, AdamW, and the joint regression/ranking objective. Training operates on
cached features and does not run an image encoder. Choose CPU or CUDA according
to the size of the full training feature matrix and available memory.

### Score scales

The fixed map is `q0 = a*s0 + b`; training labels use the same map. For the paper's
normalized evaluation-score configurations, `a=9, b=1` maps `[0,1]` to `[1,10]`:

```python
refiner = fit_refinement(
    train_features, train_hw, train_scores, train_labels,
    score_scale=9.0, score_offset=1.0,
)
```

Any dataset-specific conversion (for example a known DMOS-to-quality convention)
must already be applied consistently to both scores and labels before this call.
Choose the map from the dataset protocol, never by fitting evaluation labels.
At inference, MetaRefine returns `s0 + mean(delta)/a`. The offset is accounted for
when constructing the head input; it is not added again to the output.

## 5. Add refinement to evaluation

```python
from metarefine import MetaRefine

refiner = MetaRefine.load("refiner.pt", device="cpu")

# Inside your evaluator, after its unchanged baseline scoring/feature collection:
refined_scores = refiner.predict(features, original_hw, original_scores)
scores_for_metrics = refined_scores.cpu().numpy()
# Feed scores_for_metrics to your existing metric computation.
```

`predict()` accepts NumPy arrays or tensors and moves inputs to the refiner's
device. It uses the checkpoint's fixed score map and training normalization,
sets evaluation mode, and disables gradients. Hidden-layer dropout is active
only during training. The returned score tensor uses FP64 to preserve the
precision of the score addition; the residual heads compute in FP32.

After baseline features have been collected with the required context, refiner
inference can be batched independently. The cache CLI demonstrates this with
`--batch-size`. Keep layer selection, pooling, ordering, and feature dimension
identical to training. Matching dimensions alone do not establish compatible
feature semantics. A checkpoint from one model or dataset configuration is not
a universal replacement for separately trained refiners.

## 6. What is stored and what is released

Checkpoints contain the heads, normalization statistics, fixed score map, and
architecture metadata needed by `MetaRefine.load`. They do not store images,
feature caches, baseline weights, dataset paths, or a pickled baseline model.
The loader uses PyTorch's `weights_only=True` format.

This repository releases MetaRefine's own architecture and objective. It includes
no third-party baseline implementations, benchmark data, trained checkpoints, or
machine-specific experiment configuration. The included helper is a generic
single-view example; model-specific extraction still follows the corresponding
assessment model and the paper's appendix.

## Check the integration

- With newly initialized heads, refined scores equal the original scores.
- The baseline stays frozen and produces its original scores before refinement.
- Each cache row has the correct features, original dimensions, score, and label.
- Test features use the same extraction and fixed score conventions as training.
- Loading a saved refiner reproduces its predictions with dropout disabled.

Run `python -B -m unittest discover -s tests -v` for the included numerical,
checkpoint, and integration checks. The synthetic demo validates execution; it
does not reproduce the paper's benchmark tables.
