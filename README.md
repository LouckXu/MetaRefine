<p align="center">
  <img src="assets/header.svg" width="100%" alt="MetaRefine: Score Refinement with Multi-Level Features for Image Assessment">
</p>

<p align="center">
  <b>Chuanzhi Xu · Chengkun Yue · Haolan Guo · Xuanhua Yin<br>Boyu Wei · Zihan Deng · Qiang Qu · Weidong Cai</b>
</p>
<p align="center">
  The University of Sydney · Indiana University · The University of Hong Kong
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.40487">arXiv paper</a> &nbsp; / &nbsp;
  <a href="https://arxiv.org/pdf/2610.40487">PDF</a> &nbsp; / &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; / &nbsp;
  <a href="docs/integration.md">Integration guide</a> &nbsp; / &nbsp;
  <a href="#results">Results</a> &nbsp; / &nbsp;
  <a href="#citation">Citation</a> &nbsp; / &nbsp;
  <a href="LICENSE">MIT license</a>
</p>

**MetaRefine improves an existing image assessment model by learning lightweight score corrections.** It combines the model's multi-level visual features and original score with the image's original dimensions. The assessment model stays frozen; only the residual heads are trained.

This repository contains our refinement architecture, training objective, and integration utilities. Bring your existing assessment model and its feature-extraction routine. Train a separate refiner for each baseline and target-dataset configuration using that dataset's training scores.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="MetaRefine architecture: frozen image assessment model, geometric metadata, input normalization and three unbounded residual heads">
</p>

| Reuse | Train | Deploy |
|:--|:--|:--|
| Frozen features and original scores | Three small residual heads | Original score + mean correction |
| Original preprocessing and evaluation context | Target-dataset training labels | Fixed training normalization |
| Original image height and width | No additional image encoder | Same assessment model |

## Quick start

**Python 3.10+ · PyTorch 2.5+ · NumPy 1.26+**

From the repository root, install the local package. For CUDA, install a compatible PyTorch build for your system first.

```bash
python -m pip install -e .
python -B examples/demo.py
python -B -m unittest discover -s tests -v
```

The demo runs on CPU with generated arrays. It needs no downloads, images, or pretrained checkpoints. Its scores are synthetic demonstration outputs, separate from the paper's benchmark results.

### Train and refine in a few lines

```python
from metarefine import MetaRefine, fit_refinement

# NumPy arrays from your frozen model's original scoring pipeline:
# train_features: [N, C]   train_hw: [N, 2], in [height, width] order
# train_scores:   [N]      train_labels: [N]
refiner = fit_refinement(
    train_features, train_hw, train_scores, train_labels,
    device="cpu",  # or "cuda"
)

refiner.save("refiner.pt")
refiner = MetaRefine.load("refiner.pt", device="cpu")
refined_scores = refiner.predict(test_features, test_hw, test_scores)
```

`predict()` uses the saved score map and training statistics, disables dropout, and returns a tensor on the refiner's device. It accepts NumPy arrays or tensors. Scores are returned on the original evaluation scale. For NumPy output, use `refined_scores.cpu().numpy()`.

## Connect your assessment model

1. **Keep the original evaluator.** Freeze its parameters and use `eval()`, with its existing preprocessing, views, auxiliary inputs, and batch context.
2. **Collect features with scores.** During the original forward computation, obtain the final readout representation and selected intermediate features. Pool them to one vector per image and concatenate them in a fixed order.
3. **Record original dimensions.** Keep `[height, width]` before resizing or cropping. MetaRefine computes `log(H*W)` and `log(W/H)` internally.
4. **Train the correction.** Use cached training features, original training scores, and training labels. Keep held-out data separate.
5. **Insert refinement after scoring.** Call `refiner.predict(features, original_hw, original_scores)` in your evaluator and compute its usual metrics from the returned scores.

**[Read the integration guide →](docs/integration.md)** for a forward-hook example, score scales, multi-view models, cache files, and deployment details.

### Already have cached features?

Store numeric arrays in an NPZ file with keys `features`, `original_hw`, `original_scores`, and, for training, `labels`.

```bash
python examples/refine_cache.py train --data train.npz --checkpoint refiner.pt
python examples/refine_cache.py predict --data test.npz --checkpoint refiner.pt --output refined_scores.npy
```

Add `--device cuda` to either command to use a CUDA-enabled PyTorch installation. For datasets whose evaluation scores and labels are in `[0,1]`, the paper's `1–10` refinement convention is selected with `--score-scale 9 --score-offset 1` during training; prediction restores that map from the checkpoint. The default map is the identity.

## Results

Reported in the paper across **100 configurations, 51 assessment methods, and 21 datasets**:

| Metric | Mean relative change | Configurations improved |
|:--|--:|--:|
| PLCC ↑ | **+7.55%** | 88 / 100 |
| SRCC ↑ | **+7.10%** | 85 / 100 |
| MAE ↓ | **−23.27%** | 90 / 100 |
| RMSE ↓ | **−21.93%** | 89 / 100 |

Both correlations improve in **84/100** configurations. Mean added parameters: **1.64M**; median relative parameter overhead: **1.11%**. The actual head size depends on the feature dimension.

## Method at a glance

```mermaid
flowchart LR
    A["Frozen image assessment model"] --> V["Final + intermediate visual features"]
    A --> S["Original score s0"]
    S --> Q["Mapped score q0 = a × s0 + b"]
    G["Original image H, W"] --> L["Geometry: log(HW), log(W/H)"]
    V --> N["Concatenate and normalize<br/>using training-set statistics"]
    L --> N
    Q --> N
    N --> R["3 residual heads"]
    R --> D["Mean residual / a"]
    D --> O["Refined score = s0 + mean(delta) / a"]
    S --> O
    classDef frozen fill:#edf5ef,stroke:#5d8b6b,color:#183c25;
    classDef refine fill:#fceeed,stroke:#bd7470,color:#64312e;
    class A,V,S,G,L frozen;
    class Q,N,R,D,O refine;
```

Each head is `Linear(D,64) → SiLU → Dropout(0.5) → Linear(64,1) → ×0.375`. The output layer starts at zero. **The factor 0.375 is an output multiplier, not a correction bound.** Inference averages the heads with dropout disabled; scores are not clipped to the dataset range.

<details>
<summary><b>Default training settings and implementation map</b></summary>

| Setting | Value |
|:--|:--|
| Independent heads / seeds | 3 / `(42, 17, 2026)` |
| Hidden width | 64 |
| Optimizer | AdamW, learning rate `0.001`, weight decay `0.02` |
| Training | 85 full-batch updates per head; final checkpoint |
| Gradient norm clipping | 1 |
| Normalization | Training population statistics, std floor `0.01`, clip `[-10,10]` |
| Objective | Huber regression + smoothed absolute error + correlation + pairwise ranking + residual penalty |
| Pair sampling | 65,536 candidates; up to 16,384 valid pairs; resample after 20/40/60/80 updates |

The loss constants and pair filtering are defined in `metarefine/objective.py`. Training requires at least 50 images and 16 valid ranking pairs on the chosen refinement score scale.

```text
metarefine/
  model.py        # Feature aggregation, geometry, normalization, heads, prediction
  objective.py    # Joint regression/ranking loss and pair sampling
  training.py     # Independent residual-head fitting
  __init__.py     # Public API
examples/         # Synthetic demo, feature collection, cache-based training/inference
tests/            # Mathematical and integration checks
docs/             # Integration guide
assets/           # README visuals
```

</details>

## Citation

If this implementation supports your work, please cite:

```bibtex
@misc{xu2026metarefine,
  title  = {{MetaRefine}: Score Refinement with Multi-Level Features for Image Assessment},
  author = {Chuanzhi Xu and Chengkun Yue and Haolan Guo and Xuanhua Yin and
            Boyu Wei and Zihan Deng and Qiang Qu and Weidong Cai},
  year          = {2026},
  eprint        = {2610.40487},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2610.40487},
  url           = {https://arxiv.org/abs/2610.40487}
}
```

## License

The MetaRefine code is available under the [MIT License](LICENSE). Assessment models, datasets, and pretrained weights remain subject to their respective licenses.
