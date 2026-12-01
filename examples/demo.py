"""Synthetic CPU demo: no downloads, images, weights, or file outputs."""

import numpy as np
import torch

from metarefine import fit_refinement


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(160, 48)).astype(np.float32)
    hw = rng.integers(256, 1024, size=(160, 2))
    scores = rng.uniform(2, 8, size=160)
    labels = scores + .15 * np.tanh(features[:, 0])
    # Train and inference partitions are disjoint; no evaluation labels used.
    model = fit_refinement(features[:128], hw[:128], scores[:128], labels[:128])
    refined = model.predict(features[128:], hw[128:], scores[128:])
    max_change = float((refined - torch.from_numpy(scores[128:])).abs().max())
    print("Synthetic demonstration completed (3 heads, 85 updates per head).")
    print("Inference images:", len(refined))
    print("Maximum absolute score correction:", round(max_change, 6))
    print("Added cost:", model.added_cost())
    print("Synthetic outputs are not paper evaluation results.")


if __name__ == "__main__":
    main()
