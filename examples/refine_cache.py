"""Train or apply MetaRefine using numeric NPZ feature caches."""

import argparse
from pathlib import Path

import numpy as np

from metarefine import MetaRefine, fit_refinement


def read_cache(path, *, training):
    keys = ["features", "original_hw", "original_scores"]
    if training:
        keys.append("labels")
    with np.load(path, allow_pickle=False) as data:
        missing = set(keys).difference(data.files)
        if missing:
            raise ValueError(f"Missing cache arrays: {sorted(missing)}")
        arrays = [data[key] for key in keys]
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Fit residual heads on the training partition.")
    predict = sub.add_parser("predict", help="Refine held-out scores without labels.")
    for cmd in (train, predict):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
    train.add_argument("--score-scale", type=float, default=1.0)
    train.add_argument("--score-offset", type=float, default=0.0)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.command == "train":
        refiner = fit_refinement(
            *read_cache(args.data, training=True), device=args.device,
            score_scale=args.score_scale, score_offset=args.score_offset,
        )
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        refiner.save(args.checkpoint)
        print("Saved trained residual heads.")
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        features, hw, scores = read_cache(args.data, training=False)
        if len(features) == 0 or len(hw) != len(features) or len(scores) != len(features):
            raise ValueError("Prediction cache must contain equally sized, nonempty arrays.")
        refiner = MetaRefine.load(args.checkpoint, device=args.device)
        chunks = [refiner.predict(features[i:i + args.batch_size],
                                  hw[i:i + args.batch_size],
                                  scores[i:i + args.batch_size]).cpu().numpy()
                  for i in range(0, len(features), args.batch_size)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, np.concatenate(chunks), allow_pickle=False)
        print(f"Refined {len(scores)} scores.")


if __name__ == "__main__":
    main()
