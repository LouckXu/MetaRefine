"""Checks for the documented hook integration with an independent toy assessor."""

import unittest

import numpy as np
import torch
from torch import nn

from examples.collect_features import collect_batch
from metarefine import spatial_average_pool


class ToyAssessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer2 = nn.Conv2d(3, 4, 1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.score = nn.Linear(4, 1)

    def forward(self, x):
        return self.score(self.avgpool(self.layer2(x)).flatten(1))


class IntegrationTests(unittest.TestCase):
    def test_features_and_scores_share_original_forward(self):
        torch.manual_seed(5)
        model = ToyAssessor().eval()
        images = torch.randn(3, 3, 8, 8)
        hw = np.array([[240, 320], [480, 640], [512, 256]])
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            expected_scores = model(images).squeeze(-1)
            expected_vectors = model.avgpool(model.layer2(images)).flatten(1)
        features, sizes, scores = collect_batch(
            model, images, hw,
            [("avgpool", lambda x: x.flatten(1)), ("layer2", spatial_average_pool)],
            lambda x: x.squeeze(-1),
        )
        np.testing.assert_allclose(features[:, :4], expected_vectors.numpy())
        np.testing.assert_allclose(features[:, 4:], expected_vectors.numpy())
        np.testing.assert_array_equal(sizes, hw)
        np.testing.assert_allclose(scores, expected_scores.numpy())
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))

    def test_hooks_removed_when_selector_fails(self):
        model = ToyAssessor()
        with self.assertRaises(ValueError):
            collect_batch(model, torch.zeros(2, 3, 8, 8), [[8, 8], [8, 8]],
                          [("avgpool", lambda x: x)], lambda x: x.squeeze(-1))
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))


if __name__ == "__main__":
    unittest.main()
