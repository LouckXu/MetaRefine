"""Small CPU checks of the method's mathematical and serialization contracts."""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from metarefine import (
    UnboundedResidualHead, MetaRefine, TrainInputNormalization,
    aggregate_visual_features, fit_refinement, geometric_context, joint_input,
    joint_regression_ranking_loss, sample_training_pairs,
    spatial_average_pool, token_average_pool,
)


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_pooling_and_concatenation_order(self):
        maps = torch.arange(24.).reshape(2, 3, 2, 2)
        tokens = torch.arange(30.).reshape(2, 5, 3)
        final = tokens[:, 0]
        pooled = token_average_pool(tokens, prefix_tokens=1)
        visual = aggregate_visual_features(final, [spatial_average_pool(maps), pooled])
        torch.testing.assert_close(visual[:, :3], final)
        torch.testing.assert_close(visual[:, 3:6], maps.flatten(2).mean(-1))
        torch.testing.assert_close(visual[:, 6:], tokens[:, 1:].mean(1))

    def test_geometry_and_score_map(self):
        hw = np.array([[100, 200], [400, 200]])
        expected = np.array([[np.log(20000), np.log(2)], [np.log(80000), np.log(.5)]])
        np.testing.assert_allclose(geometric_context(hw), expected)
        u = joint_input(np.ones((2, 5)), hw, np.array([0., 1.]), score_scale=9, score_offset=1)
        np.testing.assert_array_equal(u[:, -1], [1, 10])
        self.assertEqual(u.shape, (2, 8))
        with self.assertRaises(ValueError):
            geometric_context(np.array([[0, 10]]))

    def test_train_only_normalization_and_clipping(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(1050, 7)).astype(np.float32)
        x[:, 0] = 2
        norm = TrainInputNormalization(7)
        norm.fit(x)
        np.testing.assert_allclose(norm.mean.numpy(), x.astype(np.float64).mean(0), atol=1e-7)
        np.testing.assert_allclose(norm.std.numpy(), x.astype(np.float64).std(0).clip(.01), atol=1e-7)
        before = {k: v.clone() for k, v in norm.state_dict().items()}
        z = norm(torch.full((3, 7), 1e6))
        self.assertTrue(torch.all(z == 10))
        for key, value in before.items():
            torch.testing.assert_close(norm.state_dict()[key], value)

    def test_initial_identity_score_map_and_parameter_count(self):
        rng = np.random.default_rng(2)
        raw = rng.normal(size=(50, 11)).astype(np.float32)
        scores = torch.linspace(-1, 2, 50, dtype=torch.float64)
        for scale, offset in [(1, 0), (9, 1)]:
            model = MetaRefine(11, score_scale=scale, score_offset=offset).eval()
            model.normalization.fit(raw)
            x = torch.from_numpy(raw)
            torch.testing.assert_close(model(x, scores), scores, rtol=0, atol=0)
            with torch.no_grad():
                for head in model.heads:
                    head.output.weight.normal_(0, 100)
                    head.output.bias.fill_(100)
            expected = scores + model.per_head_corrections(x).double().mean(0) / scale
            torch.testing.assert_close(model(x, scores), expected)
            self.assertEqual(model.added_cost()["parameters"], 3 * (11 * 64 + 129))
            self.assertEqual(model.added_cost()["dense_head_macs_per_image"], 3 * (11 * 64 + 64))
            torch.testing.assert_close(model(x, scores), model(x, scores), rtol=0, atol=0)

    def test_pairs_are_reproducible_filtered_and_refreshed(self):
        y = np.linspace(1, 10, 128, dtype=np.float32)
        i, j = sample_training_pairs(y)
        i_again, j_again = sample_training_pairs(y)
        self.assertTrue(torch.equal(i, i_again) and torch.equal(j, j_again))
        self.assertTrue(torch.all(i != j))
        self.assertTrue(np.all(np.abs(y[i] - y[j]) >= .25))
        self.assertEqual(len(i), 16384)
        self.assertFalse(torch.equal(i, sample_training_pairs(y, 20)[0]))
        for invalid in [np.ones(128), np.arange(49.)]:
            with self.assertRaises(ValueError):
                sample_training_pairs(invalid)

    def test_joint_loss_value_and_gradient(self):
        y = torch.linspace(1, 10, 64, dtype=torch.float64)
        delta = (.1 * torch.sin(y)).requires_grad_()
        pred = y + .2 * torch.cos(y) + delta
        pairs = sample_training_pairs(y.numpy())
        loss = joint_regression_ranking_loss(pred, y, delta, pairs)
        error = pred - y
        huber = torch.where(error.abs() <= .2, .5 * error.square(), .2 * (error.abs() - .1)).mean() / .2
        corr = torch.corrcoef(torch.stack([pred, y]))[0, 1]
        i, j = pairs
        target = torch.sigmoid((y[i] - y[j]) / .5)
        logits = (pred[i] - pred[j]) / .5
        bce = (F.softplus(logits) - target * logits).mean()
        expected = huber + .05 * (error.square() + .02**2).sqrt().mean() + .5 * (1 - corr) + .05 * bce + .005 * delta.square().mean()
        torch.testing.assert_close(loss, expected)
        actual_grad = torch.autograd.grad(loss, delta, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, delta)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_training_and_state_roundtrip(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(80, 12)).astype(np.float32)
        hw = rng.integers(100, 800, size=(80, 2))
        scores = np.linspace(.1, .9, 80)
        labels = scores + .03 * np.tanh(features[:, 0])
        kwargs = dict(score_scale=9, score_offset=1, updates=3)
        model = fit_refinement(features, hw, scores, labels, **kwargs)
        self.assertTrue(all(torch.count_nonzero(h.output.weight) > 0 for h in model.heads))
        self.assertFalse(torch.equal(model.heads[0].output.weight, model.heads[1].output.weight))
        raw = joint_input(features, hw, scores, score_scale=9, score_offset=1)
        x, base = torch.from_numpy(raw), torch.from_numpy(scores)
        with torch.inference_mode():
            expected = model(x, base)
        memory = io.BytesIO()
        torch.save(model.state_dict(), memory)
        memory.seek(0)
        restored = MetaRefine(15).eval()
        restored.load_state_dict(torch.load(memory, weights_only=True))
        torch.testing.assert_close(restored(x, base), expected, rtol=0, atol=0)
        self.assertEqual(restored.score_scale.item(), 9)
        self.assertEqual(restored.score_offset.item(), 1)
        repeated = fit_refinement(features, hw, scores, labels, **kwargs)
        torch.testing.assert_close(repeated(x, base), expected, rtol=0, atol=0)

    def test_predict_and_checkpoint_with_fixed_score_maps(self):
        rng = np.random.default_rng(11)
        features = rng.normal(size=(80, 12)).astype(np.float32)
        hw = rng.integers(100, 1000, size=(80, 2))
        scores = np.linspace(.1, .9, 80)
        labels = scores + .03 * np.tanh(features[:, 0])
        for scale, offset in ((1, 0), (9, 1)):
            model = fit_refinement(features, hw, scores, labels,
                                   score_scale=scale, score_offset=offset, updates=3)
            raw = joint_input(features, hw, scores, score_scale=scale, score_offset=offset)
            with torch.inference_mode():
                expected = model(torch.from_numpy(raw), torch.from_numpy(scores))
            model.train()
            actual = model.predict(features, hw, scores)
            self.assertFalse(model.training)
            self.assertFalse(actual.requires_grad)
            self.assertEqual(actual.dtype, torch.float64)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            tensors = torch.from_numpy(features).requires_grad_()
            torch.testing.assert_close(model.predict(tensors, torch.from_numpy(hw),
                                                    torch.from_numpy(scores)), actual,
                                       rtol=0, atol=0)
            self.assertIsNone(tensors.grad)
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = Path(folder) / "refinement.pt"
                model.save(checkpoint)
                loaded = MetaRefine.load(checkpoint)
                self.assertFalse(loaded.training)
                self.assertEqual(loaded.score_scale.item(), scale)
                self.assertEqual(loaded.score_offset.item(), offset)
                torch.testing.assert_close(loaded.predict(features, hw, scores), actual,
                                           rtol=0, atol=0)

    def test_frozen_assessment_model_is_unchanged(self):
        torch.manual_seed(13)
        assessment_model = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.SiLU())
        assessment_model.eval().requires_grad_(False)
        before = {key: value.clone() for key, value in assessment_model.state_dict().items()}
        with torch.no_grad():
            features = assessment_model(torch.randn(80, 6))
        hw = np.full((80, 2), 512)
        scores = np.linspace(1, 10, 80)
        labels = scores + .03 * features[:, 0].numpy()
        refinement = fit_refinement(features.numpy(), hw, scores, labels, updates=3)
        refinement.predict(features, hw, scores)
        for key, value in assessment_model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in assessment_model.parameters()))
        self.assertFalse(assessment_model.training)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_predict_and_checkpoint_on_cuda(self):
        rng = np.random.default_rng(17)
        features = rng.normal(size=(80, 12)).astype(np.float32)
        hw = np.full((80, 2), 512)
        scores = np.linspace(1, 10, 80)
        model = fit_refinement(features, hw, scores, scores, updates=3, device="cuda")
        expected = model.predict(features, hw, scores)
        self.assertEqual(expected.device.type, "cuda")
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "refinement.pt"
            model.save(checkpoint)
            loaded = MetaRefine.load(checkpoint, device="cuda")
            actual = loaded.predict(torch.from_numpy(features).cuda(),
                                    torch.from_numpy(hw).cuda(), torch.from_numpy(scores).cuda())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
