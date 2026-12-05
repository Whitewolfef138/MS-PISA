"""Regression checks for the geometry, quadratic reduction, and data order."""

import unittest

import torch

from bregman_admm.adult import accumulated_gradient, evaluate, make_model, shuffled_indices
from bregman_admm.geometry import Geometry
from bregman_admm.mirror import Consensus
from scripts.report_adult import crossing_rounds


class ConsensusTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        self.dtype = torch.float64
        self.weights = torch.tensor([0.2, 0.3, 0.5], dtype=self.dtype)
        self.initial = torch.randn(11, dtype=self.dtype)

    def test_shifted_inverse_for_signed_coordinates(self):
        points = torch.linspace(-12, 12, 1001, dtype=self.dtype)
        for name in ("quadratic", "logcosh", "pseudohuber"):
            for shift in (0.0, 0.05, 4.0):
                kernel = Geometry(name)
                torch.testing.assert_close(
                    kernel.inverse(kernel.gradient(points) + shift * points, shift),
                    points, rtol=1e-13, atol=1e-13,
                )

    def test_quadratic_matches_primal_sisa_updates(self):
        ridge = 0.17
        multipliers = torch.zeros((3, 11), dtype=self.dtype)
        alpha = self.weights[:, None]
        sigma = 3.0
        current = sigma * self.initial / (sigma + ridge)
        state = Consensus(self.initial, self.weights, Geometry("quadratic"), sigma, ridge)
        torch.testing.assert_close(state.model_vector, current)
        for sigma in (3.0, 4.5, 7.0):
            gradients = torch.randn(3, 11, dtype=self.dtype)
            metric = torch.rand(3, 11, dtype=self.dtype)
            local = current - (gradients + multipliers) / (sigma + metric)
            multipliers = multipliers + sigma * (local - current)
            expected_residual = ((alpha * (local - current).square()).sum()).sqrt()
            current = (alpha * (sigma * local + multipliers)).sum(0) / (sigma + ridge)
            residual = state.advance(gradients, metric, sigma)
            torch.testing.assert_close(state.multipliers, multipliers)
            torch.testing.assert_close(state.model_vector, current)
            self.assertAlmostEqual(residual, float(expected_residual), places=14)

    def test_nonlinear_server_uses_updated_multipliers(self):
        sigma, ridge = 20.0, 0.4
        gradients = torch.randn(3, 11, dtype=self.dtype)
        metric = torch.rand(3, 11, dtype=self.dtype)
        for name in ("logcosh", "pseudohuber"):
            kernel = Geometry(name)
            state = Consensus(self.initial, self.weights, kernel, sigma, ridge)
            y = kernel.gradient(state.model_vector)
            previous = state.multipliers.clone()
            delta = -(gradients + previous) / (sigma + metric)
            state.advance(gradients, metric, sigma)
            torch.testing.assert_close(state.multipliers, -gradients - metric * delta)
            lhs = sigma * (kernel.gradient(state.model_vector) - y) + ridge * state.model_vector
            rhs = (self.weights[:, None] * (2 * state.multipliers - previous)).sum(0)
            torch.testing.assert_close(lhs, rhs, rtol=1e-12, atol=1e-12)

    def test_scaled_quadratic_matches_rescaled_coefficients(self):
        scale, sigma, ridge = 1.5, 20.0, 0.4
        scaled = Consensus(self.initial, self.weights,
                           Geometry("quadratic", quadratic_step_scale=scale), sigma, ridge)
        reference = Consensus(self.initial, self.weights, Geometry("quadratic"), sigma / scale, ridge)
        torch.testing.assert_close(scaled.model_vector, reference.model_vector)
        for _ in range(3):
            gradients = torch.randn(3, 11, dtype=self.dtype)
            metric = torch.rand(3, 11, dtype=self.dtype)
            actual = scaled.advance(gradients, metric, sigma)
            expected = reference.advance(gradients, metric / scale, sigma / scale)
            self.assertAlmostEqual(actual, expected, places=14)
            torch.testing.assert_close(scaled.model_vector, reference.model_vector)
            torch.testing.assert_close(scaled.multipliers, reference.multipliers)


class BenchmarkBatchTest(unittest.TestCase):
    def test_crossings_use_streak_start_and_censor_incomplete_streaks(self):
        trajectories = [[81] + [79] + [80] * 10, [79] * 3 + [80] * 9]
        self.assertEqual(crossing_rounds(trajectories, 1), [1, 4])
        self.assertEqual(crossing_rounds(trajectories, 10), [3, 13])

    def test_adult_f1_uses_positive_class_and_macro_average(self):
        logits = torch.tensor([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
        labels = torch.tensor([1, 0, 0, 0])
        result = evaluate(torch.nn.Identity(), (logits, labels))
        self.assertAlmostEqual(result.accuracy, 3 / 4)
        self.assertAlmostEqual(result.f1, 2 / 3)
        self.assertAlmostEqual(result.macro_f1, (2 / 3 + 4 / 5) / 2)

    def test_upstream_sampler_and_unweighted_short_batch(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        model = make_model()
        features = torch.randn(137, 123)
        labels = torch.randint(2, (137,))
        dataset = torch.utils.data.TensorDataset(features, labels, torch.arange(len(labels)))
        initial_rng = torch.get_rng_state()
        reference = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        indices = []
        for xb, yb, index in reference:
            indices.append(index)
            torch.nn.functional.cross_entropy(model(xb), yb).backward()
        expected_gradient = torch.nn.utils.parameters_to_vector(p.grad for p in model.parameters())
        torch.set_rng_state(initial_rng)
        torch.testing.assert_close(shuffled_indices(len(labels)), torch.cat(indices))
        torch.set_rng_state(initial_rng)
        actual_gradient = accumulated_gradient(model, features, labels)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
