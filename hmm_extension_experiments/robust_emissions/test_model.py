"""Small checks for inference, fixed emissions, fitting, and event scoring
to make sure the code is working as expected."""

import itertools
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .inference import forward_backward, viterbi
from .model import BROAD_SD, CLEAN_SD, INITIAL, emission_terms, fit, gaussian_log_density
from .run_experiment import event_metrics


class TestModels(unittest.TestCase):
    def test_forward_backward_matches_all_eight_paths(self):
        emission = np.array([[0.8, 0.2], [0.4, 0.7], [0.3, 0.9]])
        transition = np.array([[0.9, 0.1], [0.2, 0.8]])
        states = np.zeros((3, 2))
        counts = np.zeros((2, 2))
        total = 0.0
        for path in itertools.product((0, 1), repeat=3):
            weight = INITIAL[path[0]] * emission[0, path[0]]
            for t in (1, 2):
                weight *= transition[path[t - 1], path[t]] * emission[t, path[t]]
            total += weight
            for t, state in enumerate(path):
                states[t, state] += weight
                if t > 0:
                    counts[path[t - 1], state] += weight
        posterior, transitions, likelihood = forward_backward(
            np.log(emission[None, :, :]), transition, INITIAL
        )
        assert_allclose(posterior[0], states / total)
        assert_allclose(transitions, counts / total)
        assert_allclose(likelihood, np.log(total))

    def test_emission_densities(self):
        x = np.array([[0.1, 0.7, 1.8]])
        residual = x[:, :, None] - np.array([0.0, 1.0])
        narrow = 9 * np.exp(-0.5 * (9 * residual)**2) / np.sqrt(2 * np.pi)
        wide = np.exp(-0.5 * residual**2) / np.sqrt(2 * np.pi)
        clean = gaussian_log_density(x, CLEAN_SD)
        broad = gaussian_log_density(x, BROAD_SD)
        log_gaussian, _ = emission_terms(clean, broad, 0.0)
        log_mixture, prob_broad = emission_terms(clean, broad, 0.04)
        expected = 0.96 * narrow + 0.04 * wide
        assert_allclose(log_gaussian, np.log(narrow))
        assert_allclose(log_mixture, np.log(expected))
        assert_allclose(prob_broad, 0.04 * wide / expected)

    def test_em_fits_valid_probabilities(self):
        rng = np.random.default_rng(23)
        x = np.tile(np.repeat([0.0, 1.0, 0.0], 12), (8, 1))
        x += rng.normal(0, CLEAN_SD, size=x.shape)
        x[:, 4] += 1.8
        for robust in (False, True):
            transition, epsilon, updates, path = fit(x, robust)
            self.assertTrue(np.all(transition >= 0))
            assert_allclose(transition.sum(axis=1), 1)
            self.assertGreater(updates, 0)
            if robust:
                self.assertTrue(0 < epsilon < 1)
            else:
                self.assertEqual(epsilon, 0)
            log_b, _ = emission_terms(gaussian_log_density(x, CLEAN_SD),
                                      gaussian_log_density(x, BROAD_SD), epsilon)
            self.assertTrue(np.isfinite(forward_backward(log_b, transition, INITIAL)[2]))
            self.assertEqual(path.shape, x.shape)

    def test_viterbi_path(self):
        x = np.array([[0.0, 0.05, 1.0, 0.92, 0.0]])
        transition = np.array([[0.8, 0.2], [0.1, 0.9]])
        path = viterbi(gaussian_log_density(x, CLEAN_SD), transition, INITIAL)
        assert_array_equal(path, [[0, 0, 1, 1, 0]])

    def test_event_scoring(self):
        truth = np.array([[0, 1, 0, 0, 1], [1, 1, 1, 0, 0]])
        path = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 0, 0]])
        scores = event_metrics(truth, path)
        self.assertEqual(scores["false_per_1000"], 1000 * 3 / 4)
        self.assertEqual(scores["recall"], 3 / 4)
        self.assertEqual(scores["dwells_1"], 1)
        self.assertEqual(scores["recovered_1"], 1)
        self.assertEqual(scores["dwell_recall_1"], 1)
        self.assertEqual(event_metrics(truth, 1 - truth)["recall"], 0)
        self.assertEqual(event_metrics(truth, np.zeros_like(truth))["dwell_recall_1"], 0)


if __name__ == "__main__":
    unittest.main()
