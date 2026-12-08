"""Small numerical checks for the two-state experiment to make sure the code is working as expected"""

import itertools
import unittest

import numpy as np

from run_experiment import TRUE_RATES, evaluate, simulate_ensemble
from baselines import fit_sequential
from model import (INITIAL, MEANS, SNR, fit_mixture, forward_backward, mixture_e_step,
                   scaled_emissions, update_matrix)


class TestModels(unittest.TestCase):
    def test_forward_backward_matches_eight_paths(self):
        signal = np.array([0.42, 0.53, 0.48])
        matrix = np.array([[0.8, 0.2], [0.3, 0.7]])
        emissions, offsets = scaled_emissions(signal[None, :])
        gamma, pairs, log_lik = forward_backward(emissions[0], matrix, INITIAL)

        # calculate the joint probability of each state path and the observed signal directly
        state_counts = np.zeros((3, 2))
        pair_counts = np.zeros((2, 2, 2))
        total = 0.0
        for path in itertools.product(range(2), repeat=3):
            probability = INITIAL[path[0]]
            for t, state in enumerate(path):
                residual = (signal[t] - MEANS[state]) * SNR
                density = SNR / np.sqrt(2 * np.pi) * np.exp(-0.5 * residual**2)
                probability *= density
                if t > 0:
                    probability *= matrix[path[t - 1], state]
            total += probability
            for t, state in enumerate(path):
                state_counts[t, state] += probability
                if t > 0:
                    pair_counts[t - 1, path[t - 1], state] += probability

        np.testing.assert_allclose(log_lik + offsets[0], np.log(total))
        np.testing.assert_allclose(gamma, state_counts / total)
        np.testing.assert_allclose(pairs, pair_counts / total)

    def test_sequential_matrices(self):
        traces, _ = simulate_ensemble(0, 100)
        emissions, offsets = scaled_emissions(traces)
        matrices, labels, steps = fit_sequential(emissions, offsets, np.random.default_rng(1))
        np.testing.assert_allclose(matrices.sum(axis=2), 1)
        self.assertTrue(np.all(matrices >= 0))
        self.assertEqual(len(np.unique(labels)), 2)
        self.assertGreater(steps, 1)

    def test_mixture_em_update(self):
        traces, _ = simulate_ensemble(0, 100)
        emissions, offsets = scaled_emissions(traces[:12])
        matrices = np.array([[[0.90, 0.10], [0.15, 0.85]], [[0.99, 0.01], [0.07, 0.93]]])
        resp, before, counts = mixture_e_step(emissions, offsets, matrices, [0.5, 0.5])
        np.testing.assert_allclose(resp.sum(axis=1), 1)
        self.assertTrue(np.all(resp >= 0))
        for c in range(2):
            weighted_counts = (resp[:, c, None, None] * counts[c]).sum(axis=0)
            matrices[c] = update_matrix(weighted_counts, matrices[c])
        _, after, _ = mixture_e_step(emissions, offsets, matrices, resp.mean(axis=0))
        self.assertGreater(after, before)

    def test_label_switching(self):
        matrices = np.array([[[0.97, 0.03], [0.04, 0.96]], [[0.90, 0.10], [0.20, 0.80]]])
        labels = np.array([0, 0, 1, 1])
        truth = np.array([0, 1, 1, 1])
        original = evaluate(matrices, labels, truth)
        swapped = evaluate(matrices[::-1], 1 - labels, truth)
        for first, second in zip(original[:4], swapped[:4]):
            np.testing.assert_allclose(first, second)

    def test_joint_recovery_on_long_traces(self):
        traces, truth = simulate_ensemble(23, 1000)
        emissions, offsets = scaled_emissions(traces)
        matrices, weights, resp, _ = fit_mixture(emissions, offsets, np.random.default_rng(2))
        accuracy, _, rates, _, _ = evaluate(matrices, resp.argmax(axis=1), truth)
        self.assertGreater(accuracy, 0.95)
        np.testing.assert_allclose(rates, TRUE_RATES, rtol=0.15)
        np.testing.assert_allclose(weights.sum(), 1)
        self.assertTrue(np.all(weights > 0))


if __name__ == "__main__":
    unittest.main()
