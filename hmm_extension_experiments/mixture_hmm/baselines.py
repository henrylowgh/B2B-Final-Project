"""Fit each molecule to individual HMM, cluster its log switching rates, then refit one HMM per cluster"""

import numba as nb
import numpy as np
from sklearn.cluster import KMeans

from model import INITIAL, MAX_STEPS, converged, forward_backward, random_matrices, update_matrix


@nb.njit(cache=True)
def fit_shared(emissions, offsets, starts): # fit one HMM transition matrix to the supplied trajectories
    """Fit one matrix to the supplied traces, keeping the best converged start."""
    best_ll = -np.inf
    best_matrix = starts[0].copy()
    best_occupancy = np.zeros(2)
    best_step = 0
    for matrix in starts:
        previous = -np.inf
        for step in range(1, MAX_STEPS + 1):
            counts = np.zeros((2, 2))
            log_lik = offsets.sum()
            for trace in emissions:
                _, pairs, trace_ll = forward_backward(trace, matrix, INITIAL)
                counts += pairs.sum(axis=0)
                log_lik += trace_ll
            if converged(log_lik, previous):
                if log_lik > best_ll:
                    best_ll = log_lik
                    best_matrix = matrix
                    best_occupancy = counts.sum(axis=1)
                    best_step = step
                break
            matrix = update_matrix(counts, matrix)
            previous = log_lik
    if best_step == 0:
        raise RuntimeError("No shared HMM start converged")
    return best_matrix, best_occupancy, best_step


def fit_sequential(emissions, offsets, rng, individual_starts=2, pooled_starts=1):
    # function for generating sequential baseline: fit each molecule to individual HMM,
    # cluster its log switching rates, then refit one HMM per cluster
    n, frames, _ = emissions.shape
    starts = random_matrices(rng, individual_starts)
    rates = np.empty((n, 2))
    occupancy = np.empty((n, 2))
    max_step = 0
    for m in range(n):
        matrix, occupancy[m], step = fit_shared(emissions[m : m + 1], offsets[m : m + 1], starts)
        rates[m] = matrix[0, 1], matrix[1, 0]
        max_step = max(max_step, step)

    # impute only the clustering feature when a state has < 0.5 expected departing frames
    for state in range(2):
        visited = occupancy[:, state] >= 0.5
        if not visited.any():
            raise ValueError("No molecule visited one of the fluorescence states")
        rates[~visited, state] = np.median(rates[visited, state])
    features = np.log10(np.maximum(rates, 1 / (frames - 1)))
    seed = int(rng.integers(2**31))
    labels = KMeans(n_clusters=2, n_init=20, random_state=seed).fit_predict(features)

    matrices = np.empty((2, 2, 2))
    for c in range(2):
        members = labels == c
        if not members.any():
            raise ValueError("K-means produced an empty group")
        starts = random_matrices(rng, pooled_starts)
        matrices[c], _, step = fit_shared(emissions[members], offsets[members], starts)
        max_step = max(max_step, step)
    return matrices, labels, max_step
