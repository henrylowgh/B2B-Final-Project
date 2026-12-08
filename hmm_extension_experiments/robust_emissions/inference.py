"""Two-state ML inference from externally computed log emission densities.

Adapted from the fused backward sweep and batched Viterbi in the team's
`tMAVEN_HMM_CPU_GPU_Acceleration.ipynb` (embedded `consensus_cpu.py`).

This implementation accepts arbitrary emission log-likelihoods, enabling both standard Gaussian
and robust Gaussian-mixture emission models without changing the inference algorithms.
"""

import numba as nb
import numpy as np


def _prepare(log_emission, transition, initial):
    emission = np.asarray(log_emission, dtype=np.float64)
    transition = np.asarray(transition, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    if emission.ndim != 3 or emission.shape[2] != 2 or 0 in emission.shape:
        raise ValueError("log_emission must have shape (molecules, frames, 2), all nonempty")
    if transition.shape != (2, 2) or initial.shape != (2,):
        raise ValueError("expected a 2-by-2 transition matrix and two initial probabilities")
    for probabilities in (transition, initial):
        normalized = np.allclose(probabilities.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
        if np.any(probabilities < 0) or not normalized:
            raise ValueError("probabilities must be nonnegative and normalized")

    # shifting both states equally preserves their relative likelihood even for extreme spikes
    offsets = np.maximum(emission[:, :, 0], emission[:, :, 1])
    if not np.isfinite(offsets).all():
        raise ValueError("each frame needs a finite log emission, with no NaN or +inf")
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)
        log_initial = np.log(initial)
    shifted = np.ascontiguousarray(emission - offsets[:, :, None])
    return shifted, offsets, log_transition, log_initial


@nb.njit(cache=True)
def _smooth_trace(emission, log_transition, log_initial, posterior, counts):
    frames = emission.shape[0]
    scale = np.empty(frames)
    # posterior stores normalized log alpha until its row is consumed in the backward sweep
    for t in range(frames):
        for j in range(2):
            if t == 0:
                predicted = log_initial[j]
            else:
                predicted = np.logaddexp(
                    posterior[t - 1, 0] + log_transition[0, j],
                    posterior[t - 1, 1] + log_transition[1, j],
                )
            posterior[t, j] = predicted + emission[t, j]
        scale[t] = np.logaddexp(posterior[t, 0], posterior[t, 1])
        if scale[t] == -np.inf:
            return -np.inf
        for j in range(2):
            posterior[t, j] -= scale[t]

    beta = np.zeros(2)
    previous_beta = np.empty(2)
    for j in range(2):
        posterior[-1, j] = np.exp(posterior[-1, j])
    for t in range(frames - 2, -1, -1):
        right0 = emission[t + 1, 0] + beta[0] - scale[t + 1]
        right1 = emission[t + 1, 1] + beta[1] - scale[t + 1]
        for i in range(2):
            term0 = log_transition[i, 0] + right0
            term1 = log_transition[i, 1] + right1
            log_alpha = posterior[t, i]
            counts[i, 0] += np.exp(log_alpha + term0)
            counts[i, 1] += np.exp(log_alpha + term1)
            previous_beta[i] = np.logaddexp(term0, term1)
            posterior[t, i] = np.exp(log_alpha + previous_beta[i])
        beta, previous_beta = previous_beta, beta
    return scale.sum()


@nb.njit(parallel=True, cache=True)
def _forward_backward(emission, log_transition, log_initial):
    molecules = emission.shape[0]
    posterior = np.empty_like(emission)
    counts = np.zeros((molecules, 2, 2))
    likelihood = np.empty(molecules)
    for n in nb.prange(molecules):
        likelihood[n] = _smooth_trace(
            emission[n], log_transition, log_initial, posterior[n], counts[n]
        )
    return posterior, counts, likelihood


def forward_backward(log_emission, transition, initial):
    """Return frame posteriors (N,T,2), pooled counts (2,2), and total log likelihood.

    log_emission[n,t,k] is log p(x[n,t] | state k). Each molecule starts from
    initial. transition[i,j] is P(next=j | current=i). (Zero probabilities are allowed.)
    """
    emission, offsets, log_transition, log_initial = _prepare(log_emission, transition, initial)
    posterior, counts, likelihood = _forward_backward(emission, log_transition, log_initial)
    total = likelihood.sum() + offsets.sum()
    if not np.isfinite(total):
        raise ValueError("Nonfinite HMM log likelihood")
    return posterior, counts.sum(axis=0), total


@nb.njit(parallel=True, cache=True)
def _viterbi(emission, log_transition, log_initial):
    molecules, frames, _ = emission.shape
    paths = np.empty((molecules, frames), dtype=np.int64)
    for n in nb.prange(molecules):
        score = log_initial + emission[n, 0]
        next_score = np.empty(2)
        source = np.empty((frames, 2), dtype=np.int64)
        for t in range(1, frames):
            for j in range(2):
                from0 = score[0] + log_transition[0, j]
                from1 = score[1] + log_transition[1, j]
                source[t, j] = int(from1 > from0)
                next_score[j] = max(from0, from1) + emission[n, t, j]
            score, next_score = next_score, score
        if max(score[0], score[1]) == -np.inf:
            paths[n, 0] = -1
        else:
            paths[n, -1] = int(score[1] > score[0])
            for t in range(frames - 2, -1, -1):
                paths[n, t] = source[t + 1, paths[n, t + 1]]
    return paths


def viterbi(log_emission, transition, initial):
    """Return the most likely joint state path for each molecule, shape (N,T)."""
    emission, _, log_transition, log_initial = _prepare(log_emission, transition, initial)
    paths = _viterbi(emission, log_transition, log_initial)
    if np.any(paths[:, 0] < 0):
        raise ValueError("a trace has zero likelihood under the supplied HMM")
    return paths
