"""Two-state HMMs with fixed Gaussian emissions and one kinetic class per molecule"""

import numba as nb
import numpy as np

MEANS = np.array([0.0, 1.0])
SNR = 9.0
INITIAL = np.array([0.6, 0.4])
MAX_STEPS = 5000
REL_TOL = 1e-10


def scaled_emissions(traces): # convert fluorescence traces to scaled Gaussian densities for HMM fitting
    """Gaussian densities for both states at every frame, plus a log offset per trace"""
    sd = 1 / SNR
    residual = (traces[:, :, None] - MEANS) / sd
    log_density = -np.log(sd * np.sqrt(2 * np.pi)) - 0.5 * residual**2
    # scale each frame by its largest density and restore the offsets in the log likelihood
    shift = log_density.max(axis=2, keepdims=True)
    return np.exp(log_density - shift), shift[:, :, 0].sum(axis=1)


@nb.njit(cache=True)
def forward_backward(p_x_z, A, pi):
    """Scaled forward–backward implementation from the team notebook tMAVEN_HMM_CPU_GPU_Acceleration.ipynb.

    Its orig_forward_backward routine comes from tmaven/controllers/modeler/fxns/hmm.py.

    p_x_z: (T, K) emission likelihoods; A: (K, K) row-stochastic; pi: (K,).
    Returns state posteriors g (T, K), pairwise posteriors xi (T-1, K, K) and the log of
    the sequence likelihood under the rescaled emissions
    """
    T, K = p_x_z.shape
    a = np.zeros((T, K), dtype=np.float64)
    b = np.zeros((T, K), dtype=np.float64)
    c = np.zeros(T, dtype=np.float64)
    g = np.zeros((T, K), dtype=np.float64)
    xi = np.zeros((T - 1, K, K), dtype=np.float64)
    ln_z = 0.0

    for k in range(K):
        a[0, k] = pi[k] * p_x_z[0, k]
        c[0] += a[0, k]
    for k in range(K):
        a[0, k] /= c[0] + 1e-300

    for t in range(1, T):
        for k in range(K):
            for l in range(K):
                a[t, k] += p_x_z[t, k] * A[l, k] * a[t - 1, l]
            c[t] += a[t, k]
        for k in range(K):
            a[t, k] /= c[t] + 1e-300

    for k in range(K):
        b[T - 1, k] = 1.0
    for tt in range(T - 1):
        t = T - 2 - tt
        for k in range(K):
            for l in range(K):
                b[t, k] += p_x_z[t + 1, l] * A[k, l] * b[t + 1, l]
            b[t, k] /= c[t + 1] + 1e-300

    for k in range(K):
        for t in range(T):
            g[t, k] = a[t, k] * b[t, k]

    for t in range(T - 1):
        for k in range(K):
            for l in range(K):
                xi[t, k, l] = (a[t, k] * A[k, l] * p_x_z[t + 1, l] * b[t + 1, l]
                               / (c[t + 1] + 1e-300))

    for t in range(T):
        ln_z += np.log(c[t] + 1e-300)

    return g, xi, ln_z


def random_matrices(rng, number):
    """Draw starting switch probabilities uniformly on a log scale"""
    p01, p10 = 10 ** rng.uniform(-2.5, -0.5, size=(number, 2)).T
    matrices = np.empty((number, 2, 2))
    matrices[:, 0, 0] = 1 - p01
    matrices[:, 0, 1] = p01
    matrices[:, 1, 0] = p10
    matrices[:, 1, 1] = 1 - p10
    return matrices


@nb.njit(cache=True)
def update_matrix(counts, previous): # update transition matrices using expected transitions from the E-step
    matrix = previous.copy()
    for state in range(2):
        total = counts[state].sum()
        # a state with no observed departures gives no information about that row
        if total > 0:
            matrix[state] = counts[state] / total
    return matrix


@nb.njit(cache=True)
def converged(current, previous):
    if not np.isfinite(current):
        raise ValueError("Nonfinite HMM log likelihood")
    tolerance = REL_TOL * max(1.0, abs(current))
    if current < previous - tolerance:
        raise ValueError("EM log likelihood decreased")
    return current - previous <= tolerance


@nb.njit(cache=True, parallel=True)
def class_statistics(emissions, matrix):
    """Score each molecule separately and sum its expected transitions over time"""
    n = len(emissions)
    log_lik = np.empty(n)
    counts = np.empty((n, 2, 2))
    for m in nb.prange(n):
        _, pairs, log_lik[m] = forward_backward(emissions[m], matrix, INITIAL)
        counts[m] = pairs.sum(axis=0)
    return log_lik, counts


def mixture_e_step(emissions, offsets, matrices, weights): # compute responsibilites for every molecule
    n = len(emissions)
    log_joint = np.empty((n, 2))
    counts = np.empty((2, n, 2, 2))
    for c in range(2):
        trace_ll, counts[c] = class_statistics(emissions, matrices[c])
        log_weight = np.log(weights[c]) if weights[c] > 0 else -np.inf
        log_joint[:, c] = trace_ll + log_weight

    # the class applies to a whole trace, both classes share its emission offset
    log_total = np.logaddexp(log_joint[:, 0], log_joint[:, 1])
    responsibilities = np.exp(log_joint - log_total[:, None])
    return responsibilities, (log_total + offsets).sum(), counts


def fit_mixture(emissions, offsets, rng, starts=3): # fit a two-class mixture of HMMs to the supplied trajectories
    """Select the converged two-class fit with the highest observed-data likelihood"""
    best = None
    best_ll = -np.inf
    for _ in range(starts):
        matrices = random_matrices(rng, 2)
        weights = np.array([0.5, 0.5])
        previous = -np.inf
        for step in range(1, MAX_STEPS + 1):
            resp, log_lik, counts = mixture_e_step(emissions, offsets, matrices, weights)
            if converged(log_lik, previous):
                if log_lik > best_ll:
                    best_ll = log_lik
                    best = matrices, weights, resp, step
                break
            for c in range(2):
                weighted = (resp[:, c, None, None] * counts[c]).sum(axis=0)
                matrices[c] = update_matrix(weighted, matrices[c])
            weights = resp.mean(axis=0)
            previous = log_lik
    if best is None:
        raise RuntimeError("No mixture start converged")
    return best
