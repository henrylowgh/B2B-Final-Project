"""Single-molecule trajectory simulators matching Verma et al. (Biophysical Journal 2024)."""

import numpy as np
import numba as nb
from .math_utils import gen_mc_acf_fast


@nb.njit(cache=True)
def _numba_choice(K, pi):
    x = np.random.rand()
    y = np.cumsum(pi) / np.sum(pi)
    for i in range(len(y)):
        if x < y[i]:
            return K[i]
    return K[-1]


@nb.njit(cache=True)
def _generate_chain_and_trace(T, pi, tm, mu, sigma, seed):
    np.random.seed(seed)
    K = tm.shape[0]
    K_arr = np.arange(K, dtype=np.float64)
    chain = np.empty(T, dtype=np.int64)
    ideal = np.empty(T, dtype=np.float64)
    trace = np.empty(T, dtype=np.float64)
    state = int(_numba_choice(K_arr, pi))
    for t in range(T):
        chain[t] = state
        state = int(_numba_choice(K_arr, tm[state]))
    for t in range(T):
        s = chain[t]
        ideal[t] = mu[s]
        trace[t] = mu[s] + np.random.normal(0.0, sigma[s])
    return trace, ideal, chain


@nb.njit(parallel=True, cache=True)
def _simulate_batch_parallel(N, T, pi, tm, mu, sigma, base_seed):
    traces = np.empty((N, T), dtype=np.float64)
    ideals = np.empty((N, T), dtype=np.float64)
    chains = np.empty((N, T), dtype=np.int64)
    for j in nb.prange(N):
        tr, idl, ch = _generate_chain_and_trace(T, pi, tm, mu, sigma, base_seed + j)
        traces[j] = tr
        ideals[j] = idl
        chains[j] = ch
    return traces, ideals, chains


def simulate_hom(rep_number=0, nrestarts=100, nmols=200, nt=1000, snr=9.0, **extra):
    """Homogeneous 2-state Markov system (Fig. 1a, 3, 4 of Verma et al. 2024)."""
    mu = np.array([0.0, 1.0], dtype=np.float64)
    s = np.array([1.0, 1.0], dtype=np.float64) / snr
    pi = np.array([0.6, 0.4], dtype=np.float64)
    transition = np.array([[0.98, 0.02], [0.03, 0.97]], dtype=np.float64)
    seed = int((nrestarts * nmols) * 0 + rep_number * nmols)
    return _simulate_batch_parallel(nmols, nt, pi, transition, mu, s, seed)


def simulate_hetstat(rep_number=0, nrestarts=100, nmols=200, nt=1000, snr=9.0, prop=0.25, **extra):
    """Statically heterogeneous 2-subpopulation system (Fig. 1b, 5 of Verma et al. 2024)."""
    mu = np.array([0.0, 1.0], dtype=np.float64)
    s = np.array([1.0, 1.0], dtype=np.float64) / snr
    pi = np.array([0.6, 0.4], dtype=np.float64)
    transition_fast = np.array([[0.94, 0.06], [0.09, 0.91]], dtype=np.float64)
    transition_slow = np.array([[0.98, 0.02], [0.03, 0.97]], dtype=np.float64)

    N1 = int(nmols * prop)
    N2 = nmols - N1
    seed = int((nrestarts * nmols) * 1 + rep_number * nmols)

    traces = np.empty((nmols, nt), dtype=np.float64)
    ideals = np.empty((nmols, nt), dtype=np.float64)
    chains = np.empty((nmols, nt), dtype=np.int64)
    if N1 > 0:
        tr1, id1, ch1 = _simulate_batch_parallel(N1, nt, pi, transition_fast, mu, s, seed)
        traces[:N1], ideals[:N1], chains[:N1] = tr1, id1, ch1
    if N2 > 0:
        tr2, id2, ch2 = _simulate_batch_parallel(N2, nt, pi, transition_slow, mu, s, seed + N1)
        traces[N1:], ideals[N1:], chains[N1:] = tr2, id2, ch2
    return traces, ideals, chains


def simulate_hetdyn(rep_number=0, nrestarts=100, nmols=200, nt=1000, snr=9.0, tsh=4.0, prop=0.5, **extra):
    """Dynamically heterogeneous 4-state system with degenerate emissions (Fig. 1c, 6)."""
    mu = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    s = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64) / snr
    pi = np.array([0.6, 0.4, 0.6, 0.4], dtype=np.float64)
    pi /= pi.sum()

    t1 = np.array([[0.98, 0.02], [0.03, 0.97]], dtype=np.float64)  # slow
    t2 = np.array([[0.94, 0.06], [0.09, 0.91]], dtype=np.float64)  # fast
    p_sw = 0.0005 * tsh
    t3 = np.array([[1.0 - p_sw, p_sw], [p_sw, 1.0 - p_sw]], dtype=np.float64)

    transition = np.array([
        [t1[0, 0] * t3[0, 0], t1[0, 1] * t3[0, 0], t2[0, 0] * t3[0, 1], t2[0, 1] * t3[0, 1]],
        [t1[1, 0] * t3[0, 0], t1[1, 1] * t3[0, 0], t2[1, 0] * t3[0, 1], t2[1, 1] * t3[0, 1]],
        [t1[0, 0] * t3[1, 0], t1[0, 1] * t3[1, 0], t2[0, 0] * t3[1, 1], t2[0, 1] * t3[1, 1]],
        [t1[1, 0] * t3[1, 0], t1[1, 1] * t3[1, 0], t2[1, 0] * t3[1, 1], t2[1, 1] * t3[1, 1]],
    ], dtype=np.float64)

    seed = int((nrestarts * nmols) * 3 + rep_number * nmols)
    return _simulate_batch_parallel(nmols, nt, pi, transition, mu, s, seed)


def true_acf(dataset, snr=9.0, prop=0.25, tsh=4.0, nsteps=1000):
    """Exact ground-truth analytical ACF for `hom`, `hetstat`, or `hetdyn`."""
    var2 = np.array([1.0, 1.0]) / (snr ** 2)
    var4 = np.array([1.0, 1.0, 1.0, 1.0]) / (snr ** 2)
    if dataset == "hom":
        A = np.array([[0.98, 0.02], [0.03, 0.97]])
        mu = np.array([0.0, 1.0])
        pi = np.array([0.6, 0.4])
        return gen_mc_acf_fast(1.0, nsteps, A, mu, var2, pi)
    elif dataset == "hetstat":
        t_fast = np.array([[0.94, 0.06], [0.09, 0.91]])
        t_slow = np.array([[0.98, 0.02], [0.03, 0.97]])
        A = np.zeros((4, 4))
        A[:2, :2] = t_fast
        A[2:, 2:] = t_slow
        mu = np.array([0.0, 1.0, 0.0, 1.0])
        pi = np.array([0.6 * prop, 0.4 * prop, 0.6 * (1.0 - prop), 0.4 * (1.0 - prop)])
        return gen_mc_acf_fast(1.0, nsteps, A, mu, var4, pi)
    elif dataset == "hetdyn":
        t1 = np.array([[0.98, 0.02], [0.03, 0.97]])
        t2 = np.array([[0.94, 0.06], [0.09, 0.91]])
        p_sw = 0.0005 * tsh
        t3 = np.array([[1.0 - p_sw, p_sw], [p_sw, 1.0 - p_sw]])
        A = np.array([
            [t1[0, 0] * t3[0, 0], t1[0, 1] * t3[0, 0], t2[0, 0] * t3[0, 1], t2[0, 1] * t3[0, 1]],
            [t1[1, 0] * t3[0, 0], t1[1, 1] * t3[0, 0], t2[1, 0] * t3[0, 1], t2[1, 1] * t3[0, 1]],
            [t1[0, 0] * t3[1, 0], t1[0, 1] * t3[1, 0], t2[0, 0] * t3[1, 1], t2[0, 1] * t3[1, 1]],
            [t1[1, 0] * t3[1, 0], t1[1, 1] * t3[1, 0], t2[1, 0] * t3[1, 1], t2[1, 1] * t3[1, 1]],
        ])
        mu = np.array([0.0, 1.0, 0.0, 1.0])
        return gen_mc_acf_fast(1.0, nsteps, A, mu, var4, None)
    raise ValueError(f"Unknown dataset: {dataset}")
