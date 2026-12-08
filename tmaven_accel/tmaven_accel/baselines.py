"""Headless, NumPy 2.x-compatible exact baselines from tMAVEN (v0.3.0).

Preserves the exact algorithms, data layouts, and loop structures of:
  - tmaven/controllers/modeler/hmm_vb_consensus.py  (Global Consensus VB-HMM)
  - tmaven/controllers/modeler/hhmm_vmp.py          (Hierarchical HMM via VMP)
  - tmaven/controllers/modeler/fxns/hmm.py          (forward_backward, viterbi)

Only removes PyQt5 dependencies and replaces removed `np.NINF` with `-np.inf`.
"""

from dataclasses import dataclass
import numpy as np
import numba as nb
from .math_utils import psi, gammaln, invpsi, dkl_dirichlet, rev_eye


@dataclass
class HMMResult:
    model_type: str
    nstates: int
    mean: np.ndarray
    var: np.ndarray
    frac: np.ndarray
    tmatrix: np.ndarray          # Dirichlet posterior / counts (or normalized for hHMM)
    norm_tmatrix: np.ndarray     # Row-stochastic transition matrix
    elbo: float
    elbo_trace: np.ndarray
    iterations: int
    extra: dict = None


# ---------------------------------------------------------------------------
# Original tMAVEN low-level Numba kernels (single-threaded, full xi alloc)
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _orig_ln_p_normal(x, mu, var):
    out = np.zeros((x.size, mu.size), dtype=np.float64)
    for j in range(mu.size):
        if var[j] > 0.0:
            for i in range(x.size):
                out[i, j] = -0.5 * np.log(2.0 * np.pi) - 0.5 * np.log(var[j]) - 0.5 / var[j] * (x[i] - mu[j]) ** 2
        else:
            for i in range(x.size):
                out[i, j] = -np.inf
    return out


@nb.njit(cache=True)
def _orig_p_normal(x, mu, var):
    return np.exp(_orig_ln_p_normal(x, mu, var)) + 1e-300


@nb.njit(cache=True)
def orig_forward_backward(p_x_z, A, pi):
    """Exact copy of tmaven/controllers/modeler/fxns/hmm.py:forward_backward."""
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
                xi[t, k, l] = (a[t, k] * A[k, l] * p_x_z[t + 1, l] * b[t + 1, l]) / (c[t + 1] + 1e-300)

    for t in range(T):
        ln_z += np.log(c[t] + 1e-300)

    return g, xi, ln_z


@nb.njit(cache=True)
def orig_viterbi(x, mu, var, tmatrix, ppi):
    """Exact copy of tmaven/controllers/modeler/fxns/hmm.py:viterbi."""
    K = tmatrix.shape[0]
    tm = np.zeros_like(tmatrix)
    for i in range(K):
        tm[i] = tmatrix[i] / np.sum(tmatrix[i])
    ln_p_x_z = np.log(_orig_p_normal(x, mu, var))
    ln_A = np.log(tm)
    ln_ppi = np.log(ppi)
    T = x.size
    omega = np.empty((T, K), dtype=np.float64)
    zmax = np.empty((T, K), dtype=np.int64)
    omega[0] = ln_ppi + ln_p_x_z[0]
    for t in range(1, T):
        for i in range(K):
            scores = ln_A[:, i] + omega[t - 1]
            omega[t, i] = ln_p_x_z[t, i] + np.max(scores)
            zmax[t, i] = np.argmax(scores)
    zhat = np.empty(T, dtype=np.int64)
    zhat[T - 1] = np.argmax(omega[T - 1])
    for tt in range(T - 1):
        t = T - tt - 2
        zhat[t] = zmax[t + 1, zhat[t + 1]]
    return zhat


# ---------------------------------------------------------------------------
# Original tMAVEN Global Consensus VB-HMM (hmm_vb_consensus.py)
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _orig_m_updates(x, r, a0, b0, m0, beta0):
    K = r.shape[1]
    nk = np.sum(r, axis=0) + 1e-16
    xbark = np.zeros(K, dtype=np.float64)
    sk = np.zeros(K, dtype=np.float64)
    for i in range(K):
        s = 0.0
        for j in range(r.shape[0]):
            s += r[j, i] * x[j]
        xbark[i] = s / nk[i]
        v = 0.0
        for j in range(r.shape[0]):
            d = x[j] - xbark[i]
            v += r[j, i] * d * d
        sk[i] = v / nk[i]

    beta = beta0 + nk
    m = (beta0 * m0 + nk * xbark) / beta
    a = a0 + 0.5 * nk
    b = b0 + 0.5 * (nk * sk + beta0 * nk / (beta0 + nk) * (xbark - m0) ** 2)
    return a, b, m, beta, nk, xbark, sk


@nb.njit(cache=True)
def _orig_calc_lowerbound(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0, lnz):
    lt74 = 0.0
    lt77 = 0.0
    lnb0 = a0 * np.log(b0) - gammaln(a0)
    lnbk = a * np.log(b) - gammaln(a)
    hk = -lnbk - (a - 1.0) * E_lnlam + a
    Fgw = 0.0
    for i in range(m.shape[0]):
        lt74 += 0.5 * (
            np.log(beta0[i] / 2.0 / np.pi)
            + E_lnlam[i]
            - beta0[i] / beta[i]
            - beta0[i] * a[i] / b[i] * (m[i] - m0[i]) ** 2
        )
        lt74 += lnb0[i] + (a0[i] - 1.0) * E_lnlam[i] - a[i] * b0[i] / b[i]
        lt77 += 0.5 * E_lnlam[i] + 0.5 * np.log(beta[i] / 2.0 * np.pi) - 0.5 - hk[i]
        Fgw = lt74 - lt77
    Fpi = -dkl_dirichlet(pik, pi0)
    Ftm = 0.0
    for i in range(tm.shape[0]):
        Ftm -= dkl_dirichlet(tm[i], tm0[i])
    ll1 = lnz + Fgw + Fpi + Ftm
    return np.array((ll1, lnz, Fgw, Fpi, Ftm))


@nb.njit(cache=True)
def _orig_individual_e_step(x, a, b, beta, m, pik, tm):
    T = x.size
    K = m.size
    E_lntm = np.zeros_like(tm)
    E_dld = np.zeros((T, K), dtype=np.float64)
    for i in range(T):
        E_dld[i] = 1.0 / beta + a / b * (x[i] - m) ** 2
    E_lnlam = psi(a) - np.log(b)
    E_lnpi = psi(pik) - psi(np.sum(pik))
    for i in range(K):
        E_lntm[i] = psi(tm[i]) - psi(np.sum(tm[i]))

    prob = np.zeros((T, K), dtype=np.float64)
    inv_sqrt2pi = (2.0 * np.pi) ** (-0.5)
    for i in range(K):
        for j in range(T):
            val = inv_sqrt2pi * np.exp(-0.5 * (E_dld[j, i] - E_lnlam[i]))
            if val < 1e-300:
                val = 1e-300
            prob[j, i] = val

    r, xi, lnz = orig_forward_backward(prob, np.exp(E_lntm), np.exp(E_lnpi))
    return r, xi, lnz, E_lntm, E_lnlam, E_lnpi


@nb.njit(cache=True)
def _orig_consensus_outer_loop(xind, xdata, a, b, m, beta, pik, tm, m0, beta0, a0, b0, pi0, tm0, maxiters, threshold):
    """Exact inner EM loop of hmm_vb_consensus.py:outer_loop (starting from initialized params)."""
    N = xind[-1] + 1
    T_total = xdata.size
    K = m.size

    iteration = 0
    ll1 = -np.inf
    ll0 = -np.inf
    ll = np.zeros((maxiters, 5), dtype=np.float64)
    r = np.zeros((T_total, K), dtype=np.float64)

    while iteration < maxiters:
        r = np.zeros((T_total, K), dtype=np.float64)
        xi_sum = np.zeros((K, K), dtype=np.float64)
        pi_sum = np.zeros(K, dtype=np.float64)
        ll0 = ll1

        for Ni in range(N):
            ind = xind == Ni
            trace = xdata[ind]
            ri, xii, lnzi, E_lntmi, E_lnlami, E_lnpii = _orig_individual_e_step(trace, a, b, beta, m, pik, tm)
            r[ind] = ri
            pi_sum += ri[0]
            xi_sum += xii.sum(0)
            lli = _orig_calc_lowerbound(a, b, m, beta, pik, tm, E_lnlami, a0, b0, m0, beta0, pi0, tm0, lnzi)
            ll[iteration] += lli
        ll1 = ll[iteration, 0]

        if iteration > 1:
            dl = np.abs(ll0 - ll1) / np.abs(ll0)
            if dl < threshold or np.isnan(ll1):
                break

        a, b, m, beta, nk, xbark, sk = _orig_m_updates(xdata, r, a0, b0, m0, beta0)
        pik = pi0 + pi_sum
        tm = tm0 + xi_sum
        iteration += 1

    _, _, _, E_lntm, E_lnlam, E_lnpi = _orig_individual_e_step(xdata[:1], a, b, beta, m, pik, tm)
    return r, a, b, m, beta, pik, tm, E_lnlam, E_lnpi, E_lntm, ll[: iteration + 1 if iteration < maxiters else maxiters], iteration


def default_consensus_priors(X, nstates):
    xdata = np.asarray(X, dtype=np.float64).ravel()
    mu_prior = np.percentile(xdata, np.linspace(0, 100, nstates + 2))[1:-1]
    beta_prior = np.ones(nstates, dtype=np.float64) * 0.25
    a_prior = np.ones(nstates, dtype=np.float64) * 2.5
    b_prior = np.ones(nstates, dtype=np.float64) * 0.01
    pi_prior = np.ones(nstates, dtype=np.float64) * 1.0
    tm_prior = np.ones((nstates, nstates), dtype=np.float64) * 1.0
    return (mu_prior, beta_prior, a_prior, b_prior, pi_prior, tm_prior)


def init_consensus_params(X, nstates, priors, rng=None):
    """Reproduces tMAVEN's consensus HMM parameter initialization (with explicit RNG for reproducibility)."""
    if rng is None:
        rng = np.random.default_rng()
    N = X.shape[0]
    xdata = np.ascontiguousarray(X, dtype=np.float64).ravel()
    m0, beta0, a0, b0, pi0, tm0 = priors
    mu = m0.copy()
    var = b0 / a0

    prob = _orig_p_normal(xdata, mu, var)
    r = prob / (prob.sum(axis=1, keepdims=True) + 1e-10)
    a, b, _, beta, nk, _, _ = _orig_m_updates(xdata, r, a0, b0, m0, beta0)
    m = m0 + rng.normal(size=nstates) / np.sqrt(beta)
    m = np.sort(m)
    prob = _orig_p_normal(xdata, m, b / a)
    r = prob / (prob.sum(axis=1, keepdims=True) + 1e-10)
    a, b, _, beta, nk, _, _ = _orig_m_updates(xdata, r, a, b, m, beta)

    pik = np.sqrt(nk + 1.0)
    tm = tm0.copy()
    paths = orig_viterbi(xdata, m, b / a, tm, pik)
    for k in range(nstates):
        keep = paths == k
        if keep.sum() > 0:
            pik[k] = float(keep.sum()) / float(xdata.size) * np.sqrt(float(N))
            for kk in range(nstates):
                if k != kk:
                    tm[k, kk] = np.sum((paths[1:] == kk) & (paths[:-1] == k)) + 1.0
            tm[k] /= np.sum(tm[k]) * 10.0
            tm[k, k] = 1.0 - np.sum(tm[k])
            tm *= np.sqrt(float(N))
    tm = np.maximum(tm, 1e-6)
    pik = np.maximum(pik, 1e-6)
    return a, b, m, beta, pik, tm


def baseline_consensus_vb_hmm(
    X,
    nstates=2,
    maxiters=1000,
    threshold=1e-10,
    nrestarts=4,
    priors=None,
    init_list=None,
    seed=42,
):
    """Exact original tMAVEN Consensus VB-HMM baseline."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X.shape
    if priors is None:
        priors = default_consensus_priors(X, nstates)
    m0, beta0, a0, b0, pi0, tm0 = priors

    xind = np.repeat(np.arange(N, dtype=np.int64), T)
    xdata = X.ravel()

    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_consensus_params(X, nstates, priors, rng) for _ in range(nrestarts)]

    best_elbo = -np.inf
    best_out = None
    for init_params in init_list:
        a, b, m, beta, pik, tm = [arr.copy() for arr in init_params]
        r, a, b, m, beta, pik, tm, E_lnlam, E_lnpi, E_lntm, ll, iters = _orig_consensus_outer_loop(
            xind, xdata, a, b, m, beta, pik, tm, m0, beta0, a0, b0, pi0, tm0, maxiters, threshold
        )
        elbo = float(ll[-1, 0])
        if np.isfinite(elbo) and elbo > best_elbo:
            best_elbo = elbo
            best_out = (r, a, b, m, beta, pik, tm, E_lnlam, ll, iters)

    r, a, b, m, beta, pik, tm, E_lnlam, ll, iters = best_out
    ppi = r.sum(axis=0)
    ppi /= ppi.sum()
    var = 1.0 / np.exp(E_lnlam)
    norm_tm = tm / tm.sum(axis=1, keepdims=True)
    return HMMResult(
        model_type="baseline_consensus_vb_hmm",
        nstates=nstates,
        mean=m,
        var=var,
        frac=ppi,
        tmatrix=tm,
        norm_tmatrix=norm_tm,
        elbo=float(ll[-1, 0]),
        elbo_trace=ll[:, 0],
        iterations=int(iters),
        extra={"a": a, "b": b, "beta": beta, "pi": pik},
    )


# ---------------------------------------------------------------------------
# Original tMAVEN Hierarchical HMM via VMP (hhmm_vmp.py — pure Python FB!)
# ---------------------------------------------------------------------------

def _orig_getprior(bound, guess, tm):
    tolerance = 1.0
    out = guess.copy()
    newout = out.copy()
    while True:
        for i in range(tm.shape[1]):
            newout[:, i] = invpsi(psi(np.sum(out[:, i])) + np.log(tm[:, i]))
        newout *= bound / np.sum(newout)
        if np.sum(np.abs(newout - out)) < tolerance:
            return newout
        out = newout.copy()


def init_hhmm_2level(X, M=2, K=2, guess=None, rng=None):
    """Exact initialization matching tMAVEN hhmm_vmp.py:initialize for depth_vec=[M], prod_states=K."""
    if rng is None:
        rng = np.random.default_rng()
    if guess is None:
        guess = np.linspace(0.0, 1.0, K)
    dat = np.asarray(X, dtype=np.float64).ravel()
    total_pts = dat.size

    # Level 1 (bottom): M nodes, each K states
    pi1 = np.full((M, K), 1.0 / K, dtype=np.float64)
    tm1 = np.empty((M, K, K), dtype=np.float64)
    exit1 = np.empty((M, K), dtype=np.float64)
    tm_exit_alpha1 = np.empty((M, K + 1, K), dtype=np.float64)
    pi_alpha1 = np.empty((M, K), dtype=np.float64)

    bound1 = total_pts / M / 20.0
    carryover = 0.0
    for j in range(M):
        t = rev_eye(K) * (0.1 + rng.random((K, K))) / 5.0 + np.eye(K)
        ex = t.min(axis=0) / 10.0
        temp = np.vstack((t, ex[None, :]))
        col_sum = temp.sum(axis=0)
        tm1[j] = t / col_sum
        exit1[j] = ex / col_sum
        temp = np.vstack((tm1[j], exit1[j][None, :]))
        temp2 = np.diag(-np.log(tm1[j]))
        temp2 = 1.0 - temp2 / np.sum(temp2)
        guess_tm_ex = (bound1 / M * temp) * temp2[None, :]
        guess_pi = (bound1 / M * pi1[j]).reshape(-1, 1)
        tm_exit_alpha1[j] = _orig_getprior(bound1, guess_tm_ex, temp)
        pi_alpha1[j] = _orig_getprior(bound1, guess_pi, pi1[j].reshape(-1, 1)).ravel()
        carryover += np.sum(tm_exit_alpha1[j][-1, :])

    # Level 0 (top): 1 node, M states
    pi0 = np.full(M, 1.0 / M, dtype=np.float64)
    t0 = np.eye(M) * (0.1 + rng.random((M, M))) / 5.0 + rev_eye(M)
    ex0 = t0.min(axis=0) / 10.0
    temp0 = np.vstack((t0, ex0[None, :]))
    col_sum0 = temp0.sum(axis=0)
    tm0 = t0 / col_sum0
    exit0 = ex0 / col_sum0
    temp0 = np.vstack((tm0, exit0[None, :]))
    bound0 = carryover / 20.0
    temp2_0 = np.diag(-np.log(tm0))
    temp2_0 = 1.0 - temp2_0 / np.sum(temp2_0)
    guess_tm_ex0 = (bound0 * temp0) * temp2_0[None, :]
    guess_pi0 = (bound0 * pi0).reshape(-1, 1)
    tm_exit_alpha0 = _orig_getprior(bound0, guess_tm_ex0, temp0)
    pi_alpha0 = _orig_getprior(bound0, guess_pi0, pi0.reshape(-1, 1)).ravel()

    mixture_mix = np.full(K, 1.0 / K, dtype=np.float64)
    mixture_alpha = mixture_mix * total_pts / 10.0
    a = np.ones(K, dtype=np.float64)
    b = np.full(K, np.var(dat, ddof=1) / (K ** 2), dtype=np.float64)
    beta = np.full(K, 1e2, dtype=np.float64)
    mu = np.asarray(guess, dtype=np.float64).copy()

    return {
        "M": M,
        "K": K,
        "pi0": pi0,
        "tm0": tm0,
        "exit0": exit0,
        "tm_exit_alpha0": tm_exit_alpha0,
        "pi_alpha0": pi_alpha0,
        "pi1": pi1,
        "tm1": tm1,
        "exit1": exit1,
        "tm_exit_alpha1": tm_exit_alpha1,
        "pi_alpha1": pi_alpha1,
        "mixture_mix": mixture_mix,
        "mixture_alpha": mixture_alpha,
        "a": a,
        "b": b,
        "beta": beta,
        "mu": mu,
    }


@nb.njit(cache=True)
def _orig_gauss_prob_evaluate(data, post_a, post_b, post_beta, post_mu):
    a_t = post_a.flatten()
    b_t = post_b.flatten()
    beta_t = post_beta.flatten()
    m_t = post_mu.flatten()
    conprob = (
        -np.log(2.0 * np.pi)
        + psi(a_t)
        - np.log(b_t)
        - (a_t / (2.0 * b_t) * (1.0 / beta_t + m_t ** 2))
        + a_t / (2.0 * b_t) * (-data ** 2 + 2.0 * post_mu * data).T
    )
    conprob = np.exp(conprob.T)
    for i in range(conprob.shape[0]):
        for j in range(conprob.shape[1]):
            if conprob[i, j] == 0.0:
                conprob[i, j] = 2.22044604925e-16
    conprob *= 1.0 / np.sum(conprob, 0)
    return conprob.T


def _orig_dirichlet_update(update_alpha, hyper_alpha, phi, bound):
    if hyper_alpha.shape[1] == 1:
        message = np.sum(phi, 0).reshape(-1, 1)
        phi_u = (hyper_alpha - 1.0) + message
        update_alpha = phi_u + 1.0
    else:
        update_alpha = phi + 1.0 + hyper_alpha
    update_mix = np.empty_like(update_alpha)
    for i in range(update_alpha.shape[1]):
        update_mix[:, i] = np.exp(psi(update_alpha[:, i]) - psi(np.sum(update_alpha[:, i])))
    update_mix *= 1.0 / np.sum(update_mix, 0)
    lowerbound = bound
    for i in range(update_alpha.shape[1]):
        lowerbound = lowerbound - dkl_dirichlet(update_alpha[:, i], hyper_alpha[:, i])
    return update_alpha, update_mix, lowerbound


def _orig_gauss_update(data, update_a, update_b, update_beta, update_mu, hyper_a, hyper_b, hyper_beta, hyper_mu, hyper_mixture_mix, conprob, i, bound):
    message_mu = np.zeros((2, len(data)))
    message_mu[0, :] = data * hyper_a[i, 0] / hyper_b[i, 0]
    message_mu[1, :] = -np.ones(len(data)) * hyper_a[i, 0] / (2.0 * hyper_b[i, 0])
    message_mu *= conprob
    phi_mu = np.array([hyper_beta[i, 0] * hyper_mu[i, 0], -hyper_beta[i, 0] / 2.0]) + np.sum(message_mu, 1)
    update_beta[i, 0] = -2.0 * phi_mu[1]
    update_mu[i, 0] = phi_mu[0] / update_beta[i, 0]

    message_prec = np.zeros((2, len(data)))
    message_prec[0, :] = -0.5 * (
        data ** 2 - 2.0 * data * update_mu[i, 0] + update_mu[i, 0] ** 2 + 1.0 / update_beta[i, 0]
    )
    message_prec[1, :] = 0.5
    message_prec *= conprob
    phi_prec = np.array([-hyper_b[i, 0], hyper_a[i, 0] - 1.0]) + np.sum(message_prec, 1)
    update_b[i, 0] = -phi_prec[0]
    update_a[i, 0] = phi_prec[1] + 1.0

    lb_mu = -(
        (update_beta[i, 0] * update_mu[i, 0] - hyper_beta[i, 0] * hyper_mu[i, 0]) * update_mu[i, 0]
        + (-update_beta[i, 0] / 2.0 + hyper_beta[i, 0] / 2.0) * (update_mu[i, 0] ** 2 + 1.0 / update_beta[i, 0])
        + 0.5
        * (
            np.log(update_beta[i, 0])
            - update_beta[i, 0] * update_mu[i, 0] ** 2
            - np.log(hyper_beta[i, 0])
            + hyper_beta[i, 0] * hyper_mu[i, 0] ** 2
        )
    )
    lb_prec = (
        (-update_b[i, 0] + hyper_b[i, 0]) * (update_a[i, 0] / update_b[i, 0])
        + (update_a[i, 0] - hyper_a[i, 0]) * (psi(update_a[i, 0]) - np.log(update_b[i, 0]))
        + update_a[i, 0] * np.log(update_b[i, 0])
        - gammaln(update_a[i, 0])
        - hyper_a[i, 0] * np.log(hyper_b[i, 0])
        + gammaln(hyper_a[i, 0])
    )
    lowerbound = bound - hyper_mixture_mix[i, 0] * (lb_mu + lb_prec)
    return update_mu, update_beta, update_a, update_b, float(lowerbound)


def _orig_fb_activation(depth, path, depth_num, pi, tm, exit_, conprob, T):
    """Exact copy of tmaven/controllers/modeler/hhmm_vmp.py:fb_activation (pure Python!)."""
    scale = np.zeros((T + 1, 1))
    test = [[0 for _ in range(int(path[i - 1, -1]))] for i in range(depth, 0, -1)]
    dim = np.flip([len(i) for i in test])

    alpha_entry = [[0] * i for i in dim]
    alpha_exit = [[0] * i for i in dim]
    beta_entry = [[0] * i for i in dim]
    beta_exit = [[0] * i for i in dim]

    for i in range(depth):
        for j in range(int(path[i, -1])):
            alpha_entry[i][j] = np.ones((T, len(pi[i][j][0])))
            alpha_exit[i][j] = np.ones((T, len(pi[i][j][0])))
            beta_entry[i][j] = np.ones((T, len(pi[i][j][0])))
            beta_exit[i][j] = np.ones((T, len(pi[i][j][0])))
            if i == 0:
                alpha_entry[i][j][0] = pi[i][j][0]
            else:
                parent = int(np.unique(path[i - 1, path[i, :] == j + 1])[0])
                ca = ((j + 1) % depth_num[i]) + depth_num[i] * (((j + 1) % depth_num[i]) == 0)
                alpha_entry[i][j][0] = alpha_entry[i - 1][parent - 1][0][ca - 1] * pi[i][j][0]

    for time in range(1, T):
        for i in range(depth, 0, -1):
            for j in range(int(path[i - 1, -1])):
                if i == depth:
                    alpha_exit[i - 1][j][time - 1] = alpha_entry[i - 1][j][time - 1] * conprob[time - 1]
                    scale[time - 1][0] += np.sum(alpha_exit[i - 1][j][time - 1])
                else:
                    if i != 1:
                        child = np.unique(path[i, path[i - 1, :] == j + 1])
                        for k in range(len(child)):
                            alpha_exit[i - 1][j][time - 1][k] = np.sum(
                                alpha_exit[i][int(child[k]) - 1][time - 1] * exit_[i][int(child[k]) - 1]
                            )
                    else:
                        for k in range(int(path[i, -1])):
                            alpha_exit[i - 1][j][time - 1][k] = np.sum(alpha_exit[i][k][time - 1] * exit_[i][k])
            if i == depth:
                for j in range(int(path[i - 1, -1])):
                    alpha_exit[i - 1][j][time - 1] /= scale[time - 1]

        for i in range(depth):
            if i == 0:
                for j in range(int(path[i, -1])):
                    alpha_entry[i][j][time] = np.dot(alpha_exit[i][j][time - 1], tm[i][j].T)
            else:
                for j in range(int(path[i, -1])):
                    parent = np.unique(path[i - 1, path[i, :] == j + 1])[0]
                    ca = ((j + 1) % depth_num[i]) + depth_num[i] * (((j + 1) % depth_num[i]) == 0)
                    alpha_entry[i][j][time] = (
                        alpha_entry[i - 1][int(parent - 1)][time][ca - 1] * pi[i][j]
                        + np.dot(alpha_exit[i][j][time - 1], tm[i][j].T)
                    )

    time = T
    for i in range(depth, 0, -1):
        for j in range(int(path[i - 1, -1])):
            if i == depth:
                alpha_exit[i - 1][j][time - 1] = alpha_entry[i - 1][j][time - 1] * conprob[time - 1]
                scale[time - 1][0] += np.sum(alpha_exit[i - 1][j][time - 1])
            else:
                child = np.unique(path[i, path[i - 1, :] == i])
                for k in range(len(child)):
                    alpha_exit[i - 1][j][time - 1][k] = np.sum(
                        alpha_exit[i][int(child[k]) - 1][time - 1] * exit_[i][int(child[k]) - 1]
                    )
        if i == depth:
            for j in range(int(path[i - 1, -1])):
                alpha_exit[i - 1][j][time - 1] /= scale[time - 1]

    scale[time] = np.sum(alpha_exit[0][0][T - 1] * exit_[0][0])

    beta_exit[0][0][T - 1] = exit_[0][0] / scale[T]
    for i in range(1, depth):
        for j in range(int(path[i, -1])):
            parent = np.unique(path[i - 1, path[i, :] == j + 1])[0]
            ca = ((j + 1) % depth_num[i]) + depth_num[i] * (((j + 1) % depth_num[i]) == 0)
            beta_exit[i][j][time - 1] = beta_exit[i - 1][int(parent) - 1][T - 1][ca - 1] * exit_[i][j]

    for time in range(T - 1, 0, -1):
        for i in range(depth, 0, -1):
            for j in range(int(path[i - 1, -1])):
                if i == depth:
                    beta_entry[i - 1][j][time] = beta_exit[i - 1][j][time] * conprob[time] / scale[time]
                else:
                    child = np.unique(path[i, path[i - 1, :] == i])
                    for k in range(len(child)):
                        beta_entry[i - 1][j][time][k] = np.sum(
                            beta_entry[i][int(child[k]) - 1][time] * pi[i][int(child[k]) - 1]
                        )
        for i in range(depth):
            for j in range(int(path[i, -1])):
                if i == 0:
                    beta_exit[i][j][time - 1] = np.dot(beta_entry[i][j][time], tm[i][j])
                else:
                    parent = np.unique(path[i - 1, path[i, :] == j + 1])[0]
                    ca = ((j + 1) % depth_num[i]) + depth_num[i] * (((j + 1) % depth_num[i]) == 0)
                    beta_exit[i][j][time - 1] = (
                        beta_exit[i - 1][int(parent) - 1][time - 1][ca - 1] * exit_[i][j]
                        + np.dot(beta_entry[i][j][time], tm[i][j])
                    )

    time = 0
    for i in range(depth, 0, -1):
        for j in range(int(path[i - 1, -1])):
            if i == depth:
                beta_entry[i - 1][j][time] = beta_exit[i - 1][j][time] * conprob[time] / scale[time]
            else:
                child = np.unique(path[i, path[i - 1, :] == i])
                for k in range(len(child)):
                    beta_entry[i - 1][j][time][k] = np.sum(
                        beta_entry[i][int(child[k]) - 1][time] * pi[i][int(child[k]) - 1]
                    )

    out_a = [[0] * i for i in dim]
    out_pi = [[0] * i for i in dim]
    out_exit = [[0] * i for i in dim]
    out_gamma = [0] * dim[-1]

    for i in range(depth - 1, -1, -1):
        for j in range(int(path[i, -1])):
            out_a[i][j] = np.ones((depth_num[i + 1], depth_num[i + 1]))
            out_pi[i][j] = np.ones((1, depth_num[i + 1]))
            out_exit[i][j] = np.ones((1, depth_num[i + 1]))

    for i in range(depth):
        for j in range(int(path[i, -1])):
            for k in range(depth_num[i + 1]):
                for m in range(depth_num[i + 1]):
                    out_a[i][j][m][k] = np.sum(
                        alpha_exit[i][j][0:-1][:, k] * tm[i][j][m][k] * beta_entry[i][j][1:][:, m]
                    )
            if i != 0:
                parent = np.unique(path[i - 1, path[i, :] == j + 1])[0]
                ca = ((j + 1) % depth_num[i]) + depth_num[i] * (((j + 1) % depth_num[i]) == 0)
                out_pi[i][j] = alpha_entry[i][j][0] * beta_entry[i][j][0] + np.sum(
                    alpha_entry[i - 1][int(parent) - 1][1:].T[ca - 1] * (beta_entry[i][j][1:] * pi[i][j]).T, 1
                )
                out_exit[i][j] = alpha_exit[i][j][T - 1] * beta_exit[i][j][T - 1] + np.sum(
                    beta_exit[i - 1][int(parent) - 1][1:].T[ca - 1] * (alpha_exit[i][j][1:] * exit_[i][j]).T, 1
                )
            else:
                out_pi[i][j] = alpha_entry[i][j][0] * beta_entry[i][j][0]
                out_exit[i][j] = alpha_exit[i][j][T - 1] * beta_exit[i][j][T - 1]

    for i in range(int(path[-1, -1])):
        out_gamma[i] = alpha_exit[-1][i] * beta_exit[-1][i]

    like = float(np.sum(np.log(scale)))
    return out_a, out_pi, out_exit, out_gamma, like


def flatten_hhmm_params(post_mu, post_a, post_b, post_pi0, post_tm0, post_exit0, post_pi1, post_tm1, post_exit1):
    """Exact flattening of 2-level hHMM (M parents x K production states) to (M*K)-state HMM.

    Matches tmaven_paper/analyse/analyze_hHMM.py lines 17-50.
    """
    M = post_pi0.size
    K = post_mu.size
    S = M * K
    flat_tm = np.zeros((S, S), dtype=np.float64)

    # Column-stochastic -> row-stochastic
    tm0_row = post_tm0.T.copy()
    tm0_row /= tm0_row.sum(axis=1, keepdims=True)
    tm1_rows = np.empty_like(post_tm1)
    for j in range(M):
        t = post_tm1[j].T.copy()
        t /= t.sum(axis=1, keepdims=True)
        tm1_rows[j] = t

    for j in range(M):
        for j2 in range(M):
            if j == j2:
                flat_tm[j * K : (j + 1) * K, j * K : (j + 1) * K] = tm1_rows[j]
            else:
                flat_tm[j * K : (j + 1) * K, j2 * K : (j2 + 1) * K] = (
                    np.outer(post_exit1[j], post_pi1[j2]) * tm0_row[j, j2]
                )
    flat_tm /= flat_tm.sum(axis=1, keepdims=True)

    mu = np.tile(post_mu.ravel(), M)
    var = np.tile((post_b / post_a).ravel(), M)
    # Match analyze_hHMM.py steady-state/initial weighting
    upper_pi = post_exit0 * post_pi0
    pi = np.zeros(S, dtype=np.float64)
    if M == 2:
        pi[:K] = upper_pi[0] * post_pi1[0] * post_exit1[1]
        pi[K:] = upper_pi[1] * post_pi1[1] * post_exit1[0]
    else:
        for j in range(M):
            pi[j * K : (j + 1) * K] = upper_pi[j] * post_pi1[j]
    pi /= pi.sum()
    return flat_tm, mu, var, pi


def baseline_vmp_hhmm(
    X,
    M=2,
    K=2,
    max_iter=100,
    tol=1e-4,
    restarts=2,
    guess=None,
    init_list=None,
    seed=42,
    select_best=True,
):
    """Exact original tMAVEN VMP hHMM baseline (pure Python fb_activation)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X.shape
    fulldata = X.ravel()
    depth = 2
    path = np.vstack((np.ones(M), np.arange(1, M + 1, dtype=np.float64)))
    depth_num = [1, M, K]

    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_hhmm_2level(X, M=M, K=K, guess=guess, rng=rng) for _ in range(restarts + 1)]

    best_ev = -np.inf
    best_res = None

    for init_d in init_list:
        post_pi = [[init_d["pi0"].reshape(1, M).copy()], [init_d["pi1"][j].reshape(1, K).copy() for j in range(M)]]
        post_tm = [[init_d["tm0"].copy()], [init_d["tm1"][j].copy() for j in range(M)]]
        post_exit = [[init_d["exit0"].copy()], [init_d["exit1"][j].copy() for j in range(M)]]
        prior_tm_exit_alpha = [[init_d["tm_exit_alpha0"].copy()], [init_d["tm_exit_alpha1"][j].copy() for j in range(M)]]
        post_tm_exit_alpha = [[init_d["tm_exit_alpha0"].copy()], [init_d["tm_exit_alpha1"][j].copy() for j in range(M)]]
        prior_pi_alpha = [[init_d["pi_alpha0"].reshape(-1, 1).copy()], [init_d["pi_alpha1"][j].reshape(-1, 1).copy() for j in range(M)]]
        post_pi_alpha = [[init_d["pi_alpha0"].reshape(-1, 1).copy()], [init_d["pi_alpha1"][j].reshape(-1, 1).copy() for j in range(M)]]

        prior_a = init_d["a"].reshape(-1, 1).copy()
        prior_b = init_d["b"].reshape(-1, 1).copy()
        prior_beta = init_d["beta"].reshape(-1, 1).copy()
        prior_mu = init_d["mu"].reshape(-1, 1).copy()
        prior_mixture_mix = init_d["mixture_mix"].reshape(-1, 1).copy()
        prior_mixture_alpha = init_d["mixture_alpha"].reshape(-1, 1).copy()

        post_a = prior_a.copy()
        post_b = prior_b.copy()
        post_beta = prior_beta.copy()
        post_mu = prior_mu.copy()
        post_mixture_alpha = prior_mixture_alpha.copy()

        gamma_all = np.zeros((N * T, K), dtype=np.float64)
        record_evidence = []
        count = 1
        while True:
            tempev = np.zeros(N, dtype=np.float64)
            acc_a = [[None], [None] * M]
            acc_pi = [[None], [None] * M]
            acc_exit = [[None], [None] * M]

            for index in range(N):
                temp = X[index]
                conprob = _orig_gauss_prob_evaluate(temp, post_a, post_b, post_beta, post_mu)
                out_a, out_pi, out_exit, out_gamma, like = _orig_fb_activation(
                    depth, path, depth_num, post_pi, post_tm, post_exit, conprob, T
                )
                tempev[index] = like
                for i in range(depth):
                    for j in range(int(path[i, -1])):
                        if index == 0:
                            acc_a[i][j] = out_a[i][j].copy()
                            acc_pi[i][j] = out_pi[i][j].copy()
                            acc_exit[i][j] = out_exit[i][j].copy()
                        else:
                            acc_a[i][j] += out_a[i][j]
                            acc_pi[i][j] += out_pi[i][j]
                            acc_exit[i][j] += out_exit[i][j]
                g_sum = np.zeros((T, K), dtype=np.float64)
                for j in range(M):
                    g_sum += out_gamma[j]
                gamma_all[index * T : (index + 1) * T, :] = g_sum

            evidence = float(np.sum(tempev))
            for i in range(depth):
                for j in range(int(path[i, -1])):
                    tm_ex_a, tm_ex_mix, evidence = _orig_dirichlet_update(
                        post_tm_exit_alpha[i][j],
                        prior_tm_exit_alpha[i][j],
                        np.vstack((acc_a[i][j], acc_exit[i][j][None, :])),
                        evidence,
                    )
                    pi_a, pi_mix, evidence = _orig_dirichlet_update(
                        post_pi_alpha[i][j],
                        prior_pi_alpha[i][j],
                        acc_pi[i][j].reshape(1, -1),
                        evidence,
                    )
                    post_tm_exit_alpha[i][j] = tm_ex_a
                    post_pi_alpha[i][j] = pi_a
                    post_tm[i][j] = tm_ex_mix[:-1, :]
                    post_exit[i][j] = tm_ex_mix[-1, :]
                    post_pi[i][j] = pi_mix.T

            for k_idx in range(K):
                post_mu, post_beta, post_a, post_b, evidence = _orig_gauss_update(
                    fulldata,
                    post_a,
                    post_b,
                    post_beta,
                    post_mu,
                    prior_a,
                    prior_b,
                    prior_beta,
                    prior_mu,
                    prior_mixture_mix,
                    gamma_all[:, k_idx],
                    k_idx,
                    evidence,
                )

            post_mixture_alpha, _ = _orig_dirichlet_update(
                post_mixture_alpha, prior_mixture_alpha, gamma_all, evidence
            )[:2]

            record_evidence.append(evidence)
            count += 1
            if count > 2:
                diag = abs(record_evidence[-1] - record_evidence[-2]) / abs(record_evidence[-1])
                if diag < tol or count > max_iter:
                    break

        ev = record_evidence[-1]
        if (not select_best) or (np.isfinite(ev) and ev > best_ev):
            best_ev = ev
            best_res = (
                post_mu.ravel().copy(),
                post_a.ravel().copy(),
                post_b.ravel().copy(),
                post_beta.ravel().copy(),
                post_pi[0][0].ravel().copy(),
                post_tm[0][0].copy(),
                post_exit[0][0].copy(),
                np.array([p.ravel() for p in post_pi[1]]),
                np.array(post_tm[1]),
                np.array(post_exit[1]),
                np.array(record_evidence, dtype=np.float64),
                count - 1,
            )

    pmu, pa, pb, pbeta, ppi0, ptm0, pex0, ppi1, ptm1, pex1, ev_trace, iters = best_res
    flat_tm, mu, var, pi = flatten_hhmm_params(pmu, pa, pb, ppi0, ptm0, pex0, ppi1, ptm1, pex1)
    return HMMResult(
        model_type="baseline_vmp_hhmm",
        nstates=M * K,
        mean=mu,
        var=var,
        frac=pi,
        tmatrix=flat_tm,
        norm_tmatrix=flat_tm,
        elbo=float(ev_trace[-1]),
        elbo_trace=ev_trace,
        iterations=int(iters),
        extra={
            "post_mu": pmu,
            "post_a": pa,
            "post_b": pb,
            "post_beta": pbeta,
            "post_pi0": ppi0,
            "post_tm0": ptm0,
            "post_exit0": pex0,
            "post_pi1": ppi1,
            "post_tm1": ptm1,
            "post_exit1": pex1,
        },
    )
