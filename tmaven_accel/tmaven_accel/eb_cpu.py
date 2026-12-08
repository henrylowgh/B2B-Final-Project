"""Multi-core Numba CPU Accelerated Empirical Bayes HMM (ebHMM / ebFRET).

Accelerates `tmaven/controllers/modeler/hmm_eb.py` (van de Meent et al., Biophys. J. 2014):
  - Eliminates `xdata[xind == Ni]` O(N^2 T) boolean mask scan
  - Uses fused register-resident Forward-Backward (zero (T-1, K, K) `xi` allocation)
  - Enables `nb.prange(N)` multi-core parallelism across all N traces in every EB outer step
"""

import numpy as np
import numba as nb
from .math_utils import psi, psi_scalar, trigamma, invpsi, gammaln, dkl_dirichlet
from .baselines import HMMResult, default_consensus_priors, orig_viterbi, _orig_p_normal, _orig_m_updates
from .consensus_cpu import _fused_e_step_trace, _calc_kl_terms


@nb.njit(cache=True)
def _vb_trace_eb_inner(x, m_init, var_init, tm_init, m0, beta0, a0, b0, pi0, tm0, maxiters, threshold):
    """Fused per-trace VBEM inner loop for Empirical Bayes HMM."""
    T = x.size
    K = m0.size
    # Initialize responsibilities
    prob = _orig_p_normal(x, m_init, var_init)
    r0 = np.empty((T, K), dtype=np.float64)
    for t in range(T):
        row = prob[t] + 0.01
        r0[t] = row / np.sum(row)

    a, b, m, beta, _, _, _ = _orig_m_updates(x, r0, a0, b0, m0, beta0)
    pik = pi0 + np.sum(r0, axis=0)
    tm = tm_init.copy()

    alpha_buf = np.empty((T, K), dtype=np.float64)
    c_buf = np.empty(T, dtype=np.float64)
    E_lntm = np.empty((K, K), dtype=np.float64)

    ll0 = -np.inf
    ll1 = -np.inf
    nk = np.ones(K, dtype=np.float64)
    sx = np.zeros(K, dtype=np.float64)
    sxx_c = np.zeros(K, dtype=np.float64)
    pi_0 = np.zeros(K, dtype=np.float64)
    xi_sum = np.zeros((K, K), dtype=np.float64)

    for it in range(maxiters):
        E_lnlam = psi(a) - np.log(b)
        E_lnpi = psi(pik) - psi_scalar(np.sum(pik))
        for i in range(K):
            ps = psi_scalar(np.sum(tm[i]))
            for j in range(K):
                E_lntm[i, j] = psi_scalar(tm[i, j]) - ps
        A_tilde = np.exp(E_lntm)
        pi_tilde = np.exp(E_lnpi)

        nk, sx, sxx_c, pi_0, xi_sum, ln_z = _fused_e_step_trace(
            x, A_tilde, pi_tilde, m, 1.0 / beta, a / b, E_lnlam, alpha_buf, c_buf
        )
        kl = _calc_kl_terms(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0)
        ll0 = ll1
        ll1 = ln_z + kl
        if it > 1 and ((ll1 - ll0) / abs(ll0) < threshold or np.isnan(ll1)):
            break

        nk_s = nk + 1e-16
        xbark = sx / nk_s
        diff_ref = xbark - m
        sk = np.maximum(sxx_c / nk_s - diff_ref * diff_ref, 0.0)
        beta = beta0 + nk_s
        m = (beta0 * m0 + nk_s * xbark) / beta
        a = a0 + 0.5 * nk_s
        b = b0 + 0.5 * (nk_s * sk + beta0 * nk_s / (beta0 + nk_s) * (xbark - m0) ** 2)
        pik = pi0 + pi_0
        tm = tm0 + xi_sum

    nk_s = nk + 1e-16
    xbark = sx / nk_s
    diff_ref = xbark - m
    sk = np.maximum(sxx_c / nk_s - diff_ref * diff_ref, 0.0)
    Ez_excl0 = np.maximum(nk - pi_0, 0.0)
    return m, beta, a, b, pik, tm, Ez_excl0, pi_0, xi_sum, xbark, sk, ll1


@nb.njit(cache=True)
def _h_step_normgamma(w_m, w_beta, w_a, w_b):
    N, K = w_m.shape
    E_l = np.sum(w_a / w_b, axis=0) / N
    log_E_l = np.log(E_l)
    E_ml = np.sum(w_m * w_a / w_b, axis=0) / N
    E_m2l = np.sum(1.0 / w_beta + (w_m ** 2) * w_a / w_b, axis=0) / N
    E_log_l = np.sum(psi(w_a) - np.log(w_b), axis=0) / N

    a = np.full(K, 2.0, dtype=np.float64)
    for _ in range(200):
        a_old = a.copy()
        g = psi(a) - np.log(a) - (E_log_l - log_E_l)
        H = trigamma(a) - 1.0 / a
        a = np.maximum(a - g / H, 1.0 + 1e-3 * (a - 1.0))
        if np.all(np.abs(a - a_old) / a < 1e-6):
            break

    u_m = E_ml / E_l
    u_beta = np.maximum(1.0 / np.maximum(E_m2l - (E_ml ** 2) / E_l, 1e-12), 1e-3)
    u_a = np.maximum(a, 1.001)
    u_b = u_a / E_l
    return u_m, u_beta, u_a, u_b


@nb.njit(cache=True)
def _estimate_dirichlet(pnk):
    N, K = pnk.shape
    E = np.zeros(K, dtype=np.float64)
    for n in range(N):
        pn0 = psi_scalar(np.sum(pnk[n]) + 1e-16)
        for k in range(K):
            E[k] += (psi_scalar(pnk[n, k] + 1e-16) - pn0) / float(N)
    alpha = np.ones(K, dtype=np.float64)
    last_pa0 = np.inf
    for _ in range(500):
        pa0 = psi_scalar(np.sum(alpha) + 1e-16)
        for k in range(K):
            alpha[k] = invpsi(pa0 + E[k] + 1e-16)
        if abs(pa0 - last_pa0) <= 1e-8 * (1.0 + abs(pa0)):
            break
        last_pa0 = pa0
    return alpha


@nb.njit(parallel=True, cache=True)
def _eb_step_all_traces_parallel(X, emp_mu, emp_beta, emp_a, emp_b, emp_pi, emp_tm, maxiters, threshold):
    N = X.shape[0]
    K = emp_mu.size
    pos_mu = np.empty((N, K), dtype=np.float64)
    pos_beta = np.empty((N, K), dtype=np.float64)
    pos_a = np.empty((N, K), dtype=np.float64)
    pos_b = np.empty((N, K), dtype=np.float64)
    pos_pi = np.empty((N, K), dtype=np.float64)
    pos_tm = np.empty((N, K, K), dtype=np.float64)
    E_z = np.empty((N, K), dtype=np.float64)
    E_z1 = np.empty((N, K), dtype=np.float64)
    E_zz = np.empty((N, K, K), dtype=np.float64)
    E_x = np.empty((N, K), dtype=np.float64)
    V_x = np.empty((N, K), dtype=np.float64)
    Ls = np.empty(N, dtype=np.float64)

    var_init = emp_b / emp_a
    for n in nb.prange(N):
        m, bt, a, b, pk, tm, ez, ez1, ezz, xb, sk, lln = _vb_trace_eb_inner(
            X[n], emp_mu, var_init, emp_tm, emp_mu, emp_beta, emp_a, emp_b, emp_pi, emp_tm, maxiters, threshold
        )
        pos_mu[n] = m
        pos_beta[n] = bt
        pos_a[n] = a
        pos_b[n] = b
        pos_pi[n] = pk
        pos_tm[n] = tm
        E_z[n] = ez
        E_z1[n] = ez1
        E_zz[n] = ezz
        E_x[n] = xb
        V_x[n] = sk
        Ls[n] = lln

    return pos_mu, pos_beta, pos_a, pos_b, pos_pi, pos_tm, E_z, E_z1, E_zz, E_x, V_x, np.sum(Ls)


def eb_hmm_cpu(X, nstates=2, max_outer=30, max_inner=100, threshold=1e-6, nrestarts=2, seed=42):
    """Multi-core Empirical Bayes HMM (ebFRET) matching tmaven/controllers/modeler/hmm_eb.py."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X.shape
    xdata = X.ravel()
    rng = np.random.default_rng(seed)

    _, beta_p, a_p, b_p, pi_p, tm_p = default_consensus_priors(X, nstates)
    xlim = np.linspace(0.0, 100.0, nstates + 1)

    best_L = -np.inf
    best_out = None

    for _ in range(nrestarts):
        cuts = rng.random(nstates) * (xlim[1:] - xlim[:-1]) + xlim[:-1]
        emp_mu = np.sort(np.percentile(xdata, cuts))
        var0 = np.full(nstates, np.var(xdata) / float(nstates))
        prob = _orig_p_normal(xdata, emp_mu, var0)
        r = prob / np.sum(prob, axis=1, keepdims=True)
        emp_a, emp_b, _, emp_beta, nk, _, _ = _orig_m_updates(xdata, r, a_p, b_p, emp_mu, beta_p)
        emp_pi = np.sqrt(nk + 1.0)
        emp_tm = tm_p.copy()
        paths = orig_viterbi(xdata, emp_mu, emp_b / emp_a, emp_tm, emp_pi)
        for k in range(nstates):
            keep = paths == k
            if keep.sum() > 0:
                emp_pi[k] = float(keep.sum()) / float(xdata.size) * np.sqrt(float(N))
                for kk in range(nstates):
                    if k != kk:
                        emp_tm[k, kk] = np.sum((paths[1:] == kk) & (paths[:-1] == k)) + 1e-3
                emp_tm[k] /= np.sum(emp_tm[k]) * 10.0
                emp_tm[k, k] = 1.0 - np.sum(emp_tm[k])
                emp_tm *= np.sqrt(float(N))

        L_trace = []
        for it in range(max_outer):
            pos_mu, pos_beta, pos_a, pos_b, pos_pi, pos_tm, E_z, E_z1, E_zz, E_x, V_x, L_sum = (
                _eb_step_all_traces_parallel(X, emp_mu, emp_beta, emp_a, emp_b, emp_pi, emp_tm, max_inner, threshold)
            )
            L_trace.append(float(L_sum))
            if it >= 2 and (abs(L_trace[-1] - L_trace[-2]) < threshold * abs(L_trace[-2]) or abs(L_trace[-1] - L_trace[-2]) < 0.01):
                break

            # Empirical Bayes H-step (update shared prior hyperparameters across N molecules)
            w_mu, w_beta, w_a, w_b, w_tm, w_pi = pos_mu, pos_beta, pos_a, pos_b, pos_tm, pos_pi
            for _ in range(25):
                emp_mu, emp_beta, emp_a, emp_b = _h_step_normgamma(w_mu, w_beta, w_a, w_b)
                for k in range(nstates):
                    emp_tm[k] = _estimate_dirichlet(w_tm[:, k, :])
                emp_pi = _estimate_dirichlet(w_pi)
                w_pi = emp_pi[None, :] + E_z1
                w_tm = emp_tm[None, :, :] + E_zz
                w_beta = emp_beta[None, :] + E_z
                w_mu = (E_z * E_x + emp_beta[None, :] * emp_mu[None, :]) / w_beta
                w_a = 0.5 * E_z + emp_a[None, :]
                w_b = emp_b[None, :] + 0.5 * (E_z * V_x + (E_z * emp_beta[None, :] / w_beta) * ((E_x - emp_mu[None, :]) ** 2))

        if np.isfinite(L_trace[-1]) and L_trace[-1] > best_L:
            best_L = L_trace[-1]
            frac = (E_z + 1.0).sum(axis=0)
            frac /= frac.sum()
            best_out = (emp_mu.copy(), (emp_b / emp_a).copy(), frac, emp_tm.copy(), np.array(L_trace), len(L_trace))

    mu, var, frac, tm, L_arr, iters = best_out
    norm_tm = tm / tm.sum(axis=1, keepdims=True)
    return HMMResult(
        model_type="cpu_parallel_eb_hmm",
        nstates=nstates,
        mean=mu,
        var=var,
        frac=frac,
        tmatrix=tm,
        norm_tmatrix=norm_tm,
        elbo=float(L_arr[-1]),
        elbo_trace=L_arr,
        iterations=int(iters),
    )
