"""Multi-core Numba CPU Accelerated Composite HMM (Per-Trace VB-HMM + VB-GMM).

Exact mathematical match to tmaven_paper/analyse/analyze_vbHMM_GMM.py +
tmaven/controllers/modeler/hmm_vb.py + gmm_vb.py, eliminating:
  - Inner-loop `np.percentile(np.concatenate(dataset))` recomputation (N*K times!)
  - Full (T-1, K, K) `xi` tensor allocations per trace
  - Serial Python loop over N traces (parallelized with nb.prange)
"""

from math import exp, log, pi as M_PI
import numpy as np
import numba as nb
from .math_utils import psi, psi_scalar, gammaln, dkl_dirichlet
from .consensus_cpu import _fused_e_step_trace, _calc_kl_terms


@nb.njit(cache=True)
def _kmeans_1d_trace(x, K, seed):
    """Fast 1D k-means matching tmaven/controllers/modeler/kmeans.py."""
    np.random.seed(seed)
    T = x.size
    if K == 1:
        mu = np.array([np.mean(x)], dtype=np.float64)
        var = np.array([max(np.var(x), 1e-6)], dtype=np.float64)
        ppi = np.array([1.0], dtype=np.float64)
        return mu, var, ppi

    xmean = np.mean(x)
    xstd = np.std(x)
    if xstd < 1e-12:
        xstd = 1.0
    xn = (x - xmean) / xstd
    delta = np.max(xn) - np.min(xn)

    mu = np.empty(K, dtype=np.float64)
    for k in range(K):
        mu[k] = xn[np.random.randint(0, T)] + np.random.normal() * delta / 10.0
    mu.sort()

    r = np.zeros(T, dtype=np.int64)
    counts = np.zeros(K, dtype=np.float64)
    mu_new = np.zeros(K, dtype=np.float64)
    flag = True
    for _ in range(200):
        for k in range(K):
            mu_new[k] = 0.0
            counts[k] = 0.0
        for i in range(T):
            best_k = 0
            best_d = abs(xn[i] - mu[0])
            for k in range(1, K):
                d = abs(xn[i] - mu[k])
                if d < best_d:
                    best_d = d
                    best_k = k
            r[i] = best_k
            mu_new[best_k] += xn[i]
            counts[best_k] += 1.0

        any_empty = False
        for k in range(K):
            if counts[k] > 0.0:
                mu_new[k] /= counts[k]
            else:
                any_empty = True
                mu_new[k] = xn[np.random.randint(0, T)] + np.random.normal() * 1e-3
        if any_empty:
            mu_new.sort()
            flag = False
            for k in range(K):
                mu[k] = mu_new[k]
            continue

        norm_old = 0.0
        norm_diff = 0.0
        for k in range(K):
            norm_old += mu[k] * mu[k]
            d = mu_new[k] - mu[k]
            norm_diff += d * d
            mu[k] = mu_new[k]
        if flag and norm_old > 0.0 and (norm_diff / norm_old) < 1e-18:
            break
        flag = True

    out_mu = np.empty(K, dtype=np.float64)
    out_var = np.empty(K, dtype=np.float64)
    out_pi = np.empty(K, dtype=np.float64)
    for k in range(K):
        c = 0.0
        s1 = 0.0
        s2 = 0.0
        for i in range(T):
            if r[i] == k:
                c += 1.0
                s1 += x[i]
                s2 += x[i] * x[i]
        if c > 0.0:
            mk = s1 / c
            out_mu[k] = mk
            out_var[k] = max(s2 / c - mk * mk, 1e-6)
            out_pi[k] = c / float(T)
        else:
            out_mu[k] = xmean
            out_var[k] = max(xstd * xstd, 1e-6)
            out_pi[k] = 1.0 / float(K)
    return out_mu, out_var, out_pi


@nb.njit(cache=True)
def _vb_hmm_single_trace(x, K, maxiters, threshold, seed):
    """Fused single-trace VB-HMM matching tmaven/controllers/modeler/hmm_vb.py."""
    T = x.size
    mu_init, var_init, _ = _kmeans_1d_trace(x, K, seed)
    # Match hmm_vb.py: mu_mode=False uses mu_prior = mu_init
    m0 = mu_init.copy()
    beta0 = np.full(K, 0.25, dtype=np.float64)
    a0 = np.full(K, 2.5, dtype=np.float64)
    b0 = np.full(K, 0.01, dtype=np.float64)
    pi0 = np.ones(K, dtype=np.float64)
    tm0 = np.ones((K, K), dtype=np.float64)

    # Initial tmatrix (matching initialize_tmatrix)
    tm = np.ones((K, K), dtype=np.float64)
    if K > 1:
        for i in range(K):
            for j in range(K):
                tm[i, j] = 0.9 if i == j else 0.1 / (K - 1)

    # Initial responsibilities from Gaussian + 0.01 smoothing
    nk = np.zeros(K, dtype=np.float64)
    sx = np.zeros(K, dtype=np.float64)
    sxx = np.zeros(K, dtype=np.float64)
    ln2pi = log(2.0 * M_PI)
    for t in range(T):
        xt = x[t]
        row = np.empty(K, dtype=np.float64)
        srow = 0.0
        for k in range(K):
            d = xt - mu_init[k]
            v = exp(-0.5 * ln2pi - 0.5 * log(var_init[k]) - 0.5 * d * d / var_init[k]) + 0.01
            row[k] = v
            srow += v
        inv_s = 1.0 / srow
        for k in range(K):
            rk = row[k] * inv_s
            nk[k] += rk
            sx[k] += rk * xt
            sxx[k] += rk * xt * xt

    nk_safe = nk + 1e-16
    xbark = sx / nk_safe
    sk = np.maximum(sxx / nk_safe - xbark * xbark, 0.0)
    beta = beta0 + nk_safe
    m = (beta0 * m0 + nk_safe * xbark) / beta
    a = a0 + 0.5 * nk_safe
    b = b0 + 0.5 * (nk_safe * sk + beta0 * nk_safe / (beta0 + nk_safe) * (xbark - m0) ** 2)
    pik = pi0 + nk_safe

    alpha_buf = np.empty((T, K), dtype=np.float64)
    c_buf = np.empty(T, dtype=np.float64)
    E_lntm = np.empty((K, K), dtype=np.float64)

    ll0 = -np.inf
    ll1 = -np.inf
    nk_last = nk_safe.copy()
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
        nk_last = nk

        if it > 1:
            dl = (ll1 - ll0) / abs(ll0)
            if dl < threshold or np.isnan(ll1):
                break

        nk_safe = nk + 1e-16
        xbark = sx / nk_safe
        diff_ref = xbark - m
        sk = np.maximum(sxx_c / nk_safe - diff_ref * diff_ref, 0.0)
        beta = beta0 + nk_safe
        m = (beta0 * m0 + nk_safe * xbark) / beta
        a = a0 + 0.5 * nk_safe
        b = b0 + 0.5 * (nk_safe * sk + beta0 * nk_safe / (beta0 + nk_safe) * (xbark - m0) ** 2)
        pik = pi0 + pi_0
        tm = tm0 + xi_sum

    E_lnlam = psi(a) - np.log(b)
    var = 1.0 / np.exp(E_lnlam)
    frac = nk_last / np.sum(nk_last)
    return m, var, frac, tm, ll1


@nb.njit(cache=True)
def _viterbi_single_trace(x, mu, var, tmatrix, ppi):
    T = x.size
    K = mu.size
    if K == 1:
        return np.zeros(T, dtype=np.int64)
    ln_A = np.empty((K, K), dtype=np.float64)
    for i in range(K):
        s = np.sum(tmatrix[i])
        for j in range(K):
            ln_A[i, j] = log(max(tmatrix[i, j] / s, 1e-300))
    ln_pi = np.log(np.maximum(ppi / np.sum(ppi), 1e-300))
    inv_2v = 0.5 / var
    ce = -0.5 * np.log(2.0 * M_PI * var)

    w_prev = np.empty(K, dtype=np.float64)
    w_curr = np.empty(K, dtype=np.float64)
    zmax = np.empty((T, K), dtype=np.int64)
    x0 = x[0]
    for k in range(K):
        d = x0 - mu[k]
        w_prev[k] = ln_pi[k] + ce[k] - inv_2v[k] * d * d
    for t in range(1, T):
        xt = x[t]
        for j in range(K):
            best_v = -1e300
            best_i = 0
            for i in range(K):
                v = w_prev[i] + ln_A[i, j]
                if v > best_v:
                    best_v = v
                    best_i = i
            d = xt - mu[j]
            w_curr[j] = best_v + ce[j] - inv_2v[j] * d * d
            zmax[t, j] = best_i
        for j in range(K):
            w_prev[j] = w_curr[j]
    path = np.empty(T, dtype=np.int64)
    best_k = 0
    for k in range(1, K):
        if w_prev[k] > w_prev[best_k]:
            best_k = k
    path[T - 1] = best_k
    for tt in range(T - 1):
        t = T - 2 - tt
        path[t] = zmax[t + 1, path[t + 1]]
    return path


@nb.njit(parallel=True, cache=True)
def _fit_all_traces_modelselect_2state(X, maxiters, threshold, base_seed):
    """Parallel per-trace VB-HMM model selection (k in {1, 2}) across all N traces."""
    N, T = X.shape
    idealized = np.empty((N, T), dtype=np.float64)
    k_sel = np.empty(N, dtype=np.int64)
    means = np.zeros((N, 2), dtype=np.float64)
    vars_ = np.zeros((N, 2), dtype=np.float64)
    tms = np.zeros((N, 2, 2), dtype=np.float64)

    for n in nb.prange(N):
        xn = X[n]
        m1, v1, f1, tm1, elbo1 = _vb_hmm_single_trace(xn, 1, maxiters, threshold, base_seed + 2 * n)
        m2, v2, f2, tm2, elbo2 = _vb_hmm_single_trace(xn, 2, maxiters, threshold, base_seed + 2 * n + 1)
        if elbo2 >= elbo1:
            k_sel[n] = 2
            means[n] = m2
            vars_[n] = v2
            tms[n] = tm2
            vit = _viterbi_single_trace(xn, m2, v2, tm2, f2)
            for t in range(T):
                idealized[n, t] = m2[vit[t]]
        else:
            k_sel[n] = 1
            means[n, 0] = m1[0]
            vars_[n, 0] = v1[0]
            tms[n, 0, 0] = tm1[0, 0]
            for t in range(T):
                idealized[n, t] = m1[0]

    return idealized, k_sel, means, vars_, tms


@nb.njit(cache=True)
def _vb_gmm_1d(x, K, maxiters, threshold, seed):
    """Fast 1D VB-GMM matching tmaven/controllers/modeler/gmm_vb.py."""
    N = x.size
    mu, var, ppi = _kmeans_1d_trace(x, K, seed)
    beta0 = np.full(K, 0.25, dtype=np.float64)
    m0 = mu.copy()
    a0 = np.full(K, 2.5, dtype=np.float64)
    b0 = np.full(K, 0.01, dtype=np.float64)
    alpha0 = np.ones(K, dtype=np.float64)

    ln2pi = log(2.0 * M_PI)
    nk = np.zeros(K, dtype=np.float64)
    sx = np.zeros(K, dtype=np.float64)
    sxx = np.zeros(K, dtype=np.float64)
    for i in range(N):
        xi = x[i]
        row = np.empty(K, dtype=np.float64)
        s = 0.0
        for k in range(K):
            d = xi - mu[k]
            v = ppi[k] * (exp(-0.5 * ln2pi - 0.5 * log(var[k]) - 0.5 * d * d / var[k]) + 1e-300)
            row[k] = v
            s += v
        inv_s = 1.0 / (s + 1e-10)
        for k in range(K):
            rk = row[k] * inv_s
            nk[k] += rk
            sx[k] += rk * xi
            sxx[k] += rk * xi * xi

    nk_s = nk + 1e-300
    xbark = sx / nk_s
    sk = np.maximum(sxx / nk_s - xbark * xbark, 0.0)
    beta = beta0 + nk_s
    m = (beta0 * m0 + nk_s * xbark) / beta
    a = a0 + 0.5 * nk_s
    b = b0 + 0.5 * (nk_s * sk + beta0 * nk_s / (beta0 + nk_s) * (xbark - m0) ** 2)
    alpha = alpha0 + nk_s

    for _ in range(maxiters):
        E_lnlam = psi(a) - np.log(b)
        E_lnpi = psi(alpha) - psi_scalar(np.sum(alpha))
        nk.fill(0.0)
        sx.fill(0.0)
        sxx.fill(0.0)
        for i in range(N):
            xi = x[i]
            row = np.empty(K, dtype=np.float64)
            mlog = -1e300
            for k in range(K):
                d = xi - m[k]
                ed = 1.0 / beta[k] + (a[k] / b[k]) * d * d
                lp = E_lnpi[k] + 0.5 * E_lnlam[k] - 0.5 * ln2pi - 0.5 * ed
                row[k] = lp
                if lp > mlog:
                    mlog = lp
            s = 0.0
            for k in range(K):
                row[k] = exp(row[k] - mlog)
                s += row[k]
            inv_s = 1.0 / (s + 1e-300)
            for k in range(K):
                rk = row[k] * inv_s
                nk[k] += rk
                sx[k] += rk * xi
                sxx[k] += rk * xi * xi
        nk_s = nk + 1e-300
        xbark = sx / nk_s
        sk = np.maximum(sxx / nk_s - xbark * xbark, 0.0)
        beta = beta0 + nk_s
        m_new = (beta0 * m0 + nk_s * xbark) / beta
        a = a0 + 0.5 * nk_s
        b = b0 + 0.5 * (nk_s * sk + beta0 * nk_s / (beta0 + nk_s) * (xbark - m0) ** 2)
        alpha = alpha0 + nk_s
        if np.max(np.abs(m_new - m)) < threshold:
            m = m_new
            break
        m = m_new

    E_lnlam = psi(a) - np.log(b)
    var_out = 1.0 / np.exp(E_lnlam)
    frac_out = alpha / np.sum(alpha)
    order = np.argsort(m)
    return m[order], var_out[order], frac_out[order]


def composite_vb_hmm_cpu(X, nstates=2, maxiters=20, threshold=1e-6, seed=42):
    """Accelerated Composite HMM (Per-Trace VB-HMM + VB-GMM) matching analyze_vbHMM_GMM.py."""
    if nstates != 2:
        raise ValueError("composite_vb_hmm_cpu currently supports nstates=2 for Figs. 3-4.")
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X.shape

    idealized, k_sel, means, vars_, tms = _fit_all_traces_modelselect_2state(X, maxiters, threshold, seed * 10000)
    gmm_mean, gmm_var, gmm_frac = _vb_gmm_1d(idealized.ravel(), 2, maxiters, threshold, seed * 10000 + 9999)

    tmatrix = np.ones((2, 2), dtype=np.float64)
    for i in range(N):
        k = int(k_sel[i])
        vb_mean = means[i, :k]
        vb_tm = tms[i, :k, :k]

        # Idealized path under GMM (matches lines 69-74 of analyze_vbHMM_GMM.py)
        p_tr = np.exp(-0.5 * ((idealized[i, :, None] - gmm_mean[None, :]) ** 2) / gmm_var[None, :]) / np.sqrt(2.0 * np.pi * gmm_var[None, :])
        p_tr /= np.sum(p_tr, axis=1, keepdims=True) + 1e-300
        p_tr *= gmm_frac[None, :]
        chain_i = np.argmax(p_tr, axis=1)
        state_set = np.sort(np.unique(chain_i))

        probs = np.exp(-0.5 * ((vb_mean[:, None] - gmm_mean[None, :]) ** 2) / gmm_var[None, :]) / np.sqrt(2.0 * np.pi * gmm_var[None, :])
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-300

        # Exact compositing rule from analyze_vbHMM_GMM.py lines 98-103
        for j, st_k in enumerate(state_set):
            if j >= probs.shape[1]:
                continue
            for m_idx, st_n in enumerate(state_set):
                if m_idx >= probs.shape[1]:
                    continue
                tmatrix[st_k, st_n] += np.sum(vb_tm * (probs[:, st_k][:, None]) * (probs[:, st_n][None, :]))

    norm_tm = tmatrix / tmatrix.sum(axis=1, keepdims=True)
    return gmm_mean, gmm_var, gmm_frac, norm_tm
