"""Multi-core Numba CPU Accelerated Global Consensus VB-HMM & Batched Viterbi.

Key optimizations over tMAVEN baseline (hmm_vb_consensus.py):
  1. Contiguous (N, T) memory layout: eliminates the O(N^2 * T) `xind == Ni` boolean mask scan.
  2. Hoisted variational expectations (E_lnlam, E_lnpi, E_lntm, A_tilde, pi_tilde): computed once
     per EM iteration instead of N times.
  3. Fused Forward-Backward + Sufficient Statistics reduction:
       - ZERO (T-1, K, K) `xi` tensor allocation!
       - ZERO (N, T, K) `r` global write during EM!
       - Log-shift emission stabilization (immune to FP32 & FP64 underflow).
       - Centered variance sufficient stats around `m_ref = m[k]` (avoids catastrophic cancellation).
  4. Multi-core `nb.prange(N)` parallelism across traces (and single-pass batched Viterbi).
"""

from math import exp, log, pi as M_PI
import numpy as np
import numba as nb
from .math_utils import psi, gammaln, dkl_dirichlet
from .baselines import HMMResult, default_consensus_priors, init_consensus_params


@nb.njit(cache=True)
def _fused_e_step_trace(x, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam, alpha_buf, c_buf):
    """Fused forward-backward + sufficient stats for a single trace (no xi or r allocation)."""
    T = x.size
    K = m.size
    half_ln_2pi = 0.5 * log(2.0 * M_PI)

    # --- Forward pass (log-shift stabilized) ---
    # Store scaled emission b_hat on-the-fly? Better: compute b_hat at t in forward,
    # and recompute in backward (1 exp per (t,k) saves O(T*K) RAM bandwidth!).
    ln_z = 0.0
    m_t = -1e300
    log_b = np.empty(K, dtype=np.float64)
    b_hat = np.empty(K, dtype=np.float64)

    # t = 0
    x0 = x[0]
    for k in range(K):
        d = x0 - m[k]
        lb = -half_ln_2pi - 0.5 * (inv_beta[k] + a_over_b[k] * d * d - E_lnlam[k])
        log_b[k] = lb
        if lb > m_t:
            m_t = lb
    c0 = 0.0
    for k in range(K):
        bh = exp(log_b[k] - m_t)
        val = pi_tilde[k] * bh
        alpha_buf[0, k] = val
        c0 += val
    inv_c0 = 1.0 / (c0 + 1e-300)
    for k in range(K):
        alpha_buf[0, k] *= inv_c0
    c_buf[0] = c0
    ln_z += m_t + log(c0 + 1e-300)

    # t = 1..T-1
    for t in range(1, T):
        xt = x[t]
        m_t = -1e300
        for k in range(K):
            d = xt - m[k]
            lb = -half_ln_2pi - 0.5 * (inv_beta[k] + a_over_b[k] * d * d - E_lnlam[k])
            log_b[k] = lb
            if lb > m_t:
                m_t = lb
        ct = 0.0
        for k in range(K):
            bh = exp(log_b[k] - m_t)
            s = 0.0
            for l in range(K):
                s += alpha_buf[t - 1, l] * A_tilde[l, k]
            val = bh * s
            alpha_buf[t, k] = val
            ct += val
        inv_ct = 1.0 / (ct + 1e-300)
        for k in range(K):
            alpha_buf[t, k] *= inv_ct
        c_buf[t] = ct
        ln_z += m_t + log(ct + 1e-300)

    # --- Backward pass + fused sufficient statistics ---
    beta_cur = np.ones(K, dtype=np.float64)
    beta_prev = np.empty(K, dtype=np.float64)
    nk = np.zeros(K, dtype=np.float64)
    sx = np.zeros(K, dtype=np.float64)
    sxx_c = np.zeros(K, dtype=np.float64)
    xi_sum = np.zeros((K, K), dtype=np.float64)

    # Accumulate t = T - 1
    x_last = x[T - 1]
    for k in range(K):
        g = alpha_buf[T - 1, k]
        nk[k] += g
        sx[k] += g * x_last
        d = x_last - m[k]
        sxx_c[k] += g * d * d

    # Sweep t = T - 2 down to 0
    for tt in range(T - 1):
        t = T - 2 - tt
        x_next = x[t + 1]
        m_next = -1e300
        for l in range(K):
            d = x_next - m[l]
            lb = -half_ln_2pi - 0.5 * (inv_beta[l] + a_over_b[l] * d * d - E_lnlam[l])
            log_b[l] = lb
            if lb > m_next:
                m_next = lb
        inv_c_next = 1.0 / (c_buf[t + 1] + 1e-300)
        for l in range(K):
            b_hat[l] = exp(log_b[l] - m_next) * beta_cur[l] * inv_c_next

        xt = x[t]
        for k in range(K):
            ak = alpha_buf[t, k]
            bk = 0.0
            for l in range(K):
                prod = A_tilde[k, l] * b_hat[l]
                bk += prod
                xi_sum[k, l] += ak * prod
            beta_prev[k] = bk
            g = ak * bk
            nk[k] += g
            sx[k] += g * xt
            d = xt - m[k]
            sxx_c[k] += g * d * d

        for k in range(K):
            beta_cur[k] = beta_prev[k]

    pi_0 = np.empty(K, dtype=np.float64)
    for k in range(K):
        pi_0[k] = alpha_buf[0, k] * beta_cur[k]

    return nk, sx, sxx_c, pi_0, xi_sum, ln_z


@nb.njit(parallel=True, cache=True)
def _e_step_all_traces_parallel(X, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam):
    """Parallel E-step over N traces returning per-trace sufficient stats for deterministic reduction."""
    N, T = X.shape
    K = m.size
    nk_all = np.empty((N, K), dtype=np.float64)
    sx_all = np.empty((N, K), dtype=np.float64)
    sxx_all = np.empty((N, K), dtype=np.float64)
    pi0_all = np.empty((N, K), dtype=np.float64)
    xi_all = np.empty((N, K, K), dtype=np.float64)
    lnz_all = np.empty(N, dtype=np.float64)

    for n in nb.prange(N):
        alpha_buf = np.empty((T, K), dtype=np.float64)
        c_buf = np.empty(T, dtype=np.float64)
        nk, sx, sxx_c, pi_0, xi_sum, ln_z = _fused_e_step_trace(
            X[n], A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam, alpha_buf, c_buf
        )
        nk_all[n] = nk
        sx_all[n] = sx
        sxx_all[n] = sxx_c
        pi0_all[n] = pi_0
        xi_all[n] = xi_sum
        lnz_all[n] = ln_z

    return (
        np.sum(nk_all, axis=0),
        np.sum(sx_all, axis=0),
        np.sum(sxx_all, axis=0),
        np.sum(pi0_all, axis=0),
        np.sum(xi_all, axis=0),
        np.sum(lnz_all),
    )


@nb.njit(cache=True)
def _e_step_all_traces_serial(X, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam):
    """Single-threaded optimized E-step (reuses one alpha_buf across traces for L1/L2 cache residency)."""
    N, T = X.shape
    K = m.size
    nk_tot = np.zeros(K, dtype=np.float64)
    sx_tot = np.zeros(K, dtype=np.float64)
    sxx_tot = np.zeros(K, dtype=np.float64)
    pi0_tot = np.zeros(K, dtype=np.float64)
    xi_tot = np.zeros((K, K), dtype=np.float64)
    lnz_tot = 0.0

    alpha_buf = np.empty((T, K), dtype=np.float64)
    c_buf = np.empty(T, dtype=np.float64)
    for n in range(N):
        nk, sx, sxx_c, pi_0, xi_sum, ln_z = _fused_e_step_trace(
            X[n], A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam, alpha_buf, c_buf
        )
        nk_tot += nk
        sx_tot += sx
        sxx_tot += sxx_c
        pi0_tot += pi_0
        xi_tot += xi_sum
        lnz_tot += ln_z

    return nk_tot, sx_tot, sxx_tot, pi0_tot, xi_tot, lnz_tot


@nb.njit(cache=True)
def _calc_kl_terms(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0):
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
    return Fgw + Fpi + Ftm


@nb.njit(cache=True)
def _consensus_em_core(X, a, b, m, beta, pik, tm, m0, beta0, a0, b0, pi0, tm0, maxiters, threshold, parallel, exact_tmaven_elbo):
    N = X.shape[0]
    K = m.size
    ll = np.zeros(maxiters, dtype=np.float64)
    ll0 = -np.inf
    ll1 = -np.inf
    iteration = 0
    nk_last = np.ones(K, dtype=np.float64)

    E_lntm = np.empty((K, K), dtype=np.float64)
    while iteration < maxiters:
        # Hoist variational expectations ONCE per EM step
        E_lnlam = psi(a) - np.log(b)
        E_lnpi = psi(pik) - psi(np.sum(pik))
        for i in range(K):
            E_lntm[i] = psi(tm[i]) - psi(np.sum(tm[i]))
        A_tilde = np.exp(E_lntm)
        pi_tilde = np.exp(E_lnpi)
        inv_beta = 1.0 / beta
        a_over_b = a / b

        if parallel:
            nk, sx, sxx_c, pi_sum, xi_sum, lnz_sum = _e_step_all_traces_parallel(
                X, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam
            )
        else:
            nk, sx, sxx_c, pi_sum, xi_sum, lnz_sum = _e_step_all_traces_serial(
                X, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam
            )

        kl_prior = _calc_kl_terms(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0)
        ll0 = ll1
        if exact_tmaven_elbo:
            ll1 = lnz_sum + float(N) * kl_prior
        else:
            ll1 = lnz_sum + kl_prior
        ll[iteration] = ll1
        nk_last = nk

        if iteration > 1:
            dl = np.abs(ll0 - ll1) / np.abs(ll0)
            if dl < threshold or np.isnan(ll1):
                break

        # M-step using centered sufficient stats:
        # sum r*(x - xbark)^2 = sum r*(x - m_old)^2 - nk*(xbark - m_old)^2
        nk_safe = nk + 1e-16
        xbark = sx / nk_safe
        diff_ref = xbark - m
        sk = np.maximum(sxx_c / nk_safe - diff_ref * diff_ref, 0.0)

        beta = beta0 + nk_safe
        m = (beta0 * m0 + nk_safe * xbark) / beta
        a = a0 + 0.5 * nk_safe
        b = b0 + 0.5 * (nk_safe * sk + beta0 * nk_safe / (beta0 + nk_safe) * (xbark - m0) ** 2)
        pik = pi0 + pi_sum
        tm = tm0 + xi_sum
        iteration += 1

    E_lnlam = psi(a) - np.log(b)
    n_ll = iteration + 1 if iteration < maxiters else maxiters
    return a, b, m, beta, pik, tm, E_lnlam, nk_last, ll[:n_ll], iteration


@nb.njit(parallel=True, cache=True)
def viterbi_batch_cpu(X, mu, var, tmatrix, ppi):
    """Multi-core batched Viterbi decoding across all N traces in a single pass."""
    N, T = X.shape
    K = mu.size
    ln_A = np.empty((K, K), dtype=np.float64)
    for i in range(K):
        s = np.sum(tmatrix[i])
        for j in range(K):
            ln_A[i, j] = np.log(max(tmatrix[i, j] / s, 1e-300))
    ln_ppi = np.log(np.maximum(ppi / np.sum(ppi), 1e-300))
    inv_2var = 0.5 / var
    const_em = -0.5 * np.log(2.0 * np.pi * var)

    chains = np.empty((N, T), dtype=np.int64)
    for n in nb.prange(N):
        omega_prev = np.empty(K, dtype=np.float64)
        omega_curr = np.empty(K, dtype=np.float64)
        zmax = np.empty((T, K), dtype=np.int64)

        x0 = X[n, 0]
        for k in range(K):
            d = x0 - mu[k]
            omega_prev[k] = ln_ppi[k] + const_em[k] - inv_2var[k] * d * d

        for t in range(1, T):
            xt = X[n, t]
            for j in range(K):
                best_val = -1e300
                best_i = 0
                for i in range(K):
                    v = omega_prev[i] + ln_A[i, j]
                    if v > best_val:
                        best_val = v
                        best_i = i
                d = xt - mu[j]
                omega_curr[j] = best_val + const_em[j] - inv_2var[j] * d * d
                zmax[t, j] = best_i
            for j in range(K):
                omega_prev[j] = omega_curr[j]

        best_k = 0
        best_v = omega_prev[0]
        for k in range(1, K):
            if omega_prev[k] > best_v:
                best_v = omega_prev[k]
                best_k = k
        chains[n, T - 1] = best_k
        for tt in range(T - 1):
            t = T - 2 - tt
            chains[n, t] = zmax[t + 1, chains[n, t + 1]]
    return chains


def consensus_vb_hmm_cpu(
    X,
    nstates=2,
    maxiters=1000,
    threshold=1e-10,
    nrestarts=4,
    priors=None,
    init_list=None,
    seed=42,
    parallel=True,
    exact_tmaven_elbo=True,
):
    """Accelerated CPU Global Consensus VB-HMM (Numba single-core or multi-core)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if priors is None:
        priors = default_consensus_priors(X, nstates)
    m0, beta0, a0, b0, pi0, tm0 = priors

    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_consensus_params(X, nstates, priors, rng) for _ in range(nrestarts)]

    best_elbo = -np.inf
    best_out = None
    for init_params in init_list:
        a, b, m, beta, pik, tm = [arr.copy() for arr in init_params]
        a, b, m, beta, pik, tm, E_lnlam, nk, ll, iters = _consensus_em_core(
            X, a, b, m, beta, pik, tm, m0, beta0, a0, b0, pi0, tm0,
            maxiters, threshold, parallel, exact_tmaven_elbo,
        )
        elbo = float(ll[-1])
        if np.isfinite(elbo) and elbo > best_elbo:
            best_elbo = elbo
            best_out = (a, b, m, beta, pik, tm, E_lnlam, nk, ll, iters)

    a, b, m, beta, pik, tm, E_lnlam, nk, ll, iters = best_out
    ppi = nk / np.sum(nk)
    var = 1.0 / np.exp(E_lnlam)
    norm_tm = tm / tm.sum(axis=1, keepdims=True)
    return HMMResult(
        model_type="cpu_parallel_consensus_vb_hmm" if parallel else "cpu_serial_consensus_vb_hmm",
        nstates=nstates,
        mean=m,
        var=var,
        frac=ppi,
        tmatrix=tm,
        norm_tmatrix=norm_tm,
        elbo=float(ll[-1]),
        elbo_trace=ll,
        iterations=int(iters),
        extra={"a": a, "b": b, "beta": beta, "pi": pik},
    )
