"""JAX CPU/GPU Accelerated HMMs: Batched Sequential Scan vs O(log T) Parallel Prefix Scan.

Implements both FP64 and FP32 variants of:
  1. Standalone Forward-Backward & Viterbi microbenchmarks (scan vs associative_scan)
  2. Global Consensus VB-HMM (scan & associative_scan)
  3. 2-level Hierarchical HMM via VMP (scan & associative_scan via exact MK x MK operator)
"""

import math
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from scipy.special import digamma as sp_psi, gammaln as sp_gammaln

from .baselines import (
    HMMResult,
    default_consensus_priors,
    init_consensus_params,
    init_hhmm_2level,
    flatten_hhmm_params,
)
from .math_utils import dkl_dirichlet


def _get_dtype(precision):
    if precision == "fp64":
        jax.config.update("jax_enable_x64", True)
        return jnp.float64
    elif precision == "fp32":
        return jnp.float32
    raise ValueError(f"precision must be 'fp64' or 'fp32', got {precision}")


# ===========================================================================
# 1. Core Forward-Backward Primitives (Sequential Scan vs O(log T) Assoc Scan)
# ===========================================================================

def _fb_single_trace_scan(x, A, pi, m, inv_beta, a_over_b, E_lnlam):
    """Batched sequential-in-T Forward-Backward + fused sufficient stats for 1 trace."""
    dtype = x.dtype
    eps = jnp.asarray(1e-30 if dtype == jnp.float32 else 1e-300, dtype=dtype)
    half_ln_2pi = jnp.asarray(0.5 * math.log(2.0 * math.pi), dtype=dtype)

    # Log-shift stabilized emissions: log_b (T, K) -> m_t (T,), b_hat (T, K)
    diff = x[:, None] - m[None, :]
    log_b = -half_ln_2pi - 0.5 * (inv_beta[None, :] + a_over_b[None, :] * (diff * diff) - E_lnlam[None, :])
    m_t = jnp.max(log_b, axis=1)
    b_hat = jnp.exp(log_b - m_t[:, None])

    # Forward scan
    a0_raw = pi * b_hat[0]
    c0 = jnp.sum(a0_raw) + eps
    a0 = a0_raw / c0

    def fwd_step(a_prev, b_t):
        a_raw = (a_prev @ A) * b_t
        c_t = jnp.sum(a_raw) + eps
        a_t = a_raw / c_t
        return a_t, (a_t, c_t)

    _, (a_rest, c_rest) = lax.scan(fwd_step, a0, b_hat[1:])
    alpha = jnp.concatenate([a0[None, :], a_rest], axis=0)
    c = jnp.concatenate([c0[None], c_rest], axis=0)
    ln_z = jnp.sum(m_t + jnp.log(c))

    # Backward scan + fused xi_sum accumulation
    K = m.shape[0]
    beta_last = jnp.ones((K,), dtype=dtype)
    xi_init = jnp.zeros((K, K), dtype=dtype)

    def bwd_step(carry, inp):
        beta_next, xi_acc = carry
        a_t, b_next, c_next = inp
        scaled = (b_next * beta_next) / c_next
        # xi_t[k, l] = a_t[k] * A[k, l] * scaled[l]
        xi_t = (a_t[:, None] * A) * scaled[None, :]
        beta_t = A @ scaled
        return (beta_t, xi_acc + xi_t), beta_t

    (_, xi_sum), beta_rev = lax.scan(
        bwd_step,
        (beta_last, xi_init),
        (alpha[:-1], b_hat[1:], c[1:]),
        reverse=True,
    )
    beta = jnp.concatenate([beta_rev, beta_last[None, :]], axis=0)
    gamma = alpha * beta

    nk = jnp.sum(gamma, axis=0)
    sx = jnp.sum(gamma * x[:, None], axis=0)
    sxx_c = jnp.sum(gamma * (diff * diff), axis=0)
    pi0 = gamma[0]
    return nk, sx, sxx_c, pi0, xi_sum, ln_z


def _fb_single_trace_assoc(x, A, pi, m, inv_beta, a_over_b, E_lnlam):
    """O(log T) Parallel Prefix Scan Forward-Backward + sufficient stats for 1 trace.

    Uses exact normalized-matrix + log-scale associative monoid (M, s) so it is
    100% immune to overflow/underflow for arbitrarily long T in both FP32 and FP64.
    """
    dtype = x.dtype
    eps = jnp.asarray(1e-30 if dtype == jnp.float32 else 1e-300, dtype=dtype)
    half_ln_2pi = jnp.asarray(0.5 * math.log(2.0 * math.pi), dtype=dtype)
    K = m.shape[0]

    diff = x[:, None] - m[None, :]
    log_b = -half_ln_2pi - 0.5 * (inv_beta[None, :] + a_over_b[None, :] * (diff * diff) - E_lnlam[None, :])
    m_t = jnp.max(log_b, axis=1)
    b_hat = jnp.exp(log_b - m_t[:, None])

    # Build forward operator elements (T, K, K) and log-scales (T,)
    a0_raw = pi * b_hat[0]
    sig0 = jnp.sum(a0_raw) + eps
    M0 = jnp.zeros((K, K), dtype=dtype).at[0].set(a0_raw / sig0)
    s0 = m_t[0] + jnp.log(sig0)

    M_rest_raw = A[None, :, :] * b_hat[1:, None, :]  # (T-1, K, K)
    sig_rest = jnp.sum(M_rest_raw, axis=(1, 2)) + eps
    M_rest = M_rest_raw / sig_rest[:, None, None]
    s_rest = m_t[1:] + jnp.log(sig_rest)

    M_fwd = jnp.concatenate([M0[None, :, :], M_rest], axis=0)
    s_fwd = jnp.concatenate([s0[None], s_rest], axis=0)

    def combine_fwd(elem_l, elem_r):
        Ml, sl = elem_l
        Mr, sr = elem_r
        P = jnp.matmul(Ml, Mr)
        sig = jnp.sum(P, axis=(-2, -1)) + eps
        return P / sig[..., None, None], sl + sr + jnp.log(sig)

    F_all, s_all = lax.associative_scan(combine_fwd, (M_fwd, s_fwd), axis=0)
    alpha = F_all[:, 0, :]
    ln_z = s_all[-1]

    # Backward associative scan (reverse=True):
    # Note: in JAX associative_scan(fn, elems, reverse=True), fn(right_acc, left_elem)
    # receives the later-in-time suffix first and earlier-in-time matrix second!
    def combine_bwd(right_mat, left_mat):
        P = jnp.matmul(left_mat, right_mat)
        sig = jnp.sum(P, axis=(-2, -1)) + eps
        return P / sig[..., None, None]

    G_rest = lax.associative_scan(combine_bwd, M_rest, axis=0, reverse=True)
    ones_k = jnp.ones((K,), dtype=dtype)
    beta_rest = jnp.matmul(G_rest, ones_k)  # (T-1, K)
    beta_tilde = jnp.concatenate([beta_rest, ones_k[None, :]], axis=0)

    gamma_raw = alpha * beta_tilde
    gamma = gamma_raw / (jnp.sum(gamma_raw, axis=1, keepdims=True) + eps)

    xi_raw = (alpha[:-1, :, None] * A[None, :, :]) * (b_hat[1:, None, :] * beta_tilde[1:, None, :])
    xi = xi_raw / (jnp.sum(xi_raw, axis=(1, 2), keepdims=True) + eps)
    xi_sum = jnp.sum(xi, axis=0)

    nk = jnp.sum(gamma, axis=0)
    sx = jnp.sum(gamma * x[:, None], axis=0)
    sxx_c = jnp.sum(gamma * (diff * diff), axis=0)
    pi0 = gamma[0]
    return nk, sx, sxx_c, pi0, xi_sum, ln_z


def make_batched_fb_jax(mode="scan", precision="fp64"):
    """Return a compiled batched E-step function over (N, T) traces."""
    _ = _get_dtype(precision)
    fn_single = _fb_single_trace_scan if mode == "scan" else _fb_single_trace_assoc

    @jax.jit
    def batched_e_step(X, A, pi, m, inv_beta, a_over_b, E_lnlam):
        nk, sx, sxx_c, pi0, xi_sum, ln_z = jax.vmap(
            fn_single, in_axes=(0, None, None, None, None, None, None)
        )(X, A, pi, m, inv_beta, a_over_b, E_lnlam)
        return (
            jnp.sum(nk, axis=0),
            jnp.sum(sx, axis=0),
            jnp.sum(sxx_c, axis=0),
            jnp.sum(pi0, axis=0),
            jnp.sum(xi_sum, axis=0),
            jnp.sum(ln_z),
        )

    return batched_e_step


# ===========================================================================
# 2. Core Viterbi Primitives (Sequential Scan vs O(log T) Tropical Assoc Scan)
# ===========================================================================

def _viterbi_single_scan(x, mu, var, ln_A, ln_pi):
    dtype = x.dtype
    ln_b = -0.5 * jnp.log(2.0 * math.pi * var[None, :]) - 0.5 * ((x[:, None] - mu[None, :]) ** 2) / var[None, :]
    w0 = ln_pi + ln_b[0]

    def fwd_step(w_prev, lb_t):
        scores = w_prev[:, None] + ln_A  # (K, K): from i to j
        idx = jnp.argmax(scores, axis=0)
        w_t = jnp.max(scores, axis=0) + lb_t
        return w_t, idx

    w_last, backptrs = lax.scan(fwd_step, w0, ln_b[1:])
    last_state = jnp.argmax(w_last)

    def bwd_step(next_s, bp_t):
        prev_s = bp_t[next_s]
        return prev_s, prev_s

    _, path_rev = lax.scan(bwd_step, last_state, backptrs, reverse=True)
    return jnp.concatenate([path_rev, last_state[None]], axis=0)


def _viterbi_single_assoc(x, mu, var, ln_A, ln_pi):
    """O(log T) Tropical (max, +) Parallel Prefix Scan Viterbi (computes max-marginals -> MAP path)."""
    dtype = x.dtype
    K = mu.shape[0]
    neg_inf = jnp.asarray(-1e30 if dtype == jnp.float32 else -1e300, dtype=dtype)
    ln_b = -0.5 * jnp.log(2.0 * math.pi * var[None, :]) - 0.5 * ((x[:, None] - mu[None, :]) ** 2) / var[None, :]

    # Forward tropical scan: U_0 has row 0 = ln_pi + ln_b[0], rest = -inf
    U0 = jnp.full((K, K), neg_inf, dtype=dtype).at[0].set(ln_pi + ln_b[0])
    U_rest = ln_A[None, :, :] + ln_b[1:, None, :]
    U_fwd = jnp.concatenate([U0[None, :, :], U_rest], axis=0)

    def trop_fwd(Ul, Ur):
        return jnp.max(Ul[..., :, :, None] + Ur[..., None, :, :], axis=-2)

    F_trop = lax.associative_scan(trop_fwd, U_fwd, axis=0)
    omega_fwd = F_trop[:, 0, :]  # (T, K): max log-prob ending in state k at time t

    # Backward tropical scan for exact max-marginals (no sequential backtracking needed!)
    def trop_bwd(right_mat, left_mat):
        return jnp.max(left_mat[..., :, :, None] + right_mat[..., None, :, :], axis=-2)

    B_trop = lax.associative_scan(trop_bwd, U_rest, axis=0, reverse=True)
    omega_bwd_rest = jnp.max(B_trop, axis=-1)  # (T-1, K)
    omega_bwd = jnp.concatenate([omega_bwd_rest, jnp.zeros((1, K), dtype=dtype)], axis=0)
    return jnp.argmax(omega_fwd + omega_bwd, axis=-1)


def make_batched_viterbi_jax(mode="scan", precision="fp64"):
    _ = _get_dtype(precision)
    fn_single = _viterbi_single_scan if mode == "scan" else _viterbi_single_assoc

    @jax.jit
    def batched_viterbi(X, mu, var, ln_A, ln_pi):
        return jax.vmap(fn_single, in_axes=(0, None, None, None, None))(X, mu, var, ln_A, ln_pi)

    return batched_viterbi


# ===========================================================================
# 3. Full Global Consensus VB-HMM in JAX (Scan or Associative Scan, FP64/FP32)
# ===========================================================================

def _calc_kl_terms_np(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0):
    lnb0 = a0 * np.log(b0) - sp_gammaln(a0)
    lnbk = a * np.log(b) - sp_gammaln(a)
    hk = -lnbk - (a - 1.0) * E_lnlam + a
    lt74 = np.sum(
        0.5 * (np.log(beta0 / (2.0 * np.pi)) + E_lnlam - beta0 / beta - beta0 * a / b * (m - m0) ** 2)
        + lnb0 + (a0 - 1.0) * E_lnlam - a * b0 / b
    )
    lt77 = np.sum(0.5 * E_lnlam + 0.5 * np.log(beta / 2.0 * np.pi) - 0.5 - hk)
    Fgw = lt74 - lt77
    Fpi = -dkl_dirichlet(pik, pi0)
    Ftm = -sum(dkl_dirichlet(tm[i], tm0[i]) for i in range(tm.shape[0]))
    return float(Fgw + Fpi + Ftm)


def consensus_vb_hmm_jax(
    X,
    nstates=2,
    maxiters=1000,
    threshold=1e-10,
    nrestarts=4,
    priors=None,
    init_list=None,
    seed=42,
    mode="scan",
    precision="fp64",
    exact_tmaven_elbo=True,
    compiled_e_step=None,
):
    """Global Consensus VB-HMM using JAX (mode='scan' or 'associative', precision='fp64' or 'fp32')."""
    dtype = _get_dtype(precision)
    X_np = np.ascontiguousarray(X, dtype=np.float64)
    N = X_np.shape[0]
    if priors is None:
        priors = default_consensus_priors(X_np, nstates)
    m0, beta0, a0, b0, pi0, tm0 = priors

    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_consensus_params(X_np, nstates, priors, rng) for _ in range(nrestarts)]

    e_step_fn = compiled_e_step if compiled_e_step is not None else make_batched_fb_jax(mode=mode, precision=precision)
    X_dev = jnp.asarray(X_np, dtype=dtype)

    best_elbo = -np.inf
    best_out = None

    for init_params in init_list:
        a, b, m, beta, pik, tm = [arr.astype(np.float64).copy() for arr in init_params]
        ll = []
        ll0 = -np.inf
        ll1 = -np.inf
        nk_last = np.ones(nstates, dtype=np.float64)
        iteration = 0

        while iteration < maxiters:
            E_lnlam = sp_psi(a) - np.log(b)
            E_lnpi = sp_psi(pik) - sp_psi(np.sum(pik))
            E_lntm = sp_psi(tm) - sp_psi(np.sum(tm, axis=1, keepdims=True))
            A_tilde = np.exp(E_lntm)
            pi_tilde = np.exp(E_lnpi)
            inv_beta = 1.0 / beta
            a_over_b = a / b

            nk_j, sx_j, sxx_j, pi_sum_j, xi_sum_j, lnz_j = e_step_fn(
                X_dev,
                jnp.asarray(A_tilde, dtype=dtype),
                jnp.asarray(pi_tilde, dtype=dtype),
                jnp.asarray(m, dtype=dtype),
                jnp.asarray(inv_beta, dtype=dtype),
                jnp.asarray(a_over_b, dtype=dtype),
                jnp.asarray(E_lnlam, dtype=dtype),
            )
            nk = np.asarray(nk_j, dtype=np.float64)
            sx = np.asarray(sx_j, dtype=np.float64)
            sxx_c = np.asarray(sxx_j, dtype=np.float64)
            pi_sum = np.asarray(pi_sum_j, dtype=np.float64)
            xi_sum = np.asarray(xi_sum_j, dtype=np.float64)
            lnz_sum = float(lnz_j)

            kl_prior = _calc_kl_terms_np(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0)
            ll0 = ll1
            ll1 = lnz_sum + (float(N) * kl_prior if exact_tmaven_elbo else kl_prior)
            ll.append(ll1)
            nk_last = nk

            if iteration > 1:
                dl = abs(ll0 - ll1) / abs(ll0)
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
            pik = pi0 + pi_sum
            tm = tm0 + xi_sum
            iteration += 1

        if np.isfinite(ll[-1]) and ll[-1] > best_elbo:
            best_elbo = ll[-1]
            E_lnlam = sp_psi(a) - np.log(b)
            best_out = (a, b, m, beta, pik, tm, E_lnlam, nk_last, np.array(ll), iteration)

    a, b, m, beta, pik, tm, E_lnlam, nk, ll_arr, iters = best_out
    ppi = nk / np.sum(nk)
    var = 1.0 / np.exp(E_lnlam)
    norm_tm = tm / tm.sum(axis=1, keepdims=True)
    return HMMResult(
        model_type=f"jax_{mode}_{precision}_consensus_vb_hmm",
        nstates=nstates,
        mean=m,
        var=var,
        frac=ppi,
        tmatrix=tm,
        norm_tmatrix=norm_tm,
        elbo=float(ll_arr[-1]),
        elbo_trace=ll_arr,
        iterations=int(iters),
        extra={"a": a, "b": b, "beta": beta, "pi": pik},
    )


# ===========================================================================
# 4. 2-Level Hierarchical HMM in JAX (Sequential Scan & O(log T) Assoc Scan)
# ===========================================================================

def _hhmm_conprob_jax(x, em_c0, em_a2b, post_mu):
    dtype = x.dtype
    floor = jnp.asarray(1e-7 if dtype == jnp.float32 else 2.22044604925e-16, dtype=dtype)
    lp = em_c0[None, :] + em_a2b[None, :] * (-(x[:, None] ** 2) + 2.0 * post_mu[None, :] * x[:, None])
    lp = lp - jnp.max(lp, axis=1, keepdims=True)
    cp = jnp.maximum(jnp.exp(lp), floor)
    return cp / jnp.sum(cp, axis=1, keepdims=True)


def _hhmm_single_trace_scan(x, pi0, tm0, exit0, pi1, tm1, exit1, em_c0, em_a2b, post_mu):
    """Exact 2-level hHMM forward-backward via jax.lax.scan."""
    dtype = x.dtype
    eps = jnp.asarray(1e-30 if dtype == jnp.float32 else 1e-300, dtype=dtype)
    conprob = _hhmm_conprob_jax(x, em_c0, em_a2b, post_mu)  # (T, K)

    ae0_init = pi0  # (M,)
    ae1_init = pi0[:, None] * pi1  # (M, K)

    def fwd_step(carry, cp_t):
        ae0_t, ae1_t = carry
        ax1_raw = ae1_t * cp_t[None, :]  # (M, K)
        sc_t = jnp.sum(ax1_raw) + eps
        ax1_t = ax1_raw / sc_t
        ax0_t = jnp.sum(ax1_t * exit1, axis=1)  # (M,)
        ae0_next = jnp.matmul(tm0, ax0_t)  # (M,)
        ae1_next = ae0_next[:, None] * pi1 + jnp.einsum("mkl,ml->mk", tm1, ax1_t)
        return (ae0_next, ae1_next), (ae0_t, ae1_t, ax0_t, ax1_t, sc_t)

    _, (ae0, ae1, ax0, ax1, scale_t) = lax.scan(fwd_step, (ae0_init, ae1_init), conprob)
    sc_end = jnp.sum(ax0[-1] * exit0) + eps
    like = jnp.sum(jnp.log(scale_t)) + jnp.log(sc_end)

    bx0_last = exit0 / sc_end
    bx1_last = bx0_last[:, None] * exit1

    def bwd_step(carry, inp):
        bx0_next, bx1_next = carry
        cp_next, sc_next = inp
        be1_next = (bx1_next * cp_next[None, :]) / sc_next
        be0_next = jnp.sum(be1_next * pi1, axis=1)
        bx0_prev = jnp.matmul(be0_next, tm0)
        bx1_prev = bx0_prev[:, None] * exit1 + jnp.einsum("mk,mkl->ml", be1_next, tm1)
        return (bx0_prev, bx1_prev), (bx0_prev, bx1_prev, be0_next, be1_next)

    _, (bx0_rev, bx1_rev, be0_rest, be1_rest) = lax.scan(
        bwd_step, (bx0_last, bx1_last), (conprob[1:], scale_t[1:]), reverse=True
    )
    bx0 = jnp.concatenate([bx0_rev, bx0_last[None, :]], axis=0)
    bx1 = jnp.concatenate([bx1_rev, bx1_last[None, :, :]], axis=0)
    be1_0 = (bx1[0] * conprob[0][None, :]) / scale_t[0]
    be0_0 = jnp.sum(be1_0 * pi1, axis=1)
    be0 = jnp.concatenate([be0_0[None, :], be0_rest], axis=0)
    be1 = jnp.concatenate([be1_0[None, :, :], be1_rest], axis=0)

    out_a0 = jnp.einsum("tk,mk,tm->mk", ax0[:-1], tm0, be0[1:])
    out_a1 = jnp.einsum("tjk,jmk,tjm->jmk", ax1[:-1], tm1, be1[1:])
    out_pi0 = ae0[0] * be0[0]
    out_exit0 = ax0[-1] * bx0[-1]
    out_pi1 = ae1[0] * be1[0] + jnp.einsum("tj,tjk,jk->jk", ae0[1:], be1[1:], pi1)
    out_exit1 = ax1[-1] * bx1[-1] + jnp.einsum("tj,tjk,jk->jk", bx0[1:], ax1[1:], exit1)

    gamma = jnp.sum(ax1 * bx1, axis=1)  # (T, K)
    g_sum = jnp.sum(gamma, axis=0)
    gx_sum = jnp.sum(gamma * x[:, None], axis=0)
    gxx_sum = jnp.sum(gamma * (x[:, None] ** 2), axis=0)
    return out_a0, out_a1, out_pi0, out_pi1, out_exit0, out_exit1, g_sum, gx_sum, gxx_sum, like


def _hhmm_single_trace_assoc(x, pi0, tm0, exit0, pi1, tm1, exit1, em_c0, em_a2b, post_mu):
    """O(log T) Parallel Prefix Scan 2-level hHMM via exact flattened (MK x MK) operator!"""
    dtype = x.dtype
    eps = jnp.asarray(1e-30 if dtype == jnp.float32 else 1e-300, dtype=dtype)
    M = pi0.shape[0]
    K = post_mu.shape[0]
    S = M * K
    conprob = _hhmm_conprob_jax(x, em_c0, em_a2b, post_mu)  # (T, K)

    # Exact flat transition matrix A_flat[(j', l), (j, k)] = delta_{j,j'} tm1[j, k, l] + exit1[j', l] tm0[j, j'] pi1[j, k]
    # Build (M, K, M, K) -> reshape (S, S)
    diag_blk = jnp.einsum("ij,jkl->ikjl", jnp.eye(M, dtype=dtype), tm1)  # (j', l, j, k) wait:
    # Let's index explicitly: (j_from, l_from, j_to, k_to)
    eye_M = jnp.eye(M, dtype=dtype)
    # tm1[j, k_to, l_from] -> transpose to (j, l_from, k_to)
    tm1_fl = jnp.transpose(tm1, (0, 2, 1))
    same_parent = eye_M[:, None, :, None] * tm1_fl[:, :, None, :]  # (j_from, l_from, j_to, k_to)
    # Vertical switch: exit1[j_from, l_from] * tm0[j_to, j_from] * pi1[j_to, k_to]
    vert = exit1[:, :, None, None] * jnp.transpose(tm0, (1, 0))[:, None, :, None] * pi1[None, None, :, :]
    A_flat = (same_parent + vert).reshape(S, S)

    pi_flat = (pi0[:, None] * pi1).reshape(S)
    cp_flat = jnp.tile(conprob, (1, M))  # (T, S): repeats (K,) across M parents

    # Forward associative scan on (S, S) matrices
    a0_raw = pi_flat * cp_flat[0]
    sig0 = jnp.sum(a0_raw) + eps
    M0 = jnp.zeros((S, S), dtype=dtype).at[0].set(a0_raw / sig0)
    s0 = jnp.log(sig0)

    M_rest_raw = A_flat[None, :, :] * cp_flat[1:, None, :]
    sig_rest = jnp.sum(M_rest_raw, axis=(1, 2)) + eps
    M_rest = M_rest_raw / sig_rest[:, None, None]
    s_rest = jnp.log(sig_rest)

    M_fwd = jnp.concatenate([M0[None, :, :], M_rest], axis=0)
    s_fwd = jnp.concatenate([s0[None], s_rest], axis=0)

    def combine_fwd(elem_l, elem_r):
        Ml, sl = elem_l
        Mr, sr = elem_r
        P = jnp.matmul(Ml, Mr)
        sig = jnp.sum(P, axis=(-2, -1)) + eps
        return P / sig[..., None, None], sl + sr + jnp.log(sig)

    F_all, s_all = lax.associative_scan(combine_fwd, (M_fwd, s_fwd), axis=0)
    ax1_flat = F_all[:, 0, :]  # (T, S), exact normalized alpha_exit1!
    ax1 = ax1_flat.reshape(-1, M, K)
    # Recover exact per-step scale[t] = exp(s_all[t] - s_all[t-1])
    log_scale_t = jnp.concatenate([s_all[:1], s_all[1:] - s_all[:-1]], axis=0)
    scale_t = jnp.exp(log_scale_t)

    # Recover exact alpha_exit0, alpha_entry0, alpha_entry1 in O(1) parallel depth
    ax0 = jnp.sum(ax1 * exit1[None, :, :], axis=2)  # (T, M)
    sc_end = jnp.sum(ax0[-1] * exit0) + eps
    like = s_all[-1] + jnp.log(sc_end)

    ae0_rest = jnp.matmul(ax0[:-1], tm0.T)
    ae0 = jnp.concatenate([pi0[None, :], ae0_rest], axis=0)
    ae1_0 = pi0[:, None] * pi1
    ae1_rest = ae0_rest[:, :, None] * pi1[None, :, :] + jnp.einsum("mkl,tml->tmk", tm1, ax1[:-1])
    ae1 = jnp.concatenate([ae1_0[None, :, :], ae1_rest], axis=0)

    # Backward associative scan on (S, S) matrices
    def combine_bwd(right_mat, left_mat):
        P = jnp.matmul(left_mat, right_mat)
        sig = jnp.sum(P, axis=(-2, -1)) + eps
        return P / sig[..., None, None]

    G_rest = lax.associative_scan(combine_bwd, M_rest, axis=0, reverse=True)
    bx1_last_flat = ((exit0 / sc_end)[:, None] * exit1).reshape(S)
    bx1_rest_tilde = jnp.matmul(G_rest, bx1_last_flat)
    bx1_tilde = jnp.concatenate([bx1_rest_tilde, bx1_last_flat[None, :]], axis=0)

    # Exact scale recovery using <ax1[t], bx1[t]> == 1 at every t!
    norm_t = jnp.sum(ax1_flat * bx1_tilde, axis=1, keepdims=True) + eps
    bx1 = (bx1_tilde / norm_t).reshape(-1, M, K)

    # Recover exact be1, be0, bx0 in O(1) parallel depth!
    be1 = (bx1 * conprob[:, None, :]) / scale_t[:, None, None]
    be0 = jnp.sum(be1 * pi1[None, :, :], axis=2)
    bx0_rest = jnp.matmul(be0[1:], tm0)
    bx0 = jnp.concatenate([bx0_rest, (exit0 / sc_end)[None, :]], axis=0)

    # Exact hHMM sufficient statistics (identical to _hhmm_single_trace_scan)
    out_a0 = jnp.einsum("tk,mk,tm->mk", ax0[:-1], tm0, be0[1:])
    out_a1 = jnp.einsum("tjk,jmk,tjm->jmk", ax1[:-1], tm1, be1[1:])
    out_pi0 = ae0[0] * be0[0]
    out_exit0 = ax0[-1] * bx0[-1]
    out_pi1 = ae1[0] * be1[0] + jnp.einsum("tj,tjk,jk->jk", ae0[1:], be1[1:], pi1)
    out_exit1 = ax1[-1] * bx1[-1] + jnp.einsum("tj,tjk,jk->jk", bx0[1:], ax1[1:], exit1)

    gamma = jnp.sum(ax1 * bx1, axis=1)
    g_sum = jnp.sum(gamma, axis=0)
    gx_sum = jnp.sum(gamma * x[:, None], axis=0)
    gxx_sum = jnp.sum(gamma * (x[:, None] ** 2), axis=0)
    return out_a0, out_a1, out_pi0, out_pi1, out_exit0, out_exit1, g_sum, gx_sum, gxx_sum, like


def make_batched_hhmm_jax(mode="scan", precision="fp64"):
    _ = _get_dtype(precision)
    fn_single = _hhmm_single_trace_scan if mode == "scan" else _hhmm_single_trace_assoc

    @jax.jit
    def batched_hhmm_e_step(X, pi0, tm0, exit0, pi1, tm1, exit1, em_c0, em_a2b, post_mu):
        outs = jax.vmap(
            fn_single, in_axes=(0, None, None, None, None, None, None, None, None, None)
        )(X, pi0, tm0, exit0, pi1, tm1, exit1, em_c0, em_a2b, post_mu)
        return tuple(jnp.sum(arr, axis=0) for arr in outs)

    return batched_hhmm_e_step


def _dirichlet_update_colmat_np(hyper_alpha, phi_mat, bound):
    upd_alpha = phi_mat + 1.0 + hyper_alpha
    upd_mix = np.exp(sp_psi(upd_alpha) - sp_psi(np.sum(upd_alpha, axis=0, keepdims=True)))
    upd_mix /= np.sum(upd_mix, axis=0, keepdims=True)
    lb = bound - sum(dkl_dirichlet(upd_alpha[:, c], hyper_alpha[:, c]) for c in range(upd_alpha.shape[1]))
    return upd_alpha, upd_mix, float(lb)


def _dirichlet_update_vec_np(hyper_alpha, phi_vec, bound):
    upd_alpha = hyper_alpha + phi_vec
    upd_mix = np.exp(sp_psi(upd_alpha) - sp_psi(np.sum(upd_alpha)))
    upd_mix /= np.sum(upd_mix)
    lb = bound - dkl_dirichlet(upd_alpha, hyper_alpha)
    return upd_alpha, upd_mix, float(lb)


def _gauss_update_fused_np(g_sum, gx_sum, gxx_sum, hyper_a, hyper_b, hyper_beta, hyper_mu, hyper_mix, bound):
    K = hyper_mu.size
    upd_mu = np.empty(K)
    upd_beta = np.empty(K)
    upd_a = np.empty(K)
    upd_b = np.empty(K)
    lb = bound
    for k in range(K):
        ha, hb, hbeta, hmu = hyper_a[k], hyper_b[k], hyper_beta[k], hyper_mu[k]
        prec0 = ha / hb
        phi_mu0 = hbeta * hmu + prec0 * gx_sum[k]
        phi_mu1 = -0.5 * hbeta - 0.5 * prec0 * g_sum[k]
        ubeta = -2.0 * phi_mu1
        umu = phi_mu0 / ubeta
        phi_p0 = -hb - 0.5 * (gxx_sum[k] - 2.0 * umu * gx_sum[k] + (umu * umu + 1.0 / ubeta) * g_sum[k])
        phi_p1 = (ha - 1.0) + 0.5 * g_sum[k]
        ub = -phi_p0
        ua = phi_p1 + 1.0
        upd_mu[k], upd_beta[k], upd_a[k], upd_b[k] = umu, ubeta, ua, ub

        lb_mu = -(
            (ubeta * umu - hbeta * hmu) * umu
            + (-0.5 * ubeta + 0.5 * hbeta) * (umu * umu + 1.0 / ubeta)
            + 0.5 * (np.log(ubeta) - ubeta * umu * umu - np.log(hbeta) + hbeta * hmu * hmu)
        )
        lb_prec = (
            (-ub + hb) * (ua / ub)
            + (ua - ha) * (sp_psi(ua) - np.log(ub))
            + ua * np.log(ub)
            - sp_gammaln(ua)
            - ha * np.log(hb)
            + sp_gammaln(ha)
        )
        lb -= hyper_mix[k] * (lb_mu + lb_prec)
    return upd_mu, upd_beta, upd_a, upd_b, float(lb)


def vmp_hhmm_jax(
    X,
    M=2,
    K=2,
    max_iter=100,
    tol=1e-4,
    restarts=2,
    guess=None,
    init_list=None,
    seed=42,
    mode="scan",
    precision="fp64",
    select_best=True,
    compiled_e_step=None,
):
    """2-level Hierarchical HMM via VMP in JAX (mode='scan' or 'associative', precision='fp64'/'fp32')."""
    dtype = _get_dtype(precision)
    X_np = np.ascontiguousarray(X, dtype=np.float64)
    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_hhmm_2level(X_np, M=M, K=K, guess=guess, rng=rng) for _ in range(restarts + 1)]

    e_step_fn = compiled_e_step if compiled_e_step is not None else make_batched_hhmm_jax(mode=mode, precision=precision)
    X_dev = jnp.asarray(X_np, dtype=dtype)
    ln2pi = math.log(2.0 * math.pi)

    best_ev = -np.inf
    best_res = None

    for init_d in init_list:
        post_pi0 = init_d["pi0"].copy()
        post_tm0 = init_d["tm0"].copy()
        post_exit0 = init_d["exit0"].copy()
        post_pi1 = init_d["pi1"].copy()
        post_tm1 = init_d["tm1"].copy()
        post_exit1 = init_d["exit1"].copy()
        post_a = init_d["a"].copy()
        post_b = init_d["b"].copy()
        post_beta = init_d["beta"].copy()
        post_mu = init_d["mu"].copy()

        prior_tm_ex_a0 = init_d["tm_exit_alpha0"]
        prior_pi_a0 = init_d["pi_alpha0"]
        prior_tm_ex_a1 = init_d["tm_exit_alpha1"]
        prior_pi_a1 = init_d["pi_alpha1"]
        prior_a = init_d["a"]
        prior_b = init_d["b"]
        prior_beta = init_d["beta"]
        prior_mu = init_d["mu"]
        prior_mix = init_d["mixture_mix"]

        ev_trace = []
        count = 0
        while count < max_iter:
            em_a2b = post_a / (2.0 * post_b)
            em_c0 = -ln2pi + sp_psi(post_a) - np.log(post_b) - em_a2b * (1.0 / post_beta + post_mu ** 2)

            outs = e_step_fn(
                X_dev,
                jnp.asarray(post_pi0, dtype=dtype),
                jnp.asarray(post_tm0, dtype=dtype),
                jnp.asarray(post_exit0, dtype=dtype),
                jnp.asarray(post_pi1, dtype=dtype),
                jnp.asarray(post_tm1, dtype=dtype),
                jnp.asarray(post_exit1, dtype=dtype),
                jnp.asarray(em_c0, dtype=dtype),
                jnp.asarray(em_a2b, dtype=dtype),
                jnp.asarray(post_mu, dtype=dtype),
            )
            acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_sum, gx_sum, gxx_sum, ev = [
                np.asarray(v, dtype=np.float64) for v in outs
            ]
            ev = float(ev)

            phi0 = np.vstack((acc_a0, acc_ex0[None, :]))
            _, tm_ex_mix0, ev = _dirichlet_update_colmat_np(prior_tm_ex_a0, phi0, ev)
            _, pi_mix0, ev = _dirichlet_update_vec_np(prior_pi_a0, acc_pi0, ev)
            post_tm0 = tm_ex_mix0[:M, :]
            post_exit0 = tm_ex_mix0[M, :]
            post_pi0 = pi_mix0

            for j in range(M):
                phi1 = np.vstack((acc_a1[j], acc_ex1[j][None, :]))
                _, tm_ex_mix1, ev = _dirichlet_update_colmat_np(prior_tm_ex_a1[j], phi1, ev)
                _, pi_mix1, ev = _dirichlet_update_vec_np(prior_pi_a1[j], acc_pi1[j], ev)
                post_tm1[j] = tm_ex_mix1[:K, :]
                post_exit1[j] = tm_ex_mix1[K, :]
                post_pi1[j] = pi_mix1

            post_mu, post_beta, post_a, post_b, ev = _gauss_update_fused_np(
                g_sum, gx_sum, gxx_sum, prior_a, prior_b, prior_beta, prior_mu, prior_mix, ev
            )
            ev_trace.append(ev)
            count += 1
            if count >= 2:
                diag = abs(ev_trace[-1] - ev_trace[-2]) / abs(ev_trace[-1])
                if diag < tol or np.isnan(ev):
                    break

        if (not select_best) or (np.isfinite(ev_trace[-1]) and ev_trace[-1] > best_ev):
            best_ev = ev_trace[-1]
            best_res = (
                post_mu.copy(), post_a.copy(), post_b.copy(), post_beta.copy(),
                post_pi0.copy(), post_tm0.copy(), post_exit0.copy(),
                post_pi1.copy(), post_tm1.copy(), post_exit1.copy(),
                np.array(ev_trace), count,
            )

    pmu, pa, pb, pbeta, ppi0, ptm0, pex0, ppi1, ptm1, pex1, ev_arr, iters = best_res
    flat_tm, mu, var, pi = flatten_hhmm_params(pmu, pa, pb, ppi0, ptm0, pex0, ppi1, ptm1, pex1)
    return HMMResult(
        model_type=f"jax_{mode}_{precision}_vmp_hhmm",
        nstates=M * K,
        mean=mu,
        var=var,
        frac=pi,
        tmatrix=flat_tm,
        norm_tmatrix=flat_tm,
        elbo=float(ev_arr[-1]),
        elbo_trace=ev_arr,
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
