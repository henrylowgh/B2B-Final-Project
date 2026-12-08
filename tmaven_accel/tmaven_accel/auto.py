"""Unified high-level API: variable-length (ragged) trace support & regime-aware CPU/GPU dispatch.

Real experimental single-molecule trajectories (e.g. smFRET after photobleaching truncation)
often have different lengths T_n per molecule, passed either as:
  - a Python list of 1D arrays `[y_0, y_1, ..., y_{N-1}]`, or
  - a 2D `(N, T_max)` array padded with `np.nan` after photobleaching.

This module provides:
  1. `consensus_vb_hmm_ragged_cpu`: Zero-copy CSR `(offsets, flat_data)` multi-core Numba
     Consensus VB-HMM for arbitrary variable-length trajectories (no `xind == Ni` O(N^2 T) scan!).
  2. `fit_consensus_hmm` & `fit_hhmm`: Smart regime-aware dispatcher that selects the fastest
     available backend based on hardware (CUDA GPU vs JAX vs Multi-Core CPU) and shape `(N, T)`:
       - Rectangular `(N, T)` on GPU with `N < 16` and `T >= 16384` -> JAX O(log T) Associative Scan
       - Rectangular `(N, T)` on GPU otherwise                      -> Custom Coalesced CUDA
       - Ragged / variable-length or CPU-only                       -> Multi-Core Numba CPU
"""

import numpy as np
import numba as nb

from .math_utils import psi
from .baselines import HMMResult, default_consensus_priors, init_consensus_params
from .consensus_cpu import (
    _fused_e_step_trace,
    _calc_kl_terms,
    consensus_vb_hmm_cpu,
    viterbi_batch_cpu,
)
from .hhmm_cpu import vmp_hhmm_cpu
from .gpu_cuda import has_cuda_gpu, consensus_vb_hmm_cuda, vmp_hhmm_cuda, viterbi_batch_cuda


def _to_csr_or_rect(X):
    """Normalize input trajectories into either contiguous 2D (N, T) or CSR (flat_data, offsets)."""
    if isinstance(X, np.ndarray) and X.ndim == 2:
        if not np.isnan(X).any():
            return True, np.ascontiguousarray(X, dtype=np.float64), None
        traces = [row[np.isfinite(row)].astype(np.float64) for row in X]
    else:
        traces = [np.asarray(tr, dtype=np.float64)[np.isfinite(tr)] for tr in X]

    traces = [tr for tr in traces if tr.size >= 2]
    if not traces:
        raise ValueError("No valid trajectories of length >= 2 provided.")
    lengths = np.array([tr.size for tr in traces], dtype=np.int64)
    if np.all(lengths == lengths[0]):
        rect = np.ascontiguousarray(np.vstack(traces), dtype=np.float64)
        return True, rect, None

    offsets = np.zeros(len(traces) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    flat_data = np.ascontiguousarray(np.concatenate(traces), dtype=np.float64)
    return False, flat_data, offsets


@nb.njit(parallel=True, cache=True)
def _e_step_csr_parallel(flat_data, offsets, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam):
    """Multi-core CSR E-step for variable-length traces: O(sum T_n) work, zero mask scanning."""
    N = offsets.size - 1
    K = m.size
    nk_all = np.empty((N, K), dtype=np.float64)
    sx_all = np.empty((N, K), dtype=np.float64)
    sxx_all = np.empty((N, K), dtype=np.float64)
    pi0_all = np.empty((N, K), dtype=np.float64)
    xi_all = np.empty((N, K, K), dtype=np.float64)
    lnz_all = np.empty(N, dtype=np.float64)

    for n in nb.prange(N):
        s = offsets[n]
        e = offsets[n + 1]
        Tn = e - s
        alpha_buf = np.empty((Tn, K), dtype=np.float64)
        c_buf = np.empty(Tn, dtype=np.float64)
        nk, sx, sxx_c, pi_0, xi_sum, ln_z = _fused_e_step_trace(
            flat_data[s:e], A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam, alpha_buf, c_buf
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


def consensus_vb_hmm_ragged_cpu(
    traces,
    nstates=2,
    maxiters=1000,
    threshold=1e-10,
    nrestarts=4,
    priors=None,
    seed=42,
    exact_tmaven_elbo=True,
):
    """Multi-core Consensus VB-HMM supporting ragged / NaN-padded variable-length trajectories."""
    is_rect, data, offsets = _to_csr_or_rect(traces)
    if is_rect:
        return consensus_vb_hmm_cpu(
            data, nstates=nstates, maxiters=maxiters, threshold=threshold,
            nrestarts=nrestarts, priors=priors, seed=seed, parallel=True,
            exact_tmaven_elbo=exact_tmaven_elbo,
        )

    N = offsets.size - 1
    if priors is None:
        priors = default_consensus_priors(data, nstates)
    m0, beta0, a0, b0, pi0, tm0 = priors

    rng = np.random.default_rng(seed)
    fake_2d = data[: (data.size // max(N, 1)) * max(N, 1)].reshape(max(N, 1), -1)
    init_list = [init_consensus_params(fake_2d, nstates, priors, rng) for _ in range(nrestarts)]

    best_elbo = -np.inf
    best_out = None
    for init_params in init_list:
        a, b, m, beta, pik, tm = [arr.copy() for arr in init_params]
        ll = []
        ll0 = -np.inf
        ll1 = -np.inf
        nk_last = np.ones(nstates, dtype=np.float64)
        iteration = 0

        while iteration < maxiters:
            E_lnlam = psi(a) - np.log(b)
            E_lnpi = psi(pik) - psi(np.sum(pik))
            E_lntm = np.empty((nstates, nstates), dtype=np.float64)
            for i in range(nstates):
                E_lntm[i] = psi(tm[i]) - psi(np.sum(tm[i]))
            A_tilde = np.exp(E_lntm)
            pi_tilde = np.exp(E_lnpi)

            nk, sx, sxx_c, pi_sum, xi_sum, lnz_sum = _e_step_csr_parallel(
                data, offsets, A_tilde, pi_tilde, m, 1.0 / beta, a / b, E_lnlam
            )
            kl = _calc_kl_terms(a, b, m, beta, pik, tm, E_lnlam, a0, b0, m0, beta0, pi0, tm0)
            ll0 = ll1
            ll1 = lnz_sum + (float(N) * kl if exact_tmaven_elbo else kl)
            ll.append(ll1)
            nk_last = nk

            if iteration > 1:
                if abs(ll0 - ll1) / abs(ll0) < threshold or np.isnan(ll1):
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
            best_out = (a, b, m, beta, pik, tm, psi(a) - np.log(b), nk_last, np.array(ll), iteration)

    a, b, m, beta, pik, tm, E_lnlam, nk, ll_arr, iters = best_out
    ppi = nk / np.sum(nk)
    var = 1.0 / np.exp(E_lnlam)
    norm_tm = tm / tm.sum(axis=1, keepdims=True)
    return HMMResult(
        model_type="cpu_csr_ragged_consensus_vb_hmm",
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


def select_optimal_backend(N, T, K=2, is_ragged=False):
    """Heuristic regime selector based on hardware availability and (N, T, K) geometry."""
    if is_ragged:
        return "cpu_csr"
    if has_cuda_gpu():
        if N <= 16 and T >= 16384:
            return "jax_associative_fp32"
        if K <= 8:
            return "cuda_fp32"
        return "jax_scan_fp32"
    return "cpu_parallel_fp64"


def fit_consensus_hmm(X, nstates=2, backend="auto", precision="auto", maxiters=500, threshold=None, nrestarts=4, seed=42):
    """Unified Global Consensus VB-HMM entry point with automatic hardware/regime dispatch."""
    is_rect, data, _ = _to_csr_or_rect(X)
    if not is_rect:
        return consensus_vb_hmm_ragged_cpu(
            X, nstates=nstates, maxiters=maxiters,
            threshold=1e-9 if threshold is None else threshold,
            nrestarts=nrestarts, seed=seed,
        )

    N, T = data.shape
    if backend == "auto":
        backend = select_optimal_backend(N, T, K=nstates, is_ragged=False)

    if backend in ("cuda", "cuda_fp32", "cuda_fp64"):
        prec = ("fp64" if backend == "cuda_fp64" else "fp32") if precision == "auto" else precision
        tol = (1e-9 if prec == "fp64" else 1e-6) if threshold is None else threshold
        return consensus_vb_hmm_cuda(data, nstates=nstates, maxiters=maxiters, threshold=tol, nrestarts=nrestarts, seed=seed, precision=prec)

    if backend.startswith("jax"):
        from .jax_hmm import consensus_vb_hmm_jax
        mode = "associative" if "assoc" in backend else "scan"
        prec = ("fp64" if "fp64" in backend else "fp32") if precision == "auto" else precision
        tol = (1e-9 if prec == "fp64" else 1e-6) if threshold is None else threshold
        return consensus_vb_hmm_jax(data, nstates=nstates, maxiters=maxiters, threshold=tol, nrestarts=nrestarts, seed=seed, mode=mode, precision=prec)

    tol = 1e-9 if threshold is None else threshold
    return consensus_vb_hmm_cpu(
        data, nstates=nstates, maxiters=maxiters, threshold=tol,
        nrestarts=nrestarts, seed=seed, parallel=(backend != "cpu_serial"),
    )


def fit_hhmm(X, M=2, K=2, backend="auto", precision="auto", max_iter=100, tol=1e-4, restarts=2, guess=None, seed=42):
    """Unified 2-level Hierarchical HMM (VMP) entry point with automatic hardware/regime dispatch."""
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X_arr.shape
    if guess is None:
        guess = np.linspace(float(np.percentile(X_arr, 15)), float(np.percentile(X_arr, 85)), K)

    if backend == "auto":
        backend = select_optimal_backend(N, T, K=M * K, is_ragged=False)

    if backend in ("cuda", "cuda_fp32", "cuda_fp64") and M <= 4 and K <= 4:
        prec = ("fp64" if backend == "cuda_fp64" else "fp32") if precision == "auto" else precision
        return vmp_hhmm_cuda(X_arr, M=M, K=K, max_iter=max_iter, tol=tol, restarts=restarts, guess=guess, seed=seed, precision=prec)

    if backend.startswith("jax"):
        from .jax_hmm import vmp_hhmm_jax
        mode = "associative" if "assoc" in backend else "scan"
        prec = ("fp64" if "fp64" in backend else "fp32") if precision == "auto" else precision
        return vmp_hhmm_jax(X_arr, M=M, K=K, max_iter=max_iter, tol=tol, restarts=restarts, guess=guess, seed=seed, mode=mode, precision=prec)

    return vmp_hhmm_cpu(
        X_arr, M=M, K=K, max_iter=max_iter, tol=tol, restarts=restarts,
        guess=guess, seed=seed, parallel=(backend != "cpu_serial"),
    )


def decode_viterbi(X, result, backend="auto"):
    """Unified batched Viterbi state-path decoder."""
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if backend == "auto":
        backend = "cuda" if (has_cuda_gpu() and result.nstates <= 8) else "cpu"
    if backend == "cuda":
        return viterbi_batch_cuda(X_arr, result.mean, result.var, result.norm_tmatrix, result.frac, precision="fp32")
    return viterbi_batch_cpu(X_arr, result.mean, result.var, result.norm_tmatrix, result.frac)
