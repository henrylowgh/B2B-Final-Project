"""Multi-core Numba CPU Accelerated 2-level Hierarchical HMM via VMP.

Key optimizations over tMAVEN baseline (hhmm_vmp.py):
  1. Complete Numba @njit compilation of fb_activation, gauss_update, and dirichlet_update
     (replaces 100% pure-Python nested loops & innermost `np.unique` calls!).
  2. Fused emission sufficient statistics (g_sum, gx_sum, gxx_sum) accumulated directly in
     the backward pass: ZERO (N*T, K) `gamma_all` or (2, N*T) temp array allocations!
  3. Multi-core `nb.prange(N)` parallelism across traces.
  4. Numerically safe max-shifted Gaussian emission normalization.
"""

from math import exp, log, pi as M_PI, lgamma
import numpy as np
import numba as nb
from .math_utils import psi, psi_scalar, gammaln, dkl_dirichlet
from .baselines import HMMResult, init_hhmm_2level, flatten_hhmm_params


@nb.njit(cache=True)
def _hhmm_fb_trace(x, pi0, tm0, exit0, pi1, tm1, exit1, post_a, post_b, post_beta, post_mu):
    """Exact 2-level hHMM forward-backward-activation for one trace (M parents x K prod states)."""
    T = x.size
    M = pi0.size
    K = post_mu.size

    # Precompute emission log-constants once
    ln2pi = log(2.0 * M_PI)
    em_c0 = np.empty(K, dtype=np.float64)
    em_a2b = np.empty(K, dtype=np.float64)
    for k in range(K):
        a2b = post_a[k] / (2.0 * post_b[k])
        em_a2b[k] = a2b
        em_c0[k] = -ln2pi + psi_scalar(post_a[k]) - log(post_b[k]) - a2b * (1.0 / post_beta[k] + post_mu[k] * post_mu[k])

    # Compute normalized conprob (T, K) with max-shift stability (exact match to gauss_prob_evaluate)
    conprob = np.empty((T, K), dtype=np.float64)
    for t in range(T):
        xt = x[t]
        x2 = xt * xt
        m_log = -1e300
        tmp = np.empty(K, dtype=np.float64)
        for k in range(K):
            lp = em_c0[k] + em_a2b[k] * (-x2 + 2.0 * post_mu[k] * xt)
            tmp[k] = lp
            if lp > m_log:
                m_log = lp
        s = 0.0
        for k in range(K):
            v = exp(tmp[k] - m_log)
            if v < 2.22044604925e-16:
                v = 2.22044604925e-16
            conprob[t, k] = v
            s += v
        inv_s = 1.0 / s
        for k in range(K):
            conprob[t, k] *= inv_s

    # Allocate forward variables (T, M) and (T, M, K)
    ae0 = np.empty((T, M), dtype=np.float64)
    ax0 = np.empty((T, M), dtype=np.float64)
    ae1 = np.empty((T, M, K), dtype=np.float64)
    ax1 = np.empty((T, M, K), dtype=np.float64)
    scale = np.empty(T + 1, dtype=np.float64)

    # Boundary conditions t = 0
    for j in range(M):
        ae0[0, j] = pi0[j]
        for k in range(K):
            ae1[0, j, k] = pi0[j] * pi1[j, k]

    # Forward pass t = 1..T-1
    for t in range(1, T):
        tm1_idx = t - 1
        sc = 0.0
        for j in range(M):
            for k in range(K):
                v = ae1[tm1_idx, j, k] * conprob[tm1_idx, k]
                ax1[tm1_idx, j, k] = v
                sc += v
        scale[tm1_idx] = sc
        inv_sc = 1.0 / (sc + 1e-300)
        for j in range(M):
            s0 = 0.0
            for k in range(K):
                v = ax1[tm1_idx, j, k] * inv_sc
                ax1[tm1_idx, j, k] = v
                s0 += v * exit1[j, k]
            ax0[tm1_idx, j] = s0

        # Entry at t
        for m in range(M):
            s0 = 0.0
            for j in range(M):
                s0 += ax0[tm1_idx, j] * tm0[m, j]
            ae0[t, m] = s0

        for j in range(M):
            ae0_tj = ae0[t, j]
            for k in range(K):
                s1 = ae0_tj * pi1[j, k]
                for l in range(K):
                    s1 += ax1[tm1_idx, j, l] * tm1[j, k, l]
                ae1[t, j, k] = s1

    # Forward cleanup at t = T - 1
    sc = 0.0
    for j in range(M):
        for k in range(K):
            v = ae1[T - 1, j, k] * conprob[T - 1, k]
            ax1[T - 1, j, k] = v
            sc += v
    scale[T - 1] = sc
    inv_sc = 1.0 / (sc + 1e-300)
    sc_end = 0.0
    for j in range(M):
        s0 = 0.0
        for k in range(K):
            v = ax1[T - 1, j, k] * inv_sc
            ax1[T - 1, j, k] = v
            s0 += v * exit1[j, k]
        ax0[T - 1, j] = s0
        sc_end += s0 * exit0[j]
    scale[T] = sc_end

    # Backward pass + fused sufficient statistics accumulation (ZERO beta array history!)
    bx0 = np.empty(M, dtype=np.float64)
    be0 = np.empty(M, dtype=np.float64)
    bx1 = np.empty((M, K), dtype=np.float64)
    be1 = np.empty((M, K), dtype=np.float64)

    out_a0 = np.zeros((M, M), dtype=np.float64)
    out_a1 = np.zeros((M, K, K), dtype=np.float64)
    out_pi0 = np.zeros(M, dtype=np.float64)
    out_exit0 = np.zeros(M, dtype=np.float64)
    out_pi1 = np.zeros((M, K), dtype=np.float64)
    out_exit1 = np.zeros((M, K), dtype=np.float64)
    g_sum = np.zeros(K, dtype=np.float64)
    gx_sum = np.zeros(K, dtype=np.float64)
    gxx_sum = np.zeros(K, dtype=np.float64)

    # Boundary conditions at t = T - 1
    inv_sc_end = 1.0 / (scale[T] + 1e-300)
    x_last = x[T - 1]
    x_last2 = x_last * x_last
    for j in range(M):
        bx0_j = exit0[j] * inv_sc_end
        bx0[j] = bx0_j
        out_exit0[j] = ax0[T - 1, j] * bx0_j
        for k in range(K):
            bx1_jk = bx0_j * exit1[j, k]
            bx1[j, k] = bx1_jk
            # t = T - 1 term for out_exit1 (and also included in [1:] sum in original hhmm_vmp.py!)
            out_exit1[j, k] += ax1[T - 1, j, k] * bx1_jk
            if T > 1:
                out_exit1[j, k] += bx0_j * ax1[T - 1, j, k] * exit1[j, k]
            g = ax1[T - 1, j, k] * bx1_jk
            g_sum[k] += g
            gx_sum[k] += g * x_last
            gxx_sum[k] += g * x_last2

    # Backward sweep t = T - 1 down to 1
    for t in range(T - 1, 0, -1):
        inv_sc_t = 1.0 / (scale[t] + 1e-300)
        for j in range(M):
            s0 = 0.0
            for k in range(K):
                v = bx1[j, k] * conprob[t, k] * inv_sc_t
                be1[j, k] = v
                s0 += v * pi1[j, k]
                # out_pi1 vertical entry at t >= 1
                out_pi1[j, k] += ae0[t, j] * v * pi1[j, k]
            be0[j] = s0

        # Transition counts from t - 1 to t
        for m in range(M):
            be0_m = be0[m]
            for j in range(M):
                out_a0[m, j] += ax0[t - 1, j] * tm0[m, j] * be0_m

        for j in range(M):
            for m in range(K):
                be1_jm = be1[j, m]
                for k in range(K):
                    out_a1[j, m, k] += ax1[t - 1, j, k] * tm1[j, m, k] * be1_jm

        # Compute beta_exit at t - 1
        xtm1 = x[t - 1]
        xtm1_2 = xtm1 * xtm1
        for j in range(M):
            s0 = 0.0
            for m in range(M):
                s0 += be0[m] * tm0[m, j]
            bx0[j] = s0
            for k in range(K):
                s1 = s0 * exit1[j, k]
                for m in range(K):
                    s1 += be1[j, m] * tm1[j, m, k]
                bx1[j, k] = s1
                if t - 1 >= 1:
                    out_exit1[j, k] += s0 * ax1[t - 1, j, k] * exit1[j, k]
                g = ax1[t - 1, j, k] * s1
                g_sum[k] += g
                gx_sum[k] += g * xtm1
                gxx_sum[k] += g * xtm1_2

    # Cleanup at t = 0
    inv_sc_0 = 1.0 / (scale[0] + 1e-300)
    for j in range(M):
        s0 = 0.0
        for k in range(K):
            v = bx1[j, k] * conprob[0, k] * inv_sc_0
            be1[j, k] = v
            s0 += v * pi1[j, k]
            out_pi1[j, k] += ae1[0, j, k] * v
        be0[j] = s0
        out_pi0[j] = ae0[0, j] * s0

    like = 0.0
    for t in range(T + 1):
        like += log(scale[t] + 1e-300)

    return out_a0, out_a1, out_pi0, out_pi1, out_exit0, out_exit1, g_sum, gx_sum, gxx_sum, like


@nb.njit(parallel=True, cache=True)
def _hhmm_e_step_parallel(X, pi0, tm0, exit0, pi1, tm1, exit1, post_a, post_b, post_beta, post_mu):
    N = X.shape[0]
    M = pi0.size
    K = post_mu.size

    a0_all = np.empty((N, M, M), dtype=np.float64)
    a1_all = np.empty((N, M, K, K), dtype=np.float64)
    pi0_all = np.empty((N, M), dtype=np.float64)
    pi1_all = np.empty((N, M, K), dtype=np.float64)
    ex0_all = np.empty((N, M), dtype=np.float64)
    ex1_all = np.empty((N, M, K), dtype=np.float64)
    g_all = np.empty((N, K), dtype=np.float64)
    gx_all = np.empty((N, K), dtype=np.float64)
    gxx_all = np.empty((N, K), dtype=np.float64)
    like_all = np.empty(N, dtype=np.float64)

    for n in nb.prange(N):
        oa0, oa1, opi0, opi1, oex0, oex1, gs, gxs, gxxs, lk = _hhmm_fb_trace(
            X[n], pi0, tm0, exit0, pi1, tm1, exit1, post_a, post_b, post_beta, post_mu
        )
        a0_all[n] = oa0
        a1_all[n] = oa1
        pi0_all[n] = opi0
        pi1_all[n] = opi1
        ex0_all[n] = oex0
        ex1_all[n] = oex1
        g_all[n] = gs
        gx_all[n] = gxs
        gxx_all[n] = gxxs
        like_all[n] = lk

    return (
        np.sum(a0_all, axis=0),
        np.sum(a1_all, axis=0),
        np.sum(pi0_all, axis=0),
        np.sum(pi1_all, axis=0),
        np.sum(ex0_all, axis=0),
        np.sum(ex1_all, axis=0),
        np.sum(g_all, axis=0),
        np.sum(gx_all, axis=0),
        np.sum(gxx_all, axis=0),
        np.sum(like_all),
    )


@nb.njit(cache=True)
def _hhmm_e_step_serial(X, pi0, tm0, exit0, pi1, tm1, exit1, post_a, post_b, post_beta, post_mu):
    N = X.shape[0]
    M = pi0.size
    K = post_mu.size

    acc_a0 = np.zeros((M, M), dtype=np.float64)
    acc_a1 = np.zeros((M, K, K), dtype=np.float64)
    acc_pi0 = np.zeros(M, dtype=np.float64)
    acc_pi1 = np.zeros((M, K), dtype=np.float64)
    acc_ex0 = np.zeros(M, dtype=np.float64)
    acc_ex1 = np.zeros((M, K), dtype=np.float64)
    g_tot = np.zeros(K, dtype=np.float64)
    gx_tot = np.zeros(K, dtype=np.float64)
    gxx_tot = np.zeros(K, dtype=np.float64)
    like_tot = 0.0

    for n in range(N):
        oa0, oa1, opi0, opi1, oex0, oex1, gs, gxs, gxxs, lk = _hhmm_fb_trace(
            X[n], pi0, tm0, exit0, pi1, tm1, exit1, post_a, post_b, post_beta, post_mu
        )
        acc_a0 += oa0
        acc_a1 += oa1
        acc_pi0 += opi0
        acc_pi1 += opi1
        acc_ex0 += oex0
        acc_ex1 += oex1
        g_tot += gs
        gx_tot += gxs
        gxx_tot += gxxs
        like_tot += lk

    return acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_tot, gx_tot, gxx_tot, like_tot


@nb.njit(cache=True)
def _dirichlet_update_colmat(hyper_alpha, phi_mat, bound):
    """Column-wise Dirichlet update for (R, C) matrix (tm stacked with exit)."""
    R, C = hyper_alpha.shape
    upd_alpha = phi_mat + 1.0 + hyper_alpha
    upd_mix = np.empty((R, C), dtype=np.float64)
    lb = bound
    for c in range(C):
        s_alpha = 0.0
        for r in range(R):
            s_alpha += upd_alpha[r, c]
        psi_sum = psi_scalar(s_alpha)
        s_mix = 0.0
        for r in range(R):
            v = exp(psi_scalar(upd_alpha[r, c]) - psi_sum)
            upd_mix[r, c] = v
            s_mix += v
        inv_s = 1.0 / s_mix
        for r in range(R):
            upd_mix[r, c] *= inv_s
        lb -= dkl_dirichlet(upd_alpha[:, c], hyper_alpha[:, c])
    return upd_alpha, upd_mix, lb


@nb.njit(cache=True)
def _dirichlet_update_vec(hyper_alpha, phi_vec, bound):
    """Vector Dirichlet update for initial probabilities pi."""
    R = hyper_alpha.size
    upd_alpha = hyper_alpha + phi_vec
    s_alpha = np.sum(upd_alpha)
    psi_sum = psi_scalar(s_alpha)
    upd_mix = np.empty(R, dtype=np.float64)
    s_mix = 0.0
    for r in range(R):
        v = exp(psi_scalar(upd_alpha[r]) - psi_sum)
        upd_mix[r] = v
        s_mix += v
    upd_mix /= s_mix
    lb = bound - dkl_dirichlet(upd_alpha, hyper_alpha)
    return upd_alpha, upd_mix, lb


@nb.njit(cache=True)
def _gauss_update_fused(g_sum, gx_sum, gxx_sum, hyper_a, hyper_b, hyper_beta, hyper_mu, hyper_mix, bound):
    """Exact O(K) VMP Gaussian parameter update from fused sufficient statistics."""
    K = hyper_mu.size
    upd_mu = np.empty(K, dtype=np.float64)
    upd_beta = np.empty(K, dtype=np.float64)
    upd_a = np.empty(K, dtype=np.float64)
    upd_b = np.empty(K, dtype=np.float64)
    lb = bound

    for k in range(K):
        ha = hyper_a[k]
        hb = hyper_b[k]
        hbeta = hyper_beta[k]
        hmu = hyper_mu[k]
        prec0 = ha / hb

        phi_mu0 = hbeta * hmu + prec0 * gx_sum[k]
        phi_mu1 = -0.5 * hbeta - 0.5 * prec0 * g_sum[k]
        ubeta = -2.0 * phi_mu1
        umu = phi_mu0 / ubeta

        phi_p0 = -hb - 0.5 * (gxx_sum[k] - 2.0 * umu * gx_sum[k] + (umu * umu + 1.0 / ubeta) * g_sum[k])
        phi_p1 = (ha - 1.0) + 0.5 * g_sum[k]
        ub = -phi_p0
        ua = phi_p1 + 1.0

        upd_mu[k] = umu
        upd_beta[k] = ubeta
        upd_a[k] = ua
        upd_b[k] = ub

        lb_mu = -(
            (ubeta * umu - hbeta * hmu) * umu
            + (-0.5 * ubeta + 0.5 * hbeta) * (umu * umu + 1.0 / ubeta)
            + 0.5 * (log(ubeta) - ubeta * umu * umu - log(hbeta) + hbeta * hmu * hmu)
        )
        lb_prec = (
            (-ub + hb) * (ua / ub)
            + (ua - ha) * (psi_scalar(ua) - log(ub))
            + ua * log(ub)
            - lgamma(ua)
            - ha * log(hb)
            + lgamma(ha)
        )
        lb -= hyper_mix[k] * (lb_mu + lb_prec)

    return upd_mu, upd_beta, upd_a, upd_b, lb


@nb.njit(cache=True)
def _hhmm_em_core(
    X,
    pi0, tm0, exit0, prior_tm_ex_a0, prior_pi_a0,
    pi1, tm1, exit1, prior_tm_ex_a1, prior_pi_a1,
    prior_a, prior_b, prior_beta, prior_mu, prior_mix,
    max_iter, tol, parallel,
):
    M = pi0.size
    K = prior_mu.size
    post_pi0 = pi0.copy()
    post_tm0 = tm0.copy()
    post_exit0 = exit0.copy()
    post_pi1 = pi1.copy()
    post_tm1 = tm1.copy()
    post_exit1 = exit1.copy()
    post_a = prior_a.copy()
    post_b = prior_b.copy()
    post_beta = prior_beta.copy()
    post_mu = prior_mu.copy()

    ev_trace = np.zeros(max_iter, dtype=np.float64)
    count = 0
    while count < max_iter:
        if parallel:
            acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_sum, gx_sum, gxx_sum, ev = _hhmm_e_step_parallel(
                X, post_pi0, post_tm0, post_exit0, post_pi1, post_tm1, post_exit1, post_a, post_b, post_beta, post_mu
            )
        else:
            acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_sum, gx_sum, gxx_sum, ev = _hhmm_e_step_serial(
                X, post_pi0, post_tm0, post_exit0, post_pi1, post_tm1, post_exit1, post_a, post_b, post_beta, post_mu
            )

        # Level 0 Dirichlet updates
        phi0 = np.empty((M + 1, M), dtype=np.float64)
        phi0[:M, :] = acc_a0
        phi0[M, :] = acc_ex0
        _, tm_ex_mix0, ev = _dirichlet_update_colmat(prior_tm_ex_a0, phi0, ev)
        _, pi_mix0, ev = _dirichlet_update_vec(prior_pi_a0, acc_pi0, ev)
        post_tm0 = tm_ex_mix0[:M, :]
        post_exit0 = tm_ex_mix0[M, :]
        post_pi0 = pi_mix0

        # Level 1 Dirichlet updates
        phi1 = np.empty((K + 1, K), dtype=np.float64)
        for j in range(M):
            phi1[:K, :] = acc_a1[j]
            phi1[K, :] = acc_ex1[j]
            _, tm_ex_mix1, ev = _dirichlet_update_colmat(prior_tm_ex_a1[j], phi1, ev)
            _, pi_mix1, ev = _dirichlet_update_vec(prior_pi_a1[j], acc_pi1[j], ev)
            post_tm1[j] = tm_ex_mix1[:K, :]
            post_exit1[j] = tm_ex_mix1[K, :]
            post_pi1[j] = pi_mix1

        # Fused Gaussian emission updates
        post_mu, post_beta, post_a, post_b, ev = _gauss_update_fused(
            g_sum, gx_sum, gxx_sum, prior_a, prior_b, prior_beta, prior_mu, prior_mix, ev
        )

        ev_trace[count] = ev
        count += 1
        if count >= 2:
            diag = np.abs(ev_trace[count - 1] - ev_trace[count - 2]) / np.abs(ev_trace[count - 1])
            if diag < tol or np.isnan(ev):
                break

    return (
        post_mu, post_a, post_b, post_beta,
        post_pi0, post_tm0, post_exit0,
        post_pi1, post_tm1, post_exit1,
        ev_trace[:count], count,
    )


def vmp_hhmm_cpu(
    X,
    M=2,
    K=2,
    max_iter=100,
    tol=1e-4,
    restarts=2,
    guess=None,
    init_list=None,
    seed=42,
    parallel=True,
    select_best=True,
):
    """Accelerated CPU 2-level Hierarchical HMM (Numba single-core or multi-core)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_hhmm_2level(X, M=M, K=K, guess=guess, rng=rng) for _ in range(restarts + 1)]

    best_ev = -np.inf
    best_res = None
    for init_d in init_list:
        out = _hhmm_em_core(
            X,
            init_d["pi0"], init_d["tm0"], init_d["exit0"], init_d["tm_exit_alpha0"], init_d["pi_alpha0"],
            init_d["pi1"], init_d["tm1"], init_d["exit1"], init_d["tm_exit_alpha1"], init_d["pi_alpha1"],
            init_d["a"], init_d["b"], init_d["beta"], init_d["mu"], init_d["mixture_mix"],
            max_iter, tol, parallel,
        )
        ev = float(out[10][-1])
        if (not select_best) or (np.isfinite(ev) and ev > best_ev):
            best_ev = ev
            best_res = out

    pmu, pa, pb, pbeta, ppi0, ptm0, pex0, ppi1, ptm1, pex1, ev_trace, iters = best_res
    flat_tm, mu, var, pi = flatten_hhmm_params(pmu, pa, pb, ppi0, ptm0, pex0, ppi1, ptm1, pex1)
    return HMMResult(
        model_type="cpu_parallel_vmp_hhmm" if parallel else "cpu_serial_vmp_hhmm",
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
