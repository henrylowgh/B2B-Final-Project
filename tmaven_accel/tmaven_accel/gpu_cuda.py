"""Custom CUDA C++ Kernels (via CuPy RawKernel) for tMAVEN HMMs on NVIDIA GPUs.

GPU Systems Optimizations:
  1. Time-major (T, N) memory layout for X, alpha_buf, and c_buf:
     Adjacent threads in a warp (n, n+1, ..., n+31) access consecutive addresses at every
     time step t -> 100% coalesced 128-byte global memory transactions!
  2. Register-resident small-K state (A[K*K], alpha_t[K], beta_t[K], xi_acc[K*K] in registers):
     Zero (T-1, K, K) `xi` allocation and zero (T, N, K) `gamma` global memory writes.
  3. Reusable pre-allocated GPU workspaces across EM iterations (zero cudaMalloc in loop).
  4. Templated FP64 (`double`) and FP32 (`float`) kernels with log-shift emission stabilization
     (underflow-free in FP32 even at extreme SNR).
"""

import math
import numpy as np
from scipy.special import digamma as sp_psi, gammaln as sp_gammaln

from .baselines import (
    HMMResult,
    default_consensus_priors,
    init_consensus_params,
    init_hhmm_2level,
    flatten_hhmm_params,
)
from .jax_hmm import (
    _calc_kl_terms_np,
    _dirichlet_update_colmat_np,
    _dirichlet_update_vec_np,
    _gauss_update_fused_np,
)

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False


def has_cuda_gpu():
    if not HAS_CUPY:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# CUDA C++ Source Templates (Coalesced Time-Major Layout, Register-Resident)
# ---------------------------------------------------------------------------

_CONSENSUS_CUDA_SRC = r"""
#define MAX_K 8
typedef {REAL} real_t;

extern "C" __global__
void consensus_fb_fused(
    const real_t* __restrict__ X_tn,        // (T, N) time-major coalesced!
    const real_t* __restrict__ A_tilde,     // (K, K)
    const real_t* __restrict__ pi_tilde,    // (K,)
    const real_t* __restrict__ m,           // (K,)
    const real_t* __restrict__ inv_beta,    // (K,)
    const real_t* __restrict__ a_over_b,    // (K,)
    const real_t* __restrict__ E_lnlam,     // (K,)
    real_t* __restrict__ alpha_buf,         // (T, K, N) coalesced across N!
    real_t* __restrict__ c_buf,             // (T, N)    coalesced across N!
    real_t* __restrict__ nk_out,            // (N, K)
    real_t* __restrict__ sx_out,            // (N, K)
    real_t* __restrict__ sxx_out,           // (N, K)
    real_t* __restrict__ pi0_out,           // (N, K)
    real_t* __restrict__ xi_out,            // (N, K*K)
    real_t* __restrict__ lnz_out,           // (N,)
    const int N,
    const int T,
    const int K
) {{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const real_t eps = (real_t){EPS};
    const real_t half_ln_2pi = (real_t)0.91893853320467274178;

    // Load small parameters into thread-local registers
    real_t rA[MAX_K * MAX_K];
    real_t rpi[MAX_K], rm[MAX_K], rinvb[MAX_K], rab[MAX_K], rlnlam[MAX_K];
    for (int k = 0; k < K; ++k) {{
        rpi[k] = pi_tilde[k];
        rm[k] = m[k];
        rinvb[k] = inv_beta[k];
        rab[k] = a_over_b[k];
        rlnlam[k] = E_lnlam[k];
        for (int l = 0; l < K; ++l) {{
            rA[k * K + l] = A_tilde[k * K + l];
        }}
    }}

    real_t a_prev[MAX_K], a_curr[MAX_K], log_b[MAX_K];
    real_t ln_z = (real_t)0.0;

    // --- Forward sweep t = 0 ---
    real_t x0 = X_tn[n];
    real_t m_t = (real_t)-1e30;
    for (int k = 0; k < K; ++k) {{
        real_t d = x0 - rm[k];
        real_t lb = -half_ln_2pi - (real_t)0.5 * (rinvb[k] + rab[k] * d * d - rlnlam[k]);
        log_b[k] = lb;
        if (lb > m_t) m_t = lb;
    }}
    real_t c0 = (real_t)0.0;
    for (int k = 0; k < K; ++k) {{
        real_t v = rpi[k] * exp(log_b[k] - m_t);
        a_prev[k] = v;
        c0 += v;
    }}
    real_t inv_c0 = (real_t)1.0 / (c0 + eps);
    for (int k = 0; k < K; ++k) {{
        a_prev[k] *= inv_c0;
        alpha_buf[(0 * K + k) * N + n] = a_prev[k];
    }}
    c_buf[n] = c0;
    ln_z += m_t + log(c0 + eps);

    // --- Forward sweep t = 1..T-1 ---
    for (int t = 1; t < T; ++t) {{
        real_t xt = X_tn[t * N + n];
        m_t = (real_t)-1e30;
        for (int k = 0; k < K; ++k) {{
            real_t d = xt - rm[k];
            real_t lb = -half_ln_2pi - (real_t)0.5 * (rinvb[k] + rab[k] * d * d - rlnlam[k]);
            log_b[k] = lb;
            if (lb > m_t) m_t = lb;
        }}
        real_t ct = (real_t)0.0;
        for (int k = 0; k < K; ++k) {{
            real_t bh = exp(log_b[k] - m_t);
            real_t s = (real_t)0.0;
            for (int l = 0; l < K; ++l) {{
                s += a_prev[l] * rA[l * K + k];
            }}
            real_t v = bh * s;
            a_curr[k] = v;
            ct += v;
        }}
        real_t inv_ct = (real_t)1.0 / (ct + eps);
        for (int k = 0; k < K; ++k) {{
            a_prev[k] = a_curr[k] * inv_ct;
            alpha_buf[(t * K + k) * N + n] = a_prev[k];
        }}
        c_buf[t * N + n] = ct;
        ln_z += m_t + log(ct + eps);
    }}

    // --- Backward sweep + fused sufficient stats in registers ---
    real_t beta_cur[MAX_K], beta_prev[MAX_K], b_scaled[MAX_K];
    real_t nk[MAX_K], sx[MAX_K], sxx[MAX_K], xi_acc[MAX_K * MAX_K];
    for (int k = 0; k < K; ++k) {{
        beta_cur[k] = (real_t)1.0;
        nk[k] = (real_t)0.0;
        sx[k] = (real_t)0.0;
        sxx[k] = (real_t)0.0;
        for (int l = 0; l < K; ++l) xi_acc[k * K + l] = (real_t)0.0;
    }}

    // t = T - 1 contribution
    real_t x_last = X_tn[(T - 1) * N + n];
    for (int k = 0; k < K; ++k) {{
        real_t g = a_prev[k];
        nk[k] += g;
        sx[k] += g * x_last;
        real_t d = x_last - rm[k];
        sxx[k] += g * d * d;
    }}

    for (int t = T - 2; t >= 0; --t) {{
        real_t x_next = X_tn[(t + 1) * N + n];
        real_t m_next = (real_t)-1e30;
        for (int l = 0; l < K; ++l) {{
            real_t d = x_next - rm[l];
            real_t lb = -half_ln_2pi - (real_t)0.5 * (rinvb[l] + rab[l] * d * d - rlnlam[l]);
            log_b[l] = lb;
            if (lb > m_next) m_next = lb;
        }}
        real_t inv_cn = (real_t)1.0 / (c_buf[(t + 1) * N + n] + eps);
        for (int l = 0; l < K; ++l) {{
            b_scaled[l] = exp(log_b[l] - m_next) * beta_cur[l] * inv_cn;
        }}

        real_t xt = X_tn[t * N + n];
        for (int k = 0; k < K; ++k) {{
            real_t ak = alpha_buf[(t * K + k) * N + n];
            real_t bk = (real_t)0.0;
            for (int l = 0; l < K; ++l) {{
                real_t prod = rA[k * K + l] * b_scaled[l];
                bk += prod;
                xi_acc[k * K + l] += ak * prod;
            }}
            beta_prev[k] = bk;
            real_t g = ak * bk;
            nk[k] += g;
            sx[k] += g * xt;
            real_t d = xt - rm[k];
            sxx[k] += g * d * d;
        }}
        for (int k = 0; k < K; ++k) beta_cur[k] = beta_prev[k];
    }}

    // Write compact per-trace sufficient statistics
    for (int k = 0; k < K; ++k) {{
        nk_out[n * K + k] = nk[k];
        sx_out[n * K + k] = sx[k];
        sxx_out[n * K + k] = sxx[k];
        pi0_out[n * K + k] = alpha_buf[(0 * K + k) * N + n] * beta_cur[k];
        for (int l = 0; l < K; ++l) {{
            xi_out[n * (K * K) + k * K + l] = xi_acc[k * K + l];
        }}
    }}
    lnz_out[n] = ln_z;
}}
"""


_VITERBI_CUDA_SRC = r"""
#define MAX_K 8
typedef {REAL} real_t;

extern "C" __global__
void viterbi_batch_kernel(
    const real_t* __restrict__ X_tn,      // (T, N)
    const real_t* __restrict__ mu,        // (K,)
    const real_t* __restrict__ inv_2var,  // (K,)
    const real_t* __restrict__ const_em,  // (K,)
    const real_t* __restrict__ ln_A,      // (K, K)
    const real_t* __restrict__ ln_pi,     // (K,)
    unsigned char* __restrict__ zmax_buf, // (T, K, N) coalesced!
    int* __restrict__ chains_tn,          // (T, N) coalesced!
    const int N,
    const int T,
    const int K
) {{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    real_t rmu[MAX_K], rinv2v[MAX_K], rce[MAX_K], rlnA[MAX_K * MAX_K];
    real_t w_prev[MAX_K], w_curr[MAX_K];
    for (int k = 0; k < K; ++k) {{
        rmu[k] = mu[k];
        rinv2v[k] = inv_2var[k];
        rce[k] = const_em[k];
        for (int l = 0; l < K; ++l) rlnA[k * K + l] = ln_A[k * K + l];
    }}

    real_t x0 = X_tn[n];
    for (int k = 0; k < K; ++k) {{
        real_t d = x0 - rmu[k];
        w_prev[k] = ln_pi[k] + rce[k] - rinv2v[k] * d * d;
    }}

    for (int t = 1; t < T; ++t) {{
        real_t xt = X_tn[t * N + n];
        for (int j = 0; j < K; ++j) {{
            real_t best_v = (real_t)-1e30;
            int best_i = 0;
            for (int i = 0; i < K; ++i) {{
                real_t v = w_prev[i] + rlnA[i * K + j];
                if (v > best_v) {{
                    best_v = v;
                    best_i = i;
                }}
            }}
            real_t d = xt - rmu[j];
            w_curr[j] = best_v + rce[j] - rinv2v[j] * d * d;
            zmax_buf[(t * K + j) * N + n] = (unsigned char)best_i;
        }}
        for (int j = 0; j < K; ++j) w_prev[j] = w_curr[j];
    }}

    int best_k = 0;
    real_t best_v = w_prev[0];
    for (int k = 1; k < K; ++k) {{
        if (w_prev[k] > best_v) {{
            best_v = w_prev[k];
            best_k = k;
        }}
    }}
    chains_tn[(T - 1) * N + n] = best_k;
    int cur = best_k;
    for (int t = T - 2; t >= 0; --t) {{
        cur = (int)zmax_buf[((t + 1) * K + cur) * N + n];
        chains_tn[t * N + n] = cur;
    }}
}}
"""


_HHMM_CUDA_SRC = r"""
#define MAX_M 4
#define MAX_K 4
typedef {REAL} real_t;

extern "C" __global__
void hhmm_fb_fused(
    const real_t* __restrict__ X_tn,        // (T, N) time-major coalesced!
    const real_t* __restrict__ pi0,         // (M,)
    const real_t* __restrict__ tm0,         // (M, M)
    const real_t* __restrict__ exit0,       // (M,)
    const real_t* __restrict__ pi1,         // (M, K)
    const real_t* __restrict__ tm1,         // (M, K, K)
    const real_t* __restrict__ exit1,       // (M, K)
    const real_t* __restrict__ em_c0,       // (K,)
    const real_t* __restrict__ em_a2b,      // (K,)
    const real_t* __restrict__ post_mu,     // (K,)
    real_t* __restrict__ ae0_buf,           // (T, M, N)
    real_t* __restrict__ ax0_buf,           // (T, M, N)
    real_t* __restrict__ ax1_buf,           // (T, M*K, N)
    real_t* __restrict__ cp_buf,            // (T, K, N)
    real_t* __restrict__ scale_buf,         // (T+1, N)
    real_t* __restrict__ out_a0,            // (N, M*M)
    real_t* __restrict__ out_a1,            // (N, M*K*K)
    real_t* __restrict__ out_pi0,           // (N, M)
    real_t* __restrict__ out_pi1,           // (N, M*K)
    real_t* __restrict__ out_ex0,           // (N, M)
    real_t* __restrict__ out_ex1,           // (N, M*K)
    real_t* __restrict__ out_g,             // (N, K)
    real_t* __restrict__ out_gx,            // (N, K)
    real_t* __restrict__ out_gxx,           // (N, K)
    real_t* __restrict__ out_like,          // (N,)
    const int N,
    const int T,
    const int M,
    const int K
) {{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const real_t eps = (real_t){EPS};
    const real_t cp_floor = (real_t){CP_FLOOR};
    const int MK = M * K;

    real_t rpi0[MAX_M], rex0[MAX_M], rtm0[MAX_M * MAX_M];
    real_t rpi1[MAX_M * MAX_K], rex1[MAX_M * MAX_K], rtm1[MAX_M * MAX_K * MAX_K];
    real_t rc0[MAX_K], ra2b[MAX_K], rmu[MAX_K];

    for (int j = 0; j < M; ++j) {{
        rpi0[j] = pi0[j];
        rex0[j] = exit0[j];
        for (int m = 0; m < M; ++m) rtm0[j * M + m] = tm0[j * M + m];
        for (int k = 0; k < K; ++k) {{
            rpi1[j * K + k] = pi1[j * K + k];
            rex1[j * K + k] = exit1[j * K + k];
            for (int l = 0; l < K; ++l) {{
                rtm1[(j * K + k) * K + l] = tm1[(j * K + k) * K + l];
            }}
        }}
    }}
    for (int k = 0; k < K; ++k) {{
        rc0[k] = em_c0[k];
        ra2b[k] = em_a2b[k];
        rmu[k] = post_mu[k];
    }}

    // Forward pass (computing normalized conprob on the fly)
    real_t ae0_cur[MAX_M], ae1_cur[MAX_M * MAX_K];
    real_t ax0_cur[MAX_M], ax1_cur[MAX_M * MAX_K];
    real_t lp[MAX_K], cp_t[MAX_K];

    for (int j = 0; j < M; ++j) {{
        ae0_cur[j] = rpi0[j];
        ae0_buf[(0 * M + j) * N + n] = rpi0[j];
        for (int k = 0; k < K; ++k) {{
            ae1_cur[j * K + k] = rpi0[j] * rpi1[j * K + k];
        }}
    }}

    real_t like = (real_t)0.0;
    for (int t = 0; t < T; ++t) {{
        real_t xt = X_tn[t * N + n];
        real_t x2 = xt * xt;
        real_t m_lp = (real_t)-1e30;
        for (int k = 0; k < K; ++k) {{
            real_t v = rc0[k] + ra2b[k] * (-x2 + (real_t)2.0 * rmu[k] * xt);
            lp[k] = v;
            if (v > m_lp) m_lp = v;
        }}
        real_t s_cp = (real_t)0.0;
        for (int k = 0; k < K; ++k) {{
            real_t v = exp(lp[k] - m_lp);
            if (v < cp_floor) v = cp_floor;
            cp_t[k] = v;
            s_cp += v;
        }}
        real_t inv_scp = (real_t)1.0 / s_cp;
        for (int k = 0; k < K; ++k) {{
            cp_t[k] *= inv_scp;
            cp_buf[(t * K + k) * N + n] = cp_t[k];
        }}

        real_t sc = (real_t)0.0;
        for (int j = 0; j < M; ++j) {{
            for (int k = 0; k < K; ++k) {{
                real_t v = ae1_cur[j * K + k] * cp_t[k];
                ax1_cur[j * K + k] = v;
                sc += v;
            }}
        }}
        scale_buf[t * N + n] = sc;
        like += log(sc + eps);
        real_t inv_sc = (real_t)1.0 / (sc + eps);

        for (int j = 0; j < M; ++j) {{
            real_t s0 = (real_t)0.0;
            for (int k = 0; k < K; ++k) {{
                real_t v = ax1_cur[j * K + k] * inv_sc;
                ax1_cur[j * K + k] = v;
                ax1_buf[(t * MK + j * K + k) * N + n] = v;
                s0 += v * rex1[j * K + k];
            }}
            ax0_cur[j] = s0;
            ax0_buf[(t * M + j) * N + n] = s0;
        }}

        if (t + 1 < T) {{
            for (int m = 0; m < M; ++m) {{
                real_t s0 = (real_t)0.0;
                for (int j = 0; j < M; ++j) s0 += ax0_cur[j] * rtm0[m * M + j];
                ae0_cur[m] = s0;
                ae0_buf[((t + 1) * M + m) * N + n] = s0;
            }}
            for (int j = 0; j < M; ++j) {{
                real_t ae0_j = ae0_cur[j];
                for (int k = 0; k < K; ++k) {{
                    real_t s1 = ae0_j * rpi1[j * K + k];
                    for (int l = 0; l < K; ++l) {{
                        s1 += ax1_cur[j * K + l] * rtm1[(j * K + k) * K + l];
                    }}
                    ae1_cur[j * K + k] = s1;
                }}
            }}
        }}
    }}

    real_t sc_end = (real_t)0.0;
    for (int j = 0; j < M; ++j) sc_end += ax0_cur[j] * rex0[j];
    scale_buf[T * N + n] = sc_end;
    like += log(sc_end + eps);

    // Backward pass + fused sufficient statistics
    real_t bx0[MAX_M], be0[MAX_M], bx1[MAX_M * MAX_K], be1[MAX_M * MAX_K];
    real_t a0_acc[MAX_M * MAX_M], a1_acc[MAX_M * MAX_K * MAX_K];
    real_t pi1_acc[MAX_M * MAX_K], ex1_acc[MAX_M * MAX_K];
    real_t g_acc[MAX_K], gx_acc[MAX_K], gxx_acc[MAX_K];

    for (int i = 0; i < M * M; ++i) a0_acc[i] = (real_t)0.0;
    for (int i = 0; i < M * K * K; ++i) a1_acc[i] = (real_t)0.0;
    for (int i = 0; i < MK; ++i) {{ pi1_acc[i] = (real_t)0.0; ex1_acc[i] = (real_t)0.0; }}
    for (int k = 0; k < K; ++k) {{ g_acc[k] = (real_t)0.0; gx_acc[k] = (real_t)0.0; gxx_acc[k] = (real_t)0.0; }}

    real_t inv_sc_end = (real_t)1.0 / (sc_end + eps);
    real_t x_last = X_tn[(T - 1) * N + n];
    real_t x_last2 = x_last * x_last;
    for (int j = 0; j < M; ++j) {{
        real_t bx0_j = rex0[j] * inv_sc_end;
        bx0[j] = bx0_j;
        out_ex0[n * M + j] = ax0_cur[j] * bx0_j;
        for (int k = 0; k < K; ++k) {{
            real_t bx1_jk = bx0_j * rex1[j * K + k];
            bx1[j * K + k] = bx1_jk;
            real_t ax1_jk = ax1_cur[j * K + k];
            ex1_acc[j * K + k] += ax1_jk * bx1_jk;
            if (T > 1) ex1_acc[j * K + k] += bx0_j * ax1_jk * rex1[j * K + k];
            real_t g = ax1_jk * bx1_jk;
            g_acc[k] += g;
            gx_acc[k] += g * x_last;
            gxx_acc[k] += g * x_last2;
        }}
    }}

    for (int t = T - 1; t >= 1; --t) {{
        real_t inv_sc_t = (real_t)1.0 / (scale_buf[t * N + n] + eps);
        for (int k = 0; k < K; ++k) cp_t[k] = cp_buf[(t * K + k) * N + n];

        for (int j = 0; j < M; ++j) {{
            real_t ae0_tj = ae0_buf[(t * M + j) * N + n];
            real_t s0 = (real_t)0.0;
            for (int k = 0; k < K; ++k) {{
                real_t v = bx1[j * K + k] * cp_t[k] * inv_sc_t;
                be1[j * K + k] = v;
                s0 += v * rpi1[j * K + k];
                pi1_acc[j * K + k] += ae0_tj * v * rpi1[j * K + k];
            }}
            be0[j] = s0;
        }}

        for (int j = 0; j < M; ++j) {{
            ax0_cur[j] = ax0_buf[((t - 1) * M + j) * N + n];
            for (int k = 0; k < K; ++k) {{
                ax1_cur[j * K + k] = ax1_buf[((t - 1) * MK + j * K + k) * N + n];
            }}
        }}

        for (int m = 0; m < M; ++m) {{
            real_t be0_m = be0[m];
            for (int j = 0; j < M; ++j) {{
                a0_acc[m * M + j] += ax0_cur[j] * rtm0[m * M + j] * be0_m;
            }}
        }}
        for (int j = 0; j < M; ++j) {{
            for (int m = 0; m < K; ++m) {{
                real_t be1_jm = be1[j * K + m];
                for (int k = 0; k < K; ++k) {{
                    a1_acc[(j * K + m) * K + k] += ax1_cur[j * K + k] * rtm1[(j * K + m) * K + k] * be1_jm;
                }}
            }}
        }}

        real_t xtm1 = X_tn[(t - 1) * N + n];
        real_t xtm1_2 = xtm1 * xtm1;
        for (int j = 0; j < M; ++j) {{
            real_t s0 = (real_t)0.0;
            for (int m = 0; m < M; ++m) s0 += be0[m] * rtm0[m * M + j];
            bx0[j] = s0;
            for (int k = 0; k < K; ++k) {{
                real_t s1 = s0 * rex1[j * K + k];
                for (int m = 0; m < K; ++m) s1 += be1[j * K + m] * rtm1[(j * K + m) * K + k];
                bx1[j * K + k] = s1;
                real_t ax1_jk = ax1_cur[j * K + k];
                if (t - 1 >= 1) ex1_acc[j * K + k] += s0 * ax1_jk * rex1[j * K + k];
                real_t g = ax1_jk * s1;
                g_acc[k] += g;
                gx_acc[k] += g * xtm1;
                gxx_acc[k] += g * xtm1_2;
            }}
        }}
    }}

    // Cleanup t = 0
    real_t inv_sc_0 = (real_t)1.0 / (scale_buf[n] + eps);
    for (int k = 0; k < K; ++k) cp_t[k] = cp_buf[(0 * K + k) * N + n];
    for (int j = 0; j < M; ++j) {{
        real_t s0 = (real_t)0.0;
        for (int k = 0; k < K; ++k) {{
            real_t v = bx1[j * K + k] * cp_t[k] * inv_sc_0;
            s0 += v * rpi1[j * K + k];
            pi1_acc[j * K + k] += (rpi0[j] * rpi1[j * K + k]) * v;
        }}
        out_pi0[n * M + j] = rpi0[j] * s0;
    }}

    for (int i = 0; i < M * M; ++i) out_a0[n * (M * M) + i] = a0_acc[i];
    for (int i = 0; i < M * K * K; ++i) out_a1[n * (M * K * K) + i] = a1_acc[i];
    for (int i = 0; i < MK; ++i) {{
        out_pi1[n * MK + i] = pi1_acc[i];
        out_ex1[n * MK + i] = ex1_acc[i];
    }}
    for (int k = 0; k < K; ++k) {{
        out_g[n * K + k] = g_acc[k];
        out_gx[n * K + k] = gx_acc[k];
        out_gxx[n * K + k] = gxx_acc[k];
    }}
    out_like[n] = like;
}}
"""


_KERNEL_CACHE = {}


def _get_cuda_kernel(name, precision):
    if not has_cuda_gpu():
        raise RuntimeError("No CUDA GPU / CuPy available in this environment.")
    key = (name, precision)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    real_c = "double" if precision == "fp64" else "float"
    eps = "1e-300" if precision == "fp64" else "1e-30f"
    cp_floor = "2.22044604925e-16" if precision == "fp64" else "1e-7f"
    if name == "consensus_fb_fused":
        src = _CONSENSUS_CUDA_SRC.format(REAL=real_c, EPS=eps)
    elif name == "viterbi_batch_kernel":
        src = _VITERBI_CUDA_SRC.format(REAL=real_c)
    elif name == "hhmm_fb_fused":
        src = _HHMM_CUDA_SRC.format(REAL=real_c, EPS=eps, CP_FLOOR=cp_floor)
    else:
        raise ValueError(name)
    kern = cp.RawKernel(src, name)
    _KERNEL_CACHE[key] = kern
    return kern


def consensus_e_step_cuda(X_tn_gpu, A_tilde, pi_tilde, m, inv_beta, a_over_b, E_lnlam, workspaces, precision="fp64"):
    """Launch coalesced custom CUDA E-step kernel and reduce sufficient stats on GPU."""
    T, N = X_tn_gpu.shape
    K = m.size
    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    kern = _get_cuda_kernel("consensus_fb_fused", precision)

    A_g = cp.asarray(A_tilde, dtype=cp_dtype)
    pi_g = cp.asarray(pi_tilde, dtype=cp_dtype)
    m_g = cp.asarray(m, dtype=cp_dtype)
    invb_g = cp.asarray(inv_beta, dtype=cp_dtype)
    ab_g = cp.asarray(a_over_b, dtype=cp_dtype)
    lnlam_g = cp.asarray(E_lnlam, dtype=cp_dtype)

    block = 128
    grid = (N + block - 1) // block
    kern(
        (grid,), (block,),
        (
            X_tn_gpu, A_g, pi_g, m_g, invb_g, ab_g, lnlam_g,
            workspaces["alpha_buf"], workspaces["c_buf"],
            workspaces["nk_out"], workspaces["sx_out"], workspaces["sxx_out"],
            workspaces["pi0_out"], workspaces["xi_out"], workspaces["lnz_out"],
            np.int32(N), np.int32(T), np.int32(K),
        ),
    )
    nk = cp.sum(workspaces["nk_out"], axis=0).get().astype(np.float64)
    sx = cp.sum(workspaces["sx_out"], axis=0).get().astype(np.float64)
    sxx = cp.sum(workspaces["sxx_out"], axis=0).get().astype(np.float64)
    pi0 = cp.sum(workspaces["pi0_out"], axis=0).get().astype(np.float64)
    xi = cp.sum(workspaces["xi_out"], axis=0).reshape(K, K).get().astype(np.float64)
    lnz = float(cp.sum(workspaces["lnz_out"]).get())
    return nk, sx, sxx, pi0, xi, lnz


def alloc_consensus_cuda_workspaces(N, T, K, precision="fp64"):
    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    return {
        "alpha_buf": cp.empty((T, K, N), dtype=cp_dtype),
        "c_buf": cp.empty((T, N), dtype=cp_dtype),
        "nk_out": cp.empty((N, K), dtype=cp_dtype),
        "sx_out": cp.empty((N, K), dtype=cp_dtype),
        "sxx_out": cp.empty((N, K), dtype=cp_dtype),
        "pi0_out": cp.empty((N, K), dtype=cp_dtype),
        "xi_out": cp.empty((N, K * K), dtype=cp_dtype),
        "lnz_out": cp.empty((N,), dtype=cp_dtype),
    }


def consensus_vb_hmm_cuda(
    X,
    nstates=2,
    maxiters=1000,
    threshold=1e-10,
    nrestarts=4,
    priors=None,
    init_list=None,
    seed=42,
    precision="fp64",
    exact_tmaven_elbo=True,
):
    """Custom CUDA GPU Global Consensus VB-HMM (FP64 or FP32)."""
    X_np = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X_np.shape
    if nstates > 8:
        raise ValueError("Custom CUDA register kernel supports K <= 8 (recompile MAX_K for larger K).")
    if priors is None:
        priors = default_consensus_priors(X_np, nstates)
    m0, beta0, a0, b0, pi0, tm0 = priors

    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_consensus_params(X_np, nstates, priors, rng) for _ in range(nrestarts)]

    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    # Transpose ONCE to time-major (T, N) for 100% coalesced GPU warp access
    X_tn_gpu = cp.asarray(np.ascontiguousarray(X_np.T), dtype=cp_dtype)
    workspaces = alloc_consensus_cuda_workspaces(N, T, nstates, precision=precision)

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

            nk, sx, sxx_c, pi_sum, xi_sum, lnz_sum = consensus_e_step_cuda(
                X_tn_gpu, A_tilde, pi_tilde, m, 1.0 / beta, a / b, E_lnlam, workspaces, precision=precision
            )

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
        model_type=f"cuda_{precision}_consensus_vb_hmm",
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


def viterbi_batch_cuda(X, mu, var, tmatrix, ppi, precision="fp64"):
    """Custom CUDA coalesced batched Viterbi decoder."""
    X_np = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X_np.shape
    K = mu.size
    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    kern = _get_cuda_kernel("viterbi_batch_kernel", precision)

    tm = tmatrix / tmatrix.sum(axis=1, keepdims=True)
    ln_A = np.log(np.maximum(tm, 1e-300))
    ln_pi = np.log(np.maximum(ppi / np.sum(ppi), 1e-300))
    inv_2var = 0.5 / var
    const_em = -0.5 * np.log(2.0 * np.pi * var)

    X_tn_g = cp.asarray(np.ascontiguousarray(X_np.T), dtype=cp_dtype)
    zmax_g = cp.empty((T, K, N), dtype=cp.uint8)
    chains_tn_g = cp.empty((T, N), dtype=cp.int32)

    block = 128
    grid = (N + block - 1) // block
    kern(
        (grid,), (block,),
        (
            X_tn_g,
            cp.asarray(mu, dtype=cp_dtype),
            cp.asarray(inv_2var, dtype=cp_dtype),
            cp.asarray(const_em, dtype=cp_dtype),
            cp.asarray(ln_A, dtype=cp_dtype),
            cp.asarray(ln_pi, dtype=cp_dtype),
            zmax_g, chains_tn_g,
            np.int32(N), np.int32(T), np.int32(K),
        ),
    )
    return chains_tn_g.get().T.astype(np.int64)


def alloc_hhmm_cuda_workspaces(N, T, M, K, precision="fp64"):
    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    MK = M * K
    return {
        "ae0_buf": cp.empty((T, M, N), dtype=cp_dtype),
        "ax0_buf": cp.empty((T, M, N), dtype=cp_dtype),
        "ax1_buf": cp.empty((T, MK, N), dtype=cp_dtype),
        "cp_buf": cp.empty((T, K, N), dtype=cp_dtype),
        "scale_buf": cp.empty((T + 1, N), dtype=cp_dtype),
        "out_a0": cp.empty((N, M * M), dtype=cp_dtype),
        "out_a1": cp.empty((N, M * K * K), dtype=cp_dtype),
        "out_pi0": cp.empty((N, M), dtype=cp_dtype),
        "out_pi1": cp.empty((N, MK), dtype=cp_dtype),
        "out_ex0": cp.empty((N, M), dtype=cp_dtype),
        "out_ex1": cp.empty((N, MK), dtype=cp_dtype),
        "out_g": cp.empty((N, K), dtype=cp_dtype),
        "out_gx": cp.empty((N, K), dtype=cp_dtype),
        "out_gxx": cp.empty((N, K), dtype=cp_dtype),
        "out_like": cp.empty((N,), dtype=cp_dtype),
    }


def hhmm_e_step_cuda(X_tn_gpu, pi0, tm0, exit0, pi1, tm1, exit1, em_c0, em_a2b, post_mu, workspaces, precision="fp64"):
    T, N = X_tn_gpu.shape
    M = pi0.size
    K = post_mu.size
    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    kern = _get_cuda_kernel("hhmm_fb_fused", precision)

    block = 128
    grid = (N + block - 1) // block
    kern(
        (grid,), (block,),
        (
            X_tn_gpu,
            cp.asarray(pi0, dtype=cp_dtype),
            cp.asarray(tm0, dtype=cp_dtype),
            cp.asarray(exit0, dtype=cp_dtype),
            cp.asarray(pi1, dtype=cp_dtype),
            cp.asarray(tm1, dtype=cp_dtype),
            cp.asarray(exit1, dtype=cp_dtype),
            cp.asarray(em_c0, dtype=cp_dtype),
            cp.asarray(em_a2b, dtype=cp_dtype),
            cp.asarray(post_mu, dtype=cp_dtype),
            workspaces["ae0_buf"], workspaces["ax0_buf"], workspaces["ax1_buf"],
            workspaces["cp_buf"], workspaces["scale_buf"],
            workspaces["out_a0"], workspaces["out_a1"],
            workspaces["out_pi0"], workspaces["out_pi1"],
            workspaces["out_ex0"], workspaces["out_ex1"],
            workspaces["out_g"], workspaces["out_gx"], workspaces["out_gxx"],
            workspaces["out_like"],
            np.int32(N), np.int32(T), np.int32(M), np.int32(K),
        ),
    )
    acc_a0 = cp.sum(workspaces["out_a0"], axis=0).reshape(M, M).get().astype(np.float64)
    acc_a1 = cp.sum(workspaces["out_a1"], axis=0).reshape(M, K, K).get().astype(np.float64)
    acc_pi0 = cp.sum(workspaces["out_pi0"], axis=0).get().astype(np.float64)
    acc_pi1 = cp.sum(workspaces["out_pi1"], axis=0).reshape(M, K).get().astype(np.float64)
    acc_ex0 = cp.sum(workspaces["out_ex0"], axis=0).get().astype(np.float64)
    acc_ex1 = cp.sum(workspaces["out_ex1"], axis=0).reshape(M, K).get().astype(np.float64)
    g_sum = cp.sum(workspaces["out_g"], axis=0).get().astype(np.float64)
    gx_sum = cp.sum(workspaces["out_gx"], axis=0).get().astype(np.float64)
    gxx_sum = cp.sum(workspaces["out_gxx"], axis=0).get().astype(np.float64)
    like = float(cp.sum(workspaces["out_like"]).get())
    return acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_sum, gx_sum, gxx_sum, like


def vmp_hhmm_cuda(
    X,
    M=2,
    K=2,
    max_iter=100,
    tol=1e-4,
    restarts=2,
    guess=None,
    init_list=None,
    seed=42,
    precision="fp64",
    select_best=True,
):
    """Custom CUDA GPU 2-level Hierarchical HMM via VMP (FP64 or FP32)."""
    X_np = np.ascontiguousarray(X, dtype=np.float64)
    N, T = X_np.shape
    if init_list is None:
        rng = np.random.default_rng(seed)
        init_list = [init_hhmm_2level(X_np, M=M, K=K, guess=guess, rng=rng) for _ in range(restarts + 1)]

    cp_dtype = cp.float64 if precision == "fp64" else cp.float32
    X_tn_gpu = cp.asarray(np.ascontiguousarray(X_np.T), dtype=cp_dtype)
    workspaces = alloc_hhmm_cuda_workspaces(N, T, M, K, precision=precision)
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

            acc_a0, acc_a1, acc_pi0, acc_pi1, acc_ex0, acc_ex1, g_sum, gx_sum, gxx_sum, ev = hhmm_e_step_cuda(
                X_tn_gpu, post_pi0, post_tm0, post_exit0, post_pi1, post_tm1, post_exit1,
                em_c0, em_a2b, post_mu, workspaces, precision=precision,
            )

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
        model_type=f"cuda_{precision}_vmp_hhmm",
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
