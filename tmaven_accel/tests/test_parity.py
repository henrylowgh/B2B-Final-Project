"""Strict numerical parity tests across Baseline, Numba CPU, JAX Scan, JAX Assoc Scan, and CUDA C++."""

import ctypes
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pytest
import jax.numpy as jnp

from tmaven_accel.math_utils import gen_mc_acf_fast, gen_mc_acf_orig
from tmaven_accel.simulate import simulate_hom, simulate_hetstat, simulate_hetdyn
from tmaven_accel.baselines import (
    baseline_consensus_vb_hmm,
    baseline_vmp_hhmm,
    default_consensus_priors,
    init_consensus_params,
    init_hhmm_2level,
    orig_viterbi,
)
from tmaven_accel.consensus_cpu import consensus_vb_hmm_cpu, viterbi_batch_cpu
from tmaven_accel.hhmm_cpu import vmp_hhmm_cpu
from tmaven_accel.jax_hmm import (
    consensus_vb_hmm_jax,
    vmp_hhmm_jax,
    make_batched_viterbi_jax,
)
from tmaven_accel.gpu_cuda import (
    _CONSENSUS_CUDA_SRC,
    _VITERBI_CUDA_SRC,
    _HHMM_CUDA_SRC,
)


def test_acf_parity():
    A = np.array([[0.98, 0.02], [0.03, 0.97]])
    mu = np.array([0.0, 1.0])
    var = np.array([1.0 / 81.0, 1.0 / 81.0])
    pi = np.array([0.6, 0.4])
    t_orig, acf_orig = gen_mc_acf_orig(1.0, 200, A, mu, var, pi)
    t_fast, acf_fast = gen_mc_acf_fast(1.0, 200, A, mu, var, None)
    assert np.allclose(t_orig, t_fast)
    assert np.max(np.abs(acf_orig - acf_fast)) < 1e-12


def test_consensus_hmm_parity_all_backends():
    X, _, _ = simulate_hom(rep_number=0, nrestarts=10, nmols=20, nt=150, snr=9.0)
    priors = default_consensus_priors(X, 2)
    rng = np.random.default_rng(123)
    inits = [init_consensus_params(X, 2, priors, rng)]

    ref = baseline_consensus_vb_hmm(X, nstates=2, maxiters=30, threshold=1e-10, priors=priors, init_list=inits)
    cpu_ser = consensus_vb_hmm_cpu(X, nstates=2, maxiters=30, threshold=1e-10, priors=priors, init_list=inits, parallel=False)
    cpu_par = consensus_vb_hmm_cpu(X, nstates=2, maxiters=30, threshold=1e-10, priors=priors, init_list=inits, parallel=True)
    jax_scan64 = consensus_vb_hmm_jax(X, nstates=2, maxiters=30, threshold=1e-10, priors=priors, init_list=inits, mode="scan", precision="fp64")
    jax_assoc64 = consensus_vb_hmm_jax(X, nstates=2, maxiters=30, threshold=1e-10, priors=priors, init_list=inits, mode="associative", precision="fp64")
    jax_scan32 = consensus_vb_hmm_jax(X, nstates=2, maxiters=30, threshold=1e-7, priors=priors, init_list=inits, mode="scan", precision="fp32")
    jax_assoc32 = consensus_vb_hmm_jax(X, nstates=2, maxiters=30, threshold=1e-7, priors=priors, init_list=inits, mode="associative", precision="fp32")

    for name, res in [
        ("cpu_ser", cpu_ser),
        ("cpu_par", cpu_par),
        ("jax_scan64", jax_scan64),
        ("jax_assoc64", jax_assoc64),
    ]:
        assert abs(res.elbo - ref.elbo) / abs(ref.elbo) < 1e-11, f"{name} ELBO mismatch: {res.elbo} vs {ref.elbo}"
        assert np.max(np.abs(res.mean - ref.mean)) < 1e-11, f"{name} mean mismatch"
        assert np.max(np.abs(res.var - ref.var)) < 1e-11, f"{name} var mismatch"
        assert np.max(np.abs(res.norm_tmatrix - ref.norm_tmatrix)) < 1e-11, f"{name} tm mismatch"

    for name, res in [("jax_scan32", jax_scan32), ("jax_assoc32", jax_assoc32)]:
        assert abs(res.elbo - ref.elbo) / abs(ref.elbo) < 1e-4, f"{name} FP32 ELBO mismatch"
        assert np.max(np.abs(res.mean - ref.mean)) < 1e-4, f"{name} FP32 mean mismatch"
        assert np.max(np.abs(res.norm_tmatrix - ref.norm_tmatrix)) < 1e-4, f"{name} FP32 tm mismatch"


def test_viterbi_parity():
    X, _, _ = simulate_hom(rep_number=1, nrestarts=10, nmols=16, nt=200, snr=9.0)
    mu = np.array([0.0, 1.0])
    var = np.array([1.0 / 81.0, 1.0 / 81.0])
    A = np.array([[0.98, 0.02], [0.03, 0.97]])
    pi = np.array([0.6, 0.4])

    ref = np.array([orig_viterbi(X[i], mu, var, A, pi) for i in range(X.shape[0])])
    cpu = viterbi_batch_cpu(X, mu, var, A, pi)
    vit_scan = make_batched_viterbi_jax(mode="scan", precision="fp64")
    vit_assoc = make_batched_viterbi_jax(mode="associative", precision="fp64")
    ln_A = jnp.asarray(np.log(A), dtype=jnp.float64)
    ln_pi = jnp.asarray(np.log(pi), dtype=jnp.float64)
    res_scan = np.asarray(vit_scan(jnp.asarray(X), jnp.asarray(mu), jnp.asarray(var), ln_A, ln_pi))
    res_assoc = np.asarray(vit_assoc(jnp.asarray(X), jnp.asarray(mu), jnp.asarray(var), ln_A, ln_pi))

    assert np.array_equal(ref, cpu)
    assert np.array_equal(ref, res_scan)
    assert np.array_equal(ref, res_assoc)


def test_hhmm_parity_all_backends():
    X, _, _ = simulate_hetdyn(rep_number=0, nrestarts=10, nmols=12, nt=120, snr=9.0, tsh=4.0)
    rng = np.random.default_rng(77)
    inits = [init_hhmm_2level(X, M=2, K=2, guess=np.array([0.0, 1.0]), rng=rng)]

    ref = baseline_vmp_hhmm(X, M=2, K=2, max_iter=15, tol=1e-6, init_list=inits)
    cpu_ser = vmp_hhmm_cpu(X, M=2, K=2, max_iter=15, tol=1e-6, init_list=inits, parallel=False)
    cpu_par = vmp_hhmm_cpu(X, M=2, K=2, max_iter=15, tol=1e-6, init_list=inits, parallel=True)
    jax_scan64 = vmp_hhmm_jax(X, M=2, K=2, max_iter=15, tol=1e-6, init_list=inits, mode="scan", precision="fp64")
    jax_assoc64 = vmp_hhmm_jax(X, M=2, K=2, max_iter=15, tol=1e-6, init_list=inits, mode="associative", precision="fp64")
    jax_scan32 = vmp_hhmm_jax(X, M=2, K=2, max_iter=15, tol=1e-5, init_list=inits, mode="scan", precision="fp32")
    jax_assoc32 = vmp_hhmm_jax(X, M=2, K=2, max_iter=15, tol=1e-5, init_list=inits, mode="associative", precision="fp32")

    for name, res in [
        ("cpu_ser", cpu_ser),
        ("cpu_par", cpu_par),
        ("jax_scan64", jax_scan64),
        ("jax_assoc64", jax_assoc64),
    ]:
        assert abs(res.elbo - ref.elbo) / abs(ref.elbo) < 1e-11, f"{name} ELBO mismatch: {res.elbo} vs {ref.elbo}"
        assert np.max(np.abs(res.mean - ref.mean)) < 1e-11, f"{name} mean mismatch"
        assert np.max(np.abs(res.var - ref.var)) < 1e-11, f"{name} var mismatch"
        assert np.max(np.abs(res.norm_tmatrix - ref.norm_tmatrix)) < 1e-11, f"{name} tm mismatch"

    for name, res in [("jax_scan32", jax_scan32), ("jax_assoc32", jax_assoc32)]:
        assert abs(res.elbo - ref.elbo) / abs(ref.elbo) < 1e-3, f"{name} FP32 ELBO mismatch"
        assert np.max(np.abs(res.mean - ref.mean)) < 1e-3, f"{name} FP32 mean mismatch"
        assert np.max(np.abs(res.norm_tmatrix - ref.norm_tmatrix)) < 1e-3, f"{name} FP32 tm mismatch"


def test_cuda_kernels_compile_and_exact_numerical_parity_on_host():
    """Compile our exact CUDA C++ kernel sources with g++ (host-emulating threadIdx) and verify exact numerical parity!"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shim = """
#include <cmath>
#include <cstdint>
struct Dim3 { int x; };
static thread_local Dim3 blockIdx{0}, blockDim{1}, threadIdx{0};
#define __global__
#define __restrict__ __restrict
"""
        for precision, ctype, np_dt, eps, cp_floor in [
            ("fp64", "double", np.float64, "1e-300", "2.22044604925e-16"),
            ("fp32", "float", np.float32, "1e-30f", "1e-7f"),
        ]:
            # 1. Test Consensus CUDA kernel
            src_c = shim + _CONSENSUS_CUDA_SRC.format(REAL=ctype, EPS=eps) + f"""
extern "C" void run_consensus_host(
    const {ctype}* X_tn, const {ctype}* A, const {ctype}* pi, const {ctype}* m,
    const {ctype}* invb, const {ctype}* ab, const {ctype}* lnlam,
    {ctype}* alpha_buf, {ctype}* c_buf,
    {ctype}* nk, {ctype}* sx, {ctype}* sxx, {ctype}* pi0, {ctype}* xi, {ctype}* lnz,
    int N, int T, int K) {{
    blockDim.x = 1; blockIdx.x = 0;
    for (int n = 0; n < N; ++n) {{
        threadIdx.x = n;
        consensus_fb_fused(X_tn, A, pi, m, invb, ab, lnlam, alpha_buf, c_buf, nk, sx, sxx, pi0, xi, lnz, N, T, K);
    }}
}}
"""
            # 2. Test Viterbi CUDA kernel
            src_v = _VITERBI_CUDA_SRC.format(REAL=ctype) + f"""
extern "C" void run_viterbi_host(
    const {ctype}* X_tn, const {ctype}* mu, const {ctype}* inv2v, const {ctype}* ce,
    const {ctype}* lnA, const {ctype}* lnpi, unsigned char* zmax, int* chains,
    int N, int T, int K) {{
    blockDim.x = 1; blockIdx.x = 0;
    for (int n = 0; n < N; ++n) {{
        threadIdx.x = n;
        viterbi_batch_kernel(X_tn, mu, inv2v, ce, lnA, lnpi, zmax, chains, N, T, K);
    }}
}}
"""
            # 3. Test hHMM CUDA kernel
            src_h = _HHMM_CUDA_SRC.format(REAL=ctype, EPS=eps, CP_FLOOR=cp_floor) + f"""
extern "C" void run_hhmm_host(
    const {ctype}* X_tn, const {ctype}* pi0, const {ctype}* tm0, const {ctype}* ex0,
    const {ctype}* pi1, const {ctype}* tm1, const {ctype}* ex1,
    const {ctype}* c0, const {ctype}* a2b, const {ctype}* mu,
    {ctype}* ae0, {ctype}* ax0, {ctype}* ax1, {ctype}* cp, {ctype}* sc,
    {ctype}* oa0, {ctype}* oa1, {ctype}* opi0, {ctype}* opi1, {ctype}* oex0, {ctype}* oex1,
    {ctype}* og, {ctype}* ogx, {ctype}* ogxx, {ctype}* olk,
    int N, int T, int M, int K) {{
    blockDim.x = 1; blockIdx.x = 0;
    for (int n = 0; n < N; ++n) {{
        threadIdx.x = n;
        hhmm_fb_fused(X_tn, pi0, tm0, ex0, pi1, tm1, ex1, c0, a2b, mu,
            ae0, ax0, ax1, cp, sc, oa0, oa1, opi0, opi1, oex0, oex1, og, ogx, ogxx, olk, N, T, M, K);
    }}
}}
"""
            cpp_path = tmp / f"kernels_{precision}.cpp"
            so_path = tmp / f"kernels_{precision}.so"
            # Strip duplicate typedefs from 2nd & 3rd files
            src_v_clean = src_v.replace(f"typedef {ctype} real_t;", "").replace("#define MAX_K 8", "")
            src_h_clean = src_h.replace(f"typedef {ctype} real_t;", "").replace("#define MAX_K 4", "#undef MAX_K\n#define MAX_K 4")
            cpp_path.write_text(src_c + "\n" + src_v_clean + "\n" + src_h_clean)
            subprocess.run(["g++", "-O2", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)], check=True)
            lib = ctypes.CDLL(str(so_path))

            # Numerical parity on Consensus E-step
            X, _, _ = simulate_hom(rep_number=0, nrestarts=10, nmols=8, nt=100, snr=9.0)
            N, T = X.shape
            K = 2
            X_tn = np.ascontiguousarray(X.T, dtype=np_dt)
            A = np.array([[0.95, 0.05], [0.07, 0.93]], dtype=np_dt)
            pi = np.array([0.55, 0.45], dtype=np_dt)
            m = np.array([0.02, 0.98], dtype=np_dt)
            invb = np.array([0.01, 0.01], dtype=np_dt)
            ab = np.array([80.0, 80.0], dtype=np_dt)
            lnlam = np.array([4.38, 4.38], dtype=np_dt)

            alpha_buf = np.empty((T, K, N), dtype=np_dt)
            c_buf = np.empty((T, N), dtype=np_dt)
            nk = np.empty((N, K), dtype=np_dt)
            sx = np.empty((N, K), dtype=np_dt)
            sxx = np.empty((N, K), dtype=np_dt)
            pi0 = np.empty((N, K), dtype=np_dt)
            xi = np.empty((N, K * K), dtype=np_dt)
            lnz = np.empty((N,), dtype=np_dt)

            p = ctypes.c_void_p
            lib.run_consensus_host(
                p(X_tn.ctypes.data), p(A.ctypes.data), p(pi.ctypes.data), p(m.ctypes.data),
                p(invb.ctypes.data), p(ab.ctypes.data), p(lnlam.ctypes.data),
                p(alpha_buf.ctypes.data), p(c_buf.ctypes.data),
                p(nk.ctypes.data), p(sx.ctypes.data), p(sxx.ctypes.data),
                p(pi0.ctypes.data), p(xi.ctypes.data), p(lnz.ctypes.data),
                ctypes.c_int(N), ctypes.c_int(T), ctypes.c_int(K),
            )

            from tmaven_accel.consensus_cpu import _e_step_all_traces_serial
            r_nk, r_sx, r_sxx, r_pi0, r_xi, r_lnz = _e_step_all_traces_serial(
                X, A.astype(np.float64), pi.astype(np.float64), m.astype(np.float64),
                invb.astype(np.float64), ab.astype(np.float64), lnlam.astype(np.float64),
            )
            tol = 1e-11 if precision == "fp64" else 1e-4
            assert abs(float(lnz.sum()) - r_lnz) / abs(r_lnz) < tol
            assert np.max(np.abs(nk.sum(0) - r_nk)) / N / T < tol
            assert np.max(np.abs(xi.sum(0).reshape(K, K) - r_xi)) / N / T < tol

            # Numerical parity on Viterbi CUDA kernel
            var = np.array([1.0 / 81.0, 1.0 / 81.0], dtype=np_dt)
            inv2v = (0.5 / var).astype(np_dt)
            ce = (-0.5 * np.log(2.0 * np.pi * var)).astype(np_dt)
            lnA = np.log(A).astype(np_dt)
            lnpi = np.log(pi).astype(np_dt)
            zmax = np.empty((T, K, N), dtype=np.uint8)
            chains_tn = np.empty((T, N), dtype=np.int32)
            lib.run_viterbi_host(
                p(X_tn.ctypes.data), p(m.ctypes.data), p(inv2v.ctypes.data), p(ce.ctypes.data),
                p(lnA.ctypes.data), p(lnpi.ctypes.data), p(zmax.ctypes.data), p(chains_tn.ctypes.data),
                ctypes.c_int(N), ctypes.c_int(T), ctypes.c_int(K),
            )
            ref_vit = viterbi_batch_cpu(X, m.astype(np.float64), var.astype(np.float64), A.astype(np.float64), pi.astype(np.float64))
            assert np.array_equal(chains_tn.T, ref_vit)

            # Numerical parity on hHMM CUDA kernel
            Xh, _, _ = simulate_hetdyn(rep_number=0, nrestarts=10, nmols=6, nt=80, snr=9.0, tsh=4.0)
            Nh, Th = Xh.shape
            M = 2
            init_d = init_hhmm_2level(Xh, M=M, K=K, guess=np.array([0.0, 1.0]), rng=np.random.default_rng(7))
            from scipy.special import digamma as sp_psi
            pa, pb, pbeta, pmu = init_d["a"], init_d["b"], init_d["beta"], init_d["mu"]
            em_a2b = (pa / (2.0 * pb)).astype(np_dt)
            em_c0 = (-np.log(2.0 * np.pi) + sp_psi(pa) - np.log(pb) - (pa / (2.0 * pb)) * (1.0 / pbeta + pmu ** 2)).astype(np_dt)
            Xh_tn = np.ascontiguousarray(Xh.T, dtype=np_dt)
            h_pi0 = np.ascontiguousarray(init_d["pi0"], dtype=np_dt)
            h_tm0 = np.ascontiguousarray(init_d["tm0"], dtype=np_dt)
            h_ex0 = np.ascontiguousarray(init_d["exit0"], dtype=np_dt)
            h_pi1 = np.ascontiguousarray(init_d["pi1"], dtype=np_dt)
            h_tm1 = np.ascontiguousarray(init_d["tm1"], dtype=np_dt)
            h_ex1 = np.ascontiguousarray(init_d["exit1"], dtype=np_dt)
            h_mu = np.ascontiguousarray(pmu, dtype=np_dt)

            ae0_b = np.empty((Th, M, Nh), dtype=np_dt)
            ax0_b = np.empty((Th, M, Nh), dtype=np_dt)
            ax1_b = np.empty((Th, M * K, Nh), dtype=np_dt)
            cp_b = np.empty((Th, K, Nh), dtype=np_dt)
            sc_b = np.empty((Th + 1, Nh), dtype=np_dt)
            oa0 = np.empty((Nh, M * M), dtype=np_dt)
            oa1 = np.empty((Nh, M * K * K), dtype=np_dt)
            opi0 = np.empty((Nh, M), dtype=np_dt)
            opi1 = np.empty((Nh, M * K), dtype=np_dt)
            oex0 = np.empty((Nh, M), dtype=np_dt)
            oex1 = np.empty((Nh, M * K), dtype=np_dt)
            og = np.empty((Nh, K), dtype=np_dt)
            ogx = np.empty((Nh, K), dtype=np_dt)
            ogxx = np.empty((Nh, K), dtype=np_dt)
            olk = np.empty((Nh,), dtype=np_dt)

            lib.run_hhmm_host(
                p(Xh_tn.ctypes.data), p(h_pi0.ctypes.data), p(h_tm0.ctypes.data), p(h_ex0.ctypes.data),
                p(h_pi1.ctypes.data), p(h_tm1.ctypes.data), p(h_ex1.ctypes.data),
                p(em_c0.ctypes.data), p(em_a2b.ctypes.data), p(h_mu.ctypes.data),
                p(ae0_b.ctypes.data), p(ax0_b.ctypes.data), p(ax1_b.ctypes.data),
                p(cp_b.ctypes.data), p(sc_b.ctypes.data),
                p(oa0.ctypes.data), p(oa1.ctypes.data), p(opi0.ctypes.data), p(opi1.ctypes.data),
                p(oex0.ctypes.data), p(oex1.ctypes.data),
                p(og.ctypes.data), p(ogx.ctypes.data), p(ogxx.ctypes.data), p(olk.ctypes.data),
                ctypes.c_int(Nh), ctypes.c_int(Th), ctypes.c_int(M), ctypes.c_int(K),
            )

            from tmaven_accel.hhmm_cpu import _hhmm_e_step_serial
            ref_h = _hhmm_e_step_serial(
                Xh, init_d["pi0"], init_d["tm0"], init_d["exit0"],
                init_d["pi1"], init_d["tm1"], init_d["exit1"],
                pa, pb, pbeta, pmu,
            )
            assert abs(float(olk.sum()) - ref_h[9]) / abs(ref_h[9]) < tol
            assert np.max(np.abs(oa0.sum(0).reshape(M, M) - ref_h[0])) / Nh / Th < tol
            assert np.max(np.abs(oa1.sum(0).reshape(M, K, K) - ref_h[1])) / Nh / Th < tol
            assert np.max(np.abs(og.sum(0) - ref_h[6])) / Nh / Th < tol


def test_ragged_csr_and_auto_api_and_eb_and_composite():
    from tmaven_accel import (
        fit_consensus_hmm,
        fit_hhmm,
        decode_viterbi,
        composite_vb_hmm_cpu,
        eb_hmm_cpu,
    )

    X, _, _ = simulate_hom(rep_number=2, nrestarts=10, nmols=30, nt=300, snr=9.0)

    # 1. NaN-padded variable-length experimental trajectories via CSR ragged solver
    X_nan = X.copy()
    for i in range(X_nan.shape[0]):
        cutoff = 120 + (i * 5) % 180
        X_nan[i, cutoff:] = np.nan
    r_ragged = fit_consensus_hmm(X_nan, nstates=2, nrestarts=2, seed=7)
    order = np.argsort(r_ragged.mean)
    assert np.allclose(r_ragged.mean[order], [0.0, 1.0], atol=0.03)
    assert np.allclose(r_ragged.norm_tmatrix[np.ix_(order, order)][0, 1], 0.02, atol=0.008)

    # 2. Composite HMM & Empirical Bayes ebHMM accuracy on homogeneous ensemble
    c_mu, _, _, c_tm = composite_vb_hmm_cpu(X, nstates=2, seed=7)
    assert np.allclose(c_mu, [0.0, 1.0], atol=0.03)
    assert 0.015 < c_tm[0, 1] < 0.045

    r_eb = eb_hmm_cpu(X, nstates=2, max_outer=15, nrestarts=1, seed=7)
    order_eb = np.argsort(r_eb.mean)
    assert np.allclose(r_eb.mean[order_eb], [0.0, 1.0], atol=0.03)
    assert np.allclose(r_eb.norm_tmatrix[np.ix_(order_eb, order_eb)][0, 1], 0.02, atol=0.008)

    # 3. Auto-dispatch rectangular Consensus + Viterbi + hHMM
    r_auto = fit_consensus_hmm(X, nstates=2, backend="auto", nrestarts=1, seed=7)
    paths = decode_viterbi(X, r_auto)
    assert paths.shape == X.shape
    Xd, _, _ = simulate_hetdyn(rep_number=0, nrestarts=10, nmols=12, nt=120, snr=9.0, tsh=4.0)
    rh_auto = fit_hhmm(Xd, M=2, K=2, backend="auto", max_iter=10, restarts=0, guess=np.array([0.0, 1.0]), seed=7)
    assert rh_auto.nstates == 4

