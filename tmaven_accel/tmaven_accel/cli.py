"""Command-line interface for tmaven_accel benchmarks and parity checks."""

import argparse
import time
import numpy as np

from . import (
    __version__,
    has_cuda_gpu,
    simulate_hom,
    simulate_hetdyn,
    default_consensus_priors,
    init_consensus_params,
    init_hhmm_2level,
    baseline_consensus_vb_hmm,
    baseline_vmp_hhmm,
    consensus_vb_hmm_cpu,
    vmp_hhmm_cpu,
    consensus_vb_hmm_cuda,
    vmp_hhmm_cuda,
)


def run_benchmark(N=200, T=1000, restarts=4):
    print(f"tmaven_accel v{__version__} | CUDA GPU available: {has_cuda_gpu()}")
    # Warmup
    Xw, _, _ = simulate_hom(0, 10, 8, 40, 9.0)
    consensus_vb_hmm_cpu(Xw, 2, maxiters=3, nrestarts=1, parallel=True)
    vmp_hhmm_cpu(Xw, 2, 2, max_iter=3, restarts=0, parallel=True)
    baseline_consensus_vb_hmm(Xw, 2, maxiters=3, nrestarts=1)

    Xc, _, _ = simulate_hom(0, 100, N, T, 9.0)
    pr = default_consensus_priors(Xc, 2)
    inits_c = [init_consensus_params(Xc, 2, pr, np.random.default_rng(42 + r)) for r in range(restarts)]

    t0 = time.perf_counter()
    rb = baseline_consensus_vb_hmm(Xc, 2, maxiters=100, threshold=1e-10, priors=pr, init_list=inits_c)
    tb = time.perf_counter() - t0

    t0 = time.perf_counter()
    rc = consensus_vb_hmm_cpu(Xc, 2, maxiters=100, threshold=1e-10, priors=pr, init_list=inits_c, parallel=True)
    tc = time.perf_counter() - t0

    print(f"\n[Global Consensus VB-HMM | N={N}, T={T}, {restarts} restarts]")
    print(f"  tMAVEN Baseline (1-core)  : {tb*1e3:8.1f} ms (1.0x)")
    print(f"  Numba CPU Parallel (FP64) : {tc*1e3:8.1f} ms ({tb/tc:5.1f}x) | max|dA|={np.max(np.abs(rb.norm_tmatrix - rc.norm_tmatrix)):.2e}")
    if has_cuda_gpu():
        _ = consensus_vb_hmm_cuda(Xc, 2, maxiters=5, threshold=1e-6, priors=pr, init_list=inits_c[:1], precision="fp32")
        t0 = time.perf_counter()
        rg = consensus_vb_hmm_cuda(Xc, 2, maxiters=100, threshold=1e-6, priors=pr, init_list=inits_c, precision="fp32")
        tg = time.perf_counter() - t0
        print(f"  Custom CUDA GPU (FP32)    : {tg*1e3:8.1f} ms ({tb/tg:5.1f}x) | max|dA|={np.max(np.abs(rb.norm_tmatrix - rg.norm_tmatrix)):.2e}")

    Xh, _, _ = simulate_hetdyn(0, 100, N, T, 9.0, tsh=4.0)
    inits_h = [init_hhmm_2level(Xh, 2, 2, np.array([0.0, 1.0]), np.random.default_rng(42))]
    inits_h_sub = [init_hhmm_2level(Xh[:10], 2, 2, np.array([0.0, 1.0]), np.random.default_rng(42))]
    t0 = time.perf_counter()
    rsub = baseline_vmp_hhmm(Xh[:10], 2, 2, max_iter=5, tol=1e-4, init_list=inits_h_sub)
    tsub = time.perf_counter() - t0

    t0 = time.perf_counter()
    rh = vmp_hhmm_cpu(Xh, 2, 2, max_iter=100, tol=1e-4, init_list=inits_h, parallel=True)
    th = time.perf_counter() - t0
    tb_h = tsub * (N / 10.0) * (rh.iterations / rsub.iterations)

    print(f"\n[4-State Hierarchical HMM | N={N}, T={T}, {rh.iterations} iters]")
    print(f"  tMAVEN Baseline (est.*)   : {tb_h*1e3:8.1f} ms (1.0x)")
    print(f"  Numba CPU Parallel (FP64) : {th*1e3:8.1f} ms ({tb_h/th:5.1f}x)")
    if has_cuda_gpu():
        _ = vmp_hhmm_cuda(Xh, 2, 2, max_iter=3, tol=1e-4, init_list=inits_h, precision="fp32")
        t0 = time.perf_counter()
        rhg = vmp_hhmm_cuda(Xh, 2, 2, max_iter=100, tol=1e-4, init_list=inits_h, precision="fp32")
        thg = time.perf_counter() - t0
        print(f"  Custom CUDA GPU (FP32)    : {thg*1e3:8.1f} ms ({tb_h/thg:5.1f}x)")


def main():
    parser = argparse.ArgumentParser(prog="tmaven-accel", description="CPU & GPU Accelerated HMMs for tMAVEN")
    sub = parser.add_subparsers(dest="cmd")
    b = sub.add_parser("benchmark", help="Run CPU/GPU speedup benchmark vs tMAVEN baseline")
    b.add_argument("--N", type=int, default=200)
    b.add_argument("--T", type=int, default=1000)
    b.add_argument("--restarts", type=int, default=4)
    args = parser.parse_args()
    run_benchmark(
        N=getattr(args, "N", 200),
        T=getattr(args, "T", 1000),
        restarts=getattr(args, "restarts", 4),
    )


if __name__ == "__main__":
    main()
