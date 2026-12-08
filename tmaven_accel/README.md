# `tmaven-accel`: CPU & GPU Accelerated HMMs for Single-Molecule Biophysics

High-performance **Numba Multi-Core CPU**, **Custom Coalesced CUDA C++ (CuPy)**, and **JAX ($O(\log T)$ Parallel Prefix Scan)** implementations of the single-molecule Hidden Markov Models in **tMAVEN**:

> Verma, A.R., Ray, K.K., Bodick, M., Kinz-Thompson, C.D., & Gonzalez, Jr., R.L. (2024). *Increasing the accuracy of single-molecule data analysis using tMAVEN*. **Biophysical Journal**, 123(17):2765–2780. ([DOI: 10.1016/j.bpj.2024.01.022](https://doi.org/10.1016/j.bpj.2024.01.022))

Headless (zero `PyQt5` GUI dependencies), **NumPy 2.x compatible**, and verified to **machine precision ($\sim 10^{-16}$)** in FP64 and **$< 10^{-6}$ ACF error** in log-shift stabilized FP32.

---

## Measured Speedups ($N = 200$ trajectories, $T = 1{,}000$ frames)

| Model | Original `tmaven` (1-core) | Numba Multi-Core CPU (FP64) | Custom Coalesced CUDA (FP32) | Numerical Parity |
| :--- | ---: | ---: | ---: | :--- |
| **Global Consensus VB-HMM** (`4 restarts`) | `2,717 ms` | **`45.6 ms` (~60×)** | **`42.5 ms` (~64×)** | `< 1e-15` (FP64) / `< 1e-7` (FP32) |
| **4-State Hierarchical HMM** (`11 iters`) | `~359,087 ms` (~6 min) | **`79.5 ms` (~4,516×)** | **`72.5 ms` (~4,955×)** | `< 1e-15` (FP64) / `< 1e-6` (FP32) |
| **Batched Viterbi Decoding** | Per-trace serial loop | Multi-core `prange` | Coalesced CUDA / Tropical Scan | **100.0000% bit-exact** |

---

## Package Structure

```text
tmaven_accel/
├── pyproject.toml                       # PEP 621 pip-installable package configuration
├── README.md                            # Architecture, API, and benchmark documentation
├── tmaven_accel/
│   ├── __init__.py                      # Clean public API exports
│   ├── auto.py                          # Unified hardware/regime auto-dispatcher + CSR ragged-trace support
│   ├── consensus_cpu.py                 # Multi-core Numba Global Consensus VB-HMM & Batched Viterbi
│   ├── hhmm_cpu.py                      # Multi-core Numba 2-level Hierarchical HMM (VMP)
│   ├── composite_cpu.py                 # Multi-core Numba Composite HMM (Per-Trace VB-HMM + VB-GMM)
│   ├── eb_cpu.py                        # Multi-core Numba Empirical Bayes HMM (ebHMM / ebFRET)
│   ├── gpu_cuda.py                      # Custom CUDA C++ kernels (time-major coalesced FP64 & FP32)
│   ├── jax_hmm.py                       # JAX vmap(scan) & O(log T) associative prefix scan (HMM, hHMM, Viterbi)
│   ├── baselines.py                     # Headless NumPy 2.x-safe original tMAVEN reference solvers
│   ├── simulate.py                      # Deterministic parallel simulators (hom, hetstat, hetdyn) & true ACFs
│   ├── math_utils.py                    # Numba Cephes special functions & O(K^2 * T_lag) analytical ACF
│   └── cli.py                           # `tmaven-accel benchmark` CLI tool
├── notebooks/
│   ├── tMAVEN_Minimal_Figure_Reproduction.ipynb   # Minimal code notebook reproducing Paper Figs & Slide Benchmarks
│   └── tMAVEN_HMM_CPU_GPU_Acceleration.ipynb      # Full experimental suite (parity, N-vs-T crossover, FP32 vs FP64)
└── tests/
    └── test_parity.py                   # Strict numerical parity tests (CPU, JAX, CSR ragged, & host-compiled CUDA C++)
```

---

## Installation

```bash
# Core CPU acceleration (NumPy + SciPy + Numba)
pip install -e .

# With JAX (CPU/GPU O(log T) associative prefix scan) and notebook plotting tools
pip install -e ".[jax,notebooks]"

# With NVIDIA GPU Custom CUDA kernel support (CUDA 12.x)
pip install -e ".[gpu,jax,notebooks]"
```

---

## Quickstart API

```python
import numpy as np
from tmaven_accel import (
    simulate_hom,
    simulate_hetdyn,
    fit_consensus_hmm,
    fit_hhmm,
    decode_viterbi,
    gen_mc_acf_fast,
)

# 1. Global Consensus VB-HMM (auto-selects CUDA FP32, JAX O(log T), or Multi-Core Numba CPU;
#    also accepts variable-length ragged lists [y_0, y_1, ...] or NaN-padded experimental arrays!)
X_hom, _, _ = simulate_hom(rep_number=0, nrestarts=100, nmols=200, nt=1000, snr=9.0)
res_global = fit_consensus_hmm(X_hom, nstates=2, backend="auto")
paths = decode_viterbi(X_hom, res_global)
t_lags, acf = gen_mc_acf_fast(1.0, 200, res_global.norm_tmatrix, res_global.mean, res_global.var)

# 2. 4-State Hierarchical HMM (2 slow/fast kinetic regimes x 2 shared emission states)
X_dyn, _, _ = simulate_hetdyn(rep_number=0, nrestarts=100, nmols=200, nt=1000, snr=9.0, tsh=4.0)
res_hhmm = fit_hhmm(X_dyn, M=2, K=2, backend="auto", guess=np.array([0.0, 1.0]))
```

Run the built-in CLI benchmark or test suite:
```bash
tmaven-accel benchmark --N 200 --T 1000 --restarts 4
pytest -v tests/test_parity.py
```
