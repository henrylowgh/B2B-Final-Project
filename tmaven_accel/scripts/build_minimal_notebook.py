"""Generate `tMAVEN_Minimal_Figure_Reproduction.ipynb` — minimal-code notebook clone for reproducing the paper & slide figures."""

import base64
import json
import zlib
from pathlib import Path
import nbformat as nbf

ROOT = Path("/home/antigravity/tmaven_accel")
PKG_DIR = ROOT / "tmaven_accel"
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)
OUT_NB = NB_DIR / "tMAVEN_Minimal_Figure_Reproduction.ipynb"

MODULE_FILES = [
    "__init__.py",
    "__main__.py",
    "math_utils.py",
    "simulate.py",
    "baselines.py",
    "consensus_cpu.py",
    "composite_cpu.py",
    "hhmm_cpu.py",
    "eb_cpu.py",
    "jax_hmm.py",
    "gpu_cuda.py",
    "auto.py",
    "cli.py",
]


def md(text):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build():
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

    bundle_dict = {fname: (PKG_DIR / fname).read_text() for fname in MODULE_FILES}
    payload_b64 = base64.b64encode(zlib.compress(json.dumps(bundle_dict).encode("utf-8"), level=9)).decode("ascii")

    cells = [
        md(r"""
# Minimal Figure Reproduction — tMAVEN Paper & CPU/GPU Acceleration

Minimal, self-contained notebook reproducing the figures from Verma et al. (*Biophysical Journal* 2024) and our CPU/GPU acceleration benchmarks using the `tmaven_accel` package:
1. **Setup**: Imports `tmaven_accel` (or unpacks it automatically if uploaded standalone to Google Colab).
2. **Slide 1 — Figure 4a & 4b**: Composite vs. Global (Consensus) VB-HMM (`100` Ensembles, `1,400` Total Fits).
3. **Slide 2 — CPU & GPU Speedup Benchmark**: Global Consensus VB-HMM (`4 restarts`) & 4-State Hierarchical HMM (`11 iters`).
4. **Figures 5 & 6**: Static & Dynamic Heterogeneity (2-State Global vs. 4-State Hierarchical HMM).
"""),
        code(
            "# @title 1. Setup & Import `tmaven_accel` (Standalone Colab + Local Package Compatible)\n"
            "import base64, json, sys, time, zlib\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import matplotlib.ticker as mticker\n"
            "from matplotlib.colors import LinearSegmentedColormap\n\n"
            "if (Path.cwd().parent / 'tmaven_accel' / '__init__.py').exists():\n"
            "    sys.path.insert(0, str(Path.cwd().parent.resolve()))\n"
            "try:\n"
            "    import tmaven_accel\n"
            "except ImportError:\n"
            f"    _BUNDLE = {payload_b64!r}\n"
            "    _pkg = Path('tmaven_accel'); _pkg.mkdir(exist_ok=True)\n"
            "    for _f, _s in json.loads(zlib.decompress(base64.b64decode(_BUNDLE))).items():\n"
            "        (_pkg / _f).write_text(_s)\n"
            "    sys.path.insert(0, str(Path.cwd().resolve()))\n"
            "    import tmaven_accel\n\n"
            "import jax\n"
            "jax.config.update('jax_enable_x64', True)\n"
            "from tmaven_accel import (\n"
            "    has_cuda_gpu, simulate_hom, simulate_hetstat, simulate_hetdyn,\n"
            "    default_consensus_priors, init_consensus_params, init_hhmm_2level,\n"
            "    baseline_consensus_vb_hmm, baseline_vmp_hhmm,\n"
            "    consensus_vb_hmm_cpu, composite_vb_hmm_cpu, vmp_hhmm_cpu,\n"
            "    consensus_vb_hmm_cuda, vmp_hhmm_cuda, fit_consensus_hmm, fit_hhmm,\n"
            ")\n"
            "from tmaven_accel.jax_hmm import consensus_vb_hmm_jax, vmp_hhmm_jax, make_batched_fb_jax, make_batched_hhmm_jax\n\n"
            "HAS_CUDA = has_cuda_gpu()\n"
            "_Xw, _, _ = simulate_hom(0, 10, 8, 40, 9.0)\n"
            "_ = composite_vb_hmm_cpu(_Xw, 2, seed=0)\n"
            "_ = consensus_vb_hmm_cpu(_Xw, 2, maxiters=3, nrestarts=1, parallel=False)\n"
            "_ = consensus_vb_hmm_cpu(_Xw, 2, maxiters=3, nrestarts=1, parallel=True)\n"
            "_ = baseline_consensus_vb_hmm(_Xw, 2, maxiters=3, nrestarts=1)\n"
            "_ = vmp_hhmm_cpu(_Xw, 2, 2, max_iter=3, restarts=0, parallel=False)\n"
            "_ = vmp_hhmm_cpu(_Xw, 2, 2, max_iter=3, restarts=0, parallel=True)\n"
            "print(f'Ready: tmaven_accel v{tmaven_accel.__version__} | CUDA GPU: {HAS_CUDA} | JAX: {jax.devices()}')"
        ),
        md("## Slide 1: Figure 4a & 4b — Composite vs. Global (Consensus) VB-HMM (100 Ensembles, 1,400 Fits)"),
        code(r"""
N_ENSEMBLES = 100   # 100 Monte Carlo ensembles x 7 conditions x 2 models = 1,400 HMM fits
Ts = [100, 300, 1000, 3000]
Ns = [100, 200, 500]

t0 = time.perf_counter()
comp_T, glob_T, comp_N, glob_N = {}, {}, {}, {}

for T in Ts:
    c_p01, g_p01 = [], []
    for rep in range(N_ENSEMBLES):
        X, _, _ = simulate_hom(rep, N_ENSEMBLES, nmols=200, nt=T, snr=9.0)
        _, _, _, Ac = composite_vb_hmm_cpu(X, 2, maxiters=20, threshold=1e-6, seed=rep)
        rg = fit_consensus_hmm(X, 2, nrestarts=2, seed=rep)
        idx = np.argsort(rg.mean)
        c_p01.append(Ac[0, 1])
        g_p01.append(rg.norm_tmatrix[np.ix_(idx, idx)][0, 1])
    comp_T[T], glob_T[T] = np.array(c_p01), np.array(g_p01)

for N in Ns:
    c_p01, g_p01 = [], []
    for rep in range(N_ENSEMBLES):
        X, _, _ = simulate_hom(rep, N_ENSEMBLES, nmols=N, nt=1000, snr=9.0)
        _, _, _, Ac = composite_vb_hmm_cpu(X, 2, maxiters=20, threshold=1e-6, seed=rep)
        rg = fit_consensus_hmm(X, 2, nrestarts=2, seed=rep)
        idx = np.argsort(rg.mean)
        c_p01.append(Ac[0, 1])
        g_p01.append(rg.norm_tmatrix[np.ix_(idx, idx)][0, 1])
    comp_N[N], glob_N[N] = np.array(c_p01), np.array(g_p01)

print(f"Completed {14 * N_ENSEMBLES} total HMM fits in {time.perf_counter() - t0:.1f} s")

fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.4), dpi=130)
for col, (title, dT, dN) in enumerate([("Composite", comp_T, comp_N), ("Global (Consensus)", glob_T, glob_N)]):
    ax = axes[0, col]
    ax.axhline(0.02, ls="--", color="#1b365d", lw=1.4)
    ax.errorbar(Ts, [dT[t].mean() for t in Ts], yerr=[dT[t].std() for t in Ts],
                fmt="o", color="#0c3c6e", ecolor="black", capsize=3, ms=6)
    ax.set(xscale="log", xlim=(80, 3800), ylim=(0.015, 0.045), xlabel="Length of Trajectory")
    ax.set_title(title, fontweight="bold")

    ax2 = axes[1, col]
    ax2.axhline(0.02, ls="--", color="#1b365d", lw=1.4)
    ax2.errorbar(Ns, [dN[n].mean() for n in Ns], yerr=[dN[n].std() for n in Ns],
                 fmt="o", color="#0c3c6e", ecolor="black", capsize=3, ms=6)
    ax2.set(xscale="log", xlim=(90, 560), ylim=(0.019, 0.023), xlabel="Number of Trajectories")
    ax2.set_title(title, fontweight="bold")
    ax2.set_xticks([100, 200, 300, 400, 500])
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())

axes[0, 0].set_ylabel("$P_{01}$"); axes[1, 0].set_ylabel("$P_{01}$")
axes[0, 1].set_yticklabels([]); axes[1, 1].set_yticklabels([])
axes[0, 0].text(-0.22, 1.05, "a", transform=axes[0, 0].transAxes, fontsize=14, fontweight="bold")
axes[1, 0].text(-0.22, 1.05, "b", transform=axes[1, 0].transAxes, fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
"""),
        md("## Slide 2: CPU & GPU Speedup Benchmark — Global Consensus VB-HMM & 4-State hHMM"),
        code(r"""
def timed(fn, runs=3):
    res = fn()  # warmup
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); res = fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), res

N_b, T_b = 200, 1000
Xc, _, _ = simulate_hom(0, 100, N_b, T_b, 9.0)
pr = default_consensus_priors(Xc, 2)
in_c = [init_consensus_params(Xc, 2, pr, np.random.default_rng(42)) for _ in range(4)]

fb_s64, fb_s32, fb_a32 = make_batched_fb_jax("scan", "fp64"), make_batched_fb_jax("scan", "fp32"), make_batched_fb_jax("associative", "fp32")
c_specs = [
    ("tMAVEN Baseline (1-core)", lambda: baseline_consensus_vb_hmm(Xc, 2, 100, 1e-10, priors=pr, init_list=in_c)),
    ("Numba CPU Serial (FP64)", lambda: consensus_vb_hmm_cpu(Xc, 2, 100, 1e-10, priors=pr, init_list=in_c, parallel=False)),
    ("Numba CPU Parallel (FP64)", lambda: consensus_vb_hmm_cpu(Xc, 2, 100, 1e-10, priors=pr, init_list=in_c, parallel=True)),
    ("JAX Scan (FP64)", lambda: consensus_vb_hmm_jax(Xc, 2, 100, 1e-10, priors=pr, init_list=in_c, mode="scan", precision="fp64", compiled_e_step=fb_s64)),
    ("JAX Scan (FP32)", lambda: consensus_vb_hmm_jax(Xc, 2, 100, 1e-6, priors=pr, init_list=in_c, mode="scan", precision="fp32", compiled_e_step=fb_s32)),
    ("JAX Assoc Scan (FP32)", lambda: consensus_vb_hmm_jax(Xc, 2, 100, 1e-6, priors=pr, init_list=in_c, mode="associative", precision="fp32", compiled_e_step=fb_a32)),
]
if HAS_CUDA:
    c_specs += [
        ("Custom CUDA (FP64)", lambda: consensus_vb_hmm_cuda(Xc, 2, 100, 1e-10, priors=pr, init_list=in_c, precision="fp64")),
        ("Custom CUDA (FP32)", lambda: consensus_vb_hmm_cuda(Xc, 2, 100, 1e-6, priors=pr, init_list=in_c, precision="fp32")),
    ]

c_res = [(lbl, *timed(fn, runs=1 if "Baseline" in lbl else 3)) for lbl, fn in c_specs]
tb_c = c_res[0][1]

Xh, _, _ = simulate_hetdyn(0, 100, N_b, T_b, 9.0, tsh=4.0)
in_h = [init_hhmm_2level(Xh, 2, 2, np.array([0.0, 1.0]), np.random.default_rng(42))]
in_h_sub = [init_hhmm_2level(Xh[:10], 2, 2, np.array([0.0, 1.0]), np.random.default_rng(42))]
t_sub, r_sub = timed(lambda: baseline_vmp_hhmm(Xh[:10], 2, 2, max_iter=5, tol=1e-4, init_list=in_h_sub), runs=1)

hh_s64, hh_s32, hh_a32 = make_batched_hhmm_jax("scan", "fp64"), make_batched_hhmm_jax("scan", "fp32"), make_batched_hhmm_jax("associative", "fp32")
h_specs = [
    ("Numba CPU Serial (FP64)", lambda: vmp_hhmm_cpu(Xh, 2, 2, 100, 1e-4, init_list=in_h, parallel=False)),
    ("Numba CPU Parallel (FP64)", lambda: vmp_hhmm_cpu(Xh, 2, 2, 100, 1e-4, init_list=in_h, parallel=True)),
    ("JAX Scan (FP64)", lambda: vmp_hhmm_jax(Xh, 2, 2, 100, 1e-4, init_list=in_h, mode="scan", precision="fp64", compiled_e_step=hh_s64)),
    ("JAX Scan (FP32)", lambda: vmp_hhmm_jax(Xh, 2, 2, 100, 1e-4, init_list=in_h, mode="scan", precision="fp32", compiled_e_step=hh_s32)),
    ("JAX Assoc Scan (FP32)", lambda: vmp_hhmm_jax(Xh, 2, 2, 100, 1e-4, init_list=in_h, mode="associative", precision="fp32", compiled_e_step=hh_a32)),
]
if HAS_CUDA:
    h_specs += [
        ("Custom CUDA (FP64)", lambda: vmp_hhmm_cuda(Xh, 2, 2, 100, 1e-4, init_list=in_h, precision="fp64")),
        ("Custom CUDA (FP32)", lambda: vmp_hhmm_cuda(Xh, 2, 2, 100, 1e-4, init_list=in_h, precision="fp32")),
    ]

h_raw = [(lbl, *timed(fn, runs=3)) for lbl, fn in h_specs]
h_iters = h_raw[0][2].iterations
tb_h = t_sub * (N_b / 10.0) * (h_iters / r_sub.iterations)
h_res = [("tMAVEN Baseline (1-core, est.*)", tb_h, h_raw[0][2])] + h_raw

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=130)
for ax, rows, tb, title in [
    (axes[0], c_res, tb_c, f"Global Consensus VB-HMM (N={N_b}, T={T_b}, 4 restarts)"),
    (axes[1], h_res, tb_h, f"4-State Hierarchical HMM (N={N_b}, T={T_b}, {h_iters} iters)"),
]:
    labels = [r[0] for r in rows][::-1]
    ms = [r[1] * 1e3 for r in rows][::-1]
    colors = (["#888888"] + [plt.cm.viridis(i / max(len(rows) - 2, 1)) for i in range(len(rows) - 1)])[::-1]
    bars = ax.barh(labels, ms, color=colors)
    ax.set(xscale="log", xlabel="Wall-Clock Time (ms, log scale — lower is better)")
    ax.set_title(title, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for bar, t_ms in zip(bars, ms):
        ax.text(t_ms * 1.15, bar.get_y() + bar.get_height() / 2, f"{t_ms:,.1f} ms ({(tb*1e3)/t_ms:,.1f}x)", va="center", fontsize=9)
    ax.set_xlim(right=max(ms) * 14)
plt.tight_layout()
plt.show()
"""),
        md("## Optional: Figures 5 & 6 — Static & Dynamic Heterogeneity (Global vs. 4-State hHMM)"),
        code(r"""
N_ENS_HET = 20   # Set to 100 on GPU for full paper ensemble count (~2 min on GPU)

def flat_tm_paper(ex):
    p20, p21 = ex["post_pi0"]; p30, p31 = ex["post_pi1"][0]; p32, p33 = ex["post_pi1"][1]
    e20, e21 = ex["post_exit0"]; e30, e31 = ex["post_exit1"][0]; e32, e33 = ex["post_exit1"][1]
    t0, t10, t11 = ex["post_tm0"].T, ex["post_tm1"][0].T, ex["post_tm1"][1].T
    F = np.zeros((4, 4))
    F[0, 1] = t10[0, 1] + e30 * t0[0, 0] * p31 + e30 * e20 * p20 * p31
    F[1, 0] = t10[1, 0] + e31 * t0[0, 0] * p30 + e31 * e20 * p20 * p30
    F[2, 3] = t11[0, 1] + e32 * t0[1, 1] * p33 + e32 * e21 * p21 * p33
    F[3, 2] = t11[1, 0] + e33 * t0[1, 1] * p32 + e33 * e21 * p21 * p32
    if ex["post_mu"][0] > ex["post_mu"][1]:
        F = F[np.ix_([1, 0, 3, 2], [1, 0, 3, 2])]
    return min(F[0, 1], F[2, 3]), max(F[0, 1], F[2, 3]), min(F[1, 0], F[3, 2]), max(F[1, 0], F[3, 2])

# --- Figure 5: Static Heterogeneity (prop = 0.05..0.95) ---
props = [round(0.05 * j, 2) for j in range(1, 20)]
fig5 = {p: ([], [], [], [], [], []) for p in props}
for p in props:
    for rep in range(N_ENS_HET):
        Xs, _, _ = simulate_hetstat(rep, 100, 200, 1000, 9.0, prop=p)
        rg = fit_consensus_hmm(Xs, 2, nrestarts=2, seed=rep)
        idx = np.argsort(rg.mean); Ag = rg.norm_tmatrix[np.ix_(idx, idx)]
        rh = fit_hhmm(Xs, 2, 2, restarts=1, guess=np.array([0.0, 1.0]), seed=rep)
        s01, f01, s10, f10 = flat_tm_paper(rh.extra)
        for lst, val in zip(fig5[p], (Ag[0, 1], Ag[1, 0], s01, f01, s10, f10)): lst.append(val)

cmap5 = LinearSegmentedColormap.from_list("s", ["#4a62b4", "#7e5383", "#bd4141"])
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), dpi=130, sharey=True)
for row, (hi, lo, x0, dx, yl) in enumerate([(0.06, 0.02, 0.02, 0.04, "$P_{01}$"), (0.09, 0.03, 0.03, 0.06, "$P_{10}$")]):
    axes[row, 0].plot([x0, hi], [x0, hi], color="0.55", lw=1)
    for col in (0, 1):
        axes[row, col].axhline(hi, ls="--", color="#bd4141", lw=1.2)
        axes[row, col].axhline(lo, ls="--", color="#4a62b4", lw=1.2)
    for p in props:
        x, clr, d = x0 + p * dx, cmap5((p - 0.05) / 0.90), [np.array(v) for v in fig5[p]]
        axes[row, 0].errorbar(x, d[row].mean(), yerr=d[row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
        axes[row, 1].errorbar(x, d[2 + 2*row].mean(), yerr=d[2 + 2*row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
        axes[row, 1].errorbar(x, d[3 + 2*row].mean(), yerr=d[3 + 2*row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
    axes[row, 0].set_ylabel(yl); axes[row, 0].set_ylim(0, 0.13)
axes[0, 0].set_title("Fig. 5 · Global (Static)", fontweight="bold"); axes[0, 1].set_title("Fig. 5 · Hierarchical (Static)", fontweight="bold")
axes[1, 0].set_xlabel("Average Transition Probability"); axes[1, 1].set_xlabel("Average Transition Probability")
plt.tight_layout(); plt.show()

# --- Figure 6: Dynamic Heterogeneity (tsh = 1..20 -> P_sf + P_fs = 0.001..0.020) ---
tshs = list(range(1, 21))
fig6 = {t: ([], [], [], [], [], []) for t in tshs}
for t in tshs:
    for rep in range(N_ENS_HET):
        Xd, _, _ = simulate_hetdyn(rep, 100, 200, 1000, 9.0, tsh=float(t))
        rg = fit_consensus_hmm(Xd, 2, nrestarts=2, seed=rep)
        idx = np.argsort(rg.mean); Ag = rg.norm_tmatrix[np.ix_(idx, idx)]
        rh = fit_hhmm(Xd, 2, 2, restarts=1, guess=np.array([0.0, 1.0]), seed=rep)
        s01, f01, s10, f10 = flat_tm_paper(rh.extra)
        for lst, val in zip(fig6[t], (Ag[0, 1], Ag[1, 0], s01, f01, s10, f10)): lst.append(val)

cmap6 = LinearSegmentedColormap.from_list("d", ["#1b3b73", "#4c79c4", "#9bc2ff"])
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), dpi=130, sharey=True)
for row, (hi, mid, lo, yl) in enumerate([(0.06, 0.04, 0.02, "$P_{01}$"), (0.09, 0.06, 0.03, "$P_{10}$")]):
    axes[row, 0].axhline(mid, ls="--", color="0.55", lw=1)
    for col in (0, 1):
        axes[row, col].axhline(hi, ls="--", color="#bd4141", lw=1.2)
        axes[row, col].axhline(lo, ls="--", color="#4a62b4", lw=1.2)
    for t in tshs:
        x, clr, d = 0.001 * t, cmap6(t / 20.0), [np.array(v) for v in fig6[t]]
        axes[row, 0].errorbar(x, d[row].mean(), yerr=d[row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
        axes[row, 1].errorbar(x, d[2 + 2*row].mean(), yerr=d[2 + 2*row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
        axes[row, 1].errorbar(x, d[3 + 2*row].mean(), yerr=d[3 + 2*row].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5)
    axes[row, 0].set_ylabel(yl); axes[row, 0].set_ylim(0, 0.12)
axes[0, 0].set_title("Fig. 6 · Global (Dynamic)", fontweight="bold"); axes[0, 1].set_title("Fig. 6 · Hierarchical (Dynamic)", fontweight="bold")
axes[1, 0].set_xlabel("$P_{sf} + P_{fs}$"); axes[1, 1].set_xlabel("$P_{sf} + P_{fs}$")
plt.tight_layout(); plt.show()
"""),
    ]

    nb["cells"] = cells
    OUT_NB.write_text(nbf.writes(nb))
    print(f"Wrote {OUT_NB} ({len(cells)} cells, {OUT_NB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
