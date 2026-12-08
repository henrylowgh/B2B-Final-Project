"""Generate the full 2-column Composite vs. Global (Consensus) Figure 4a & 4b (100 ensembles)."""

import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from tmaven_accel.simulate import simulate_hom
from tmaven_accel.consensus_cpu import consensus_vb_hmm_cpu
from tmaven_accel.composite_cpu import composite_vb_hmm_cpu

OUT_DIR = Path("/home/antigravity/tmaven_accel/paper_figs")
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/1c0d9b62-fb83-4b16-a7dd-5746280c2848")


def main(n_ens=100):
    t0 = time.perf_counter()
    Ts = [100, 300, 1000, 3000]
    Ns = [100, 200, 500]

    # Warm up JIT
    Xw, _, _ = simulate_hom(0, 10, 10, 100, 9.0)
    composite_vb_hmm_cpu(Xw, 2, seed=0)
    consensus_vb_hmm_cpu(Xw, 2, maxiters=20, nrestarts=1, seed=0, parallel=True)

    comp_T, glob_T = {}, {}
    for T in Ts:
        cp01, gp01 = [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hom(rep, n_ens, 200, T, 9.0)
            _, _, _, Ac = composite_vb_hmm_cpu(X, 2, maxiters=20, threshold=1e-6, seed=rep)
            cp01.append(Ac[0, 1])

            rg = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=2, seed=rep, parallel=True)
            order = np.argsort(rg.mean)
            Ag = rg.norm_tmatrix[np.ix_(order, order)]
            gp01.append(Ag[0, 1])
        comp_T[T] = np.array(cp01)
        glob_T[T] = np.array(gp01)
        print(f"T={T:4d}: Composite P01={comp_T[T].mean():.5f}+/-{comp_T[T].std():.5f} | "
              f"Global(Consensus) P01={glob_T[T].mean():.5f}+/-{glob_T[T].std():.5f}", flush=True)

    comp_N, glob_N = {}, {}
    for N in Ns:
        cp01, gp01 = [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hom(rep, n_ens, N, 1000, 9.0)
            _, _, _, Ac = composite_vb_hmm_cpu(X, 2, maxiters=20, threshold=1e-6, seed=rep)
            cp01.append(Ac[0, 1])

            rg = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=2, seed=rep, parallel=True)
            order = np.argsort(rg.mean)
            Ag = rg.norm_tmatrix[np.ix_(order, order)]
            gp01.append(Ag[0, 1])
        comp_N[N] = np.array(cp01)
        glob_N[N] = np.array(gp01)
        print(f"N={N:4d}: Composite P01={comp_N[N].mean():.5f}+/-{comp_N[N].std():.5f} | "
              f"Global(Consensus) P01={glob_N[N].mean():.5f}+/-{glob_N[N].std():.5f}", flush=True)

    print(f"Done 700 Composite + 700 Global(Consensus) ensembles in {time.perf_counter()-t0:.1f}s", flush=True)

    # Plot full 2-column Fig. 4a & 4b matching published layout
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.6), dpi=180)
    c_dot = "#0c3c6e"
    c_line = "#1b365d"

    # Row 0: Fig 4a (Varying T)
    for col, (title, d) in enumerate([("Composite", comp_T), ("Global (Consensus)", glob_T)]):
        ax = axes[0, col]
        ax.axhline(0.02, ls="--", color=c_line, lw=1.4)
        ax.errorbar(
            Ts, [d[t].mean() for t in Ts], yerr=[d[t].std() for t in Ts],
            fmt="o", color=c_dot, ecolor="black", capsize=3, markersize=6, elinewidth=1.2
        )
        ax.set_xscale("log")
        ax.set_xlim(80, 3800)
        ax.set_ylim(0.015, 0.045)
        ax.set_xlabel("Length of Trajectory")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        if col == 0:
            ax.set_ylabel("$P_{01}$")
            ax.text(-0.22, 1.06, "a", transform=ax.transAxes, fontsize=14, fontweight="bold")
        else:
            ax.set_yticklabels([])

    # Row 1: Fig 4b (Varying N)
    for col, (title, d) in enumerate([("Composite", comp_N), ("Global (Consensus)", glob_N)]):
        ax = axes[1, col]
        ax.axhline(0.02, ls="--", color=c_line, lw=1.4)
        ax.errorbar(
            Ns, [d[n].mean() for n in Ns], yerr=[d[n].std() for n in Ns],
            fmt="o", color=c_dot, ecolor="black", capsize=3, markersize=6, elinewidth=1.2
        )
        ax.set_xscale("log")
        ax.set_xlim(90, 560)
        ax.set_xticks([100, 200, 300, 400, 500])
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_ylim(0.019, 0.023)
        ax.set_xlabel("Number of Trajectories")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        if col == 0:
            ax.set_ylabel("$P_{01}$")
            ax.text(-0.22, 1.06, "b", transform=ax.transAxes, fontsize=14, fontweight="bold")
        else:
            ax.set_yticklabels([])

    fig.tight_layout(h_pad=1.6, w_pad=0.8)
    out_path = OUT_DIR / "fig4_repro.png"
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(ART_DIR / "fig4_repro.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved full 2-column Fig. 4a & 4b to {out_path}", flush=True)


if __name__ == "__main__":
    main(n_ens=100)
