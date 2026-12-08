"""Reproduce Verma et al. (Biophys. J. 2024) Figures 3, 4, 5, and 6 using tmaven_accel."""

import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from tmaven_accel.simulate import simulate_hom, simulate_hetstat, simulate_hetdyn, true_acf
from tmaven_accel.consensus_cpu import consensus_vb_hmm_cpu
from tmaven_accel.hhmm_cpu import vmp_hhmm_cpu
from tmaven_accel.math_utils import gen_mc_acf_fast

OUT_DIR = Path("/home/antigravity/tmaven_accel/paper_figs")
OUT_DIR.mkdir(exist_ok=True)


def gen_flat_tm_paper(extra):
    """Exact full 4x4 flattened transition matrix from Main_Static.ipynb / Main_Dynamic.ipynb."""
    pi_2_0, pi_2_1 = extra["post_pi0"][0], extra["post_pi0"][1]
    pi_3_0, pi_3_1 = extra["post_pi1"][0, 0], extra["post_pi1"][0, 1]
    pi_3_2, pi_3_3 = extra["post_pi1"][1, 0], extra["post_pi1"][1, 1]

    E_2_0, E_2_1 = extra["post_exit0"][0], extra["post_exit0"][1]
    E_3_0, E_3_1 = extra["post_exit1"][0, 0], extra["post_exit1"][0, 1]
    E_3_2, E_3_3 = extra["post_exit1"][1, 0], extra["post_exit1"][1, 1]

    tm0 = extra["post_tm0"].T
    tm1_0 = extra["post_tm1"][0].T
    tm1_1 = extra["post_tm1"][1].T

    A_2_00, A_2_01 = tm0[0, 0], tm0[0, 1]
    A_2_10, A_2_11 = tm0[1, 0], tm0[1, 1]
    A_3_00, A_3_01 = tm1_0[0, 0], tm1_0[0, 1]
    A_3_10, A_3_11 = tm1_0[1, 0], tm1_0[1, 1]
    A_3_22, A_3_23 = tm1_1[0, 0], tm1_1[0, 1]
    A_3_32, A_3_33 = tm1_1[1, 0], tm1_1[1, 1]

    flat_tm = np.zeros((4, 4))
    flat_tm[0, 0] = A_3_00 + E_3_0 * A_2_00 * pi_3_0 + E_3_0 * E_2_0 * pi_2_0 * pi_3_0
    flat_tm[0, 1] = A_3_01 + E_3_0 * A_2_00 * pi_3_1 + E_3_0 * E_2_0 * pi_2_0 * pi_3_1
    flat_tm[1, 0] = A_3_10 + E_3_1 * A_2_00 * pi_3_0 + E_3_1 * E_2_0 * pi_2_0 * pi_3_0
    flat_tm[1, 1] = A_3_11 + E_3_1 * A_2_00 * pi_3_1 + E_3_1 * E_2_0 * pi_2_0 * pi_3_1

    flat_tm[2, 2] = A_3_22 + E_3_2 * A_2_11 * pi_3_2 + E_3_2 * E_2_1 * pi_2_1 * pi_3_2
    flat_tm[2, 3] = A_3_23 + E_3_2 * A_2_11 * pi_3_3 + E_3_2 * E_2_1 * pi_2_1 * pi_3_3
    flat_tm[3, 2] = A_3_32 + E_3_3 * A_2_11 * pi_3_2 + E_3_3 * E_2_1 * pi_2_1 * pi_3_2
    flat_tm[3, 3] = A_3_33 + E_3_3 * A_2_11 * pi_3_3 + E_3_3 * E_2_1 * pi_2_1 * pi_3_3

    flat_tm[0, 2] = E_3_0 * A_2_01 * pi_3_2 + E_3_0 * E_2_0 * pi_2_1 * pi_3_2
    flat_tm[0, 3] = E_3_0 * A_2_01 * pi_3_3 + E_3_0 * E_2_0 * pi_2_1 * pi_3_3
    flat_tm[1, 2] = E_3_1 * A_2_01 * pi_3_2 + E_3_1 * E_2_0 * pi_2_1 * pi_3_2
    flat_tm[1, 3] = E_3_1 * A_2_01 * pi_3_3 + E_3_1 * E_2_0 * pi_2_1 * pi_3_3

    flat_tm[2, 0] = E_3_2 * A_2_10 * pi_3_0 + E_3_2 * E_2_1 * pi_2_0 * pi_3_0
    flat_tm[2, 1] = E_3_2 * A_2_10 * pi_3_1 + E_3_2 * E_2_1 * pi_2_0 * pi_3_1
    flat_tm[3, 0] = E_3_3 * A_2_10 * pi_3_0 + E_3_3 * E_2_1 * pi_2_0 * pi_3_0
    flat_tm[3, 1] = E_3_3 * A_2_10 * pi_3_1 + E_3_3 * E_2_1 * pi_2_0 * pi_3_1

    return flat_tm


def run_figs_3_and_4(n_ens=100):
    t0 = time.perf_counter()
    n_lags = 600
    t_lags, acf_true = true_acf("hom", snr=9.0, nsteps=n_lags)

    Ts = [100, 300, 1000, 3000]
    Ns = [100, 200, 500]

    acfs_T, p01_T = {}, {}
    for T in Ts:
        acfs, p01s = [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hom(rep, n_ens, 200, T, 9.0)
            r = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=2, seed=rep, parallel=True)
            order = np.argsort(r.mean)
            A = r.norm_tmatrix[np.ix_(order, order)]
            p01s.append(A[0, 1])
            _, acf_r = gen_mc_acf_fast(1.0, n_lags, A, r.mean[order], r.var[order], None)
            acfs.append(acf_r)
        acfs_T[T] = np.array(acfs)
        p01_T[T] = np.array(p01s)

    acfs_N, p01_N = {}, {}
    for N in Ns:
        acfs, p01s = [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hom(rep, n_ens, N, 1000, 9.0)
            r = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=2, seed=rep, parallel=True)
            order = np.argsort(r.mean)
            A = r.norm_tmatrix[np.ix_(order, order)]
            p01s.append(A[0, 1])
            _, acf_r = gen_mc_acf_fast(1.0, n_lags, A, r.mean[order], r.var[order], None)
            acfs.append(acf_r)
        acfs_N[N] = np.array(acfs)
        p01_N[N] = np.array(p01s)

    dt = time.perf_counter() - t0
    print(f"[Figs 3 & 4] {n_ens} ensembles x 7 sweeps = {7*n_ens} fits done in {dt:.1f}s")
    for T in Ts:
        print(f"  T={T:4d}: P01 = {p01_T[T].mean():.5f} +/- {p01_T[T].std():.5f} (true 0.02000)")
    for N in Ns:
        print(f"  N={N:4d}: P01 = {p01_N[N].mean():.5f} +/- {p01_N[N].std():.5f} (true 0.02000)")

    # --- Plot Figure 3 (Global Column, matching paper layout & log lag axis) ---
    fig = plt.figure(figsize=(5.0, 9.2), dpi=160)
    gs = fig.add_gridspec(6, 1, height_ratios=[2.2, 1.0, 2.2, 1.0, 2.2, 1.0], hspace=0.22)
    lags_pos = t_lags[1:]
    c_blue = "#1f4e79"

    # (a) Fixed N=200, T=1000
    ax0 = fig.add_subplot(gs[0])
    ax0r = fig.add_subplot(gs[1], sharex=ax0)
    arr = acfs_T[1000]
    m_a, s_a = arr.mean(0), arr.std(0)
    res = arr - acf_true[None, :]
    ax0.plot(lags_pos, acf_true[1:], color="0.45", lw=1.6, label="Truth")
    ax0.plot(lags_pos, m_a[1:], ls="--", color=c_blue, lw=1.4, label="Model (Global)")
    ax0.set_xscale("log")
    ax0.set_xlim(0.8, 550)
    ax0.set_ylim(-0.04, 1.05)
    ax0.set_ylabel("Normalized ACF")
    ax0.set_title("a  Global (N=200, T=1000 — 100 ensembles)", fontweight="bold", loc="left", fontsize=10)
    ax0.legend(fontsize=8, frameon=True)
    plt.setp(ax0.get_xticklabels(), visible=False)

    ax0r.axhline(0.0, ls="--", color="0.7", lw=1)
    ax0r.plot(lags_pos, res.mean(0)[1:], ls="--", color=c_blue, lw=1.2)
    ax0r.fill_between(lags_pos, (res.mean(0) - res.std(0))[1:], (res.mean(0) + res.std(0))[1:], color="#8db4e2", alpha=0.35)
    ax0r.set_ylim(-0.035, 0.035)
    ax0r.set_ylabel("Residual")
    ax0r.set_xlabel("Lag Time")

    # (b top) Varying T
    ax1 = fig.add_subplot(gs[2])
    ax1r = fig.add_subplot(gs[3], sharex=ax1)
    ax1.plot(lags_pos, acf_true[1:], color="0.45", lw=1.6, label="Truth")
    styles = ["-", "--", "-.", ":"]
    for T, ls in zip(Ts, styles):
        m_a = acfs_T[T].mean(0)
        res = acfs_T[T] - acf_true[None, :]
        ax1.plot(lags_pos, m_a[1:], ls=ls, color=c_blue, lw=1.2, label=f"T = {T}")
        ax1r.plot(lags_pos, res.mean(0)[1:], ls=ls, color=c_blue, lw=1.1)
        ax1r.fill_between(lags_pos, (res.mean(0) - res.std(0))[1:], (res.mean(0) + res.std(0))[1:], color="#8db4e2", alpha=0.18)
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 550)
    ax1.set_ylim(-0.04, 1.05)
    ax1.set_ylabel("Normalized ACF")
    ax1.set_title("b  Global — Varying Length T", fontweight="bold", loc="left", fontsize=10)
    ax1.legend(fontsize=7.5, frameon=True)
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1r.axhline(0.0, ls="--", color="0.7", lw=1)
    ax1r.set_ylim(-0.22, 0.22)
    ax1r.set_ylabel("Residual")
    plt.setp(ax1r.get_xticklabels(), visible=False)

    # (b bottom) Varying N
    ax2 = fig.add_subplot(gs[4])
    ax2r = fig.add_subplot(gs[5], sharex=ax2)
    ax2.plot(lags_pos, acf_true[1:], color="0.45", lw=1.6, label="Truth")
    for N, ls in zip(Ns, ["-", "--", "-."]):
        m_a = acfs_N[N].mean(0)
        res = acfs_N[N] - acf_true[None, :]
        ax2.plot(lags_pos, m_a[1:], ls=ls, color=c_blue, lw=1.2, label=f"N = {N}")
        ax2r.plot(lags_pos, res.mean(0)[1:], ls=ls, color=c_blue, lw=1.1)
        ax2r.fill_between(lags_pos, (res.mean(0) - res.std(0))[1:], (res.mean(0) + res.std(0))[1:], color="#8db4e2", alpha=0.22)
    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 550)
    ax2.set_ylim(-0.04, 1.05)
    ax2.set_ylabel("Normalized ACF")
    ax2.set_title("    Global — Varying Number N", fontweight="bold", loc="left", fontsize=10)
    ax2.legend(fontsize=7.5, frameon=True)
    plt.setp(ax2.get_xticklabels(), visible=False)
    ax2r.axhline(0.0, ls="--", color="0.7", lw=1)
    ax2r.set_ylim(-0.045, 0.045)
    ax2r.set_ylabel("Residual")
    ax2r.set_xlabel("Lag Time")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_repro.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot Figure 4 (Global Column, exact paper y-limits & log x-axes) ---
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 7.2), dpi=160)
    ax = axes[0]
    ax.axhline(0.02, ls="--", color="#1b365d", lw=1.4)
    ax.errorbar(Ts, [p01_T[t].mean() for t in Ts], yerr=[p01_T[t].std() for t in Ts],
                fmt="o", color="#0c3c6e", ecolor="black", capsize=3, markersize=6)
    ax.set_xscale("log")
    ax.set_xlim(80, 3800)
    ax.set_ylim(0.015, 0.045)
    ax.set_ylabel("$P_{01}$")
    ax.set_xlabel("Length of Trajectory")
    ax.set_title("a  Global (Reproduced, 100 ensembles)", fontweight="bold", loc="left")

    ax = axes[1]
    ax.axhline(0.02, ls="--", color="#1b365d", lw=1.4)
    ax.errorbar(Ns, [p01_N[n].mean() for n in Ns], yerr=[p01_N[n].std() for n in Ns],
                fmt="o", color="#0c3c6e", ecolor="black", capsize=3, markersize=6)
    ax.set_xscale("log")
    ax.set_xlim(90, 560)
    ax.set_xticks([100, 200, 300, 400, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.019, 0.023)
    ax.set_ylabel("$P_{01}$")
    ax.set_xlabel("Number of Trajectories")
    ax.set_title("b  Global (Reproduced, 100 ensembles)", fontweight="bold", loc="left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_repro.png", bbox_inches="tight")
    plt.close(fig)


def run_fig_5(n_ens=20):
    t0 = time.perf_counter()
    props = [round(0.05 * j, 2) for j in range(1, 20)]  # 0.05 to 0.95 (exact 19 points of Fig 5!)
    g_p01, g_p10 = {}, {}
    h_p01_s, h_p01_f, h_p10_s, h_p10_f = {}, {}, {}, {}

    for p in props:
        gp01, gp10 = [], []
        hp01s, hp01f, hp10s, hp10f = [], [], [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hetstat(rep, 100, 200, 1000, 9.0, prop=p)
            rg = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=2, seed=rep, parallel=True)
            order = np.argsort(rg.mean)
            Ag = rg.norm_tmatrix[np.ix_(order, order)]
            gp01.append(Ag[0, 1])
            gp10.append(Ag[1, 0])

            rh = vmp_hhmm_cpu(X, 2, 2, max_iter=60, tol=1e-4, restarts=1, guess=np.array([0.0, 1.0]), seed=rep, parallel=True)
            ftm = gen_flat_tm_paper(rh.extra)
            # Ensure state 0 < state 1 in emission mean
            if rh.extra["post_mu"][0] > rh.extra["post_mu"][1]:
                perm = [1, 0, 3, 2]
                ftm = ftm[np.ix_(perm, perm)]
            hp01s.append(min(ftm[0, 1], ftm[2, 3]))
            hp01f.append(max(ftm[0, 1], ftm[2, 3]))
            hp10s.append(min(ftm[1, 0], ftm[3, 2]))
            hp10f.append(max(ftm[1, 0], ftm[3, 2]))

        g_p01[p], g_p10[p] = np.array(gp01), np.array(gp10)
        h_p01_s[p], h_p01_f[p] = np.array(hp01s), np.array(hp01f)
        h_p10_s[p], h_p10_f[p] = np.array(hp10s), np.array(hp10f)
        print(f"  [Fig5] prop={p:.2f} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    dt = time.perf_counter() - t0
    print(f"[Fig 5 Static] {len(props)} prop pts x {n_ens} ensembles (Global + hHMM) done in {dt:.1f}s", flush=True)
    for p in [0.25, 0.40, 0.50]:
        print(f"  prop={p:.2f}: Global P01={g_p01[p].mean():.4f} | hHMM slow={h_p01_s[p].mean():.4f}, fast={h_p01_f[p].mean():.4f} (true 0.020, 0.060)", flush=True)

    cmap = LinearSegmentedColormap.from_list("stat_br", ["#4a62b4", "#7e5383", "#bd4141"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), dpi=160, sharey=True)

    # Top row: P01
    for col, title in [(0, "Global"), (1, "Hierarchical")]:
        ax = axes[0, col]
        ax.axhline(0.06, ls="--", color="#bd4141", lw=1.2)
        ax.axhline(0.02, ls="--", color="#4a62b4", lw=1.2)
        if col == 0:
            ax.plot([0.02, 0.06], [0.02, 0.06], color="0.55", lw=1.0, zorder=1)
        for p in props:
            x = 0.02 + p * 0.04
            clr = cmap((p - 0.05) / 0.90)
            if col == 0:
                ax.errorbar(x, g_p01[p].mean(), yerr=g_p01[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
            else:
                ax.errorbar(x, h_p01_s[p].mean(), yerr=h_p01_s[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
                ax.errorbar(x, h_p01_f[p].mean(), yerr=h_p01_f[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
        ax.set_xlim(0.019, 0.061)
        ax.set_ylim(0.0, 0.13)
        ax.set_xticks([0.02, 0.03, 0.04, 0.05, 0.06])
        ax.set_title(f"{title} (Reproduced)", fontweight="bold")
        ax.tick_params(axis="x", rotation=-45)
    axes[0, 0].set_ylabel("$P_{01}$")

    # Bottom row: P10
    for col in [0, 1]:
        ax = axes[1, col]
        ax.axhline(0.09, ls="--", color="#bd4141", lw=1.2)
        ax.axhline(0.03, ls="--", color="#4a62b4", lw=1.2)
        if col == 0:
            ax.plot([0.03, 0.09], [0.03, 0.09], color="0.55", lw=1.0, zorder=1)
        for p in props:
            x = 0.03 + p * 0.06
            clr = cmap((p - 0.05) / 0.90)
            if col == 0:
                ax.errorbar(x, g_p10[p].mean(), yerr=g_p10[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
            else:
                ax.errorbar(x, h_p10_s[p].mean(), yerr=h_p10_s[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
                ax.errorbar(x, h_p10_f[p].mean(), yerr=h_p10_f[p].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
        ax.set_xlim(0.028, 0.092)
        ax.set_ylim(0.0, 0.13)
        ax.set_xticks([0.03, 0.05, 0.07, 0.09])
        ax.set_xlabel("Average Transition\nProbability")
        ax.tick_params(axis="x", rotation=-45)
    axes[1, 0].set_ylabel("$P_{10}$")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.05, vmax=0.95))
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.03, fraction=0.04)
    cbar.ax.set_title("Fraction of Fast\nSubpopulation", fontsize=9, pad=8)
    cbar.set_ticks([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    fig.savefig(OUT_DIR / "fig5_repro.png", bbox_inches="tight")
    plt.close(fig)


def run_fig_6(n_ens=12):
    t0 = time.perf_counter()
    tshs = list(range(1, 21))  # 1 to 20 -> P_sf + P_fs = 0.001 to 0.020 (exact 20 points of Fig 6!)
    g_p01, g_p10 = {}, {}
    h_p01_s, h_p01_f, h_p10_s, h_p10_f = {}, {}, {}, {}

    for tsh in tshs:
        gp01, gp10 = [], []
        hp01s, hp01f, hp10s, hp10f = [], [], [], []
        for rep in range(n_ens):
            X, _, _ = simulate_hetdyn(rep, 100, 200, 1000, 9.0, tsh=float(tsh))
            rg = consensus_vb_hmm_cpu(X, 2, maxiters=200, threshold=1e-9, nrestarts=1, seed=rep, parallel=True)
            order = np.argsort(rg.mean)
            Ag = rg.norm_tmatrix[np.ix_(order, order)]
            gp01.append(Ag[0, 1])
            gp10.append(Ag[1, 0])

            rh = vmp_hhmm_cpu(X, 2, 2, max_iter=60, tol=1e-4, restarts=1, guess=np.array([0.0, 1.0]), seed=rep, parallel=True)
            ftm = gen_flat_tm_paper(rh.extra)
            if rh.extra["post_mu"][0] > rh.extra["post_mu"][1]:
                perm = [1, 0, 3, 2]
                ftm = ftm[np.ix_(perm, perm)]
            hp01s.append(min(ftm[0, 1], ftm[2, 3]))
            hp01f.append(max(ftm[0, 1], ftm[2, 3]))
            hp10s.append(min(ftm[1, 0], ftm[3, 2]))
            hp10f.append(max(ftm[1, 0], ftm[3, 2]))

        g_p01[tsh], g_p10[tsh] = np.array(gp01), np.array(gp10)
        h_p01_s[tsh], h_p01_f[tsh] = np.array(hp01s), np.array(hp01f)
        h_p10_s[tsh], h_p10_f[tsh] = np.array(hp10s), np.array(hp10f)
        print(f"  [Fig6] tsh={tsh:2d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    dt = time.perf_counter() - t0
    print(f"[Fig 6 Dynamic] {len(tshs)} tsh pts x {n_ens} ensembles (Global + hHMM) done in {dt:.1f}s", flush=True)
    for tsh in [1, 4, 10, 20]:
        print(f"  tsh={tsh:2d} (p_sw={0.001*tsh:.3f}): Global P01={g_p01[tsh].mean():.4f} | hHMM slow={h_p01_s[tsh].mean():.4f}, fast={h_p01_f[tsh].mean():.4f}", flush=True)

    cmap = LinearSegmentedColormap.from_list("dyn_b", ["#1b3b73", "#4c79c4", "#9bc2ff"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), dpi=160, sharey=True)

    # Top row: P01
    for col, title in [(0, "Global"), (1, "Hierarchical")]:
        ax = axes[0, col]
        ax.axhline(0.06, ls="--", color="#bd4141", lw=1.2)
        ax.axhline(0.02, ls="--", color="#4a62b4", lw=1.2)
        if col == 0:
            ax.axhline(0.04, ls="--", color="0.55", lw=1.0)
        for tsh in tshs:
            x = 2.0 * 0.0005 * tsh
            clr = cmap(tsh / 20.0)
            if col == 0:
                ax.errorbar(x, g_p01[tsh].mean(), yerr=g_p01[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
            else:
                ax.errorbar(x, h_p01_s[tsh].mean(), yerr=h_p01_s[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
                ax.errorbar(x, h_p01_f[tsh].mean(), yerr=h_p01_f[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
        ax.set_xlim(0.0, 0.021)
        ax.set_ylim(0.0, 0.12)
        ax.set_xticks([0.0, 0.005, 0.010, 0.015, 0.020])
        ax.set_title(f"{title} (Reproduced)", fontweight="bold")
        plt.setp(ax.get_xticklabels(), visible=False)
    axes[0, 0].set_ylabel("$P_{01}$")

    # Bottom row: P10
    for col in [0, 1]:
        ax = axes[1, col]
        ax.axhline(0.09, ls="--", color="#bd4141", lw=1.2)
        ax.axhline(0.03, ls="--", color="#4a62b4", lw=1.2)
        if col == 0:
            ax.axhline(0.06, ls="--", color="0.55", lw=1.0)
        for tsh in tshs:
            x = 2.0 * 0.0005 * tsh
            clr = cmap(tsh / 20.0)
            if col == 0:
                ax.errorbar(x, g_p10[tsh].mean(), yerr=g_p10[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
            else:
                ax.errorbar(x, h_p10_s[tsh].mean(), yerr=h_p10_s[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
                ax.errorbar(x, h_p10_f[tsh].mean(), yerr=h_p10_f[tsh].std(), fmt="o", color=clr, ecolor="k", capsize=2, ms=4.5, elinewidth=0.9)
        ax.set_xlim(0.0, 0.021)
        ax.set_ylim(0.0, 0.12)
        ax.set_xticks([0.0, 0.005, 0.010, 0.015, 0.020])
        ax.set_xlabel("$P_{sf} + P_{fs}$")
        ax.tick_params(axis="x", rotation=-45)
    axes[1, 0].set_ylabel("$P_{10}$")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=0.020))
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.03, fraction=0.04)
    cbar.ax.set_title("Total\nInterchange\nProbability", fontsize=8.5, pad=8)

    fig.savefig(OUT_DIR / "fig6_repro.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if not (OUT_DIR / "fig3_repro.png").exists():
        run_figs_3_and_4(n_ens=100)
    run_fig_5(n_ens=10)
    run_fig_6(n_ens=10)
    print("ALL 4 REPRODUCED FIGURES SAVED!", flush=True)
