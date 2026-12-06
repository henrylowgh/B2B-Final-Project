"""Quality-control for the Fig. 4a simulation bundle.

Everything here reads the *saved* .npz files, so QC validates the actual
artifact being shipped (not arrays still sitting in memory).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from .simulate import ensemble_path, simulate_one

__all__ = ["run_qc", "plot_examples", "plot_true_p01", "verify_regeneration"]


def _sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _empirical_transitions(chains: np.ndarray):
    """Empirical p01 and p10 from a (N, T) integer state array."""
    a = chains[:, :-1]
    b = chains[:, 1:]
    n0 = (a == 0).sum()
    n1 = (a == 1).sum()
    p01 = ((a == 0) & (b == 1)).sum() / n0 if n0 else np.nan
    p10 = ((a == 1) & (b == 0)).sum() / n1 if n1 else np.nan
    return float(p01), float(p10)


def run_qc(cfg: dict, write: bool = True) -> dict:
    """Stream every ensemble, compute QC statistics and content hashes.

    Writes ``qc/qc_summary.txt`` and ``qc/content_hashes.csv`` and raises
    AssertionError if any sanity check fails.
    """
    bundle = Path(cfg["bundle"])
    qc_dir = bundle / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    TS = list(cfg["TS"])
    N_ENS = int(cfg["N_ENS"])
    N = int(cfg["N"])
    expected_std = float(np.sqrt((1.0 / cfg["snr"]) ** 2 + 0.4 * 0.6))

    per_T = {
        T: dict(p01=[], p10=[], n=0, sum=0.0, sumsq=0.0, count=0,
                occ=0, states=0, nans=0, shape=None)
        for T in TS
    }
    hash_rows = []
    total_bytes = 0

    for T in TS:
        for i in range(N_ENS):
            path = ensemble_path(bundle, T, i)
            if not path.is_file():
                raise FileNotFoundError(f"missing ensemble file: {path}")
            total_bytes += path.stat().st_size
            d = np.load(path)
            tr = d["traces"]
            vi = d["vits"]
            ch = d["chains"]

            if tr.shape != (N, int(T)) or ch.shape != (N, int(T)) or vi.shape != (N, int(T)):
                raise AssertionError(
                    f"{path.name}: unexpected shapes traces={tr.shape}, "
                    f"vits={vi.shape}, chains={ch.shape}; expected {(N, int(T))}"
                )
            if per_T[T]["shape"] is None:
                per_T[T]["shape"] = tr.shape
            elif per_T[T]["shape"] != tr.shape:
                raise AssertionError(f"{path}: inconsistent shape within T={T}")

            nans = int((~np.isfinite(tr)).sum())
            per_T[T]["nans"] += nans

            per_T[T]["n"] += 1
            per_T[T]["sum"] += float(tr.sum())
            per_T[T]["sumsq"] += float(np.square(tr).sum())
            per_T[T]["count"] += tr.size
            per_T[T]["occ"] += int((ch == 1).sum())
            per_T[T]["states"] += ch.size

            p01, p10 = _empirical_transitions(ch)
            per_T[T]["p01"].append(p01)
            per_T[T]["p10"].append(p10)

            hash_rows.append(
                (int(T), int(i), _sha256_array(tr), _sha256_array(vi), _sha256_array(ch))
            )

    # ---- aggregate -----------------------------------------------------
    stats = {"per_T": {}, "pooled": {}, "checks": []}
    pooled_sum = pooled_sumsq = pooled_count = 0.0
    pooled_occ = pooled_states = 0
    all_p01, all_p10 = [], []

    for T in TS:
        s = per_T[T]
        mean = s["sum"] / s["count"]
        var = s["sumsq"] / s["count"] - mean ** 2
        p01 = np.asarray(s["p01"], dtype=float)
        p10 = np.asarray(s["p10"], dtype=float)
        stats["per_T"][int(T)] = {
            "n_ensembles": s["n"],
            "shape": [int(x) for x in s["shape"]],
            "trace_mean": float(mean),
            "trace_std": float(np.sqrt(max(var, 0.0))),
            "occupancy_state1": float(s["occ"] / s["states"]),
            "p01_mean": float(np.nanmean(p01)),
            "p01_std": float(np.nanstd(p01)),
            "p10_mean": float(np.nanmean(p10)),
            "p10_std": float(np.nanstd(p10)),
            "nans": int(s["nans"]),
        }
        pooled_sum += s["sum"]
        pooled_sumsq += s["sumsq"]
        pooled_count += s["count"]
        pooled_occ += s["occ"]
        pooled_states += s["states"]
        all_p01.extend(p01.tolist())
        all_p10.extend(p10.tolist())

    pmean = pooled_sum / pooled_count
    pstd = float(np.sqrt(max(pooled_sumsq / pooled_count - pmean ** 2, 0.0)))
    stats["pooled"] = {
        "trace_mean": float(pmean),
        "trace_std": pstd,
        "occupancy_state1": float(pooled_occ / pooled_states),
        "p01_mean": float(np.nanmean(all_p01)),
        "p10_mean": float(np.nanmean(all_p10)),
        "n_files": len(hash_rows),
        "total_bytes": int(total_bytes),
    }

    # ---- checks --------------------------------------------------------
    def check(name, ok, detail):
        stats["checks"].append({"name": name, "pass": bool(ok), "detail": detail})

    check("all files present",
          len(hash_rows) == len(TS) * N_ENS,
          f"{len(hash_rows)} == {len(TS) * N_ENS}")
    check("no NaNs in traces",
          all(stats["per_T"][int(T)]["nans"] == 0 for T in TS),
          {str(T): stats["per_T"][int(T)]["nans"] for T in TS})
    check("trace mean ~ 0.40", abs(stats["pooled"]["trace_mean"] - 0.40) < 0.02,
          f"{stats['pooled']['trace_mean']:.4f}")
    check("trace std ~ expected",
          abs(stats["pooled"]["trace_std"] - expected_std) < 0.02,
          f"{stats['pooled']['trace_std']:.4f} vs {expected_std:.4f}")
    check("state-1 occupancy ~ 0.40",
          abs(stats["pooled"]["occupancy_state1"] - 0.40) < 0.02,
          f"{stats['pooled']['occupancy_state1']:.4f}")
    check("true p01 ~ 0.020",
          abs(stats["pooled"]["p01_mean"] - 0.02) < 0.002,
          f"{stats['pooled']['p01_mean']:.4f}")
    check("true p10 ~ 0.030",
          abs(stats["pooled"]["p10_mean"] - 0.03) < 0.002,
          f"{stats['pooled']['p10_mean']:.4f}")

    if write:
        # content hashes (reproducibility, independent of npz zip metadata)
        with open(qc_dir / "content_hashes.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["T", "rep", "traces_sha256", "vits_sha256", "chains_sha256"])
            w.writerows(hash_rows)

        lines = []
        lines.append("Fig. 4a simulation QC")
        lines.append("=" * 72)
        lines.append(f"bundle      : {bundle}")
        lines.append(f"conditions  : {TS}")
        lines.append(f"ensembles/T : {N_ENS}")
        lines.append(f"molecules   : {N}")
        lines.append(f"snr         : {cfg['snr']}")
        lines.append(f"files       : {len(hash_rows)}")
        lines.append(f"size        : {total_bytes / 1e6:.1f} MB")
        lines.append("")
        lines.append("Per trajectory length (statistics over 100 ensembles):")
        header = (f"{'T':>6} {'n':>4} {'shape':>12} {'tr_mean':>9} "
                  f"{'tr_std':>8} {'occ1':>7} {'p01_mean':>9} {'p01_std':>9} {'p10_mean':>9}")
        lines.append(header)
        lines.append("-" * len(header))
        for T in TS:
            s = stats["per_T"][int(T)]
            lines.append(
                f"{int(T):>6} {s['n_ensembles']:>4} {str(tuple(s['shape'])):>12} "
                f"{s['trace_mean']:>9.4f} {s['trace_std']:>8.4f} "
                f"{s['occupancy_state1']:>7.4f} {s['p01_mean']:>9.5f} "
                f"{s['p01_std']:>9.5f} {s['p10_mean']:>9.5f}"
            )
        lines.append("")
        lines.append("Checks:")
        for c in stats["checks"]:
            lines.append(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']}: {c['detail']}")
        (qc_dir / "qc_summary.txt").write_text("\n".join(lines) + "\n")

    failed = [c for c in stats["checks"] if not c["pass"]]
    if failed:
        raise AssertionError(
            "QC failed: " + "; ".join(f"{c['name']} ({c['detail']})" for c in failed)
        )

    print((qc_dir / "qc_summary.txt").read_text() if write else "QC passed")
    return stats


def plot_examples(cfg: dict, T: int = 1000, reps=(0, 1, 2, 3), path=None) -> Path:
    """Plot a few noisy traces with the true state path overlaid."""
    import matplotlib.pyplot as plt

    bundle = Path(cfg["bundle"])
    path = Path(path) if path else bundle / "qc" / f"example_traces_T{int(T)}.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(reps), 1, figsize=(9, 1.8 * len(reps)), sharex=True)
    if len(reps) == 1:
        axes = [axes]
    for ax, r in zip(axes, reps):
        d = np.load(ensemble_path(bundle, T, r))
        tr = d["traces"][0]
        ch = d["chains"][0].astype(float)
        ax.plot(tr, lw=0.6, color="#20416a", label="noisy trace")
        ax.step(np.arange(ch.size), ch, where="post", lw=1.0, color="k", alpha=0.7,
                label="true state")
        ax.set_ylabel(f"rep {r}")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[-1].set_xlabel("frame")
    fig.suptitle(f"Example simulated traces (T={T}, molecule 0 of each ensemble)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_true_p01(cfg: dict, stats: dict, path=None) -> Path:
    """p01 computed from the true chains vs trajectory length (should be flat)."""
    import matplotlib.pyplot as plt

    bundle = Path(cfg["bundle"])
    path = Path(path) if path else bundle / "qc" / "true_p01_vs_T.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    Ts = sorted(stats["per_T"])
    means = [stats["per_T"][T]["p01_mean"] for T in Ts]
    stds = [stats["per_T"][T]["p01_std"] for T in Ts]

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.errorbar(Ts, means, yerr=stds, fmt="o", color="#20416a",
                ecolor="k", capsize=2, label="true chains")
    ax.axhline(0.02, ls="--", color="#20416a", alpha=1, label="true p01 = 0.02")
    ax.set_xscale("log")
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(t) for t in Ts])
    ax.set_xlabel("Length of Trajectory")
    ax.set_ylabel("$p_{01}$")
    ax.set_ylim(0.015, 0.045)
    ax.set_title("Simulation is unbiased at every T")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def verify_regeneration(cfg: dict, n_random: int = 5, seed: int = 0) -> bool:
    """Re-simulate random ensembles and compare arrays to the saved files."""
    rng = np.random.default_rng(seed)
    TS = list(cfg["TS"])
    N_ENS = int(cfg["N_ENS"])

    pairs, seen = [], set()
    while len(pairs) < min(n_random, len(TS) * N_ENS):
        T = int(rng.choice(TS))
        i = int(rng.integers(0, N_ENS))
        if (T, i) in seen:
            continue
        seen.add((T, i))
        pairs.append((T, i))

    ok = True
    for T, i in pairs:
        fresh = simulate_one(i, T, cfg)
        saved = np.load(ensemble_path(cfg["bundle"], T, i))
        checks = {k: np.array_equal(fresh[k], saved[k]) for k in ("traces", "vits", "chains")}
        good = all(checks.values())
        ok = ok and good
        detail = ", ".join(f"{k}={'OK' if v else 'MISMATCH'}" for k, v in checks.items())
        print(f"  (T={T}, rep={i}): {detail}")

    print("regeneration:", "PASS" if ok else "FAIL")
    return ok
