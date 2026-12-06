"""Summarize the fits across ensembles and plot means with sample standard deviations."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run_experiment import HERE, RATES, REPLICATES, write_csv

MODELS = ("Gaussian", "Robust")
METRICS = ("p01", "p10", "epsilon", "false_per_1000", "recall", "dwell_recall_1")


def summarize(fits):
    rows = []
    for rate in RATES:
        for model in MODELS:
            group = fits[(fits["artifact_rate"] == rate) & (fits["model"] == model)]
            if not np.array_equal(np.sort(group["rep"]), np.arange(REPLICATES)):
                raise ValueError(f"Expected one {model} fit per ensemble at artifact rate {rate}")
            row = dict(artifact_rate=rate, model=model, ensembles=len(group))
            for metric in METRICS:
                row[metric + "_mean"] = group[metric].mean()
                row[metric + "_sd"] = group[metric].std(ddof=1)
            rows.append(row)
    return rows


def plot_metric(ax, rows, metric, ylabel, factor=1):
    for model, marker in zip(MODELS, ("o", "s")):
        selected = [r for r in rows if r["model"] == model]
        rates = [100 * r["artifact_rate"] for r in selected]
        means = [factor * r[metric + "_mean"] for r in selected]
        sds = [factor * r[metric + "_sd"] for r in selected]
        ax.errorbar(rates, means, yerr=sds, marker=marker, capsize=3, label=model)
    ax.set(xticks=np.array(RATES) * 100, xlabel="Injected frames (%)", ylabel=ylabel)


def main():
    results = HERE / "results"
    fits = np.genfromtxt(results / "fits.csv", delimiter=",", names=True, dtype=None,
                         encoding="utf-8")
    rows = summarize(fits)
    write_csv(results / "summary.csv", rows)
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, metric, target, label in zip(axes, ("p01", "p10"), (0.02, 0.03), ("0 → 1", "1 → 0")):
        plot_metric(ax, rows, metric, f"Fitted probability ({label})")
        ax.axhline(target, ls="--", color="gray", label="Generating probability")
    axes[0].legend()
    fig.suptitle("Switching probabilities (mean ± SD across ensembles)")
    fig.savefig(figures / "kinetic_recovery.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    plot_metric(axes[0], rows, "false_per_1000", "False / 1,000 no-switch boundaries")
    plot_metric(axes[1], rows, "recall", "Exact switch recall (%)", 100)
    plot_metric(axes[2], rows, "dwell_recall_1", "One-frame dwell recall (%)", 100)
    axes[0].legend()
    fig.suptitle("Decoded switching events (mean ± SD across ensembles)")
    fig.savefig(figures / "transition_events.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
