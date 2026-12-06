"""Summarize the two methods across ensembles and draw the two coursework figures."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    fits = np.genfromtxt(HERE / "results/fits.csv", delimiter=",", names=True,
                         dtype=None, encoding="utf-8")
    lengths = np.unique(fits["frames"])
    methods = ("Sequential", "Mixture")
    summary = []
    for frames in lengths:
        for method in methods:
            rows = fits[(fits["frames"] == frames) & (fits["method"] == method)]
            if len(rows) < 2:
                raise ValueError("At least two ensembles are needed for a standard deviation")
            summary.append(dict(frames=frames, method=method, ensembles=len(rows),
                                accuracy_mean=rows["accuracy"].mean(),
                                accuracy_sd=rows["accuracy"].std(ddof=1),
                                error_mean=rows["relative_error"].mean(),
                                error_sd=rows["relative_error"].std(ddof=1)))

    with (HERE / "results/summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)

    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    for metric, ylabel, filename in (
        ("accuracy", "Fraction of molecules classified correctly", "classification.png"),
        ("error", "Mean absolute relative error in kinetics", "kinetic_error.png"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
        for method, marker in zip(methods, ("o", "s")):
            selected = [row for row in summary if row["method"] == method]
            means = [row[f"{metric}_mean"] for row in selected]
            sds = [row[f"{metric}_sd"] for row in selected]
            ax.errorbar(lengths, means, yerr=sds, marker=marker, markerfacecolor="none",
                        capsize=4, label=method)
        ax.set(xlabel="Trajectory length (frames)", ylabel=ylabel, xticks=lengths)
        ax.set_title("Mean ± SD across replicate ensembles")
        ax.legend()
        fig.savefig(figures / filename, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
