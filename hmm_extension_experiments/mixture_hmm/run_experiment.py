"""Compare two ways to recover slow and fast molecules from the same simulated traces"""
# The first uses a sequential baseline: fit each molecule to individual HMM, 
# cluster its log switching rates, then refit one HMM per cluster.
# The second uses a mixture of HMMs, which fits two classes simultaneously to all molecules.

import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# keep compiled caches inside this experiment when importing the paper's simulator
sys.dont_write_bytecode = True
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "__pycache__"))
sys.path.insert(0, str(HERE.parents[1] / "panel4a_sim" / "code"))

import numba as nb
import numpy as np
from tmaven_paper.simulate.simulate_hetstat import simulate_hetstat

from baselines import fit_sequential
from model import SNR, fit_mixture, scaled_emissions

LENGTHS = (100, 300, 1000)
REPLICATES = 20
MOLECULES = 200
# rows are slow and fast. columns are p01 and p10, used only for evaluation
TRUE_RATES = np.array([[0.02, 0.03], [0.06, 0.09]])


def simulate_ensemble(rep, frames): # generate an ensemble of traces and their true classes
    traces, _, _ = simulate_hetstat(rep, 100, MOLECULES, frames, SNR, prop=0.5)
    labels = np.zeros(MOLECULES, dtype=int)
    labels[:MOLECULES // 2] = 1  # the simulator lists fast molecules first
    order = np.random.default_rng([20261204, rep]).permutation(MOLECULES)
    return traces[order], labels[order]


def evaluate(matrices, labels, truth):
    """Choose one class permutation for both assignments and transition matrices."""
    if np.any(matrices < 0) or not np.allclose(matrices.sum(axis=2), 1):
        raise ValueError("Invalid fitted transition matrix")
    rates = np.column_stack((matrices[:, 0, 1], matrices[:, 1, 0]))
    accuracy = np.mean(labels == truth)
    # on an exact tie, call the class with the lower total switching rate slow
    swap = accuracy < 0.5
    if accuracy == 0.5:
        swap = (rates[0].sum(), rates[0, 0]) > (rates[1].sum(), rates[1, 0])
    if swap:
        rates = rates[::-1]
        labels = 1 - labels
    error = np.mean(np.abs(rates - TRUE_RATES) / TRUE_RATES)
    return np.mean(labels == truth), error, rates, labels, swap


def run_ensemble(rep, frames):
    traces, truth = simulate_ensemble(rep, frames)
    emissions, offsets = scaled_emissions(traces)
    seq_rng = np.random.default_rng([4242, rep, frames, 0])
    mix_rng = np.random.default_rng([4242, rep, frames, 1])
    seq_matrices, seq_labels, seq_steps = fit_sequential(emissions, offsets, seq_rng)
    mix_matrices, weights, resp, mix_steps = fit_mixture(emissions, offsets, mix_rng)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Invalid mixture weights")

    seq_acc, seq_error, seq_rates, seq_labels, _ = evaluate(seq_matrices, seq_labels, truth)
    mix_acc, mix_error, mix_rates, mix_labels, swap = evaluate(mix_matrices, resp.argmax(1), truth)
    fast_class = 0 if swap else 1

    fits = []
    for method, accuracy, error, rates, fraction, steps in (
        ("Sequential", seq_acc, seq_error, seq_rates, seq_labels.mean(), seq_steps),
        ("Mixture", mix_acc, mix_error, mix_rates, weights[fast_class], mix_steps),
    ):
        fits.append(dict(frames=frames, replicate=rep, method=method,
                         accuracy=accuracy, relative_error=error, max_em_steps=steps,
                         slow_p01=rates[0, 0], slow_p10=rates[0, 1], fast_p01=rates[1, 0],
                         fast_p10=rates[1, 1], fast_fraction=fraction))

    molecules = []
    for m in range(MOLECULES):
        molecules.append(dict(frames=frames, replicate=rep, molecule=m, true_class=truth[m],
                              sequential_class=seq_labels[m], mixture_class=mix_labels[m],
                              mixture_prob_fast=resp[m, fast_class]))
    return fits, molecules


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    nb.set_num_threads(min(4, nb.get_num_threads()))
    fits = []
    molecules = []
    for frames in LENGTHS:
        for rep in range(REPLICATES):
            rows, assignments = run_ensemble(rep, frames)
            fits.extend(rows)
            molecules.extend(assignments)
        print(f"Finished {REPLICATES} ensembles at {frames} frames", flush=True)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    write_csv(results / "fits.csv", fits)
    write_csv(results / "assignments.csv", molecules)


if __name__ == "__main__":
    main()
