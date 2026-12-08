"""Compare Gaussian and robust HMMs on the same artifact-contaminated ensembles."""

import csv
from pathlib import Path

import numba as nb
import numpy as np

from .model import fit

# re-use Figure 4a reproduction data from the original paper, which has 20 ensembles of 300 traces each
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "panel4a_sim/traces/T0300"
RATES = (0.0, 0.005, 0.02)
ARTIFACT_SEED = 20261204
REPLICATES = 20


def event_metrics(truth, path):
    switched = truth[:, 1:] != truth[:, :-1]
    predicted = path[:, 1:] != path[:, :-1]
    # for two states, the correct destination at a true switch determines its direction
    matched = switched & predicted & (path[:, 1:] == truth[:, 1:])
    false_switches = (~switched & predicted).sum()
    singletons = switched[:, :-1] & switched[:, 1:]
    recovered = singletons & matched[:, :-1] & matched[:, 1:]
    no_switches = (~switched).sum()
    true_switches = switched.sum()
    dwells = singletons.sum()
    found = recovered.sum()
    return {
        "false_per_1000": 1000 * false_switches / no_switches if no_switches else np.nan,
        "recall": matched.sum() / true_switches if true_switches else np.nan,
        "dwells_1": dwells,
        "recovered_1": found,
        "dwell_recall_1": found / dwells if dwells else np.nan,
    }



def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    nb.set_num_threads(min(4, nb.get_num_threads()))
    rows = []
    for rep in range(REPLICATES):
        with np.load(DATA / f"rep{rep:03d}.npz") as data:
            x, truth = data["traces"], data["chains"]
        rng = np.random.default_rng(ARTIFACT_SEED + rep)
        uniforms = rng.random(x.shape)
        amplitudes = rng.standard_normal(x.shape)
        for rate in RATES:
            observed = x + (uniforms < rate) * amplitudes
            for model in ("Gaussian", "Robust"):
                transition, epsilon, updates, path = fit(observed, robust=(model == "Robust"))
                row = dict(rep=rep, artifact_rate=rate, model=model, p01=transition[0, 1],
                           p10=transition[1, 0], epsilon=epsilon, updates=updates)
                row.update(event_metrics(truth, path))
                rows.append(row)
        print(f"Finished ensemble {rep + 1} of {REPLICATES}", flush=True)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    write_csv(results / "fits.csv", rows)


if __name__ == "__main__":
    main()
