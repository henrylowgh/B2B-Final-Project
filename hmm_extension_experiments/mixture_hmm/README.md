# Can short fluorescence traces distinguish slow and fast molecules?

Two molecules can visit the same fluorescence levels but switch between them at different
rates. We asked whether fitting two hidden Markov models (HMMs) jointly helps identify
each molecule's kinetic class and estimate its switching probabilities.

## Simulation

We used the static-heterogeneity simulator from Verma et al. (2024). Each ensemble has
100 slow and 100 fast molecules. A molecule keeps its kinetic class for the whole trace.
The transition matrices give the probability of the next fluorescence state (columns)
given the current state (rows, ordered 0 then 1).
[Paper](https://doi.org/10.1016/j.bpj.2024.01.022) · [Simulator](../../panel4a_sim/code/tmaven_paper/simulate/simulate_hetstat.py)

| Class | From state 0 to (0, 1) | From state 1 to (0, 1) |
|---|---|---|
| Slow | (0.98, 0.02) | (0.03, 0.97) |
| Fast | (0.94, 0.06) | (0.09, 0.91) |

Both methods know the fluorescence means (0 and 1), the shared standard deviation (1/9),
and the initial state probabilities (0.6 and 0.4). We used replicate IDs 0–19 at each
length. The simulator gives molecule j seed `20000 + 200*rep + j`, so shorter hidden chains
are prefixes of longer ones. We shuffled molecules with seed `[20261204, rep]` before fitting
because the simulator lists fast molecules first.

## Two ways to fit the same traces

- **Sequential.** Fit a two-state HMM to each molecule. Cluster its two log switching
  probabilities with K-means, then pool the traces in each cluster to refit its transition
  matrix. A trace that never visits a state gives little information about departures from
  that state. For clustering, we substitute the ensemble median for that rate when expected
  occupancy before a transition is below half a frame. Rates are floored at 1/(frames − 1)
  before taking logs, so zero-switch traces can still contribute.
- **Joint mixture.** Forward–backward gives the likelihood and expected transition counts
  of each whole trace under each matrix. Expectation-maximization (EM) alternates between
  calculating class probabilities and updating the matrices. A molecule with an 80% slow
  probability contributes 80% of its expected slow-model counts to the slow matrix.
  The average class probabilities give the population weights.

The fits use 2 starts per individual HMM, 1 per pooled HMM, and 3 per mixture, keeping
the highest-likelihood converged fit. On replicates 0 and 1 at all three lengths, increasing
those counts to 3, 2 and 5 gave the same accuracy and changed mean relative error by less
than 0.000001. Fit seeds are `[4242, rep, frames, method]` (0 for sequential, 1 for mixture).

## Results

Entries are means ± sample standard deviations across 20 ensembles. For scoring, we choose
the class labeling that matches the most simulated labels and apply it to both matrices.
Kinetic error is the average of |estimate − truth| / truth over the four switching probabilities.

| Frames | Sequential accuracy | Mixture accuracy | Sequential kinetic error | Mixture kinetic error |
|---:|---:|---:|---:|---:|
| 100 | 84.0% ± 4.3% | 87.8% ± 3.1% | 0.1195 ± 0.0567 | 0.0705 ± 0.0276 |
| 300 | 95.5% ± 1.5% | 97.9% ± 0.7% | 0.0478 ± 0.0186 | 0.0317 ± 0.0188 |
| 1,000 | 100% ± 0% | 100% ± 0% | 0.0164 ± 0.0058 | 0.0164 ± 0.0058 |

The joint fit had higher average accuracy and lower kinetic error at 100 and 300 frames.
At 1,000 frames both methods recovered every class assignment, and their rate errors were
nearly identical. These results concern balanced simulated populations with two fixed classes,
known emissions, and well-separated fluorescence levels.
[Classification figure](figures/classification.png) · [Kinetic error figure](figures/kinetic_error.png)

## Run the experiment

From this directory, in a Python 3.10 virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_model
python run_experiment.py
python plot_results.py
```

The plotting command also works directly from the saved [replicate fits](results/fits.csv).
[Assignments](results/assignments.csv) use 0 for slow and 1 for fast. 
The forward–backward routine comes from the team's tMAVEN acceleration notebook.
