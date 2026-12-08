# Can short fluorescence traces distinguish slow and fast molecules?

Molecules can have the same fluorescence states but switch between them at different rates. The tMAVEN paper showed that slow and fast kinetic populations could be distinguished. We wanted to see whether fitting a mixture of two HMMs could identify which population each molecule belongs to, especially from short traces.

## Simulation

We used the original [static-heterogeneity simulator](../../panel4a_sim/code/tmaven_paper/simulate/simulate_hetstat.py) from [Verma et al. (2024)](https://doi.org/10.1016/j.bpj.2024.01.022). Each ensemble has 100 slow and 100 fast molecules, with class membership fixed throughout each trajectory.

| Class | From state 0 to (0, 1) | From state 1 to (0, 1) |
|---|---|---|
| Slow | (0.98, 0.02) | (0.03, 0.97) |
| Fast | (0.94, 0.06) | (0.09, 0.91) |

We generated 20 ensembles at each length (100, 300, and 1,000 frames) and shuffled the molecules before fitting to remove the simulator's class ordering. Both methods use the known fluorescence means (0 and 1), standard deviation (1/9), and initial probabilities (0.6 and 0.4).

## Comparing two approaches

- **Sequential:** Fit a two-state HMM to each molecule, cluster the log switching rates with K-means, and refit one pooled HMM per cluster. Rates that could not be reliably estimated were replaced with the ensemble median before clustering.
- **Joint mixture:** Fit two HMMs together using expectation-maximization (EM). Each molecule gets a probability of belonging to either class, which is used to update the two transition matrices. For example, a molecule with an 80% slow-class probability contributes 80% of its expected transition counts to the slow model.

Forward–Backward was adapted from our team's tMAVEN acceleration work. We used 2 starts for individual HMMs, 1 for pooled HMMs, and 3 for the mixture, keeping the highest-likelihood converged fit.

## Results

Results are means ± sample standard deviations over 20 ensembles. We aligned the predicted slow/fast labels with the true labels before scoring. Kinetic error is the mean absolute relative error over the four switching probabilities.

| Frames | Sequential accuracy | Mixture accuracy | Sequential kinetic error | Mixture kinetic error |
|---:|---:|---:|---:|---:|
| 100 | 84.0% ± 4.3% | 87.8% ± 3.1% | 0.1195 ± 0.0567 | 0.0705 ± 0.0276 |
| 300 | 95.5% ± 1.5% | 97.9% ± 0.7% | 0.0478 ± 0.0186 | 0.0317 ± 0.0188 |
| 1,000 | 100% ± 0% | 100% ± 0% | 0.0164 ± 0.0058 | 0.0164 ± 0.0058 |

The mixture fit improved classification accuracy and kinetic estimates at 100 and 300 frames. At 1,000 frames, both methods classified every molecule correctly and had nearly identical rate errors. These results are limited to balanced simulated populations with two fixed classes and known, well-separated fluorescence emissions.

[Classification figure](figures/classification.png) · [Kinetic error figure](figures/kinetic_error.png)

## Run the experiment

From this directory, in a Python 3.10 virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_model
python run_experiment.py
python plot_results.py
```

Plots can also be generated from the saved [replicate fits](results/fits.csv). The [assignments](results/assignments.csv) use 0 for slow and 1 for fast.
