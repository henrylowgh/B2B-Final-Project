# Can an HMM distinguish fluorescence artifacts from real switches?

A single unusually bright or dim fluorescence measurement can look like a brief transition to another state. We compared a standard Gaussian HMM with a robust HMM that allows occasional observations to come from a broader Gaussian centered on the same state mean. Both models use expectation-maximization (EM) and Forward–Backward inference to estimate switching probabilities. We then used Viterbi decoding to compare predicted state transitions against the simulated ground truth.

| Injected frames | Model | Fitted p01 / p10 | False switches per 1,000 no-switch boundaries | Exact switch recall | One-frame dwell recall |
|---:|---|---:|---:|---:|---:|
| 0% | Gaussian | 0.02009 / 0.02994 | 0.000 | 100.00% | 100.00% |
| 0% | Robust | 0.02009 / 0.02994 | 0.000 | 99.99% | 99.87% |
| 0.5% | Gaussian | 0.02236 / 0.03328 | 2.852 | 99.64% | 99.83% |
| 0.5% | Robust | 0.02012 / 0.02997 | 0.749 | 98.15% | 69.36% |
| 2% | Gaussian | 0.02895 / 0.04300 | 11.124 | 98.71% | 98.54% |
| 2% | Robust | 0.02007 / 0.02991 | 0.374 | 93.67% | 0.00% |

The generating probabilities were p01 = 0.02 and p10 = 0.03. At 2% artifacts, the robust fit stayed close to both values and reduced false switches by **96.6%**. However, its decoder missed all 724 genuine interior one-frame dwells. A one-frame visit requires a switch into the other state and a switch back. The broad Gaussian lets the decoder explain an unusual frame as noise while remaining in the same state, suppressing both false switches and some real short-lived events.

[Kinetic estimates](figures/kinetic_recovery.png) · [Decoded events](figures/transition_events.png)

## How we measured it

We used the first 20 [Figure 4a ensembles at 300 frames](../../panel4a_sim/traces/T0300/) from the team's reproduction of [Verma et al. (2024)](https://doi.org/10.1016/j.bpj.2024.01.022). Each ensemble contains 200 molecules. We added standard normal noise to randomly selected frames at rates of 0%, 0.5%, and 2%, using fixed random seeds. Both models received the same contaminated observations.

Both models use the known state means (0 and 1), clean standard deviation (1/9), and initial probabilities (0.6 and 0.4). Both learn a shared transition matrix across molecules. The robust model also learns the fraction of broad observations, epsilon; the Gaussian model fixes epsilon at zero. EM starts with a 0.1 switching probability in either direction and a robust epsilon of 0.01.

We adapted the team's existing Forward–Backward and Viterbi implementations to accept externally computed emission likelihoods, so the same inference code can be used with either emission model.

Recall requires the correct switch direction at the exact frame boundary. Recovering an interior one-frame dwell requires matching both its entry and exit. The table gives each ensemble equal weight. The figures and [summary CSV](results/summary.csv) report means and sample standard deviations across the 20 ensembles.

The broad standard deviation is fixed at nine times the clean value, close to the scale of the injected noise. This favors the robust model in this controlled simulation. Persistent blinking, drift, and unknown fluorescence parameters would require separate evaluation.

## Reproduce the comparison

From the repository root, in a Python 3.10 virtual environment, run:

```bash
python -m pip install -r hmm_extension_experiments/robust_emissions/requirements.txt
python -m hmm_extension_experiments.robust_emissions.test_model
python -m hmm_extension_experiments.robust_emissions.run_experiment
python -m hmm_extension_experiments.robust_emissions.plot_results
```

The plotting command also works directly from the [saved replicate fits](results/fits.csv).
