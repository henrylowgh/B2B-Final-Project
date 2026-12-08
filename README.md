# B2B Final Project — HMMs for single-molecule data

Work built around Verma et al., *Biophys. J.* 2024 (tMAVEN): simulating single-molecule
trajectories, accelerating the HMMs, and extending them (robustness, mixtures, ligand binding).

| # | Item | Where | Notebook / entry point |
|---|---|---|---|
| 1 | Fig. 4a **simulation** | `panel4a_sim/` | `panel4a_sim/fig4a_simulation.ipynb` |
| 2 | **CPU/GPU optimization + Fig. 4a repro** (models, not the simulation) | `tmaven_accel/` | `tmaven_accel/notebooks/tMAVEN_HMM_CPU_GPU_Acceleration.ipynb`, `tmaven_accel/notebooks/tMAVEN_Minimal_Figure_Reproduction.ipynb` |
| 3 | Experiment 1 — **Robustness of HMMs to measurement artifacts** | `hmm_extension_experiments/robust_emissions/` | scripts (no notebook): `run_experiment.py` → `plot_results.py` |
| 4 | Experiment 2 — **Mixture-of-HMMs & kinetic recovery** (static heterogeneity) | `hmm_extension_experiments/mixture_hmm/` | scripts (no notebook): `run_experiment.py` → `plot_results.py` |
| 5 | Experiment 3 — **Ligand–receptor titration** (induced fit vs. conformational selection) | `IFCS_HMM.ipynb` (root) | `IFCS_HMM.ipynb` |

## Simulated data

- **Fig. 4a traces (the shared dataset):** `panel4a_sim/traces/T{100,300,1000,3000}/rep###.npz`
  — 400 ensembles (100 reps × 4 lengths), 200 molecules each; `["traces"]` is what you fit,
  `["chains"]`/`["vits"]` are ground truth (QC). Parameters/seeds: `manifest.json`, integrity: `checksums.sha256`.
  Regenerate with `panel4a_sim/regenerate.py` or the notebook.
- **Experiment 1 data:** no file of its own — loads the first 20 ensembles from
  `panel4a_sim/traces/T0300/` and injects artifacts on the fly (`robust_emissions/run_experiment.py`).
- **Experiment 2 data:** no file of its own — generated on the fly by
  `panel4a_sim/code/tmaven_paper/simulate/simulate_hetstat.py` (`mixture_hmm/run_experiment.py`).
- **Experiment 3 data:** generated inside `IFCS_HMM.ipynb` (§3 Simulation); fits/figures are cached in `IFCS_result/`.
- `tmaven_accel/tmaven_accel/simulate.py` only makes **benchmark** inputs for the speed tests — not the Fig. 4a dataset.


## Reproduce (from repo root)

```bash
# Experiment 1
python -m pip install -r hmm_extension_experiments/robust_emissions/requirements.txt
python -m hmm_extension_experiments.robust_emissions.run_experiment
python -m hmm_extension_experiments.robust_emissions.plot_results

# Experiment 2
python -m pip install -r hmm_extension_experiments/mixture_hmm/requirements.txt
python hmm_extension_experiments/mixture_hmm/run_experiment.py

# Experiment 3
jupyter notebook IFCS_HMM.ipynb
```
