# Fig. 4a simulation bundle

Simulated data for **Fig. 4a** of Verma et al., *Biophysical Journal* (2024),
*Increasing the accuracy of single-molecule data analysis using tMAVEN*.

This bundle contains **only the simulation**. The HMM fits are performed by
the modelling teammate using `run_models_from_sim.py`.

## What is in here

```
traces/T####/rep###.npz   400 ensembles (4 lengths x 100 ensembles)
qc/                       QC summary, content hashes, figures
code/                     all source code used to simulate this data
manifest.json             parameters, seeds, shapes, environment
fig4a_simulation.ipynb    the notebook that produced this bundle
regenerate.py             standalone script that recreates this data
run_models_from_sim.py    adapter that fits the models to THIS data
checksums.sha256          file integrity (sha256sum -c)
content_hashes.csv        per-array hashes for reproducibility checks
```

`code/` contains the complete simulation source: the `fig4a/` helper package
and a verbatim copy of `tmaven_paper/simulate/` from the commit recorded in
`manifest.json`. `regenerate.py` runs against the bundled copy if no
`tmaven_paper/` checkout is available.

## Simulation parameters

- two-state homogeneous, `mu = [0, 1]`, `sigma = 1/snr`, `snr = 9.0`
- `pi = [0.6, 0.4]`, transition matrix `[[0.98, 0.02], [0.03, 0.97]]`
- true `p01 = 0.02`, true `p10 = 0.03`
- 100 ensembles per condition, 200 molecules each
- trajectory lengths `T = [100, 300, 1000, 3000]`

`simulate_hom` is called as `simulate_hom(rep, 100, 200, T, 9.0)`.
Seeds are `seed = rep * N`, so the four `T` conditions are nested truncations of
the same chains (verified by the notebook).

## Loading an ensemble

```python
import numpy as np
d = np.load("traces/T1000/rep000.npz")
traces = d["traces"]      # (200, 1000) float64  -> feed this to the HMM
vits   = d["vits"]        # (200, 1000) uint8    -> QC only
chains = d["chains"]      # (200, 1000) uint8    -> true states, QC only
```

## Running the models (modelling teammate)

**You must use tMAVEN v0.2.3 or a pre-Nov-2024 commit.** The paper-era analysis
code calls `vb_em_gmm(..., prior_strengths=...)`; tMAVEN 0.3.0 renamed that
keyword to `priors` and `analyse/analyze_vbHMM_GMM.py` will raise
`TypeError: vb_em_gmm() got an unexpected keyword argument 'prior_strengths'`.

```bash
# from a tMAVEN v0.2.3 checkout, with tmaven_paper available:
export PYTHONPATH=/path/to/tmaven_v023:/path/to/tmaven_paper

python run_models_from_sim.py composite --sim-dir .
python run_models_from_sim.py global    --sim-dir .
```

This writes, by default, into `tmaven_paper/figures/results/`:

- `Resultdicts_2_hom_9.0_composite_changeT.p`
- `Resultdicts_2_hom_9.0_global_changeT.p`
- matching `ACFdicts_...` files

Then render the panel by executing cell 13 of
`tmaven_paper/figures/Main_Homogenous.ipynb` **from inside `figures/`** so that
the relative `results/` path resolves.

## Expected result

- **Composite (left):** `p01` overestimates 0.02 at short `T` and converges
  downward as `T` grows.
- **Global (right):** `p01` stays at 0.02 for all `T`.

`qc/true_p01_vs_T.png` shows `p01` computed from the *true chains* is flat at
0.02 at every `T`, so any trend in the model output is model error, not the
simulation.

## Regenerating the data

```bash
python regenerate.py --paper-root /path/to/tmaven_paper --out .
```

The result is deterministic; `python`-level array equality is checked by the
notebook (`verify_regeneration`).

Environment used to build this bundle:

```json
{
  "created_utc": "2026-12-02T16:55:42+00:00",
  "python": "3.12.15",
  "numpy": "1.26.4",
  "numba": "0.68.1",
  "platform": "Linux-7.0.0-43-generic-x86_64-with-glibc2.43",
  "hostname": "YazdanPC",
  "tmaven_paper_commit": "81bb267f6fcc4f04eb26c3a63f93d4af46b2fffc",
  "tmaven_commit": "10f4230b6d13c6d2ad67b05d801696b4a40eff4a",
  "bundle_layout": "traces/T####/rep###.npz",
  "seed_formula": "seed = rep * N (dataset_number = 0)"
}
```
