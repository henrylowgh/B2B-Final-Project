# Simulation source code

Everything used to generate the ensembles in this bundle.

```
fig4a/
  __init__.py
  simulate.py       wraps simulate_hom(), streams ensembles to .npz
  qc.py             disk-based QC, per-array hashes, plots, regeneration check
  handoff.py        builds this bundle
tmaven_paper/simulate/   verbatim from tmaven_paper commit 81bb267f6fcc4f04eb26c3a63f93d4af46b2fffc
  simulate_hom.py         the two-state homogeneous simulation
  generate_trace.py       Markov chain + Gaussian emissions
  simulate_hetstat.py     (unused for Fig. 4a, included for completeness)
  simulate_hetdyn.py      (unused for Fig. 4a, included for completeness)
  __init__.py
```

Entry points:
- `../regenerate.py`         standalone: regenerate the .npz data
- `../fig4a_simulation.ipynb`  notebook record (needs the original workspace)
- `../run_models_from_sim.py`  model adapter (not simulation code)

`regenerate.py` uses `code/tmaven_paper` automatically when no
`tmaven_paper/` checkout sits next to the bundle.
