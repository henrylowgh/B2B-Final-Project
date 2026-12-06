"""Build the self-describing handoff bundle for the Fig. 4a simulation."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

__all__ = ["write_bundle"]

_ASSETS = Path(__file__).resolve().parent / "assets"


def _manifest(cfg: dict, env: dict, qc: dict) -> dict:
    return {
        "figure": "Fig. 4a (Verma et al., Biophys. J. 2024)",
        "description": (
            "Simulated homogeneous two-state ensembles used to reproduce the "
            "effect of trajectory length on p01 inferred by composite vs global HMMs."
        ),
        "source_module": "tmaven_paper/simulate/simulate_hom.py",
        "call": "simulate_hom(rep, n_ensembles, n_molecules, T, snr)",
        "seed_formula": "seed = rep * N (dataset_number = 0)",
        "nesting": "All four T conditions use the same seeds, so longer trajectories are truncations of the same chains.",
        "parameters": {
            "snr": cfg["snr"],
            "n_molecules": int(cfg["N"]),
            "n_ensembles": int(cfg["N_ENS"]),
            "trajectory_lengths": [int(t) for t in cfg["TS"]],
            "mu": [0.0, 1.0],
            "sigma": [1.0 / float(cfg["snr"])] * 2,
            "pi": [0.6, 0.4],
            "transition": [[0.98, 0.02], [0.03, 0.97]],
            "true_p01": 0.02,
            "true_p10": 0.03,
        },
        "arrays": {
            "traces": "float64 (n_molecules, T) noisy signal -- FIT THIS",
            "vits": "uint8 (n_molecules, T) noiseless idealization (QC only)",
            "chains": "uint8 (n_molecules, T) true hidden states (QC only)",
        },
        "layout": "traces/T####/rep###.npz",
        "environment": env,
        "qc": qc,
    }


def _readme(cfg: dict, env: dict) -> str:
    Ts = ", ".join(str(int(t)) for t in cfg["TS"])
    return f"""# Fig. 4a simulation bundle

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

- two-state homogeneous, `mu = [0, 1]`, `sigma = 1/snr`, `snr = {cfg['snr']}`
- `pi = [0.6, 0.4]`, transition matrix `[[0.98, 0.02], [0.03, 0.97]]`
- true `p01 = 0.02`, true `p10 = 0.03`
- {int(cfg['N_ENS'])} ensembles per condition, {int(cfg['N'])} molecules each
- trajectory lengths `T = [{Ts}]`

`simulate_hom` is called as `simulate_hom(rep, {int(cfg['N_ENS'])}, {int(cfg['N'])}, T, {cfg['snr']})`.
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
{json.dumps(env, indent=2)}
```
"""


def _message(cfg: dict) -> str:
    return f"""Fig. 4a simulation bundle is ready.

- {int(cfg['N_ENS'])} ensembles x {int(cfg['N'])} molecules x T = {list(map(int, cfg['TS']))}
- 2-state homogeneous, true p01 = 0.02, p10 = 0.03, snr = {cfg['snr']}, deterministic seeds
- `traces/T####/rep###.npz["traces"]` (float64) is what you fit
- Run: `python run_models_from_sim.py composite --sim-dir .` then `... global`
- REQUIRED: tMAVEN v0.2.3 (tMAVEN 0.3.0 renamed prior_strengths -> priors and
  will crash the paper's composite analyzer)
- Output: Resultdicts_2_hom_9.0_{{composite,global}}_changeT.p in figures/results
- Then execute cell 13 of figures/Main_Homogenous.ipynb from inside figures/

See README.md for details. qc/ shows the simulation is unbiased at every T.
"""


def _copy_code(bundle: Path, env: dict) -> None:
    """Copy the complete simulation source into the bundle's code/ directory."""
    pkg_src = Path(__file__).resolve().parent          # .../fig4a
    pkg_dst = bundle / "code" / "fig4a"
    pkg_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(pkg_src.glob("*.py")):
        shutil.copy2(path, pkg_dst / path.name)

    sim_src = pkg_src.parent / "tmaven_paper" / "simulate"
    sim_dst = bundle / "code" / "tmaven_paper" / "simulate"
    sim_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(sim_src.glob("*.py")):
        shutil.copy2(path, sim_dst / path.name)

    commit = env.get("tmaven_paper_commit") or "unknown"
    lines = [
        "# Simulation source code",
        "",
        "Everything used to generate the ensembles in this bundle.",
        "",
        "```",
        "fig4a/",
        "  __init__.py",
        "  simulate.py       wraps simulate_hom(), streams ensembles to .npz",
        "  qc.py             disk-based QC, per-array hashes, plots, regeneration check",
        "  handoff.py        builds this bundle",
        "tmaven_paper/simulate/   verbatim from tmaven_paper commit " + commit,
        "  simulate_hom.py         the two-state homogeneous simulation",
        "  generate_trace.py       Markov chain + Gaussian emissions",
        "  simulate_hetstat.py     (unused for Fig. 4a, included for completeness)",
        "  simulate_hetdyn.py      (unused for Fig. 4a, included for completeness)",
        "  __init__.py",
        "```",
        "",
        "Entry points:",
        "- `../regenerate.py`         standalone: regenerate the .npz data",
        "- `../fig4a_simulation.ipynb`  notebook record (needs the original workspace)",
        "- `../run_models_from_sim.py`  model adapter (not simulation code)",
        "",
        "`regenerate.py` uses `code/tmaven_paper` automatically when no",
        "`tmaven_paper/` checkout sits next to the bundle.",
        "",
    ]
    (bundle / "code" / "README.md").write_text("\n".join(lines))


def write_bundle(cfg: dict, env: dict, qc: dict) -> dict:
    """Write manifest.json, README.md, MESSAGE.txt, assets and checksums."""
    bundle = Path(cfg["bundle"])
    bundle.mkdir(parents=True, exist_ok=True)

    manifest = _manifest(cfg, env, qc)
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (bundle / "README.md").write_text(_readme(cfg, env))
    (bundle / "MESSAGE.txt").write_text(_message(cfg))

    for name in ("regenerate.py", "run_models_from_sim.py"):
        src = _ASSETS / name
        if not src.is_file():
            raise FileNotFoundError(f"missing bundle asset: {src}")
        shutil.copy2(src, bundle / name)

    # include the notebook that produced the bundle (if it exists)
    notebook = Path(__file__).resolve().parent.parent / "fig4a_simulation.ipynb"
    if notebook.is_file():
        shutil.copy2(notebook, bundle / notebook.name)

    # include all simulation source code
    _copy_code(bundle, env)

    lines = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
        if path.name == "checksums.sha256":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(bundle).as_posix()}")
    (bundle / "checksums.sha256").write_text("\n".join(lines) + "\n")

    print(f"handoff bundle written to {bundle} ({len(lines)} files checksummed)")
    return manifest
