"""Simulation layer for Fig. 4a of the tMAVEN paper.

Ground truth (from tmaven_paper/simulate/simulate_hom.py):

    mu         = [0.0, 1.0]
    sigma      = 1/snr per state
    pi         = [0.6, 0.4]
    transition = [[0.98, 0.02],
                  [0.03, 0.97]]      -> true p01 = 0.02, p10 = 0.03

Fig. 4a uses 100 homogeneous ensembles of N=200 trajectories at each
trajectory length T in {100, 300, 1000, 3000}, with snr = 9.

Seeds are deterministic: simulate_hom() computes
    seed = (nrestarts*nmols)*dataset_number + rep_number*nmols
with dataset_number == 0, so seed = rep_number * N.  Because N is fixed for
the changeT experiment, all four T conditions are nested truncations of the
same underlying chains.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

__all__ = [
    "ensemble_dir",
    "ensemble_path",
    "simulate_one",
    "save_ensemble",
    "generate_all",
]

_DEFAULT_PAPER_ROOT = Path(__file__).resolve().parent.parent / "tmaven_paper"


def _paper_root(cfg: dict) -> Path:
    root = Path(cfg.get("paper_root") or _DEFAULT_PAPER_ROOT)
    return root


def _import_simulate_hom(cfg: dict):
    """Import the original simulation function from tmaven_paper."""
    paper_root = _paper_root(cfg)
    if not (paper_root / "simulate" / "simulate_hom.py").is_file():
        raise FileNotFoundError(
            f"Could not find {paper_root}/simulate/simulate_hom.py. "
            "Set cfg['paper_root'] to the tmaven_paper checkout."
        )
    s = str(paper_root.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)
    from simulate.simulate_hom import simulate_hom  # noqa: WPS433

    return simulate_hom


def ensemble_dir(bundle, T) -> Path:
    """Directory holding the ensembles for one trajectory length."""
    return Path(bundle) / "traces" / f"T{int(T):04d}"


def ensemble_path(bundle, T, i) -> Path:
    """Path of a single ensemble .npz file."""
    return ensemble_dir(bundle, T) / f"rep{int(i):03d}.npz"


def simulate_one(i: int, T: int, cfg: dict) -> dict:
    """Simulate one homogeneous ensemble exactly as run_paper.py does.

    Parameters
    ----------
    i : ensemble / restart index (0 .. n_ensembles-1)
    T : trajectory length in frames
    cfg : dict with keys ``N``, ``N_ENS``, ``snr`` and optionally ``paper_root``

    Returns
    -------
    dict with ``traces`` (float64, shape (N, T)), ``vits`` and ``chains``
    (uint8, shape (N, T)), plus provenance scalars.
    """
    simulate_hom = _import_simulate_hom(cfg)

    n_ens = int(cfg["N_ENS"])
    n_mol = int(cfg["N"])
    snr = float(cfg["snr"])

    # IMPORTANT: this is the exact call signature used by run_paper.py.
    traces, vits, chains = simulate_hom(i, n_ens, n_mol, int(T), snr)

    return {
        "traces": np.asarray(traces, dtype="float64"),
        "vits": np.asarray(vits).astype("uint8"),
        "chains": np.asarray(chains).astype("uint8"),
        "T": int(T),
        "rep": int(i),
        "snr": snr,
        "N": n_mol,
    }


def save_ensemble(path, data: dict) -> None:
    """Write one ensemble to a compressed .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def generate_all(cfg: dict) -> None:
    """Generate every ensemble for every trajectory length.

    Streams one ensemble at a time to disk (never accumulates arrays in
    memory) and skips existing files unless ``cfg['overwrite']`` is True.
    """
    bundle = Path(cfg["bundle"])
    bundle.mkdir(parents=True, exist_ok=True)

    made = skipped = 0
    for T in cfg["TS"]:
        for i in tqdm(range(int(cfg["N_ENS"])), desc=f"T={T}", unit="ens"):
            path = ensemble_path(bundle, T, i)
            if path.exists() and not cfg.get("overwrite", False):
                skipped += 1
                continue
            save_ensemble(path, simulate_one(i, T, cfg))
            made += 1

    total = len(list(bundle.rglob("*.npz")))
    print(f"generated {made} ensemble(s), skipped {skipped}, total .npz files: {total}")
