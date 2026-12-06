#!/usr/bin/env python3
"""Regenerate the Fig. 4a simulation bundle from the tMAVEN paper.

Deterministic: uses tmaven_paper/simulate/simulate_hom.py unchanged.

Example
-------
    python regenerate.py --paper-root /path/to/tmaven_paper --out panel4a_sim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _default_paper_root() -> Path:
    """Prefer a sibling tmaven_paper, then the copy bundled in code/."""
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "tmaven_paper", here / "code" / "tmaven_paper"):
        if (cand / "simulate" / "simulate_hom.py").is_file():
            return cand
    return here.parent / "tmaven_paper"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper-root", default=str(_default_paper_root()),
                    help="path to tmaven_paper (default: sibling checkout, else bundled code/)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent),
                    help="output directory (default: directory of this script)")
    ap.add_argument("--snr", type=float, default=9.0)
    ap.add_argument("--n-molecules", type=int, default=200)
    ap.add_argument("--n-ensembles", type=int, default=100)
    ap.add_argument("--lengths", type=int, nargs="+", default=[100, 300, 1000, 3000])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    paper_root = Path(args.paper_root).resolve()
    if not (paper_root / "simulate" / "simulate_hom.py").is_file():
        ap.error(f"--paper-root does not contain simulate/simulate_hom.py: {paper_root}")
    sys.path.insert(0, str(paper_root))

    from simulate.simulate_hom import simulate_hom
    from tqdm import tqdm

    out = Path(args.out)
    for T in args.lengths:
        folder = out / "traces" / f"T{int(T):04d}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in tqdm(range(args.n_ensembles), desc=f"T={T}", unit="ens"):
            path = folder / f"rep{int(i):03d}.npz"
            if path.exists() and not args.overwrite:
                continue
            traces, vits, chains = simulate_hom(
                i, args.n_ensembles, args.n_molecules, int(T), args.snr
            )
            np.savez_compressed(
                path,
                traces=np.asarray(traces, dtype="float64"),
                vits=np.asarray(vits).astype("uint8"),
                chains=np.asarray(chains).astype("uint8"),
                T=int(T), rep=int(i), snr=float(args.snr), N=int(args.n_molecules),
            )
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
