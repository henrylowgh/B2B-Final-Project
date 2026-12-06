#!/usr/bin/env python3
"""Fit composite / global HMMs to the shipped Fig. 4a simulations.

Produces the pickle files expected by
`tmaven_paper/figures/Main_Homogenous.ipynb` (cell 13):

    Resultdicts_2_hom_9.0_<model>_changeT.p
    ACFdicts_2_hom_9.0_<model>_changeT.p

REQUIRES tMAVEN v0.2.3 (or any pre-Nov-2024 commit).  tMAVEN 0.3.0 renamed
the `prior_strengths` argument of `vb_em_gmm` to `priors`, so the paper's
`analyse/analyze_vbHMM_GMM.py` raises:

    TypeError: vb_em_gmm() got an unexpected keyword argument 'prior_strengths'

Example
-------
    export PYTHONPATH=/path/to/tmaven_v023:/path/to/tmaven_paper
    python run_models_from_sim.py composite --sim-dir .
    python run_models_from_sim.py global    --sim-dir .
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    default_paper = Path(__file__).resolve().parent.parent / "tmaven_paper"
    ap.add_argument("model", choices=["composite", "global"])
    ap.add_argument("--paper-root", default=str(default_paper))
    ap.add_argument("--sim-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--lengths", type=int, nargs="+", default=[100, 300, 1000, 3000])
    ap.add_argument("--n-ensembles", type=int, default=100)
    ap.add_argument("--nstates", type=int, default=2)
    ap.add_argument("--snr", type=float, default=9.0)
    ap.add_argument("--skip-acf", action="store_true",
                    help="skip gen_mc_acf (not needed for Fig. 4a)")
    args = ap.parse_args(argv)

    paper_root = Path(args.paper_root).resolve()
    sim_dir = Path(args.sim_dir).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else paper_root / "figures" / "results"
    sys.path.insert(0, str(paper_root))

    try:
        import tmaven  # noqa: F401
    except Exception as exc:  # pragma: no cover - clarity for the teammate
        raise SystemExit(
            "Cannot import tMAVEN. Put a tMAVEN v0.2.3 checkout on PYTHONPATH:\n"
            "  export PYTHONPATH=/path/to/tmaven_v023:/path/to/tmaven_paper\n"
            f"Original error: {exc}"
        )

    from tqdm import tqdm

    from analyse.acf import gen_mc_acf
    from analyse.analyze_consensusHMM import analyze_consensusHMM
    from analyse.analyze_vbHMM_GMM import analyze_vbHMM_GMM

    analyze = {"composite": analyze_vbHMM_GMM, "global": analyze_consensusHMM}[args.model]

    # fail early if any input is missing
    missing = [
        str(sim_dir / "traces" / f"T{T:04d}" / f"rep{i:03d}.npz")
        for T in args.lengths for i in range(args.n_ensembles)
        if not (sim_dir / "traces" / f"T{T:04d}" / f"rep{i:03d}.npz").is_file()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} input file(s) missing, first: {missing[0]}")

    Edict, resdict = {}, {}
    for T in args.lengths:
        ress, Es = [], []
        for i in tqdm(range(args.n_ensembles), desc=f"{args.model} T={T}", unit="ens"):
            path = sim_dir / "traces" / f"T{T:04d}" / f"rep{i:03d}.npz"
            traces = np.load(path)["traces"]

            res = analyze(traces, args.nstates)

            # exactly what run_paper.py does before writing the result pickle
            res.tmstar = res.tmatrix.copy()
            for k in range(res.tmstar.shape[0]):
                res.tmstar[k] /= res.tmstar[k].sum()

            if not args.skip_acf:
                _, E = gen_mc_acf(1, 1000, res.tmstar, res.mean, res.var, res.frac)
                Es.append(E)
            ress.append(res)

        Edict[int(T)] = Es
        resdict[int(T)] = ress

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.nstates}_hom_{float(args.snr)}_{args.model}_changeT"
    if not args.skip_acf:
        with open(out_dir / f"ACFdicts_{tag}.p", "wb") as fh:
            pickle.dump(Edict, fh)
    with open(out_dir / f"Resultdicts_{tag}.p", "wb") as fh:
        pickle.dump(resdict, fh)

    print(f"wrote model output for '{args.model}' to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
