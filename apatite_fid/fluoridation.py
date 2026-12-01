"""Classical prediction: 19F signal of mixed F/H apatite columns vs fluoride fraction.

In fluoridated hydroxyapatite (e.g. treated tooth enamel) F- replaces OH- in the same
columns. 19F-19F pairs keep the full dipolar coupling; 19F-1H pairs keep only the ZZ part
(different Larmor frequencies); 1H-1H pairs are homonuclear again. The 19F signal is
computed with the exact hardware gate schedule (range-2 swap network) on N spins by
dynamical typicality, averaged over random F/H arrangements.

  python -m apatite_fid.fluoridation --n 20 --fractions 1.0 0.75 0.5 0.25 --configs 6

Writes results/fluoridation_classical_N<n>.csv (columns: fraction, bt, t_us, G, G_err).
A 100-qubit hardware run averages over arrangements on its own: one long random column
already contains many local environments.
"""
import argparse
from pathlib import Path

import numpy as np

from . import typicality
from .model import B1_FLUORAPATITE, make_species


def predict(n, fraction, steps, bdt, configs, seed=0):
    tau = bdt / B1_FLUORAPATITE
    runs = []
    for c in range(configs if fraction < 1 else 1):
        species = make_species(n, fraction, seed + c)
        g, _ = typicality.fid(n, tau, steps, B1_FLUORAPATITE, 2, species, vectors=1, seed=seed + 100 + c)
        runs.append(g)
    runs = np.array(runs)
    err = runs.std(axis=0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else np.zeros(len(steps))
    return runs.mean(axis=0), err


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--fractions", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25])
    p.add_argument("--steps", type=int, nargs="+", default=list(range(0, 9)))
    p.add_argument("--bdt", type=float, default=0.3)
    p.add_argument("--configs", type=int, default=6)
    args = p.parse_args()

    out = Path("results") / f"fluoridation_classical_N{args.n}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        f.write("fraction,bt,t_us,G,G_err\n")
        for fr in args.fractions:
            g, e = predict(args.n, fr, args.steps, args.bdt, args.configs)
            print(f"F fraction {fr:.2f}: " + " ".join(f"{v:+.3f}" for v in g))
            for k, gi, ei in zip(args.steps, g, e):
                bt = k * args.bdt
                f.write(f"{fr},{bt:.3f},{bt / B1_FLUORAPATITE * 1e6:.2f},{gi:.5f},{ei:.5f}\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
