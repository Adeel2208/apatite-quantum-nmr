"""Exact references for the environment A/B hardware runs: the identical gate list (range-2 swap network, Trotter
step b*tau) on a 20-spin chain, with and without the 3D environment fields (environment.py).

With fields, each environment configuration is one typicality vector, so averaging over configurations also
averages the typicality noise.

  python -m apatite_fid.env_reference --bdt 0.6 --steps 1 2 3 4 5 6
Writes results/env_reference.csv.
"""
import argparse
from pathlib import Path

import numpy as np

from . import typicality
from .environment import field_matrix
from .model import B1_FLUORAPATITE
from .tn_baseline import low_priority


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--bdt", type=float, default=0.6)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--configs", type=int, default=24)
    p.add_argument("--environment", default="PF")
    p.add_argument("--out", default="results/env_reference.csv")
    args = p.parse_args()
    low_priority()

    b1, n = B1_FLUORAPATITE, args.n
    tau = args.bdt / b1
    steps = sorted(args.steps)
    bare, bare_err = typicality.fid(n, tau, steps, b1, max_range=2, vectors=2, seed=1, dtype=np.complex64)
    print("chain only done", flush=True)

    M = field_matrix(n, tuple(args.environment), b1)
    rng = np.random.default_rng(7)
    runs = []
    for c in range(args.configs):
        f = M @ rng.choice([-1.0, 1.0], size=M.shape[1])
        g, _ = typicality.fid(n, tau, steps, b1, max_range=2, vectors=1, seed=100 + c, dtype=np.complex64, fields=f)
        runs.append(g)
        print(f"  environment configuration {c + 1}/{args.configs}", flush=True)
    runs = np.array(runs)
    env, env_err = runs.mean(axis=0), runs.std(axis=0, ddof=1) / np.sqrt(len(runs))

    out = Path(args.out)
    with open(out, "w") as fh:
        fh.write("bt,t_us,G_chain,G_chain_err,G_env,G_env_err\n")
        for k, gb, eb, ge, ee in zip(steps, bare, bare_err, env, env_err):
            fh.write(f"{k * args.bdt:.3f},{k * tau * 1e6:.2f},{gb:.5f},{eb:.5f},{ge:.5f},{ee:.5f}\n")
    print(open(out).read())
    print(f"saved {out}")


if __name__ == "__main__":
    main()
