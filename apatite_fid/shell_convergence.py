"""Is the exact reference for the near shells (d <= 2) converged in patch size?

For bulk centres at a given time, the shell contributions S_d (d = 0, 1, 2) are computed exactly (dynamical
typicality, identical gate list) on patches of growing size. If S_d stops changing, the 18-site reference used in
zne_analysis is trustworthy at that time; if not, hardware-vs-exact differences may be reference error.

  python -m apatite_fid.shell_convergence results/<run>.npz --steps 6 --sizes 18 22 26 --centres 2
Appends one line per (centre, size) to results/shell_convergence.csv.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import typicality
from .analyse_lattice import light_cone
from .compare import load
from .lattice import distances, graph_couplings, patch
from .tn_baseline import low_priority


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--sizes", type=int, nargs="+", default=[18, 22, 26])
    p.add_argument("--centres", type=int, default=2, help="centres per degree (2 and 3)")
    p.add_argument("--max-shell", type=int, default=2)
    p.add_argument("--bdt", type=float, default=None, help="override the Trotter step b*tau of the run file")
    p.add_argument("--out", default="results/shell_convergence.csv")
    args = p.parse_args()
    low_priority()

    meta, _ = load(args.run)
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    if args.bdt is not None:
        tau = args.bdt / b1
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    bt = args.steps * tau * b1
    b = (dist <= light_cone(bt)).sum(axis=1)
    bulk = [q for q in range(n) if b[q] >= 0.85 * b.max()]

    chosen = []
    for want in (3, 2):
        cand = [q for q in bulk if deg[q] == want]
        chosen += cand[:: max(1, len(cand) // args.centres)][: args.centres]
    print(f"b*t = {bt:.2f}, steps = {args.steps}, b*tau = {tau * b1:.2f}; centres {chosen}", flush=True)

    out = Path(args.out)
    new = not out.exists()
    with open(out, "a") as fh:
        if new:
            fh.write("bt,bdt,steps,centre,degree,size," + ",".join(f"S{d}" for d in range(args.max_shell + 1)) + "\n")
        for c in chosen:
            for size in args.sizes:
                sites, local = patch(n, edges, c, size)
                per, _ = typicality.fid(size, tau, [args.steps], b1, couplings=graph_couplings(local, b1), site=0,
                                        vectors=2, seed=c, per_site=True,
                                        dtype=np.complex64 if size > 20 else np.complex128)
                sh = np.zeros(args.max_shell + 1)
                for i, q in enumerate(sites):
                    if dist[c, q] <= args.max_shell:
                        sh[dist[c, q]] += per[0, i]
                print(f"  centre {c} (degree {deg[c]}) N={size}: " + "  ".join(f"S{d}={v:+.4f}" for d, v in enumerate(sh)),
                      flush=True)
                fh.write(f"{bt:.3f},{tau * b1:.3f},{args.steps},{c},{deg[c]},{size}," + ",".join(f"{v:.5f}" for v in sh) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
