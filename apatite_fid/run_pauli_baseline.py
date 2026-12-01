"""Run the Pauli-propagation baseline on a saved 2D run's lattice (bulk centres as in analyse_lattice).

  python -m apatite_fid.run_pauli_baseline results/<run>_heavyhex2d.npz --eps 1e-2 3e-3 1e-3

Writes results/<run>_pauli.csv: eps, steps, bt, G (degree-3 centre), G (degree-2 centre),
weighted bulk G, number of Pauli strings kept, wall-clock seconds.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .analyse_lattice import light_cone
from .compare import load
from .lattice import distances, graph_couplings
from .pauli_prop import propagate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--eps", type=float, nargs="+", default=[1e-2, 3e-3, 1e-3])
    p.add_argument("--steps", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    p.add_argument("--max-terms", type=int, default=3_000_000)
    args = p.parse_args()

    meta, pubs = load(args.run)
    n, tau, b1, edges = meta["n"], meta["tau"], meta["b1"], [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    run_steps = sorted({m["steps"] for m, *_ in pubs})
    ball = (dist <= light_cone(max(run_steps) * tau * b1)).sum(axis=1)
    centres = [q for q in range(n) if ball[q] >= 0.85 * ball.max()]
    w3 = sum(deg[q] == 3 for q in centres) / len(centres)
    c3 = next(q for q in sorted(centres, key=lambda q: -ball[q]) if deg[q] == 3)
    c2 = next(q for q in sorted(centres, key=lambda q: -ball[q]) if deg[q] == 2)
    cpl = graph_couplings(edges, b1)

    out = Path(args.run).with_name(Path(args.run).stem + "_pauli.csv")
    with open(out, "w") as f:
        f.write("eps,steps,bt,G_d3,G_d2,G_bulk,terms_d3,terms_d2,seconds,overflow\n")
        for eps in args.eps:
            t0 = time.time()
            g3, n3, o3 = propagate(n, tau, args.steps, cpl, c3, eps, args.max_terms, b1)
            g2, n2, o2 = propagate(n, tau, args.steps, cpl, c2, eps, args.max_terms, b1)
            sec = time.time() - t0
            for i, k in enumerate(args.steps):
                gb = w3 * g3[i] + (1 - w3) * g2[i]
                f.write(f"{eps},{k},{k * tau * b1:.3f},{g3[i]:.5f},{g2[i]:.5f},{gb:.5f},{n3[i]},{n2[i]},{sec:.1f},{o3 or o2}\n")
            f.flush()
            print(f"eps={eps:g}: bulk G = " + " ".join(f"{w3 * a + (1 - w3) * b:+.3f}" for a, b in zip(g3, g2))
                  + f" | strings {max(n3)}/{max(n2)} | {sec:.0f}s{' | HIT TERM LIMIT' if o3 or o2 else ''}", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
