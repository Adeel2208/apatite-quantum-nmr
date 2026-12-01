"""Distance-shell decomposition of the 2D signal: hardware vs exact classical patches.

The signal starting on a bulk site j is G_j = sum_k C_jk. Grouping sites k by graph distance d
from j gives shell contributions S_d. Comparing S_d between hardware and exact patches of
growing size shows *where* (at which distance) hardware and classical results differ.

  python -m apatite_fid.shell_analysis --sizes 18 22 26 --steps 6 8 10
Writes results/shells_classical.npz (cached) and results/shells_comparison.csv.
"""
import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import typicality
from .analyse_lattice import light_cone, merge_runs
from .compare import _echo_at_signal_depth
from .estimators import echo_fidelity, local_fid
from .lattice import distances, graph_couplings, patch
from .tn_baseline import low_priority

BASE = "results/20261127-142558_ibm_kingston_n149_heavyhex2d.npz"


def runs_2d():
    runs = [BASE] + sorted(glob.glob("results/*hh2d_hi_*.npz"))
    for f in sorted(glob.glob("results/*hh2d_late_*.npz")):
        with np.load(f) as d:
            if json.loads(str(d["meta"]))["status"] == "done":
                runs.append(f)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[18, 22, 26])
    p.add_argument("--steps", type=int, nargs="+", default=[6, 8, 10])
    p.add_argument("--max-shell", type=int, default=6)
    args = p.parse_args()
    low_priority()

    meta, pubs = merge_runs(runs_2d())
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    ball7 = (dist <= 7).sum(axis=1)
    pool = [q for q in range(n) if ball7[q] >= 0.85 * ball7.max()]
    centres = {"d3": next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 3),
               "d2": next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 2)}

    # ---- hardware: shell contributions, averaged over the bulk centres of each type
    def bulk(lc):
        b = (dist <= lc).sum(axis=1)
        return [q for q in range(n) if b[q] >= 0.85 * b.max()]

    rows = {}
    for m, s, x, spp in pubs:
        k = m["steps"]
        if k not in args.steps:
            continue
        r = rows.setdefault(k, {"steps": k, "bt": k * tau * b1})
        cs = bulk(light_cone(r["bt"]))
        if m["kind"] == "echo":
            r["echo"], r["echo_err"] = echo_fidelity(s, x, spp, cs)
        else:
            r["data"] = (s, x, spp, cs)
    steps = sorted(rows)
    _echo_at_signal_depth(rows, steps, "echo")
    hw = {}
    for k in steps:
        s, x, spp, cs = rows[k]["data"]
        e = rows[k]["echo_fit"]
        for typ, want in (("d3", 3), ("d2", 2)):
            cc = [q for q in cs if deg[q] == want]
            prev = 0.0
            for d in range(0, args.max_shell + 1):
                g, err = local_fid(s, x, dist, d, cc, spp)
                hw[(typ, k, d)] = ((g - prev) / e, err / e)
                prev = g

    # ---- classical: per-site contributions in patches around one centre of each type
    cache = Path("results/shells_classical.npz")
    stored = dict(np.load(cache)) if cache.exists() else {}
    for size in args.sizes:
        for typ, c in centres.items():
            key = f"{typ}_N{size}"
            if key in stored:
                continue
            sites, local = patch(n, edges, c, size)
            per, _ = typicality.fid(size, tau, steps, b1, couplings=graph_couplings(local, b1), site=0,
                                    vectors=1, seed=size, dtype=np.complex64 if size > 22 else np.complex128,
                                    per_site=True)
            shells = np.zeros((len(steps), args.max_shell + 1))
            for i, q in enumerate(sites):
                if dist[c, q] <= args.max_shell:
                    shells[:, dist[c, q]] += per[:, i]
            stored[key] = shells
            stored[f"{key}_maxdist"] = np.array([max(dist[c, q] for q in sites)])
            np.savez(cache, **stored)
            print(f"computed {key}", flush=True)

    out = Path("results/shells_comparison.csv")
    with open(out, "w") as f:
        f.write("centre_type,steps,bt,shell,hardware,hardware_err," + ",".join(f"exact_N{s}" for s in args.sizes) + "\n")
        for typ in ("d3", "d2"):
            print(f"\n=== {typ} centre: shell contributions (distance d from the starting site)")
            for i, k in enumerate(steps):
                print(f"b*t = {k * tau * b1:.1f}   " + "  ".join(f"N{s}: max dist {int(stored[f'{typ}_N{s}_maxdist'][0])}" for s in args.sizes))
                print(f"   {'d':>2s} {'hardware':>16s} " + " ".join(f"{'exact N'+str(s):>10s}" for s in args.sizes))
                for d in range(0, args.max_shell + 1):
                    h, he = hw[(typ, k, d)]
                    ex = [stored[f"{typ}_N{s}"][i, d] for s in args.sizes]
                    print(f"   {d:2d} {h:+.3f} +/- {he:.3f} " + " ".join(f"{v:+10.3f}" for v in ex))
                    f.write(f"{typ},{k},{k * tau * b1:.2f},{d},{h:.5f},{he:.5f}," + ",".join(f"{v:.5f}" for v in ex) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
