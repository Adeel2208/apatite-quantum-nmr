"""Analyse a 2D (heavy-hex) run: hardware bulk signal vs exact classical patches of growing size.

  python -m apatite_fid.analyse_lattice results/<run>_heavyhex2d.npz [--sizes 10 14 18 22 26]

For each time point:
  * hardware: signal starting on sites far from the chip's edge, collected over the light
    cone (graph distance), divided by the echo calibration of those sites;
  * classical: the same quantity computed exactly (same gates, typicality) on patches of the
    k sites nearest to a bulk site, for growing k. Where patches of different size agree,
    exact classical simulation is converged and checks the hardware. Where they do not,
    the light cone holds more spins than the largest patch: exact simulation is out of reach;
  * light-cone volume: number of sites within the light cone (what an exact simulation
    of that time point would need to hold).
Patch results are cached in results/lattice_patches_<graph hash>.npz.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import typicality
from .compare import _echo_at_signal_depth, load
from .estimators import echo_fidelity, local_fid
from .lattice import distances, graph_couplings, patch


def light_cone(bt):
    return int(np.ceil(1.5 * bt)) + 2


def merge_runs(paths):
    """Concatenate the data of runs made on identical qubits/couplings with identical settings.

    Every random state is an independent sample, so states from several runs (and accounts)
    simply pool; shots per state must match so error bars stay per-state.
    """
    meta, pubs = load(paths[0])
    if len(paths) == 1:
        return meta, pubs
    pooled = {(m["kind"], m["steps"]): [m, [s], [x], spp] for m, s, x, spp in pubs}
    accounts = [meta["account_label"]]
    for path in paths[1:]:
        m2, p2 = load(path)
        if m2["edges"] != meta["edges"] or m2["layout"] != meta["layout"] or abs(m2["tau"] - meta["tau"]) > 1e-15:
            raise SystemExit(f"{path}: different qubits, couplings or time step; cannot merge")
        accounts.append(m2["account_label"])
        for m, s, x, spp in p2:
            key = (m["kind"], m["steps"])
            if key not in pooled:
                pooled[key] = [m, [], [], spp]
            if pooled[key][3] != spp:
                raise SystemExit(f"{path}: shots per state differ; cannot merge")
            pooled[key][1].append(s)
            pooled[key][2].append(x)
    meta = dict(meta, merged_runs=len(paths), account_label="+".join(accounts))
    return meta, [(m, np.concatenate(s), np.concatenate(x), spp) for m, s, x, spp in pooled.values()]


def patch_cache(edges, tau, b1):
    """Cache file keyed by the exact lattice graph and step size (reused only if identical)."""
    import hashlib
    key = hashlib.sha1(repr((sorted(map(tuple, edges)), round(tau * b1, 9))).encode()).hexdigest()[:12]
    return Path("results") / f"lattice_patches_{key}.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="+", help="one run, or several runs on identical qubits (merged)")
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 14, 18, 22, 26])
    p.add_argument("--fig", default="fig5_heavyhex2d.png")
    args = p.parse_args()

    meta, pubs = merge_runs(args.run)
    args.run = args.run[0]
    n, tau, b1, edges = meta["n"], meta["tau"], meta["b1"], [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    steps = sorted({m["steps"] for m, *_ in pubs})
    lmax = light_cone(max(steps) * tau * b1)

    # bulk centres for each time point: sites whose light-cone ball is (nearly) full size,
    # i.e. not cut by the chip's edge; earlier times allow more centres
    def bulk(lc):
        b = (dist <= lc).sum(axis=1)
        return [q for q in range(n) if b[q] >= 0.85 * b.max()]

    ball = (dist <= lmax).sum(axis=1)
    centres = bulk(lmax)
    print(f"{n} qubits, {len(edges)} couplings; {len(centres)} bulk centres at the latest time "
          f"(runs merged: {meta.get('merged_runs', 1)}, accounts: {meta['account_label']})")

    rows = {k: {"steps": k, "bt": k * tau * b1} for k in steps}
    for k in steps:
        cs = bulk(light_cone(rows[k]["bt"]))
        rows[k]["centres"], rows[k]["w3"] = cs, sum(deg[q] == 3 for q in cs) / len(cs)
    for m, s, x, spp in pubs:
        r = rows[m["steps"]]
        lc = light_cone(r["bt"])
        centres = r["centres"]
        r["light_cone"], r["cone_sites"] = lc, int((dist[centres] <= lc).sum(axis=1).mean())
        r["n_centres"] = len(centres)
        if m["kind"] == "fid":
            r["G_raw"], r["G_raw_err"] = local_fid(s, x, dist, lc, centres, spp)
        else:
            r["echo"], r["echo_err"] = echo_fidelity(s, x, spp, centres)
    _echo_at_signal_depth(rows, steps, "echo")
    for r in rows.values():
        r["G_corr"] = r["G_raw"] / r["echo_fit"]
        r["G_corr_err"] = abs(r["G_corr"]) * np.hypot(r["G_raw_err"] / r["G_raw"], r["echo_fit_err"] / r["echo_fit"])

    # exact classical patches around one bulk site of each type
    cache = patch_cache(edges, tau, b1)
    stored = dict(np.load(cache)) if cache.exists() else {}
    # patch centres: the most central degree-3 and degree-2 sites (fixed radius 7, so the
    # choice does not depend on which time points a run contains); ids stored in the cache
    ball7 = (dist <= 7).sum(axis=1)
    pool = [q for q in range(n) if ball7[q] >= 0.85 * ball7.max()]
    c3 = next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 3)
    c2 = next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 2)
    if "centres" in stored and list(stored["centres"]) != [c3, c2]:
        stored = {}
    stored["centres"] = np.array([c3, c2])
    all_k = [0] + sorted(set(steps) | {2, 4, 6, 8, 10, 12})   # fixed grid so caches line up
    for size in args.sizes:
        for label, centre in (("d3", c3), ("d2", c2)):
            key = f"{label}_N{size}"
            if key not in stored:
                _, local = patch(n, edges, centre, size)
                # single-site typicality error ~ 2^(-N/2): exact trace for small patches,
                # several random states for mid sizes, one state from ~18 spins up
                dtype = np.complex64 if size > 22 else np.complex128
                g, _ = typicality.fid(size, tau, all_k, b1, couplings=graph_couplings(local, b1),
                                      site=0, vectors=1 if size >= 18 else 16, seed=size, dtype=dtype,
                                      exact_trace=size <= 10)
                stored[key] = g
                np.savez(cache, **stored)
                print(f"  patch {key}: " + " ".join(f"{v:+.3f}" for v in g))
        for k in steps:
            i, w3 = all_k.index(k), rows[k]["w3"]
            rows[k][f"G_patch_N{size}"] = w3 * stored[f"d3_N{size}"][i] + (1 - w3) * stored[f"d2_N{size}"][i]

    big = [f"G_patch_N{s}" for s in sorted(args.sizes)[-2:]]
    cols = ["bt", "light_cone", "cone_sites", "n_centres", "G_raw", "G_corr", "G_corr_err"] + \
        [f"G_patch_N{s}" for s in args.sizes]
    print("\n" + " ".join(f"{c:>12s}" for c in cols + ["classical_conv"]))
    out = Path(args.run).with_name(Path(args.run).stem + "_lattice.csv")
    with open(out, "w") as f:
        f.write(",".join(cols + ["classical_converged"]) + "\n")
        for k in steps:
            r = rows[k]
            conv = abs(r[big[1]] - r[big[0]]) < max(r["G_corr_err"], 0.01)
            print(" ".join(f"{r[c]:12.4f}" for c in cols) + f" {'yes' if conv else 'NO':>12s}")
            f.write(",".join(f"{r[c]:.6g}" for c in cols) + f",{conv}\n")
    print(f"saved {out}")
    plot(args.run, rows, steps, args.sizes, n, args.fig)


def plot(run, rows, steps, sizes, n, figname="fig5_heavyhex2d.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bt = np.array([rows[k]["bt"] for k in steps])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    shades = plt.cm.Greys(np.linspace(0.35, 0.95, len(sizes)))
    for size, c in zip(sizes, shades):
        ax.plot(np.r_[0, bt], np.r_[1, [rows[k][f"G_patch_N{size}"] for k in steps]], "-", color=c, lw=1,
                label=f"exact classical, {size}-qubit patch")
    ax.errorbar(bt, [rows[k]["G_corr"] for k in steps], [rows[k]["G_corr_err"] for k in steps], fmt="s",
                ms=5, capsize=2, color="tab:blue", label=f"IBM hardware, {n}-qubit 2D lattice")
    for k in steps:
        ax.annotate(f"{rows[k]['cone_sites']}", (rows[k]["bt"], rows[k]["G_corr"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=7, color="tab:blue")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlabel("dimensionless time  b·t")
    ax.set_ylabel("bulk dipolar signal")
    ax.set_title("2D dipolar lattice: hardware vs exact classical patches\n(numbers: spins inside the light cone)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(Path("figures") / figname, dpi=200)
    print(f"saved figures/{figname}")


if __name__ == "__main__":
    main()
