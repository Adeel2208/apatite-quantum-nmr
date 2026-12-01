"""Zero-noise extrapolation (ZNE) test on the 2D lattice, judged shell by shell.

For each noise level lambda (1 = original, ~2 = half the CZs tripled, ~3 = all CZs tripled), the hardware shell
contributions S_d (distance d from the starting site) are echo-corrected at the same lambda, then extrapolated to
lambda = 0. The exact reference is computed for *every* bulk site the hardware averages over (18-site patches; nearby
shells d <= 2 are converged there: 18 and 22-site patches agree).

  python -m apatite_fid.zne_analysis results/*_zne_*.npz
Writes results/zne_shells.csv and figures/fig8_zne_shells.png.

With three noise levels (e.g. --fold-fractions 0 0.5 1.0 -> lambda = 1, 2, 3) several extrapolations are compared:
  lin12  straight line through lambda = 1 and 2 (the original method)
  linfit weighted least-squares line through all levels
  rich   quadratic (Richardson) through three levels
Pre-registered rule: choose the method on the time point(s) given by --select-bt (exact theory converged there) and apply
that same method, unchanged, to every other time. Choice: lowest RMS deviation among methods with chi2/point <= 2
(if none qualifies, lowest chi2/point).
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import typicality
from .analyse_lattice import light_cone
from .compare import load
from .estimators import echo_fidelity, local_fid
from .lattice import distances, graph_couplings, patch
from .tn_baseline import low_priority


def pooled(paths):
    meta, groups = None, {}
    for path in paths:
        m0, pubs = load(path)
        if meta is None:
            meta = m0
        elif m0["edges"] != meta["edges"] or m0["layout"] != meta["layout"]:
            raise SystemExit(f"{path}: different qubits")
        elif abs(m0.get("bdt", 0.3) - meta.get("bdt", 0.3)) > 1e-9:
            raise SystemExit(f"{path}: different Trotter step")
        for m, s, x, spp in pubs:
            key = (m["kind"], m["steps"], round(m.get("fold", 0.0), 3))
            g = groups.setdefault(key, {"lambda": [], "s": [], "x": [], "spp": spp})
            g["lambda"].append(m.get("lambda", 1.0))
            g["s"].append(s)
            g["x"].append(x)
    for g in groups.values():
        g["lambda"] = float(np.mean(g["lambda"]))
        g["s"], g["x"] = np.concatenate(g["s"]), np.concatenate(g["x"])
    return meta, groups


def extrapolate(lams, vals, errs, method):
    """Zero-noise value and its standard error from (lambda, value, error) triples.

    rawexp expects *raw* (not echo-divided) values: each shell decays with its own rate, S(l) = S0 exp(-g l);
    a weighted fit of ln|S| against lambda gives S0. Undefined (nan) if the sign changes between noise levels."""
    lams, vals, errs = map(np.asarray, (lams, vals, errs))
    if method == "rawexp":
        if not (np.all(vals > 0) or np.all(vals < 0)):
            return float("nan"), float("nan")
        y, sy = np.log(np.abs(vals)), errs / np.abs(vals)
        a, sa = extrapolate(lams, y, sy, "linfit")
        s0 = np.sign(vals[0]) * np.exp(a)
        return float(s0), float(abs(s0) * sa)
    if method == "linfit":
        w = 1.0 / np.maximum(errs, 1e-12) ** 2
        A = np.vstack([np.ones_like(lams), lams]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * vals))
        return float(coef[0]), float(np.sqrt(cov[0, 0]))
    idx = {"lin12": [0, 1], "rich": [0, 1, 2]}[method]
    l = lams[idx]
    c = np.array([np.prod([(0 - l[j]) / (l[i] - l[j]) for j in range(len(l)) if j != i]) for i in range(len(l))])
    return float(c @ vals[idx]), float(np.sqrt(np.sum(c ** 2 * errs[idx] ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--max-shell", type=int, default=2)
    p.add_argument("--size", type=int, default=18)
    p.add_argument("--fig", default="fig8_zne_shells.png")
    p.add_argument("--csv", default="zne_shells.csv")
    p.add_argument("--method", default=None, choices=["lin12", "linfit", "rich", "rawexp"],
                   help="extrapolation for the figure/CSV; default: chosen on --select-bt, else lin12")
    p.add_argument("--select-bt", type=float, nargs="*", default=[],
                   help="time point(s) where the extrapolation method is chosen (pre-registered rule)")
    args = p.parse_args()
    low_priority()

    meta, groups = pooled(args.runs)
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    steps = sorted({k for _, k, _ in groups})
    folds = sorted({f for _, _, f in groups})
    methods = ["lin12", "rawexp"] + (["linfit", "rich"] if len(folds) >= 3 else [])
    lam_of = {f: groups[("fid", steps[0], f)]["lambda"] for f in folds}
    bts = {k: round(k * tau * b1, 2) for k in steps}

    def bulk(lc):
        b = (dist <= lc).sum(axis=1)
        return [q for q in range(n) if b[q] >= 0.85 * b.max()]

    centres = {k: bulk(light_cone(k * tau * b1)) for k in steps}

    # exact shells for every bulk centre (cached)
    cache = Path("results/zne_exact_shells.npz")
    stored = dict(np.load(cache)) if cache.exists() else {}
    ktag = "-".join(map(str, steps))       # cached arrays belong to these time points (and step size) only
    if abs(meta.get("bdt", 0.3) - 0.3) > 1e-9:
        ktag += f"_b{meta['bdt']:g}"
    for c in sorted(set().union(*centres.values())):
        key = f"c{c}_N{args.size}_k{ktag}"
        if key in stored:
            continue
        sites, local = patch(n, edges, c, args.size)
        per, _ = typicality.fid(args.size, tau, steps, b1, couplings=graph_couplings(local, b1), site=0,
                                vectors=2, seed=c, per_site=True,
                                dtype=np.complex64 if args.size > 20 else np.complex128)   # memory: 26 sites
        sh = np.zeros((len(steps), args.max_shell + 1))
        for i, q in enumerate(sites):
            if dist[c, q] <= args.max_shell:
                sh[:, dist[c, q]] += per[:, i]
        stored[key] = sh
        np.savez(cache, **stored)

    print("Echo fidelity (signal surviving the noise):")
    for k in steps:
        cells = []
        for f in folds:
            ge = groups[("echo", k, f)]
            e, ee = echo_fidelity(ge["s"], ge["x"], ge["spp"], centres[k])
            cells.append(f"lambda={lam_of[f]:.2f}: {e:.3f} ± {ee:.3f}")
        print(f"  b*t={bts[k]:.1f} ({k} steps): " + " | ".join(cells))

    # shell values per noise level, and their zero-noise extrapolations
    shell = {}
    for k in steps:
        i = steps.index(k)
        for typ, want in (("d3", 3), ("d2", 2)):
            cc = [q for q in centres[k] if deg[q] == want]
            if not cc:
                continue
            exact = np.mean([stored[f"c{c}_N{args.size}_k{ktag}"][i] for c in cc], axis=0)
            per_fold = {}
            for f in folds:
                gf, ge = groups[("fid", k, f)], groups[("echo", k, f)]
                e, _ = echo_fidelity(ge["s"], ge["x"], ge["spp"], centres[k])
                vals, prev = [], (0.0, 0.0)
                for d in range(args.max_shell + 1):
                    g, err = local_fid(gf["s"], gf["x"], dist, d, cc, gf["spp"])
                    vals.append(((g - prev[0]) / e, np.hypot(err, prev[1]) / e, g - prev[0], np.hypot(err, prev[1])))
                    prev = (g, err)
                per_fold[f] = (gf["lambda"], vals)
            for d in range(args.max_shell + 1):
                lams = [per_fold[f][0] for f in folds]
                v = [per_fold[f][1][d][0] for f in folds]
                er = [per_fold[f][1][d][1] for f in folds]
                rv = [per_fold[f][1][d][2] for f in folds]
                re = [per_fold[f][1][d][3] for f in folds]
                z = {m: extrapolate(lams, rv, re, m) if m == "rawexp" else extrapolate(lams, v, er, m)
                     for m in methods}
                shell[(typ, k, d)] = {"exact": float(exact[d]), "lams": lams, "v": v, "e": er, "z": z}

    def score(keys, m):
        """RMS, chi2/point, max|z|; a method undefined for any shell scores as failed (inf)."""
        dz = np.array([shell[q]["z"][m][0] - shell[q]["exact"] for q in keys])
        sz = np.array([shell[q]["z"][m][1] for q in keys])
        if not np.all(np.isfinite(dz)):
            return float("inf"), float("inf"), float("inf")
        return float(np.sqrt(np.mean(dz ** 2))), float(np.mean((dz / sz) ** 2)), float(np.max(np.abs(dz / sz)))

    print("\nShell values (echo-corrected at each noise level) and zero-noise extrapolations:")
    head = " ".join(f"{'lam=' + format(lam_of[f], '.1f'):>8s}" for f in folds) + " " + \
        " ".join(f"{m:>16s}" for m in methods)
    print(f"{'type':4s} {'b*t':>4s} {'d':>2s} {'exact':>7s} {head}")
    for (typ, k, d), r in shell.items():
        cells = " ".join(f"{v:+8.3f}" for v in r["v"]) + " " + \
            " ".join(f"{r['z'][m][0]:+.3f} ± {r['z'][m][1]:.3f}" for m in methods)
        print(f"{typ:4s} {bts[k]:4.1f} {d:2d} {r['exact']:+7.3f} {cells}")

    print("\nAgreement with converged exact shells, per time point:")
    for k in steps:
        keys = [q for q in shell if q[1] == k]
        echo_rms = np.sqrt(np.mean([(shell[q]["v"][0] - shell[q]["exact"]) ** 2 for q in keys]))
        line = f"  b*t={bts[k]:.1f}: echo only (lambda=1) RMS {echo_rms:.3f}"
        for m in methods:
            rms, chi2, zmax = score(keys, m)
            line += f" | {m}: RMS {rms:.3f}, chi2/pt {chi2:.2f}, max|z| {zmax:.1f}"
        print(line)

    sel = [round(x, 2) for x in args.select_bt]
    sel_keys = [q for q in shell if bts[q[1]] in sel]
    if args.method:
        method = args.method
    elif sel_keys:
        sc = {m: score(sel_keys, m) for m in methods}
        ok = [m for m in methods if sc[m][1] <= 2.0]
        method = min(ok, key=lambda m: sc[m][0]) if ok else min(methods, key=lambda m: sc[m][1])
        print(f"\nPre-registered choice on b*t = {sel}: method '{method}'")
    else:
        method = "lin12"
    others = [q for q in shell if bts[q[1]] not in sel]
    if others:
        rms, chi2, zmax = score(others, method)
        print(f"Applied unchanged to the other times: RMS {rms:.3f}, chi2/pt {chi2:.2f}, max|z| {zmax:.1f} "
              f"({len(others)} shell values)")

    # total signal (full light cone, all bulk centres) per noise level, extrapolated to zero noise
    lat = Path("results/20261127-142558_ibm_kingston_n149_heavyhex2d_lattice.csv")
    patches = {}
    if lat.exists() and abs(meta.get("bdt", 0.3) - 0.3) < 1e-9:
        import csv
        for r in csv.DictReader(open(lat)):
            patches[round(float(r["bt"]), 2)] = {kk: float(v) for kk, v in r.items() if kk.startswith("G_patch")}
    print(f"\nTotal signal (light cone, bulk centres), method '{method}':")
    for k in steps:
        bt, lc = k * tau * b1, light_cone(k * tau * b1)
        lams, vs, es, rvs, res = [], [], [], [], []
        for f in folds:
            gf, ge = groups[("fid", k, f)], groups[("echo", k, f)]
            e, _ = echo_fidelity(ge["s"], ge["x"], ge["spp"], centres[k])
            g, err = local_fid(gf["s"], gf["x"], dist, lc, centres[k], gf["spp"])
            lams.append(gf["lambda"]); vs.append(g / e); es.append(err / e); rvs.append(g); res.append(err)
        z, ze = extrapolate(lams, rvs, res, method) if method == "rawexp" else extrapolate(lams, vs, es, method)
        line = f"  b*t={bt:.1f}: " + " | ".join(f"lambda={l:.2f} {v:+.3f} ± {s:.3f}" for l, v, s in zip(lams, vs, es))
        line += f" | ZNE {z:+.3f} ± {ze:.3f}"
        pv = patches.get(round(bt, 2), {})
        if pv:
            line += " | exact patches " + ", ".join(f"{kk[8:]} {v:+.3f}" for kk, v in sorted(pv.items(), key=lambda kv: int(kv[0].split('N')[1])))
            for kk in ("G_patch_N22", "G_patch_N26"):
                if kk in pv:
                    line += f" | z vs {kk[8:]}: {(z - pv[kk]) / ze:+.1f}"
        print(line)

    rows = []
    for (typ, k, d), r in shell.items():
        rows.append([typ, bts[k], d, r["exact"]] + list(r["v"]) + [r["z"][method][0], r["z"][method][1]]
                    + [r["z"][m][0] for m in methods])
    out = Path("results") / args.csv
    with open(out, "w") as fh:
        fh.write("centre_type,bt,shell,exact," + ",".join(f"hw_fold{f}" for f in folds) + ",hw_zne,hw_zne_err,"
                 + ",".join(f"zne_{m}" for m in methods) + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print(f"saved {out}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ex = np.array([r[3] for r in rows])
    for j, f in enumerate(folds):
        ax.plot(ex, [r[4 + j] for r in rows], "osv"[j % 3], ms=5, alpha=0.55,
                label=f"echo-corrected, λ = {lam_of[f]:.1f}")
    ax.errorbar(ex, [r[4 + len(folds)] for r in rows], [r[5 + len(folds)] for r in rows], fmt="D", ms=5,
                capsize=2, color="k", label=f"zero-noise extrapolated ({method})")
    lim = [min(ex.min(), -0.3) - 0.05, max(ex.max(), 0.4) + 0.05]
    ax.plot(lim, lim, "-", color="0.6", lw=1)
    ax.set_xlabel("exact shell contribution (converged)")
    ax.set_ylabel("hardware shell contribution")
    ax.set_title("2D lattice, b·t = " + ", ".join(f"{bts[k]:.1f}" for k in steps) + ": does ZNE remove the distortion?", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path("figures") / args.fig, dpi=200)
    print(f"saved figures/{args.fig}")


if __name__ == "__main__":
    main()
