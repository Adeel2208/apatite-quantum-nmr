"""Robustness of the zero-noise-extrapolation (ZNE) shell test to how the uncertainties are estimated.

The pre-registered analysis (zne_analysis.py) takes the error of a shell S_d = G(<=d) - G(<=d-1) as the two cumulative
errors added in quadrature, and divides by the echo fidelity without propagating its error. This module re-derives every
number from the per-random-state samples instead:

  * shell samples are formed per random state, so the correlation between cumulative sums is handled exactly;
  * a bootstrap over random states (signal and echo circuits resampled independently at every noise level) gives the
    uncertainty of each extrapolation, including the echo-fidelity error and the correlation between shells;
  * the improvement of ZNE over echo correction alone is tested for significance with the same bootstrap
    (artefactual improvements, Koester & Mauerer 2026);
  * an exploratory variant extrapolates in the effective noise level measured by the echo,
    lambda_eff = ln F(lambda) / ln F(1), instead of the gate-count ratio.

Only cached exact references are used (results/zne_exact_shells.npz); nothing new is simulated.

  python -m apatite_fid.zne_robustness            -> results/zne_robustness.csv
"""
import glob
from collections import Counter
from pathlib import Path

import numpy as np

from .analyse_lattice import light_cone
from .lattice import distances
from .zne_analysis import extrapolate, pooled

SETS = [  # name, runs, cache tag, patch size, methods, pre-specified method per time (None: chosen with data in view)
    ("2-level", "results/*_n149_zne_collab*_50[1-8].npz", "6-8", 18, ["lin12", "rawexp"], {}),
    ("3-level", "results/*_n149_zne6_*.npz", "4-6_b0.5", 18, ["lin12", "linfit", "rich", "rawexp"],
     {3.0: "linfit"}),
    ("3-level", "results/*_n149_bt36_*.npz", "6_b0.6", 26, ["lin12", "linfit", "rich", "rawexp"],
     {3.6: "rawexp"}),
]
B = 1000
MAX_SHELL = 2


def per_state(s, x, mask, cc, spp):
    """Samples (one per random state) of (1/|cc|) sum_{c in cc} s_c sum_k mask[c,k] x_k."""
    v = np.einsum("rj,jk,rk->r", s[:, cc], mask[cc].astype(float), x) / len(cc)
    return v.reshape(-1, spp).mean(axis=1)


def main():
    rng = np.random.default_rng(20261212)
    out, acc = [], {}
    print(f"{'set':8s} {'bt':>4s} {'method':7s} {'RMS':>6s} {'chi2/pt (orig)':>15s} {'chi2/pt (boot)':>15s} "
          f"{'max|z| boot':>11s}  RMS gain vs echo [95% CI]")
    for name, pattern, ktag, size, methods, fixed in SETS:
        runs = sorted(glob.glob(pattern))
        meta, groups = pooled(runs)
        n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
        edges = [tuple(e) for e in meta["edges"]]
        dist = distances(n, edges)
        deg = Counter(q for e in edges for q in e)
        steps = sorted({k for _, k, _ in groups})
        folds = sorted({f for _, _, f in groups})
        stored = np.load("results/zne_exact_shells.npz")
        for k in steps:
            bt = round(k * tau * b1, 2)
            lc = light_cone(k * tau * b1)
            ball = (dist <= lc).sum(axis=1)
            centres = [q for q in range(n) if ball[q] >= 0.85 * ball.max()]
            # samples: echo per fold; shells per (type, d, fold)
            echo, shells, lam = {}, {}, {}
            for f in folds:
                ge, gf = groups[("echo", k, f)], groups[("fid", k, f)]
                echo[f] = (ge["s"][:, centres] * ge["x"][:, centres]).mean(axis=1).reshape(-1, ge["spp"]).mean(axis=1)
                lam[f] = gf["lambda"]
                for typ, want in (("d3", 3), ("d2", 2)):
                    cc = [q for q in centres if deg[q] == want]
                    for d in range(MAX_SHELL + 1):
                        shells[(typ, d, f)] = per_state(gf["s"], gf["x"], dist == d, cc, gf["spp"])
            keys = sorted({(t, d) for t, d, _ in shells})
            exact = {}
            for typ, want in (("d3", 3), ("d2", 2)):
                cc = [q for q in centres if deg[q] == want]
                i = steps.index(k)
                ex = np.mean([stored[f"c{c}_N{size}_k{ktag}"][i] for c in cc], axis=0)
                for d in range(MAX_SHELL + 1):
                    exact[(typ, d)] = ex[d]
            ex_vec = np.array([exact[q] for q in keys])

            full_e = {f: np.arange(len(echo[f])) for f in folds}
            full_s = {f: np.arange(len(shells[keys[0] + (f,)])) for f in folds}
            # statistical errors of the per-state means (used as weights for the weighted fits)
            err_raw = {q: [shells[q + (f,)].std(ddof=1) / np.sqrt(len(shells[q + (f,)])) for f in folds] for q in keys}

            def zne_all(idx_e, idx_s, lam_mode="gate"):
                F = {f: echo[f][idx_e[f]].mean() for f in folds}
                lams = [lam[f] for f in folds] if lam_mode == "gate" else \
                    [np.log(F[f]) / np.log(F[folds[0]]) for f in folds]
                res = {"echo": []}
                for m in methods:
                    res[m] = []
                for q in keys:
                    raw = np.array([shells[q + (f,)][idx_s[f]].mean() for f in folds])
                    Fv = np.array([F[f] for f in folds])
                    cor, er = raw / Fv, np.array(err_raw[q]) / Fv
                    res["echo"].append(cor[0])
                    for m in methods:
                        v, e = (raw, np.array(err_raw[q])) if m == "rawexp" else (cor, er)
                        res[m].append(extrapolate(lams, v, e, m)[0])
                return {m: np.array(v) for m, v in res.items()}

            for lam_mode in ("gate", "echo"):
                if lam_mode == "echo" and len(folds) < 3:
                    continue
                point = zne_all(full_e, full_s, lam_mode)
                boots = []
                for _ in range(B):
                    ie = {f: rng.integers(0, len(echo[f]), len(echo[f])) for f in folds}
                    is_ = {f: rng.integers(0, len(full_s[f]), len(full_s[f])) for f in folds}
                    boots.append(zne_all(ie, is_, lam_mode))
                for m in ["echo"] + methods:
                    bv = np.array([b[m] for b in boots])                    # (B, shells)
                    ok = np.all(np.isfinite(bv), axis=1)
                    v = point[m]
                    if not np.all(np.isfinite(v)):
                        out.append([name, bt, lam_mode, m, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                                    f"undefined ({np.sum(~np.isfinite(v))} shell)"])
                        print(f"{name:8s} {bt:4.1f} {m:7s} undefined (sign change)  [{lam_mode} lambda]")
                        continue
                    sd = np.nanstd(bv[ok], axis=0, ddof=1)
                    dz = v - ex_vec
                    chi = float(np.mean((dz / sd) ** 2))
                    zmax = float(np.max(np.abs(dz / sd)))
                    rms = float(np.sqrt(np.mean(dz ** 2)))
                    gain = lo = hi = np.nan
                    if m != "echo":
                        r_echo = np.sqrt(np.mean((np.array([b["echo"] for b in boots])[ok] - ex_vec) ** 2, axis=1))
                        r_m = np.sqrt(np.mean((bv[ok] - ex_vec) ** 2, axis=1))
                        g = r_echo - r_m
                        gain = float(np.sqrt(np.mean((point["echo"] - ex_vec) ** 2)) - rms)
                        lo, hi = np.percentile(g, [2.5, 97.5])
                    grp = {1.8: "1.8+2.4", 2.4: "1.8+2.4", 3.0: "3.0+3.6", 3.6: "3.0+3.6"}.get(bt)
                    if grp and m != "echo":
                        eb = np.array([b["echo"] for b in boots])[ok] - ex_vec
                        acc.setdefault((grp, lam_mode, m), []).append((dz, sd, bv[ok] - ex_vec, point["echo"] - ex_vec, eb))
                    tag = " *fixed in advance*" if fixed.get(bt) == m and lam_mode == "gate" else ""
                    print(f"{name:8s} {bt:4.1f} {m:7s} {rms:6.3f} {'':>15s} {chi:15.2f} {zmax:11.1f}  "
                          + (f"{gain:+.3f} [{lo:+.3f}, {hi:+.3f}]" if m != "echo" else "")
                          + f"  [{lam_mode} lambda]{tag}")
                    out.append([name, bt, lam_mode, m, rms, chi, zmax, gain, lo, hi, tag.strip(" *")])
                if lam_mode == "gate" and len(folds) >= 3:
                    F = [echo[f].mean() for f in folds]
                    le = [np.log(x) / np.log(F[0]) for x in F]
                    print(f"         bt={bt}: gate-count lambda {[float(round(lam[f], 2)) for f in folds]}, "
                          f"echo-calibrated lambda {[float(round(x, 2)) for x in le]}, echo F {[float(round(x, 3)) for x in F]}")
                    out.append([name, bt, "lambda", "gate=" + "/".join(f"{lam[f]:.2f}" for f in folds),
                                *[np.nan] * 6, "echo=" + "/".join(f"{x:.2f}" for x in le)])
    print("\nPooled over times (as quoted in the paper):")
    for (grp, lam_mode, m), parts in sorted(acc.items()):
        dz = np.concatenate([p[0] for p in parts]); sd = np.concatenate([p[1] for p in parts])
        nb = min(len(p[2]) for p in parts)
        bm = np.concatenate([p[2][:nb] for p in parts], axis=1); be = np.concatenate([p[4][:nb] for p in parts], axis=1)
        e0 = np.concatenate([p[3] for p in parts])
        rms, rms_e = np.sqrt(np.mean(dz ** 2)), np.sqrt(np.mean(e0 ** 2))
        g = np.sqrt(np.mean(be ** 2, axis=1)) - np.sqrt(np.mean(bm ** 2, axis=1))
        lo, hi = np.percentile(g, [2.5, 97.5])
        chi, zmax = float(np.mean((dz / sd) ** 2)), float(np.max(np.abs(dz / sd)))
        print(f"  {grp} {m:7s} [{lam_mode} lambda]: RMS {rms:.3f} (echo only {rms_e:.3f}), chi2/pt {chi:.2f}, "
              f"max|z| {zmax:.1f}, RMS gain {rms_e - rms:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(dz)} shell values)")
        out.append(["pooled", grp, lam_mode, m, float(rms), chi, zmax, float(rms_e - rms), float(lo), float(hi),
                    f"echo-only RMS {rms_e:.4f}"])
    path = Path("results/zne_robustness.csv")
    with open(path, "w") as fh:
        fh.write("set,bt,lambda_mode,method,rms,chi2_boot,maxz_boot,rms_gain_vs_echo,gain_ci_lo,gain_ci_hi,note\n")
        for r in out:
            fh.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
