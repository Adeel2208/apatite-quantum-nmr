"""Additional checks of the references, the estimator and the error-mitigation tests (Supplementary Information).

Every check reuses archived hardware data or small classical calculations (at most 26 spins); nothing is run on
quantum hardware.

  python -m apatite_fid.si_checks flipflop   continuous-time vs Trotter-circuit reference; light-cone truncation
  python -m apatite_fid.si_checks chain      convergence of the 1D dipolar reference with chain length
  python -m apatite_fid.si_checks refunc     statistical uncertainty of the typicality references; Trotter error at
                                                 odd and even step counts
  python -m apatite_fid.si_checks cone       hardware signal against the light-cone radius; variance with/without it;
                                                 total errors and paired differences between radii
  python -m apatite_fid.si_checks shells     signed shell residuals and their cancellation in the 2D total
  python -m apatite_fid.si_checks shellerr   standard errors of the individual shells and of the total; centre counts
  python -m apatite_fid.si_checks zne        disagreement between extrapolations, its sampling dependence,
                                                 leave-one-run-out tests
  python -m apatite_fid.si_checks fluoride   spread of the F/H-column signal over random arrangements
  python -m apatite_fid.si_checks sampling   variance between and within random states (shot allocation)
  python -m apatite_fid.si_checks env        environment controls: P-only and F-only fields, bath time scales,
                                                 bound on a compilation-induced shift
  python -m apatite_fid.si_checks refs1d     site-resolved exact references for the 100-qubit chains (resumable;
                                                 repeat until it reports completion, --seconds per call)
  python -m apatite_fid.si_checks compare1d  hardware against the 100-spin references (needs refs1d)
  python -m apatite_fid.si_checks ring       continuous-time FID of a periodic ring (no end spins) against the
                                                 1973 measurement, for coupling range 1, 2 and all pairs
  python -m apatite_fid.si_checks trotter    Trotter error of the range-2 circuit at three step sizes (observed
                                                 order), with and without environment fields (exact 10-spin traces)
  python -m apatite_fid.si_checks fluoride100  site-resolved references of random 100-site F/H columns
                                                 (arrangement variability of the composition steps)
  python -m apatite_fid.si_checks shellrefs  18- and 22-site patch references around every bulk centre of the
                                                 lattice, 26-site patches for two centres (resumable; slow)
  python -m apatite_fid.si_checks shellstat  shell residuals against centre-matched references, cancellation
                                                 fractions with joint-bootstrap intervals, noise-only control
  python -m apatite_fid.si_checks zneboot    1000-resample bootstrap interval of D_inf^2 (updates si_zne_dinf.csv)

Each command writes results/si_<command>.csv (refs1d: results/si_refs1d_cache.npz; shellrefs:
results/si_shells_matched.npz; shellstat: si_shellm.csv and si_shellm_summary.csv; compare1d also
results/si_refs1d.csv and, once the compilation-control runs *_env100_{zero,none,PF}_C.npz are present,
results/si_control.csv).
"""
import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import expm

OUT = Path("results")


def _write(name, header, rows):
    path = OUT / f"si_{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in r])
    print(f"saved {path}")


# ---------------------------------------------------------------------------------------------------------------
def flipflop():
    """Flip-flop chain: hardware vs the exact Trotter-circuit and continuous-time references, and the bias from
    restricting the staggered sum to |j - k| <= L (exact, free fermions, N = 100)."""
    from .free_fermion import _propagators
    from .model import B1_FLUORAPATITE as b1
    path = glob.glob("results/*_n100_xy100_multipulse.csv")[0]
    rows = list(csv.DictReader(open(path)))
    bt = np.array([float(r["bt"]) for r in rows])
    steps = [int(r["steps"]) for r in rows]
    hw, er = np.array([float(r["S_corr"]) for r in rows]), np.array([float(r["S_corr_err"]) for r in rows])
    trot = np.array([float(r["S_exact"]) for r in rows])
    lcs = [int(r["light_cone"]) for r in rows]
    n = 100
    tau = bt[0] / steps[0] / b1
    h = np.zeros((n, n))
    for i in range(n - 1):
        h[i, i + 1] = h[i + 1, i] = -0.5        # -(b/4)(XX+YY) in units of b1
    sg = (-1) ** np.arange(n)
    st = np.outer(sg, sg)
    dist = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cont = np.array([np.sum(st * np.abs(expm(-1j * h * t)) ** 2) / n for t in bt])
    us = _propagators(n, tau, steps, b1)
    out = []
    for name, ref in (("Trotter circuit", trot), ("continuous time", cont)):
        z = (hw - ref) / er
        print(f"hardware vs {name:16s}: RMS {np.sqrt(np.mean((hw - ref) ** 2)):.4f}, chi2/pt {np.mean(z ** 2):.2f},"
              f" max|z| {np.abs(z).max():.2f}")
    print(f"max |Trotter - continuous| = {np.abs(trot - cont).max():.4f}")
    print(" bt  L   G_full    G_L     G_L+1    G_L+2   bias_L")
    for i, (u, L) in enumerate(zip(us, lcs)):
        c = st * np.abs(u) ** 2 / n
        full = c.sum()
        gl = [c[dist <= L + a].sum() for a in (0, 1, 2)]
        print(f"{bt[i]:3.0f} {L:2d} {full:+.5f} {gl[0]:+.5f} {gl[1]:+.5f} {gl[2]:+.5f} {full - gl[0]:+.1e}")
        out.append([bt[i], L, hw[i], er[i], trot[i], cont[i], full, *gl, full - gl[0]])
    _write("flipflop", ["bt", "L", "hw", "hw_err", "trotter", "continuous", "G_full", "G_L", "G_L+1", "G_L+2",
                        "bias_L"], out)


# ---------------------------------------------------------------------------------------------------------------
def chain():
    """Dipolar range-2 chain (b tau = 0.3, 8 steps): chain-averaged G for 16-22 spins with the identical gate list,
    extrapolated to 100 spins as G(n) = G_bulk + E/n; and the centre spin's correlations beyond the light cone."""
    from . import typicality
    from .analyse_lattice import light_cone
    from .model import B1_FLUORAPATITE as b1
    from .tn_baseline import low_priority
    low_priority()
    tau, steps = 0.3 / b1, list(range(1, 9))
    sizes = [16, 18, 20, 22]
    cache = OUT / "si_chain_cache.npz"          # long runs: resume where a previous call stopped
    store = dict(np.load(cache)) if cache.exists() else {}
    g = {}
    for n in sizes:
        if f"N{n}" not in store:
            store[f"N{n}"], _ = typicality.fid(n, tau, steps, b1, 2, vectors=2 if n <= 20 else 1, seed=1,
                                               dtype=np.complex64 if n > 20 else np.complex128)
            np.savez(cache, **store)
        g[n] = store[f"N{n}"]
        print(f"N = {n}: " + " ".join(f"{v:+.4f}" for v in g[n]), flush=True)
    A = np.vstack([np.ones(len(sizes)), 1.0 / np.array(sizes)]).T
    coef = np.linalg.lstsq(A, np.array([g[n] for n in sizes]), rcond=None)[0]     # (2, steps)
    g100 = coef[0] + coef[1] / 100
    nc = 22
    if "centre" not in store:
        store["centre"], _ = typicality.fid(nc, tau, steps, b1, 2, vectors=1, seed=3, site=nc // 2, per_site=True,
                                            dtype=np.complex64)
        np.savez(cache, **store)
    per = store["centre"]
    d = np.abs(np.arange(nc) - nc // 2)
    out = []
    print(" bt   G_N20   G_100(extrap)  diff   centre: G_full  bias_L  (L)")
    for i, k in enumerate(steps):
        bt = k * 0.3
        L = light_cone(bt)
        full, bias = per[i].sum(), per[i][d > L].sum()
        print(f"{bt:3.1f} {g[20][i]:+.4f} {g100[i]:+.4f} {g[20][i] - g100[i]:+.4f}   {full:+.4f} {bias:+.1e} ({L})")
        out.append([bt, *[g[n][i] for n in sizes], g100[i], g[20][i] - g100[i], full, L, bias,
                    per[i][d > L + 1].sum(), per[i][d > L + 2].sum()])
    _write("chain", ["bt"] + [f"G_N{n}" for n in sizes] + ["G_100_extrap", "N20_minus_100", "centre_G_N22", "L",
                                                           "bias_L", "bias_L+1", "bias_L+2"], out)


# ---------------------------------------------------------------------------------------------------------------
def refunc():
    """Statistical uncertainty of the typicality references and Trotter error at odd and even step counts.
    (i) 20-spin chain average (b tau = 0.3, 8 steps): two new typicality vectors (seed 11) with their standard error,
    against the values of `chain` (seed 1) and the published 20-spin reference (env/chain references of the paper).
    (ii) Site-resolved 100-spin reference: standard error from the three typicality vectors per site, propagated
    through G_100 = [2 sum_{j<=8} G_j + 82 G_bulk]/100. (iii) Trotter error of the range-2 swap-network circuit:
    exact trace on a 10-spin open chain against continuous time, at every step count (odd counts end on an unpaired
    pass of the swap network)."""
    from . import typicality
    from .exact_chain import exact_fid
    from .model import B1_FLUORAPATITE as b1
    tau, steps = 0.3 / b1, list(range(1, 9))
    g20, e20 = typicality.fid(20, tau, steps, b1, 2, vectors=2, seed=11)
    ch = list(csv.DictReader(open(OUT / "si_chain.csv")))
    pub = {round(float(r["bt"]), 1): float(r["ref_N20_published"]) for r in csv.DictReader(open(OUT / "si_refs1d.csv"))
           if r["run"] == "dipolar kingston"}
    store = _cache()
    g = np.array([[store[f"dip_j{j}_v{v}"] for v in range(3)] for j in range(EDGE)])       # (site, vector, step)
    se_site = g.std(axis=1, ddof=1) / np.sqrt(3)                                             # (site, step)
    w = np.full(EDGE, 2.0)
    w[5:] += (100 - 2 * EDGE) / 4                     # G_bulk = mean of sites 5..8
    se100 = np.sqrt(np.sum((w[:, None] * se_site) ** 2, axis=0)) / 100
    g100 = (2 * g.mean(axis=1).sum(axis=0) + (100 - 2 * EDGE) * g.mean(axis=1)[5:].mean(axis=0)) / 100
    out = []
    print(" bt   N20(chain) N20(new, se)       N20(published)  G100 site (se)    extrap   extrap-site")
    for i, k in enumerate(steps):
        bt = round(0.3 * k, 1)
        c = ch[i]
        ex = float(c["G_100_extrap"])
        print(f"{bt:3.1f}  {float(c['G_N20']):+.4f}   {g20[i]:+.4f} ({e20[i]:.4f})  {pub[bt]:+.4f}        "
              f"{g100[i]:+.4f} ({se100[i]:.4f})  {ex:+.4f}  {ex - g100[i]:+.4f}")
        out.append(["chain", bt, float(c["G_N20"]), g20[i], e20[i], pub[bt], g100[i], se100[i], ex, ex - g100[i]])
    n = 10
    for bdt, nst in ((0.3, 8), (0.6, 6)):
        tr, _ = typicality.fid(n, bdt / b1, list(range(1, nst + 1)), b1, 2, exact_trace=True)
        ct = exact_fid(n, np.array([bdt * k / b1 for k in range(1, nst + 1)]), b1, max_range=2)
        d = tr - ct
        print(f"Trotter error, {n}-spin range-2 chain, b tau = {bdt}: " + " ".join(f"{v:+.4f}" for v in d)
              + f"; max |odd| {np.abs(d[0::2]).max():.4f}, max |even| {np.abs(d[1::2]).max():.4f}")
        for k in range(nst):
            out.append([f"trotter_btau{bdt}", round(bdt * (k + 1), 1), k + 1, tr[k], ct[k], d[k], np.nan, np.nan,
                        np.nan, np.nan])
    _write("refunc", ["quantity", "bt", "a", "b", "c", "d", "e", "f", "g", "h"], out)


def trotter(n=10, configs=20):
    """Trotter error of the range-2 swap-network circuit with and without environment fields: exact traces of an
    n-spin chain at b tau = 0.6, 0.3 and 0.15 against continuous time at the common times bt = 0.6, ..., 3.6, giving
    the observed order p = log2(|eps(tau)| / |eps(tau/2)|). With fields, the same `configs` draws of the P+F
    environment are used for circuit and continuous time, so eps_B - eps_A is the field-dependent Trotter error of
    the environment shift."""
    from . import typicality
    from .environment import field_matrix, fid_with_fields
    from .exact_chain import exact_fid
    from .model import B1_FLUORAPATITE as b1
    times = np.array([0.6 * k for k in range(1, 7)])
    M = field_matrix(n, ("P", "F"), b1)
    rng = np.random.default_rng(7)
    fields = [M @ rng.choice([-1.0, 1.0], size=M.shape[1]) for _ in range(configs)]
    cont_a = exact_fid(n, times / b1, b1, max_range=2)
    cont_b = np.array([fid_with_fields(n, times / b1, f, b1, max_range=2) for f in fields])
    out, eps = [], {}
    for bdt in (0.6, 0.3, 0.15):
        m = int(round(0.6 / bdt))
        steps = [m * k for k in range(1, 7)]
        tr_a, _ = typicality.fid(n, bdt / b1, steps, b1, 2, exact_trace=True)
        tr_b = np.array([typicality.fid(n, bdt / b1, steps, b1, 2, exact_trace=True, fields=f)[0] for f in fields])
        ea, eb = tr_a - cont_a, tr_b - cont_b                       # (times,), (configs, times)
        ed = eb - ea[None, :]
        eps[bdt] = (ea, eb.mean(axis=0))
        for i, bt in enumerate(times):
            out.append([bdt, round(bt, 1), steps[i], ea[i], eb[:, i].mean(), eb[:, i].std(ddof=1),
                        ed[:, i].mean(), ed[:, i].std(ddof=1)])
        print(f"b tau {bdt}: eps_A " + " ".join(f"{v:+.4f}" for v in ea) + " | eps_B " +
              " ".join(f"{v:+.4f}" for v in eb.mean(axis=0)) + " | eps_B-eps_A " +
              " ".join(f"{v:+.4f}({s:.4f})" for v, s in zip(ed.mean(axis=0), ed.std(axis=0, ddof=1))), flush=True)
    for a, b in ((0.6, 0.3), (0.3, 0.15)):
        for lab, k in (("A", 0), ("B", 1)):
            p = np.log2(np.abs(eps[a][k]) / np.abs(eps[b][k]))
            print(f"order {lab}, b tau {a} -> {b}: " + " ".join(f"{v:.2f}" for v in p))
    _write("trotter", ["btau", "bt", "steps", "eps_A", "eps_B_mean", "eps_B_sd", "eps_diff_mean", "eps_diff_sd"],
           out)


# ---------------------------------------------------------------------------------------------------------------
def cone():
    """Hardware signal for light-cone radii L-2 ... L+3 (1D dipolar chain and 2D lattice), and the standard error
    with the light cone against the unrestricted sum."""
    from .analyse_lattice import light_cone, merge_runs
    from .compare import _echo_at_signal_depth, analyse, load
    from .estimators import _mean_and_error, echo_fidelity, fid_estimate
    from .lattice import distances
    from .shell_analysis import runs_2d
    out = []

    def extra(sf, mask_of, x, spp, nrm, f, fe, val_L):
        """Total error of G_L (sampling and echo fit in quadrature) and the paired differences G_{L+3} - G_L and
        G_{L-2} - G_L with their sampling errors (same shots; the common echo factor only rescales a difference)."""
        gl = _pair_sum(sf, mask_of(0), x) / nrm
        raw, rerr = _mean_and_error(gl, spp)
        tot = abs(raw / f) * np.hypot(rerr / abs(raw), fe / f)
        res = [tot]
        for a in (3, -2):
            dv, de = _mean_and_error(_pair_sum(sf, mask_of(a), x) / nrm - gl, spp)
            res += [dv / f, de / f]
        return res

    path = glob.glob("results/*_ibm_kingston_n100_dipolar100_range2.npz")[0]
    _, rows = analyse(path, light_cone="auto")
    echo = {r["steps"]: (r["echo_fit"], r["echo_fit_err"]) for r in rows}
    meta, pubs = load(path)
    print("1D dipolar chain (ibm_kingston), echo-corrected G for radius L-2 ... L+3; error with L / without")
    for m, s, x, spp in pubs:
        if m["kind"] != "fid":
            continue
        k = m["steps"]
        bt = k * meta["tau"] * meta["b1"]
        L = light_cone(bt)
        idx = np.arange(s.shape[1])
        dd = np.abs(idx[:, None] - idx[None, :])
        sf = s.astype(float)
        vals = [_mean_and_error(_pair_sum(sf, dd <= L + a, x) / len(idx), spp) for a in range(-2, 4)]
        full = fid_estimate(s, x, None, spp)
        f, fe = echo[k]
        ex = extra(sf, lambda a: dd <= L + a, x, spp, len(idx), f, fe, vals[2][0])
        print(f"  bt {bt:3.1f} L {L:2d}: " + " ".join(f"{v / f:+.3f}" for v, _ in vals)
              + f"   err {vals[2][1] / f:.4f} / {full[1] / f:.4f} (x{full[1] / vals[2][1]:.1f}); total {ex[0]:.4f};"
              + f" G(L+3)-G(L) {ex[1]:+.4f}({ex[2]:.4f}), G(L-2)-G(L) {ex[3]:+.4f}({ex[4]:.4f})")
        out.append(["1D", bt, L, *[v / f for v, _ in vals], vals[2][1] / f, full[0] / f, full[1] / f, *ex])
    meta, pubs = merge_runs(runs_2d())
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)

    def bulk(lc):
        b = (dist <= lc).sum(axis=1)
        return [q for q in range(n) if b[q] >= 0.85 * b.max()]

    rws = {}
    for m, s, x, spp in pubs:
        k = m["steps"]
        r = rws.setdefault(k, {"steps": k, "bt": k * tau * b1})
        cs = bulk(light_cone(r["bt"]))
        if m["kind"] == "echo":
            r["echo"], r["echo_err"] = echo_fidelity(s, x, spp, cs)
        else:
            r["data"] = (s, x, spp, cs)
    ks = sorted(rws)
    _echo_at_signal_depth(rws, ks, "echo")
    print("2D lattice (149 qubits, merged runs), bulk G for radius L-2 ... L+3; error with L / without")
    for k in ks:
        if "data" not in rws[k]:
            continue
        s, x, spp, cs = rws[k]["data"]
        bt, f, fe = rws[k]["bt"], rws[k]["echo_fit"], rws[k]["echo_fit_err"]
        L = light_cone(bt)
        sf = s[:, cs].astype(float)
        vals = [_mean_and_error(_pair_sum(sf, dist[cs] <= L + a, x) / len(cs), spp) for a in range(-2, 4)]
        full = _mean_and_error(sf.sum(axis=1) * x.sum(axis=1) / len(cs), spp)
        ex = extra(sf, lambda a: dist[cs] <= L + a, x, spp, len(cs), f, fe, vals[2][0])
        print(f"  bt {bt:3.1f} L {L:2d}: " + " ".join(f"{v / f:+.3f}" for v, _ in vals)
              + f"   err {vals[2][1] / f:.4f} / {full[1] / f:.4f} (x{full[1] / vals[2][1]:.1f}); total {ex[0]:.4f};"
              + f" G(L+3)-G(L) {ex[1]:+.4f}({ex[2]:.4f}), G(L-2)-G(L) {ex[3]:+.4f}({ex[4]:.4f})")
        out.append(["2D", bt, L, *[v / f for v, _ in vals], vals[2][1] / f, full[0] / f, full[1] / f, *ex])
    _write("cone", ["system", "bt", "L", "G_L-2", "G_L-1", "G_L", "G_L+1", "G_L+2", "G_L+3", "err_L",
                    "G_unrestricted", "err_unrestricted", "err_L_total", "d_Lp3", "d_Lp3_err", "d_Lm2",
                    "d_Lm2_err"], out)


# ---------------------------------------------------------------------------------------------------------------
def shells():
    """Signed shell residuals delta_d = S_d(hardware) - S_d(22-site patch) for the merged 2D runs, their sum (the
    residual of the light-cone total) and the cancellation measure C = 1 - |sum delta| / sum |delta|."""
    rows = list(csv.DictReader(open("results/shells_comparison.csv")))
    from .analyse_lattice import light_cone
    out, summ = [], []
    for typ in ("d3", "d2"):
        for bt in sorted({r["bt"] for r in rows}):
            rs = [r for r in rows if r["centre_type"] == typ and r["bt"] == bt]
            L = light_cone(float(bt))
            rs = [r for r in rs if int(r["shell"]) <= L]
            dl = np.array([float(r["hardware"]) - float(r["exact_N22"]) for r in rs])
            he = np.array([float(r["hardware_err"]) for r in rs])
            conv = np.array([abs(float(r["exact_N22"]) - float(r["exact_N18"])) for r in rs])
            cum = np.cumsum(dl)
            for r, a, b, c, e in zip(rs, dl, cum, conv, he):
                out.append([typ, bt, r["shell"], a, e, b, c])
            near = dl[:3]
            C = 1 - abs(dl.sum()) / np.abs(dl).sum()
            Cn = 1 - abs(near.sum()) / np.abs(near).sum()
            summ.append([typ, bt, dl.sum(), np.abs(dl).sum(), C, near.sum(), np.abs(near).sum(), Cn,
                         np.abs(near).max(), conv[:3].max(), conv[3:].max()])
            print(f"{typ} bt {bt}: delta " + " ".join(f"{v:+.3f}" for v in dl)
                  + f" | total {dl.sum():+.3f}, sum|delta| {np.abs(dl).sum():.3f}, C {C:.2f}"
                  + f" | near (d<=2): sum {near.sum():+.3f}, C {Cn:.2f} | conv near {conv[:3].max():.3f}"
                  + f" far {conv[3:].max():.3f}")
    _write("shells", ["centre_type", "bt", "shell", "delta", "hw_err", "cumulative", "ref_change_N18_N22"], out)
    _write("shells_summary", ["centre_type", "bt", "total_residual", "sum_abs_residual", "C", "near_residual",
                              "near_sum_abs", "C_near", "max_abs_near", "max_ref_change_near",
                              "max_ref_change_far"], summ)


def shellerr():
    """Standard errors of the individual shell contributions S_d and of the light-cone total, from the merged 2D runs
    (all shells of a random state taken jointly; sampling error, and sampling plus echo-fit error), and the number of
    bulk centres of each degree that enter the total signal at each time."""
    from .analyse_lattice import light_cone, merge_runs
    from .compare import _echo_at_signal_depth
    from .estimators import echo_fidelity
    from .lattice import distances
    from .shell_analysis import runs_2d
    ref = {(r["centre_type"], round(float(r["bt"]), 1), int(r["shell"])): r
           for r in csv.DictReader(open("results/shells_comparison.csv"))}
    meta, pubs = merge_runs(runs_2d())
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)

    def bulk(lc):
        b = (dist <= lc).sum(axis=1)
        return [q for q in range(n) if b[q] >= 0.85 * b.max()]

    rws = {}
    for m, s, x, spp in pubs:
        k = m["steps"]
        r = rws.setdefault(k, {"steps": k, "bt": k * tau * b1})
        cs = bulk(light_cone(r["bt"]))
        if m["kind"] == "echo":
            r["echo"], r["echo_err"] = echo_fidelity(s, x, spp, cs)
        else:
            r["data"] = (s, x, spp, cs)
    ks = sorted(rws)
    # echo fit over the times of the shell analysis only (steps 6, 8, 10), exactly as in shell_analysis
    shell_steps = [k for k in ks if any((t, round(rws[k]["bt"], 1), 0) in ref for t in ("d3", "d2"))]
    _echo_at_signal_depth(rws, shell_steps, "echo")
    out, cen = [], []
    for k in ks:
        bt = round(rws[k]["bt"], 1)
        if "data" not in rws[k]:
            continue
        s, x, spp, cs = rws[k]["data"]
        n3 = sum(deg[q] == 3 for q in cs)
        cen.append([bt, len(cs), n3, len(cs) - n3, n3 / len(cs), len(s) // spp])
        if k not in shell_steps:
            continue
        f, fe = rws[k]["echo_fit"], rws[k]["echo_fit_err"]
        # shells up to the light-cone radius that the stored references cover (as in `shells`)
        L = min(light_cone(bt), max(d for (t, b, d) in ref if b == bt))
        for typ, want in (("d3", 3), ("d2", 2)):
            cc = [q for q in cs if deg[q] == want]
            smp = np.array([per_state(s, x, dist == d, cc, spp) for d in range(L + 1)]) / f   # (shells, states)
            nst = smp.shape[1]
            mean, se = smp.mean(axis=1), smp.std(axis=1, ddof=1) / np.sqrt(nst)
            tot = smp.sum(axis=0)
            tse = tot.std(ddof=1) / np.sqrt(nst)
            for d in range(L + 1):
                rr = ref[(typ, bt, d)]
                out.append([typ, bt, d, mean[d], se[d], abs(mean[d]) * fe / f, float(rr["exact_N22"]),
                            float(rr["exact_N18"]), mean[d] - float(rr["exact_N22"])])
            dl = np.array([o[8] for o in out[-(L + 1):]])
            print(f"{typ} bt {bt}: centres {len(cc)}, delta " + " ".join(f"{v:+.3f}({e:.3f})" for v, e in
                                                                          zip(dl, se))
                  + f" | total {dl.sum():+.3f} +/- {tse:.3f} (echo {abs(tot.mean()) * fe / f:.3f})")
            out.append([typ, bt, "total", tot.mean(), tse, abs(tot.mean()) * fe / f,
                        sum(float(ref[(typ, bt, d)]["exact_N22"]) for d in range(L + 1)),
                        sum(float(ref[(typ, bt, d)]["exact_N18"]) for d in range(L + 1)), dl.sum()])
    for c in cen:
        print(f"  bt {c[0]:.1f}: {c[1]} bulk centres ({c[2]} of degree 3, {c[3]} of degree 2; weight {c[4]:.2f}), "
              f"{c[5]} random states")
    _write("shells_err", ["centre_type", "bt", "shell", "hw", "hw_err", "hw_err_echo", "ref_N22", "ref_N18",
                          "delta"], out)
    _write("shells_centres", ["bt", "n_centres", "n_degree3", "n_degree2", "weight_degree3", "states"], cen)


SHELL_STEPS = (6, 8, 10)
SHELL_CACHE = OUT / "si_shells_matched.npz"


def _lattice_2d():
    """Geometry of the merged 2D runs (from the first run's metadata): n, edges, distances, degrees, tau, b1."""
    from .lattice import distances
    from .shell_analysis import runs_2d
    meta = json.loads(str(np.load(runs_2d()[0])["meta"]))
    n, edges = meta["n"], [tuple(e) for e in meta["edges"]]
    return n, edges, distances(n, edges), Counter(q for e in edges for q in e), meta["tau"], meta["b1"]


def _bulk_centres(dist, bt):
    from .analyse_lattice import light_cone
    b = (dist <= light_cone(bt)).sum(axis=1)
    return [q for q in range(len(dist)) if b[q] >= 0.85 * b.max()]


def shellrefs(sizes=(18, 22), big=26):
    """Centre-matched shell references for the signed-shell analysis (resumable). For every bulk centre that enters
    the hardware average at bt = 1.8, 2.4 or 3.0, a typicality simulation of the identical gate list on the `size`
    sites closest to that centre gives its shell contributions S_d; also records the largest d up to which every
    shell is completely contained in the patch. 26-site patches for the two representative centres check convergence.
    Writes results/si_shells_matched.npz."""
    from .lattice import graph_couplings, patch
    from .tn_baseline import low_priority
    from . import typicality
    low_priority()
    n, edges, dist, deg, tau, b1 = _lattice_2d()
    union = sorted(set().union(*[_bulk_centres(dist, k * tau * b1) for k in SHELL_STEPS]))
    ball7 = (dist <= 7).sum(axis=1)
    pool = [q for q in range(n) if ball7[q] >= 0.85 * ball7.max()]
    rep = [next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == w) for w in (3, 2)]
    store = dict(np.load(SHELL_CACHE)) if SHELL_CACHE.exists() else {}
    jobs = [(size, c) for size in sizes for c in union] + [(big, c) for c in rep]
    print(f"{len(union)} bulk centres; {sum(f'c{c}_N{s}' not in store for s, c in jobs)} patches to compute")
    for size, c in jobs:
        key = f"c{c}_N{size}"
        if key in store:
            continue
        sites, local = patch(n, edges, c, size)
        per, _ = typicality.fid(size, tau, list(SHELL_STEPS), b1, couplings=graph_couplings(local, b1), site=0,
                                vectors=1, seed=10000 + 100 * size + c,
                                dtype=np.complex64 if size > 22 else np.complex128, per_site=True)
        sh = np.zeros((len(SHELL_STEPS), 10))
        for i, q in enumerate(sites):
            sh[:, dist[c, q]] += per[:, i]
        full, inside = Counter(dist[c]), Counter(dist[c][sites])
        store[key] = sh
        store[f"{key}_complete"] = np.array([max(d for d in range(10)
                                                 if all(inside[e] == full[e] for e in range(d + 1)))])
        np.savez(SHELL_CACHE, **store)
        print(f"computed {key} (complete through d = {int(store[f'{key}_complete'][0])})", flush=True)


def shellstat(boot=1000, seed=20261226):
    """Signed shell residuals against centre-matched references (needs `shellrefs`). For each class of bulk centres
    (degree 3, degree 2) and time, the hardware shells S_d (averaged over the same bulk centres as the total signal)
    are compared with the mean of the 22-site references of exactly those centres, for the shells d <= D that every
    patch contains completely (D = min(L, complete depth)). Cancellation C_D = 1 - |sum delta| / sum |delta| for
    D = 2 (near shells), 3 and the full covered range; the same with 18-site references. Uncertainties from a joint
    bootstrap over random states (all shells of a state together; echo circuits resampled and the echo fit redone in
    every replicate, with the echo-fit error added as a common factor drawn from its standard error); a centred bootstrap (residuals of the resample about the full-data value) gives the
    cancellation and sum |delta| expected from sampling noise alone."""
    from .analyse_lattice import light_cone, merge_runs
    from .compare import _echo_at_signal_depth
    from .shell_analysis import runs_2d
    n, edges, dist, deg, tau, b1 = _lattice_2d()
    store = np.load(SHELL_CACHE)
    meta, pubs = merge_runs(runs_2d())
    rows, data = {}, {}
    for m, s, x, spp in pubs:
        k = m["steps"]
        if k not in SHELL_STEPS:
            continue
        bt = k * tau * b1
        cs = _bulk_centres(dist, bt)
        r = rows.setdefault(k, {"steps": k, "bt": bt})
        if m["kind"] == "echo":
            r["echo_states"] = (s[:, cs] * x[:, cs]).mean(axis=1).reshape(-1, spp).mean(axis=1)
        else:
            L = light_cone(bt)
            for typ, want in (("d3", 3), ("d2", 2)):
                cc = [q for q in cs if deg[q] == want]
                data[(k, typ)] = dict(cc=cc, L=L, smp=np.array([per_state(s, x, dist == d, cc, spp)
                                                                for d in range(L + 1)]))

    def echo_fit(idx):
        rr = {k: {} for k in SHELL_STEPS}
        for k in SHELL_STEPS:
            e = rows[k]["echo_states"] if idx is None else rows[k]["echo_states"][idx[("e", k)]]
            rr[k]["echo"], rr[k]["echo_err"] = e.mean(), e.std(ddof=1) / np.sqrt(len(e))
        _echo_at_signal_depth(rr, list(SHELL_STEPS), "echo")
        return {k: rr[k]["echo_fit"] for k in SHELL_STEPS}, {k: rr[k]["echo_fit_err"] for k in SHELL_STEPS}

    def ref(cc, size, ki):
        sh = np.mean([store[f"c{c}_N{size}"][ki] for c in cc], axis=0)
        comp = min(int(store[f"c{c}_N{size}_complete"][0]) for c in cc)
        return sh, comp

    def cfrac(dl):
        return 1 - abs(dl.sum()) / np.abs(dl).sum()

    F0, Fe = echo_fit(None)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(boot):
        idx = {}
        for k in SHELL_STEPS:
            idx[("e", k)] = rng.integers(0, len(rows[k]["echo_states"]), len(rows[k]["echo_states"]))
            ns = data[(k, "d3")]["smp"].shape[1]
            idx[("s", k)] = rng.integers(0, ns, ns)          # one resample of states for both classes (same circuit)
        fb = echo_fit(idx)[0]
        # resampling the echo states reproduces only the sampling part of the echo error; the fit error (scatter
        # of ln F about the line in depth) is added as a common factor for all shells of a time
        reps.append((idx, {k: fb[k] * np.exp(rng.normal() * Fe[k] / F0[k]) for k in SHELL_STEPS}))
    out, summ = [], []
    for ki, k in enumerate(SHELL_STEPS):
        bt = round(k * tau * b1, 1)
        for typ in ("d3", "d2"):
            dd = data[(k, typ)]
            cc, L, smp = dd["cc"], dd["L"], dd["smp"]
            r22, c22 = ref(cc, 22, ki)
            r18, c18 = ref(cc, 18, ki)
            D, D18 = min(L, c22), min(L, c18)
            hw = smp.mean(axis=1) / F0[k]
            se_s = smp.std(axis=1, ddof=1) / np.sqrt(smp.shape[1]) / F0[k]
            se_e = np.abs(hw) * Fe[k] / F0[k]
            dl = hw[:D + 1] - r22[:D + 1]
            bs = np.array([smp[:, i[("s", k)]].mean(axis=1) / f[k] for i, f in reps])     # (boot, shells)
            bdl = bs[:, :D + 1] - r22[None, :D + 1]
            nul = bs[:, :D + 1] - hw[None, :D + 1]                                     # centred: noise only
            se_b = bdl.std(axis=0, ddof=1)
            z = dl / se_b
            rep = [q for q in (49, 38) if q in cc]
            r26 = None
            if rep and f"c{rep[0]}_N26" in store.files:
                r26 = store[f"c{rep[0]}_N26"][ki] - store[f"c{rep[0]}_N22"][ki]
            for d in range(L + 1):
                cov = d <= D
                out.append([typ, bt, d, len(cc), hw[d], se_s[d], se_e[d], se_b[d] if cov else np.nan, r22[d],
                            r18[d], r22[d] - r18[d] if d <= D18 else np.nan,
                            r26[d] if (r26 is not None and cov) else np.nan,
                            dl[d] if cov else np.nan, z[d] if cov else np.nan, int(cov)])
            row = [typ, bt, len(cc), L, D]
            for Dm in (2, 3, D):
                c_obs = cfrac(dl[:Dm + 1])
                cb = np.array([cfrac(b[:Dm + 1]) for b in bdl])
                row += [c_obs, *np.percentile(cb, [2.5, 97.5])]
            tot = dl.sum()
            sab = np.abs(dl).sum()
            row += [tot, bdl.sum(axis=1).std(ddof=1), sab, *np.percentile(np.abs(bdl).sum(axis=1), [2.5, 97.5]),
                    np.percentile(np.abs(nul).sum(axis=1), 95), np.median([cfrac(b) for b in nul]),
                    cfrac((hw[:D18 + 1] - r18[:D18 + 1])), D18, np.abs(z).max(), int(np.argmax(np.abs(z)))]
            summ.append(row)
            print(f"{typ} bt {bt}: {len(cc)} centres, L {L}, D {D} | delta " + " ".join(
                f"{v:+.3f}({e:.3f})" for v, e in zip(dl, se_b)) + f" | C_2 {row[5]:.2f} [{row[6]:.2f},{row[7]:.2f}]"
                  f" C_3 {row[8]:.2f} C_D {row[11]:.2f} [{row[12]:.2f},{row[13]:.2f}] | total {tot:+.3f}"
                  f"({row[15]:.3f}), sum|d| {sab:.3f} (noise-only 95% {row[19]:.3f}) | max|z| {row[-2]:.1f}"
                  f" at d={row[-1]}", flush=True)
    _write("shellm", ["centre_type", "bt", "shell", "centres", "hw", "se_sampling", "se_echo", "se_total_boot",
                      "ref_N22", "ref_N18", "ref_N22_minus_N18", "ref_N26_minus_N22_rep", "delta", "z", "covered"],
           out)
    _write("shellm_summary", ["centre_type", "bt", "centres", "L", "D", "C2", "C2_lo", "C2_hi", "C3", "C3_lo",
                              "C3_hi", "CD", "CD_lo", "CD_hi", "delta_tot", "delta_tot_err", "sum_abs",
                              "sum_abs_lo", "sum_abs_hi", "sum_abs_noise95", "C_noise_median", "C_N18", "D18",
                              "max_abs_z", "shell_max_z"], summ)


# ---------------------------------------------------------------------------------------------------------------
def _pair_sum(s, mask, x):
    """Per shot: sum_j sum_k s_j mask[j,k] x_k (a matrix product; same as einsum('rj,jk,rk->r'))."""
    return ((s @ mask.astype(float)) * x).sum(axis=1)


def per_state(s, x, mask, cc, spp):
    """Samples (one per random state) of (1/|cc|) sum_{c in cc} s_c sum_k mask[c,k] x_k."""
    return (_pair_sum(s[:, cc].astype(float), mask[cc], x) / len(cc)).reshape(-1, spp).mean(axis=1)


def _zne_prepare(runs, ktag, size, max_shell=2, only_bt=None, ref_steps=None):
    """Per time: echo and shell samples per random state at each noise level, and the exact near shells."""
    from .analyse_lattice import light_cone
    from .lattice import distances
    from .zne_analysis import pooled
    meta, groups = pooled(runs)
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    edges = [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    steps = sorted({k for _, k, _ in groups})
    folds = sorted({f for _, _, f in groups})
    stored = np.load("results/zne_exact_shells.npz")
    out = {}
    for k in steps:
        bt = round(k * tau * b1, 2)
        if only_bt is not None and abs(bt - only_bt) > 1e-6:
            continue
        lc = light_cone(k * tau * b1)
        ball = (dist <= lc).sum(axis=1)
        centres = [q for q in range(n) if ball[q] >= 0.85 * ball.max()]
        echo, sh, lam = {}, {}, {}
        for f in folds:
            ge, gf = groups[("echo", k, f)], groups[("fid", k, f)]
            echo[f] = (ge["s"][:, centres] * ge["x"][:, centres]).mean(axis=1).reshape(-1, ge["spp"]).mean(axis=1)
            lam[f] = gf["lambda"]
            for typ, want in (("d3", 3), ("d2", 2)):
                cc = [q for q in centres if deg[q] == want]
                for d in range(max_shell + 1):
                    sh[(typ, d, f)] = per_state(gf["s"], gf["x"], dist == d, cc, gf["spp"])
        keys = sorted({(t, d) for t, d, _ in sh})
        exact = {}
        for typ, want in (("d3", 3), ("d2", 2)):
            cc = [q for q in centres if deg[q] == want]
            ex = np.mean([stored[f"c{c}_N{size}_k{ktag}"][(ref_steps or steps).index(k)] for c in cc], axis=0)
            for d in range(max_shell + 1):
                exact[(typ, d)] = ex[d]
        out[bt] = dict(echo=echo, sh=sh, lam=lam, keys=keys, folds=folds, exact=np.array([exact[q] for q in keys]))
    return out


def _zne_estimates(p, idx_e=None, idx_s=None, methods=("lin12", "linfit", "rich", "rawexp")):
    from .zne_analysis import extrapolate
    folds, keys = p["folds"], p["keys"]
    pick = lambda a, i: a if i is None else a[i]
    F = {f: pick(p["echo"][f], None if idx_e is None else idx_e[f]).mean() for f in folds}
    lams = [p["lam"][f] for f in folds]
    res = {m: [] for m in ("echo",) + tuple(methods)}
    for q in keys:
        smp = [pick(p["sh"][q + (f,)], None if idx_s is None else idx_s[f]) for f in folds]
        raw = np.array([s.mean() for s in smp])
        err = np.array([s.std(ddof=1) / np.sqrt(len(s)) for s in smp])
        Fv = np.array([F[f] for f in folds])
        res["echo"].append(raw[0] / Fv[0])
        for m in methods:
            if m == "rich" and len(folds) < 3:
                res[m].append(np.nan)
                continue
            v, e = (raw, err) if m == "rawexp" else (raw / Fv, err / Fv)
            res[m].append(extrapolate(lams, v, e, m)[0])
    return {m: np.array(v) for m, v in res.items()}


FRACS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _subsample(p, frac, rng, base_e=None, base_s=None):
    """Index sets for a random fraction of the random states (without replacement), separately for the echo and
    signal circuits at every noise level; base_*: draw from these indices (a bootstrap resample) instead."""
    ie, is_ = {}, {}
    ns = len(p["sh"][p["keys"][0] + (p["folds"][0],)])
    for f in p["folds"]:
        pe = np.arange(len(p["echo"][f])) if base_e is None else base_e[f]
        ps = np.arange(ns) if base_s is None else base_s[f]
        ie[f] = pe if frac >= 1 else pe[rng.choice(len(pe), int(round(frac * len(pe))), replace=False)]
        is_[f] = ps if frac >= 1 else ps[rng.choice(len(ps), int(round(frac * len(ps))), replace=False)]
    return ie, is_


def _dsq_curve(p, pairs, rng, reps, base_e=None, base_s=None, methods=("lin12", "linfit", "rich", "rawexp")):
    """Mean over subsamples of D^2 = mean over shells of (estimate_a - estimate_b)^2 for each fixed pair, at every
    fraction in FRACS; all methods are evaluated on the same subsample, so their covariance is kept. Also counts
    subsamples in which a method is undefined (a shell changes sign for rawexp)."""
    d2 = {fr: {pr: [] for pr in pairs} for fr in FRACS}
    und = {fr: Counter() for fr in FRACS}
    for fr in FRACS:
        for _ in range(1 if fr >= 1 and base_e is None else (reps if fr < 1 else 1)):
            ie, is_ = _subsample(p, fr, rng, base_e, base_s)
            est = _zne_estimates(p, ie, is_, methods=methods)
            for m in methods:
                und[fr][m] += int(not np.all(np.isfinite(est[m])))
            for a, b in pairs:
                dd = est[a] - est[b]
                if np.all(np.isfinite(dd)):
                    d2[fr][(a, b)].append(float(np.mean(dd ** 2)))
    return d2, und


def _fit_dinf(fr, d2):
    """Least-squares fit D^2(f) = D_inf^2 + a/f; returns (D_inf^2, a)."""
    a, icpt = np.polyfit(1 / np.asarray(fr), np.asarray(d2), 1)
    return icpt, a


def zneboot(boot=1000, boot_reps=20, seed=20261227):
    """The bootstrap interval of D_inf^2 (all nine fractions) of `zne`, with `boot` outer resamples. Each outer
    resample draws random states with replacement, separately for the signal and the echo circuits at every noise
    level (states of all merged runs are pooled, so run membership is not preserved; the noise levels keep their own
    states), then repeats the subsampling at every fraction and the fit. Updates boot_lo/hi_Dinf2 in si_zne_dinf.csv
    and adds the number of outer resamples."""
    from .tn_baseline import low_priority
    low_priority()
    rng = np.random.default_rng(seed)
    sets = [("results/*_n149_zne6_*.npz", "4-6_b0.5", 18), ("results/*_n149_bt36_*.npz", "6_b0.6", 26)]
    meth = ["lin12", "linfit", "rich", "rawexp"]
    ci = {}
    for pat, ktag, size in sets:
        prep = _zne_prepare(sorted(glob.glob(pat)), ktag, size)
        for bt, p in prep.items():
            full = _zne_estimates(p)
            ok = [m for m in meth if np.all(np.isfinite(full[m]))]
            main = [(a, b) for i, a in enumerate(ok) for b in ok[i + 1:] if "rich" not in (a, b)]
            ns = len(p["sh"][p["keys"][0] + (p["folds"][0],)])
            bs = []
            for _ in range(boot):
                be = {f: rng.integers(0, len(p["echo"][f]), len(p["echo"][f])) for f in p["folds"]}
                bsig = {f: rng.integers(0, ns, ns) for f in p["folds"]}
                bd2, _ = _dsq_curve(p, main, rng, boot_reps, be, bsig,
                                    methods=tuple(sorted({m for pr in main for m in pr})))
                bc = [np.mean([np.mean(bd2[fr][pr]) if bd2[fr][pr] else np.nan for pr in main]) for fr in FRACS]
                okb = np.isfinite(bc)
                bs.append(_fit_dinf(np.array(FRACS)[okb], np.array(bc)[okb])[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ci[round(bt, 1)] = (lo, hi)
            print(f"bt {bt}: D_inf^2 95% interval ({boot} outer resamples) {lo:+.3e} .. {hi:+.3e}; "
                  f"D_inf {np.sqrt(max(lo, 0)):.4f} .. {np.sqrt(max(hi, 0)):.4f}", flush=True)
    rows = list(csv.DictReader(open(OUT / "si_zne_dinf.csv", encoding="utf-8")))
    for r in rows:
        r["boot_resamples"] = ""
        k = round(float(r["bt"]), 1)
        if r["fractions"] == "all nine" and k in ci:
            r["boot_lo_Dinf2"], r["boot_hi_Dinf2"] = ci[k]
            r["boot_resamples"] = boot
    with open(OUT / "si_zne_dinf.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("updated results/si_zne_dinf.csv")


def zne(boot=100, boot_reps=20, reps=100):
    """(i) RMS disagreement between extrapolation methods, and how it changes when only a fraction f of the random
    states is used (a statistical spread gives D^2 = D_inf^2 + a/f with D_inf = 0); the fit uses nine fractions, its
    uncertainty comes from a bootstrap over random states that repeats the whole subsampling and fit, and fits to
    subsets of the fractions show its sensitivity. The pairs of methods are fixed on the full data (a method that is
    undefined there is excluded at every f); subsamples in which a method of a pair is undefined are dropped for
    that pair and counted. (ii) Leave-one-run-out stability of the two tests fixed in advance (bootstrap errors,
    1000 resamples, as in the main text). (iii) Raw shell values at every noise level at bt = 3.6."""
    rng = np.random.default_rng(20261213)
    sets = [("3-level", "results/*_n149_zne6_*.npz", "4-6_b0.5", 18, {3.0: "linfit"}),
            ("3-level", "results/*_n149_bt36_*.npz", "6_b0.6", 26, {3.6: "rawexp"})]
    meth = ["lin12", "linfit", "rich", "rawexp"]
    out_d, out_u, out_f, out_l, out_raw = [], [], [], [], []
    print("RMS pairwise disagreement D between extrapolations (6 near shells), using a fraction f of the states")
    for name, pat, ktag, size, fixed in sets:
        runs = sorted(glob.glob(pat))
        prep = _zne_prepare(runs, ktag, size)
        ref_steps = sorted({int(v) for v in ktag.split("_")[0].split("-")})     # steps of the cached exact shells
        for bt, p in prep.items():
            full = _zne_estimates(p)
            ok = [m for m in meth if np.all(np.isfinite(full[m]))]
            pairs = [(a, b) for i, a in enumerate(ok) for b in ok[i + 1:]]
            main = [pr for pr in pairs if "rich" not in pr]
            rms_ex = {m: np.sqrt(np.mean((full[m] - p["exact"]) ** 2)) for m in ["echo"] + ok}
            d2, und = _dsq_curve(p, pairs, rng, reps)
            curve = []
            for fr in FRACS:
                for pr in pairs:
                    v = d2[fr][pr]
                    out_d.append([bt, fr, f"{pr[0]}-{pr[1]}", float(np.mean(v)) if v else np.nan, len(v)])
                for m in meth:
                    out_u.append([bt, fr, m, und[fr][m], reps if fr < 1 else 1])
                curve.append(np.mean([np.mean(d2[fr][pr]) for pr in main]))
            dall1 = np.sqrt(np.mean([np.mean(d2[1.0][pr]) for pr in pairs]))
            fits = {"all nine": FRACS, "0.2-0.5": FRACS[:4], "0.5-1.0": FRACS[3:], "0.2, 0.5, 1.0": (0.2, 0.5, 1.0)}
            res = {}
            for lab, frs in fits.items():
                idx = [FRACS.index(x) for x in frs]
                res[lab] = _fit_dinf(frs, [curve[i] for i in idx])
            # bootstrap: resample random states with replacement, repeat the subsampling and the fit
            bs = []
            ns = len(p["sh"][p["keys"][0] + (p["folds"][0],)])
            for _ in range(boot):
                be = {f: rng.integers(0, len(p["echo"][f]), len(p["echo"][f])) for f in p["folds"]}
                bsig = {f: rng.integers(0, ns, ns) for f in p["folds"]}
                bd2, _ = _dsq_curve(p, main, rng, boot_reps, be, bsig, methods=tuple(sorted({m for pr in main for m in pr})))
                bc = [np.mean([np.mean(bd2[fr][pr]) if bd2[fr][pr] else np.nan for pr in main]) for fr in FRACS]
                ok_b = np.isfinite(bc)
                bs.append(_fit_dinf(np.array(FRACS)[ok_b], np.array(bc)[ok_b])[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            for lab, (i2, a) in res.items():
                out_f.append([bt, lab, i2, np.sqrt(max(i2, 0.0)), a, a / curve[-1],
                              lo if lab == "all nine" else np.nan, hi if lab == "all nine" else np.nan])
            print(f"  bt {bt}: D(f) " + " ".join(f"{fr:.1f}:{np.sqrt(c):.4f}" for fr, c in zip(FRACS, curve))
                  + f"; D(1) all pairs incl. rich {dall1:.3f}")
            print("     fits D_inf^2 (D_inf): " + "; ".join(f"{lab} {i2:+.2e} ({np.sqrt(max(i2, 0)):.4f})"
                                                       for lab, (i2, a) in res.items())
                  + f"; bootstrap 95% interval of D_inf^2 (all nine) {lo:+.2e} .. {hi:+.2e}")
            print("     undefined subsamples: " + ", ".join(f"{m} " + "/".join(str(und[fr][m]) for fr in FRACS)
                                                       for m in meth if any(und[fr][m] for fr in FRACS)))
            print("     RMS vs exact: " + " ".join(f"{m} {v:.3f}" for m, v in rms_ex.items()))
            for m, v in rms_ex.items():
                out_d.append([bt, "rms_vs_exact", m, v, 1])
            if abs(bt - 3.6) < 1e-6:          # raw (not echo-divided) shells at every noise level
                for q, ex in zip(p["keys"], p["exact"]):
                    row = [q[0], q[1], ex]
                    for f in p["folds"]:
                        smp = p["sh"][q + (f,)]
                        row += [p["lam"][f], smp.mean(), smp.std(ddof=1) / np.sqrt(len(smp)),
                                p["echo"][f].mean(), p["echo"][f].std(ddof=1) / np.sqrt(len(p["echo"][f]))]
                    out_raw.append(row)
        # leave one run out (the method fixed in advance; bootstrap errors with 1000 resamples)
        for bt, m in fixed.items():
            for drop in [None] + runs:
                sub = [r for r in runs if r != drop]
                p = _zne_prepare(sub, ktag, size, only_bt=bt, ref_steps=ref_steps)[bt]
                pt = _zne_estimates(p, methods=(m,))[m]
                ns = len(p["sh"][p["keys"][0] + (p["folds"][0],)])
                bs = []
                for _ in range(1000):
                    ie = {f: rng.integers(0, len(p["echo"][f]), len(p["echo"][f])) for f in p["folds"]}
                    is_ = {f: rng.integers(0, ns, ns) for f in p["folds"]}
                    bs.append(_zne_estimates(p, ie, is_, methods=(m,))[m])
                bs = np.array(bs)
                tag = "all runs" if drop is None else "without " + Path(drop).stem.split("_")[-1]
                if not np.all(np.isfinite(pt)):
                    print(f"  LORO bt {bt} {m:7s} {tag:14s}: undefined ({int(np.sum(~np.isfinite(pt)))} shell)")
                    out_l.append([bt, m, tag, np.nan, np.nan, np.nan, int(np.sum(~np.isfinite(pt)))])
                    continue
                okb = np.all(np.isfinite(bs), axis=1)
                sd = bs[okb].std(axis=0, ddof=1)
                z = (pt - p["exact"]) / sd
                rms = np.sqrt(np.mean((pt - p["exact"]) ** 2))
                print(f"  LORO bt {bt} {m:7s} {tag:14s}: RMS {rms:.3f} chi2/pt {np.mean(z ** 2):5.2f} "
                      f"max|z| {np.abs(z).max():.1f}  pass={bool(np.mean(z ** 2) <= 2 and np.abs(z).max() <= 3)}")
                out_l.append([bt, m, tag, rms, float(np.mean(z ** 2)), float(np.abs(z).max()), 0])
    _write("zne_disagreement", ["bt", "fraction", "pair_or_method", "value", "n"], out_d)
    _write("zne_undefined", ["bt", "fraction", "method", "undefined", "subsamples"], out_u)
    _write("zne_dinf", ["bt", "fractions", "Dinf2", "Dinf", "a", "stat_share_f1", "boot_lo_Dinf2", "boot_hi_Dinf2"],
           out_f)
    _write("zne_loro", ["bt", "method", "runs", "rms", "chi2_boot", "maxz_boot", "undefined_shells"], out_l)
    _write("zne_bt36_raw", ["centre_type", "shell", "exact"] + [f"{c}_{i}" for i in range(3)
                                                               for c in ("lambda", "raw", "raw_err", "echo", "echo_err")],
           out_raw)


# ---------------------------------------------------------------------------------------------------------------
def fluoride():
    """G at b t = 0.9 for 20-spin windows of random F/H columns with fixed F count; the spread over windows gives
    the expected spread between independent 100-site columns (five windows each)."""
    from . import typicality
    from .model import B1_FLUORAPATITE as b1, make_species
    from .tn_baseline import low_priority
    low_priority()
    n, configs, out = 20, 40, []
    tau = 0.3 / b1
    hw = {1.0: (-0.020, 0.006), 0.75: (0.047, 0.006), 0.5: (0.126, 0.007), 0.25: (0.279, 0.010)}
    stats = {}
    for fr in (1.0, 0.75, 0.5, 0.25):
        vals = []
        for c in range(configs if fr < 1 else 1):
            sp = make_species(n, fr, 5000 + c)
            g, _ = typicality.fid(n, tau, [3], b1, 2, sp, vectors=1, seed=7000 + c)
            vals.append(g[0])
            out.append([fr, c, sp, g[0]])
        vals = np.array(vals)
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        stats[fr] = (vals.mean(), sd)
        print(f"F {fr:4.2f}: window mean {vals.mean():+.4f}, window SD {sd:.4f}, implied SD of a 100-site column "
              f"(5 windows) {sd / np.sqrt(5):.4f}", flush=True)
    fr = sorted(stats, reverse=True)
    for a, b in zip(fr, fr[1:]):
        gap = stats[b][0] - stats[a][0]
        col = np.hypot(stats[a][1], stats[b][1]) / np.sqrt(5)
        print(f"  {a:.2f} -> {b:.2f}: mean step {gap:+.3f}; column-to-column SD of the step {col:.3f} "
              f"({gap / col:.1f} SD); hardware step {hw[b][0] - hw[a][0]:+.3f}")
    _write("fluoride", ["fraction", "config", "species", "G_bt0.9"], out)


def fluoride100(columns=20):
    """Arrangement variability of whole 100-site F/H columns, with the site-resolved construction of the hardware
    references: G_F(bt = 0.9) = mean over the F sites j of G_j, each from a 17-site window of that column centred on
    j (cut at the column ends), for `columns` random columns per composition (fixed F count)."""
    from . import typicality
    from .model import B1_FLUORAPATITE as b1, make_species
    from .tn_baseline import low_priority
    low_priority()
    hw = {1.0: -0.020, 0.75: 0.047, 0.5: 0.126, 0.25: 0.279}
    out, stats = [], {}

    def column(sp):
        g = []
        for j in [q for q, c in enumerate(sp) if c == "F"]:
            lo = min(max(j - 8, 0), len(sp) - 17)
            g.append(typicality.fid(17, 0.3 / b1, [3], b1, 2, sp[lo:lo + 17], vectors=1, seed=3000 + j,
                                    site=j - lo, dtype=np.complex64)[0][0])
        return float(np.mean(g))

    for fr in (1.0, 0.75, 0.5, 0.25):
        vals = []
        for c in range(columns if fr < 1 else 1):
            sp = make_species(100, fr, 9000 + c)
            vals.append(column(sp))
            out.append([fr, c, vals[-1]])
        vals = np.array(vals)
        stats[fr] = (vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0)
        print(f"F {fr:4.2f}: column mean {stats[fr][0]:+.4f}, column-to-column SD {stats[fr][1]:.4f}", flush=True)
    fr = sorted(stats, reverse=True)
    for a, b in zip(fr, fr[1:]):
        gap, sd = stats[b][0] - stats[a][0], np.hypot(stats[a][1], stats[b][1])
        hstep = hw[b] - hw[a]
        print(f"  {a:.2f} -> {b:.2f}: mean step {gap:+.3f}, SD {sd:.3f} ({gap / sd:.1f} SD); hardware step "
              f"{hstep:+.3f} ({(hstep - gap) / sd:+.1f} SD from the mean)")
    _write("fluoride100", ["fraction", "column", "G_F_bt0.9"], out)


# ---------------------------------------------------------------------------------------------------------------
def sampling():
    """Var(G_hat) = V_between / M + W_within / (M r) for M random states and r shots per state: V and W from the
    hardware samples (per-state means and within-state variances), at two times of three experiments."""
    from .analyse_lattice import light_cone, merge_runs
    from .compare import load
    from .lattice import distances
    from .shell_analysis import runs_2d
    out = []

    def decompose(v, spp, label, bt):
        v = v.reshape(-1, spp)
        mu, w = v.mean(axis=1), v.var(axis=1, ddof=1).mean()
        vb = max(mu.var(ddof=1) - w / spp, 0.0)
        r_eq = w / vb if vb > 0 else np.inf          # shots per state at which both terms are equal
        print(f"  {label:28s} bt {bt:3.1f}: V_between {vb:.4f}, W_within {w:.4f}, W/V = {r_eq:6.1f} shots; "
              f"states {len(mu)}, shots/state {spp}")
        out.append([label, bt, len(mu), spp, vb, w, r_eq])

    for path, label in ((glob.glob("results/*_n100_dipolar100_range2.npz")[0], "1D dipolar chain"),
                        (glob.glob("results/*_n100_env100_PF_mine.npz")[0], "1D chain + environment")):
        meta, pubs = load(path)
        for m, s, x, spp in pubs:
            bt = m["steps"] * meta["tau"] * meta["b1"]
            if m["kind"] != "fid" or round(bt, 1) not in (0.9, 1.8, 1.2, 2.4):
                continue
            L = light_cone(bt)
            n = s.shape[1]
            idx = np.arange(n)
            mask = (np.abs(idx[:, None] - idx[None, :]) <= L).astype(float)
            v = _pair_sum(s.astype(float), mask, x) / n
            decompose(v, spp, label, bt)
    meta, pubs = merge_runs(runs_2d())
    n = meta["n"]
    dist = distances(n, [tuple(e) for e in meta["edges"]])
    for m, s, x, spp in pubs:
        bt = m["steps"] * meta["tau"] * meta["b1"]
        if m["kind"] != "fid" or round(bt, 1) not in (1.2, 2.4):
            continue
        L = light_cone(bt)
        b = (dist <= L).sum(axis=1)
        cs = [q for q in range(n) if b[q] >= 0.85 * b.max()]
        v = _pair_sum(s[:, cs].astype(float), dist[cs] <= L, x) / len(cs)
        decompose(v, spp, "2D lattice (merged)", bt)
    _write("sampling", ["experiment", "bt", "states", "shots_per_state", "V_between", "W_within",
                        "W_over_V"], out)


# ---------------------------------------------------------------------------------------------------------------
def env():
    """Environment controls computed classically: shift from 31P fields only and from neighbouring-column 19F fields
    only (20-spin chain, identical gate list); correlation of the fields on neighbouring sites; strongest P-P and
    interchain F-F couplings (time scale of bath dynamics); and an upper bound on a shift caused by the extra
    two-qubit gates of the environment circuits (from the measured echo fidelities)."""
    import subprocess
    import sys
    from .environment import environment_sites, field_matrix, GAMMA_P_OVER_F, C_AXIS
    from .model import B1_FLUORAPATITE as b1
    out = []
    for e in ("P", "F"):
        dst = OUT / f"si_env_reference_{e}.csv"
        if not dst.exists():
            subprocess.run([sys.executable, "-m", "apatite_fid.env_reference", "--environment", e, "--out", str(dst)],
                           check=True)
    ref = {e: list(csv.DictReader(open(OUT / f"si_env_reference_{e}.csv"))) for e in ("P", "F")}
    full = list(csv.DictReader(open(OUT / "env_reference.csv")))
    print(" bt   shift P+F   P only    F only    P+F - (P + F)  (standard errors from the environment averaging)")
    for i, r in enumerate(full):
        sp = float(ref["P"][i]["G_env"]) - float(ref["P"][i]["G_chain"])
        sf = float(ref["F"][i]["G_env"]) - float(ref["F"][i]["G_chain"])
        spf = float(r["G_env"]) - float(r["G_chain"])
        e = lambda rr: np.hypot(float(rr["G_env_err"]), float(rr["G_chain_err"]))
        # the interaction term P+F - P - F = G_PF - G_P - G_F + G_chain (one chain value, shared by all three files)
        ei = np.sqrt(float(r["G_env_err"]) ** 2 + float(ref["P"][i]["G_env_err"]) ** 2
                     + float(ref["F"][i]["G_env_err"]) ** 2 + float(r["G_chain_err"]) ** 2)
        print(f"{float(r['bt']):3.1f}  {spf:+.4f}({e(r):.4f})  {sp:+.4f}({e(ref['P'][i]):.4f})  "
              f"{sf:+.4f}({e(ref['F'][i]):.4f})  {spf - sp - sf:+.4f}({ei:.4f})")
        out.append(["shift", float(r["bt"]), spf, sp, sf])
        out.append(["shift_err", float(r["bt"]), e(r), e(ref["P"][i]), e(ref["F"][i])])
        out.append(["interaction", float(r["bt"]), spf - sp - sf, ei, np.nan])
    M = field_matrix(100, ("P", "F"))
    cov = M @ M.T
    cr = np.diag(cov, 1) / np.sqrt(np.diag(cov)[:-1] * np.diag(cov)[1:])
    cr2 = np.diag(cov, 2) / np.sqrt(np.diag(cov)[:-2] * np.diag(cov)[2:])
    print(f"field correlation between neighbouring F sites: {np.median(cr[10:-10]):+.2f}; next-nearest "
          f"{np.median(cr2[10:-10]):+.2f}")
    out.append(["field_correlation_nn", np.nan, float(np.median(cr[10:-10])), float(np.median(cr2[10:-10])), np.nan])
    P, F = environment_sites(3, zcells=(-3, 4))
    r1 = C_AXIS / 2

    def max_flipflop(pts, gamma_ratio2):
        best = 0.0
        for i in range(len(pts)):
            d = pts - pts[i]
            r = np.linalg.norm(d, axis=1)
            ok = r > 1e-6
            cos = d[ok, 2] / r[ok]
            b = np.abs(b1 * gamma_ratio2 * (r1 / r[ok]) ** 3 * (1 - 3 * cos ** 2) / 2)
            best = max(best, b.max())
        return best
    bpp = max_flipflop(P, GAMMA_P_OVER_F ** 2)
    print(f"strongest secular P-P coupling {bpp / b1:.3f} b1 -> flip-flop time ~ 1/b = {1e6 / bpp:.0f} us "
          f"(simulated up to 216 us)")
    out.append(["P_P_coupling_over_b1", np.nan, bpp / b1, 1e6 / bpp, np.nan])
    for name in ("env_ab", "env_ab_marrakesh"):
        rows = list(csv.DictReader(open(OUT / f"{name}.csv")))
        for r in rows:
            ga = float(r["hw_chain"])
            ratio = float(r["echo_env"]) / float(r["echo_chain"])
            bound = ga * (ratio - 1)
            out.append([f"compile_bound_{name}", float(r["bt"]), float(r["shift_hw"]), bound, ratio])
            if abs(float(r["bt"]) - 2.4) < 1e-6:
                print(f"{name}: bt 2.4 echo ratio B/A {ratio:.3f}; shift if none of the extra damping were corrected "
                      f"{bound:+.4f} (measured shift {float(r['shift_hw']):+.4f})")
    _write("env", ["quantity", "bt", "a", "b", "c"], out)


# ---------------------------------------------------------------------------------------------------------------
# 100-spin references for the 1D experiments, assembled from site-resolved signals.
#
# The hardware averages the signal over all N = 100 sites of an open chain. A chain-averaged simulation of a short
# open chain over-weights the end spins (4 of 20 sites are within two sites of an end, against 4 of 100), whose
# dynamics differ strongly from the bulk. Here G_j, the signal that starts on site j, is computed for the sites near
# an end (18-spin chain, starting site j = 0 ... 8; the far end is then beyond the light cone) and the bulk value is
# the mean over j = 5 ... 8. The 100-spin average is (2 sum_{j<=8} G_j + (N - 18) G_bulk) / N.
# F/H columns: G_j for every F site, each from a 17-site window of the actual column centred on j (cut at the
# column ends, as in the real column).
REF_CACHE = OUT / "si_refs1d_cache.npz"
N_SITE, EDGE = 18, 9


def _cache():
    return dict(np.load(REF_CACHE)) if REF_CACHE.exists() else {}


def _site_run(key, fn, budget):
    store = _cache()
    if key in store:
        return store[key], False
    if budget["left"] <= 0:
        return None, False
    import time
    t0 = time.time()
    store[key] = fn()
    np.savez(REF_CACHE, **store)
    budget["left"] -= time.time() - t0
    return store[key], True


def refs1d(seconds=540):
    """Compute (and cache) the site-resolved references; stops after `seconds` and resumes on the next call."""
    from . import typicality
    from .compare import load
    from .environment import field_matrix
    from .model import B1_FLUORAPATITE as b1
    from .tn_baseline import low_priority
    low_priority()
    budget = {"left": seconds}
    todo = 0
    # dipolar chain (b tau = 0.3, 8 steps) and chain-only A/B (b tau = 0.6, 6 steps): 3 typicality vectors per site
    for tag, bdt, nst in (("dip", 0.3, 8), ("envA", 0.6, 6)):
        for j in range(EDGE):
            for v in range(3):
                r, _ = _site_run(f"{tag}_j{j}_v{v}", lambda: typicality.fid(
                    N_SITE, bdt / b1, list(range(1, nst + 1)), b1, 2, vectors=1, seed=1000 * v + j, site=j,
                    dtype=np.complex64)[0], budget)
                todo += r is None
    # chain with environment fields: 12 environment configurations per site (one typicality vector each)
    M = field_matrix(N_SITE, ("P", "F"), b1)
    rng = np.random.default_rng(7)
    cfg = [M @ rng.choice([-1.0, 1.0], size=M.shape[1]) for _ in range(12)]
    for j in range(EDGE):
        for c in range(12):
            r, _ = _site_run(f"envB_j{j}_c{c}", lambda: typicality.fid(
                N_SITE, 0.6 / b1, list(range(1, 7)), b1, 2, vectors=1, seed=500 + 50 * c + j, site=j,
                dtype=np.complex64, fields=cfg[c])[0], budget)
            todo += r is None
    # F/H columns: every F site of the column that was run on hardware
    for path in sorted(glob.glob("results/*_n100_fluoridated*.npz")):
        meta, _ = load(path)
        sp = meta["species"]
        tag = Path(path).stem.split("_")[-1]
        for j in [q for q, c in enumerate(sp) if c == "F"]:
            lo = min(max(j - 8, 0), len(sp) - 17)
            r, _ = _site_run(f"{tag}_j{j}", lambda: typicality.fid(
                17, 0.3 / b1, list(range(1, 9)), b1, 2, sp[lo:lo + 17], vectors=1, seed=3000 + j, site=j - lo,
                dtype=np.complex64)[0], budget)
            todo += r is None
    print(f"site-resolved references: {todo} runs still to do" if todo else "site-resolved references complete")
    return todo


def _assemble(store, tag, n=100):
    """100-spin average and bulk value from site-resolved runs (keys tag_j{j}_v* or tag_j{j}_c*)."""
    g = np.array([np.mean([store[k] for k in store if k.startswith(f"{tag}_j{j}_")], axis=0) for j in range(EDGE)])
    bulk = g[5:].mean(axis=0)
    return (2 * g.sum(axis=0) + (n - 2 * EDGE) * bulk) / n, bulk, g


def compare1d():
    """Hardware against the 100-spin references: dipolar chains, F/H columns, environment A/B (all runs)."""
    from .analyse_lattice import light_cone
    from .compare import analyse, load
    from .estimators import _mean_and_error
    store = _cache()
    out = []

    def hw_series(path, kind="fid"):
        """Echo-corrected full-chain average (as in the paper) and bulk-site average (sites 10-89)."""
        import pickle
        cpath = OUT / "si_analyse_cache.pkl"
        cache = pickle.load(open(cpath, "rb")) if cpath.exists() else {}
        if path not in cache:
            cache[path] = analyse(path, light_cone="auto")
            pickle.dump(cache, open(cpath, "wb"))
        meta, rows = cache[path]
        f = {r["steps"]: (r["echo_fit"], r["echo_fit_err"]) for r in rows}
        _, pubs = load(path)
        sp = meta.get("species") or "F" * meta["n"]
        obs = np.array([q for q, c in enumerate(sp) if c == "F"])
        res = {}
        for m, s, x, spp in pubs:
            if m["kind"] != kind:
                continue
            k = m["steps"]
            L = light_cone(k * meta["tau"] * meta["b1"])
            d = np.abs(obs[:, None] - obs[None, :]) <= L
            sf, xf = s[:, obs].astype(float), x[:, obs]
            ga, ea = _mean_and_error(((sf @ d) * xf).sum(axis=1) / len(obs), spp)
            bmask = (obs >= 10) & (obs <= 89)
            gb, eb = _mean_and_error(((sf[:, bmask] @ d[bmask]) * xf).sum(axis=1) / bmask.sum(), spp)
            F, Fe = f[k]
            res[k] = dict(bt=k * meta["bdt"], all=(ga / F, abs(ga / F) * np.hypot(ea / max(abs(ga), 1e-12), Fe / F)),
                          bulk=(gb / F, abs(gb / F) * np.hypot(eb / max(abs(gb), 1e-12), Fe / F)),
                          old=next((r[c] for r in rows if r["steps"] == k for c in r if c.startswith("G_circuit_N")),
                                   np.nan), exp=next((r.get("G_experiment", np.nan) for r in rows if r["steps"] == k)))
        return res

    def stats(label, hw, ref, which="all", upto=None, ref_err=None):
        ks = [k for k in sorted(hw) if upto is None or hw[k]["bt"] <= upto + 1e-9]
        re = np.zeros(len(ref)) if ref_err is None else np.asarray(ref_err)
        z = np.array([(hw[k][which][0] - ref[k - 1]) / np.hypot(hw[k][which][1], re[k - 1]) for k in ks])
        dv = np.array([hw[k][which][0] - ref[k - 1] for k in ks])
        r = [label, which, upto or "all", float(np.mean(z ** 2)), float(np.abs(z).max()), float(np.sqrt(np.mean(dv ** 2))),
             float(np.abs(dv).max())]
        out.append(r)
        print(f"  {label:34s} {which:4s} {str(upto or 'all'):>4s}: chi2/pt {r[3]:6.2f}  max|z| {r[4]:4.1f}  RMS {r[5]:.3f}"
              f"  max|dev| {r[6]:.3f}")
        return r

    rows_ref = []
    g100, gbulk, _ = _assemble(store, "dip")
    print("Dipolar chain, b tau = 0.3: 100-spin reference vs the 20-spin chain average used before")
    for path in sorted(glob.glob("results/*_n100_dipolar100_range2*.npz")):
        hw = hw_series(path)
        name = "dipolar " + ("marrakesh" if "marrakesh" in path else "kingston")
        for k in sorted(hw):
            print(f"    bt {hw[k]['bt']:.1f}: HW {hw[k]['all'][0]:+.3f}({hw[k]['all'][1]:.3f})  N20 {hw[k]['old']:+.3f}"
                  f"  G100 {g100[k - 1]:+.3f}  | bulk HW {hw[k]['bulk'][0]:+.3f}  ref {gbulk[k - 1]:+.3f}")
            rows_ref.append([name, hw[k]["bt"], hw[k]["all"][0], hw[k]["all"][1], hw[k]["old"], g100[k - 1],
                             hw[k]["bulk"][0], hw[k]["bulk"][1], gbulk[k - 1], hw[k]["exp"]])
        old = np.array([hw[k]["old"] for k in sorted(hw)])
        stats(name + " vs N20 (as published)", hw, old)
        stats(name + " vs N20 (as published)", hw, old, upto=2.1)
        stats(name, hw, g100)
        stats(name, hw, g100, upto=2.1)
        stats(name, hw, gbulk, "bulk")
        if (OUT / "si_chain.csv").exists():       # independent 100-spin reference: 1/n extrapolation of chain averages
            gext = np.array([float(r["G_100_extrap"]) for r in csv.DictReader(open(OUT / "si_chain.csv"))])
            stats(name + " vs 1/n extrapolation", hw, gext)
            # sensitivity to the reference's own uncertainty: typicality standard error of G_100 (three vectors per
            # site), and conservatively also the difference between the two 100-spin constructions
            g = np.array([[store[f"dip_j{j}_v{v}"] for v in range(3)] for j in range(EDGE)])
            w = np.full(EDGE, 2.0)
            w[5:] += (100 - 2 * EDGE) / 4
            se100 = np.sqrt(np.sum((w[:, None] * g.std(axis=1, ddof=1) / np.sqrt(3)) ** 2, axis=0)) / 100
            stats(name + " incl. reference SE", hw, g100, ref_err=se100)
            stats(name + " incl. reference SE and construction", hw, g100, ref_err=np.hypot(se100, gext - g100))
    print("F/H columns")
    for path in sorted(glob.glob("results/*_n100_fluoridated*.npz")):
        tag = Path(path).stem.split("_")[-1]
        meta, _ = load(path)
        fs = [q for q, c in enumerate(meta["species"]) if c == "F"]
        g = np.array([store[f"{tag}_j{j}"] for j in fs])
        ref = g.mean(axis=0)
        bulk_ref = g[[i for i, j in enumerate(fs) if 10 <= j <= 89]].mean(axis=0)
        sd = g.std(axis=0, ddof=1)
        hw = hw_series(path)
        for k in sorted(hw):
            rows_ref.append([tag, hw[k]["bt"], hw[k]["all"][0], hw[k]["all"][1], hw[k]["old"], ref[k - 1],
                             hw[k]["bulk"][0], hw[k]["bulk"][1], bulk_ref[k - 1], np.nan])
        print(f"    {tag}: bt 0.9 HW {hw[3]['all'][0]:+.3f}({hw[3]['all'][1]:.3f})  old {hw[3]['old']:+.3f}  "
              f"new {ref[2]:+.3f}; site-to-site SD at bt 0.9 {sd[2]:.3f} -> column-to-column ~{sd[2] / np.sqrt(len(fs)):.3f}")
        stats(tag, hw, np.array([hw[k]["old"] for k in sorted(hw)]))
        stats(tag, hw, ref)
        stats(tag, hw, bulk_ref, "bulk")
    print("Environment A/B (b tau = 0.6)")
    gA, gAb, _ = _assemble(store, "envA")
    gB, gBb, _ = _assemble(store, "envB")
    for k in range(6):
        print(f"    bt {0.6 * (k + 1):.1f}: A {gA[k]:+.4f} (bulk {gAb[k]:+.4f})  B {gB[k]:+.4f}  shift {gB[k] - gA[k]:+.4f}"
              f" (bulk {gBb[k] - gAb[k]:+.4f})")
        out.append(["env_reference", f"{0.6 * (k + 1):.1f}", "", gA[k], gB[k], gB[k] - gA[k]])
    pairs = [("A kingston", "*_env100_none_collab3.npz"), ("B kingston", "*_env100_PF_mine.npz"),
             ("A marrakesh", "*_env100m_none_collab4.npz"), ("B marrakesh", "*_env100m_PF_collab.npz"),
             # control run of 2026-12-15 (ibm_kingston, same qubits, seed and states as A/B kingston): C is the
             # environment circuit with every field bound to zero, run beside same-day repeats of A and B
             ("A kingston (same day)", "*_env100_none_C.npz"), ("B kingston (same day)", "*_env100_PF_C.npz"),
             ("C kingston (fields 0)", "*_env100_zero_C.npz")]
    hwe = {}
    for label, pat in pairs:
        f = glob.glob("results/" + pat)
        if not f:
            continue
        with np.load(f[0]) as dd:
            if json.loads(str(dd["meta"])).get("status") not in (None, "done"):
                print(f"    {label}: not retrieved yet")
                continue
        hwe[label] = hw_series(f[0])
        pub = list(csv.DictReader(open(OUT / "env_reference.csv")))       # published 20-spin references
        for k in hwe[label]:
            hwe[label][k]["old"] = float(pub[k - 1]["G_env" if label.startswith("B") else "G_chain"])
        ref = gB if label.startswith("B") else gA
        stats(label, hwe[label], ref)
        for k in sorted(hwe[label]):
            rows_ref.append([label, hwe[label][k]["bt"], hwe[label][k]["all"][0], hwe[label][k]["all"][1],
                             hwe[label][k]["old"], ref[k - 1], hwe[label][k]["bulk"][0], hwe[label][k]["bulk"][1],
                             (gBb if label.startswith("B") else gAb)[k - 1], hwe[label][k]["exp"]])
    from .model import B1_FLUORAPATITE
    meta_b1_us = B1_FLUORAPATITE * 1e-6          # bt / (b1 in 1/us) = t in us
    ctrl = []                                     # per-time differences of runs on identical qubits
    for a, b, lab, physical in (
            ("A kingston", "B kingston", "shift kingston", True),
            ("A marrakesh", "B marrakesh", "shift marrakesh", True),
            ("A kingston (same day)", "B kingston (same day)", "shift kingston, same day", True),
            ("C kingston (fields 0)", "B kingston (same day)", "shift kingston, B - C (same compilation)", True),
            ("A kingston (same day)", "C kingston (fields 0)", "compilation control, C - A (exact 0)", False)):
        if a in hwe and b in hwe:
            ks = sorted(hwe[a])
            sh = np.array([hwe[b][k]["all"][0] - hwe[a][k]["all"][0] for k in ks])
            se = np.array([np.hypot(hwe[b][k]["all"][1], hwe[a][k]["all"][1]) for k in ks])
            ex = gB[:len(ks)] - gA[:len(ks)] if physical else np.zeros(len(ks))
            z = (sh - ex) / se
            print(f"  {lab:40s}: chi2/pt {np.mean(z ** 2):.2f} max|z| {np.abs(z).max():.1f}; at 144 us "
                  f"{sh[3]:+.3f} +/- {se[3]:.3f} (exact {ex[3]:+.3f})")
            out.append([lab, "shift", "all", float(np.mean(z ** 2)), float(np.abs(z).max()), float(sh[3]), float(se[3]),
                        float(ex[3])])
            for i, k in enumerate(ks):
                ctrl.append([lab, hwe[a][k]["bt"], hwe[a][k]["bt"] / meta_b1_us, sh[i], se[i], ex[i]])
    if ctrl:
        _write("control", ["comparison", "bt", "t_us", "hw", "hw_err", "exact"], ctrl)
    _write("compare1d", ["comparison", "observable", "upto_bt", "chi2", "maxz", "rms", "extra1", "extra2"], out)
    _write("refs1d", ["run", "bt", "hw_all", "hw_all_err", "ref_N20_published", "ref_100", "hw_bulk", "hw_bulk_err",
                      "ref_bulk", "experiment"], rows_ref)


# ---------------------------------------------------------------------------------------------------------------
def ring(n=16, vectors=2):
    """Continuous-time FID of a periodic n-spin 19F ring (no end spins) by dynamical typicality, for coupling range
    1, 2 and all pairs, and its RMS deviation from the 1973 measurement (Methods, Hamiltonian and couplings)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import expm_multiply
    from .model import B1_FLUORAPATITE as b1
    exp = np.loadtxt("data/experimental/fluorapatite_fid_engelsberg1973.csv", delimiter=",",
                     skiprows=3)   # two comment lines and the header
    t_us = exp[:, 0]
    dim = 2 ** n
    idx = np.arange(dim)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)
    z = 1 - 2 * bits

    def ham(max_range):
        diag = np.zeros(dim)
        rows, cols, vals = [], [], []
        for i in range(n):
            for d in range(1, min(max_range, n // 2) + 1):
                if d == n // 2 and i >= n // 2:          # the antipodal pair once
                    continue
                j, b = (i + d) % n, b1 / d ** 3
                diag += (b / 2) * z[:, i] * z[:, j]
                s = idx[bits[:, i] != bits[:, j]]
                rows.append(s ^ ((1 << i) | (1 << j))); cols.append(s); vals.append(np.full(len(s), -b / 2))
        rows.append(idx); cols.append(idx); vals.append(diag)
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(dim, dim)).tocsr()

    def sx(v):
        out = np.zeros_like(v)
        for j in range(n):
            out += v[idx ^ (1 << j)]
        return out

    rng = np.random.default_rng(3)
    tt = t_us * 1e-6
    curves = {}
    for r in (1, 2, n // 2):
        h, gs = ham(r), []
        for _ in range(vectors):
            psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            psi /= np.linalg.norm(psi)
            a = expm_multiply(-1j * h, sx(psi), start=tt[0], stop=tt[-1], num=len(tt), endpoint=True)
            b = expm_multiply(-1j * h, psi, start=tt[0], stop=tt[-1], num=len(tt), endpoint=True)
            gs.append([np.vdot(sx(b[k]), a[k]).real / n for k in range(len(tt))])
        curves[r] = np.mean(gs, axis=0)
        rms = np.sqrt(np.mean((curves[r] - exp[:, 1]) ** 2))
        print(f"ring of {n}, coupling range {r}: RMS deviation from experiment (0-{t_us[-1]:.0f} us) {rms:.3f}")
    g = curves[n // 2]
    k0 = int(np.argmax(g < 0))
    print(f"all pairs: zero crossing {t_us[k0 - 1]:.0f}-{t_us[k0]:.0f} us, minimum at "
          f"{t_us[np.argmin(np.where(t_us < 120, g, np.inf))]:.0f} us")
    _write("ring", ["t_us", "G_experiment", "G_ring_range1", "G_ring_range2", "G_ring_all"],
           [[t, e, *(curves[r][k] for r in curves)] for k, (t, e) in enumerate(exp)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["flipflop", "chain", "refunc", "cone", "shells", "shellerr", "zne", "fluoride",
                                     "sampling", "env", "refs1d", "compare1d", "ring", "shellrefs", "trotter", "fluoride100", "shellstat", "zneboot"])
    p.add_argument("--seconds", type=int, default=540, help="refs1d: time budget per call")
    a = p.parse_args()
    if a.check == "refs1d":
        refs1d(a.seconds)
    else:
        globals()[a.check]()


if __name__ == "__main__":
    main()
