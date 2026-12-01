"""Analyse saved runs and compare them with exact theory and with real experiments.

  python -m apatite_fid.compare results/<run>.npz [more runs] [--light-cone 8] [--plot]

Time is handled in dimensionless form b*t (b = coupling used in the run), so runs made
with any coupling value compare correctly. Physical time uses the first-principles
fluorapatite coupling (model.B1_FLUORAPATITE).

Columns produced (when the data exist):
  dipolar runs ("fid" + "echo"):
    G_raw, G_corr          hardware signal, raw and divided by the echo calibration
    G_trotter              exact noiseless output of the same circuit (N <= 14)
    G_exact_N<k>           exact continuous-time chain of k spins
    G_experiment           Engelsberg et al. 1973 measurement (data/experimental)
  flip-flop runs ("xx" + "xx_echo"):
    C_xx, C_xx_corr        local autocorrelation (exact check at any N: C_xx_exact)
    S_raw, S_corr          staggered signal = the multi-pulse NMR observable
    S_exact                exact free-fermion value for the same circuit
    S_J0                   continuous long-chain formula J0(2bt)
    S_experiment(_spread)  arXiv:1910.10574 measurement, mean and spread of its 5 runs
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import j0

from . import typicality
from .estimators import (autocorrelation, corrected, echo_fidelity, fid_estimate, staggered_signal,
                         to_spin_order)
from .exact_chain import exact_fid, trotter_fid
from .free_fermion import xx_autocorrelation, xy_staggered
from .model import B1_FLUORAPATITE, observed_sites

DATA = Path(__file__).resolve().parent.parent / "data" / "experimental"
D_MULTIPULSE = 15.5e3  # s^-1, coupling fitted in arXiv:1910.10574 (sets that experiment's time scale)


def load(path):
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    if meta.get("status") != "done":
        raise SystemExit(f"{path}: job not finished yet; run run_experiment --retrieve {path}")
    pubs = []
    for i, m in enumerate(meta["pubs"]):
        s, x = data[f"s_{i}"].astype(int), data[f"x_{i}"].astype(int)
        if len(x) != len(s):  # older files stored one sign row per state
            s = np.repeat(s, len(x) // len(s), axis=0)
        if "order" in m:      # swap-network circuits end with permuted qubits
            x = to_spin_order(x, m["order"])
        pubs.append((m, s, x, len(x) // meta["states"]))
    return meta, pubs


def _read_csv(f):
    """Numeric rows of a CSV with '#' comment lines and one header line."""
    lines = [l for l in Path(f).read_text().splitlines() if l and not l.startswith("#")]
    return np.array([[float(v) for v in l.split(",")] for l in lines[1:]])


def experiment_engelsberg(t_us):
    f = DATA / "fluorapatite_fid_engelsberg1973.csv"
    if not f.exists():
        return None
    d = _read_csv(f)
    return np.where(t_us <= d[-1, 0], np.interp(t_us, d[:, 0], d[:, 1]), np.nan)


def experiment_multipulse(bt):
    """Mean and spread of the 5 measured runs at time t = bt / D."""
    f = DATA / "fluorapatite_multipulse_1910.10574.csv"
    if not f.exists():
        return None, None
    d = _read_csv(f)
    t_us = np.asarray(bt) / D_MULTIPULSE * 1e6
    curves = []
    for tau in np.unique(d[:, 0]):
        sel = d[d[:, 0] == tau]
        # the measured series starts after one cycle; G(0) = 1 by normalisation
        tt, gg = np.r_[0.0, sel[:, 1]], np.r_[1.0, sel[:, 2]]
        curves.append(np.where(t_us <= tt[-1], np.interp(t_us, tt, gg), np.nan))
    curves = np.array(curves)
    return np.nanmean(curves, axis=0), np.nanstd(curves, axis=0, ddof=1)


def _site_profiles(pubs):
    """Per-qubit echo fidelity relative to the mean, for each echo time point.

    Used for site-resolved correction: measured spins on noisier qubits are scaled up by
    1 / (their fidelity relative to the average) before the global echo correction.
    """
    prof = {}
    for m, s, x, _ in pubs:
        if m["kind"] in ("echo", "xx_echo"):
            f = np.clip((s * x).mean(axis=0), 0.05, None)
            prof[(m["kind"], m["steps"])] = f / f.mean()
    return prof


def analyse(path, light_cone=None, n_ref=12, n_typ=20, site_echo=False):
    meta, pubs = load(path)
    n, tau, b1 = meta["n"], meta["tau"], meta["b1"]
    species = meta.get("species")
    obs = observed_sites(species, n)
    rows = {}
    prof = _site_profiles(pubs) if site_echo else {}
    for m, s, x, spp in pubs:
        echo_kind = {"fid": "echo", "xx": "xx_echo"}.get(m["kind"])
        if site_echo and (echo_kind, m["steps"]) in prof:
            x = x / prof[(echo_kind, m["steps"])]
        k = m["steps"]
        bt_k = k * tau * b1
        row = rows.setdefault(k, {"steps": k, "bt": bt_k})
        lc = light_cone
        if light_cone == "auto":
            # correlations spread at most ~1 site per unit of b*t (flip-flop chain); 50% margin + 2
            lc = int(np.ceil(1.5 * bt_k)) + 2
            row["light_cone"] = lc
        if m["kind"] == "fid":
            row["G_raw"], row["G_raw_err"] = fid_estimate(s, x, lc, spp, obs)
        elif m["kind"] == "echo":
            row["echo"], row["echo_err"] = echo_fidelity(s, x, spp, obs)
        elif m["kind"] == "xx_echo":
            row["xx_echo"], row["xx_echo_err"] = echo_fidelity(s, x, spp)
        else:
            row["C_xx"], row["C_xx_err"] = autocorrelation(s, x, spp)
            row["S_raw"], row["S_raw_err"] = staggered_signal(s, x, spp, lc)

    steps = sorted(rows)
    bt = np.array([rows[k]["bt"] for k in steps])
    t_us = bt / B1_FLUORAPATITE * 1e6
    for k, t in zip(steps, t_us):
        rows[k]["t_us"] = t

    if any("G_raw" in rows[k] for k in steps):
        mixed = species is not None and "H" in species
        if n <= 14 and meta["max_range"] == 1 and not mixed:
            for k, g in zip(steps, trotter_fid(n, tau, steps, b1, max_range=1)):
                rows[k]["G_trotter"] = g
        else:
            # same gate schedule on n_typ-spin pieces of the chain (exact circuit, typicality).
            # Mixed chains: average over consecutive windows of the actual F/H column, weighted
            # by their number of F spins, so the reference describes the same column.
            m_typ = min(n, n_typ)
            windows = [species[i:i + m_typ] for i in range(0, n - m_typ + 1, m_typ)] if mixed else [None]
            gs, ws = [], []
            for sp in windows:
                g, _ = typicality.fid(m_typ, tau, steps, b1, meta["max_range"], sp, vectors=2 if not mixed else 1)
                gs.append(g)
                ws.append(sp.count("F") if sp else 1)
            gs, ws = np.array(gs), np.array(ws, dtype=float)
            g = (gs * ws[:, None]).sum(axis=0) / ws.sum()
            e = gs.std(axis=0, ddof=1) / np.sqrt(len(gs)) if len(gs) > 1 else np.zeros(len(steps))
            for k, gi, ei in zip(steps, g, e):
                rows[k][f"G_circuit_N{m_typ}"], rows[k][f"G_circuit_N{m_typ}_err"] = gi, ei
        if not mixed:
            ref_n = min(n, n_ref)
            for k, g in zip(steps, exact_fid(ref_n, bt / b1, b1, max_range=meta["max_range"])):
                rows[k][f"G_exact_N{ref_n}"] = g
        exp = experiment_engelsberg(t_us) if not mixed else None  # measured on pure fluorapatite only
        if exp is not None:
            for k, g in zip(steps, exp):
                if np.isfinite(g):
                    rows[k]["G_experiment"] = g

    if any("C_xx" in rows[k] for k in steps):
        for k, c, sv in zip(steps, xx_autocorrelation(n, tau, steps, b1), xy_staggered(n, tau, steps, b1)):
            rows[k]["C_xx_exact"], rows[k]["S_exact"] = c, sv
        for k, x in zip(steps, bt):
            rows[k]["S_J0"] = j0(2 * x)
        mean, spread = experiment_multipulse(bt)
        if mean is not None:
            for k, g, e in zip(steps, mean, spread):
                if np.isfinite(g):
                    rows[k]["S_experiment"], rows[k]["S_experiment_spread"] = g, e

    for key in ("echo", "xx_echo"):
        _echo_at_signal_depth(rows, steps, key)
    for k in steps:
        r = rows[k]
        if "G_raw" in r and "echo_fit" in r:
            r["G_corr"], r["G_corr_err"] = corrected(r["G_raw"], r["G_raw_err"], r["echo_fit"], r["echo_fit_err"])
        if "C_xx" in r and "xx_echo_fit" in r:
            r["C_xx_corr"], r["C_xx_corr_err"] = corrected(r["C_xx"], r["C_xx_err"], r["xx_echo_fit"], r["xx_echo_fit_err"])
            r["S_corr"], r["S_corr_err"] = corrected(r["S_raw"], r["S_raw_err"], r["xx_echo_fit"], r["xx_echo_fit_err"])
    return meta, [rows[k] for k in steps]


def _echo_at_signal_depth(rows, steps, key):
    """Echo fidelity at the signal circuit's own depth.

    The echo for k steps runs 2*ceil(k/2) steps (forward + back), one more than the signal
    circuit when k is odd. Fit log(echo) = a + c * steps_run over all echo points and read
    it at k steps. For even k this equals the measured value up to the fit; the measured
    echoes come in equal pairs (k, k+1), which confirms the depth dependence.
    """
    pts = [(2 * ((k + 1) // 2), rows[k][key], rows[k][key + "_err"]) for k in steps if key in rows[k]]
    if not pts:
        return
    if len(pts) < 2:
        for k in steps:
            if key in rows[k]:
                rows[k][key + "_fit"], rows[k][key + "_fit_err"] = rows[k][key], rows[k][key + "_err"]
        return
    depth, val, err = map(np.array, zip(*pts))
    w = (val / err) ** 2                      # weights for log(val)
    a, c = np.polynomial.polynomial.polyfit(depth, np.log(val), 1, w=np.sqrt(w))
    resid = np.log(val) - (a + c * depth)
    rel = max(np.sqrt(np.sum(resid ** 2) / max(len(pts) - 2, 1)), float(np.min(err / val)))
    for k in steps:
        if key in rows[k]:
            fit = np.exp(a + c * k)
            rows[k][key + "_fit"], rows[k][key + "_fit_err"] = fit, fit * rel


def _columns(table):
    cols = []
    for r in table:
        cols += [c for c in r if c not in cols]
    return cols


def print_table(meta, table):
    cols = [c for c in _columns(table) if c != "steps"]
    print(f"\n{meta['backend']}  n={meta['n']}  states={meta['states']}  account={meta['account_label']}")
    print(" ".join(f"{c:>12.12s}" for c in cols))
    for r in table:
        print(" ".join(f"{r[c]:12.4f}" if c in r else f"{'':>12s}" for c in cols))


def save_csv(path, table):
    cols = _columns(table)
    out = Path(path).with_suffix(".csv")
    with open(out, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in table:
            f.write(",".join(f"{r[c]:.6g}" if c in r else "" for c in cols) + "\n")
    print(f"saved {out}")


def plot(path, meta, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def col(key):
        return np.array([r.get(key, np.nan) for r in table])

    bt = col("bt")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if "G_raw" in table[-1]:
        ref = next((c for c in _columns(table) if c.startswith("G_exact")), None)
        if ref:
            ax.plot(bt, col(ref), "k:", label=f"exact chain ({ref.split('_N')[1]} spins)")
        if "G_trotter" in table[-1]:
            ax.plot(bt, col("G_trotter"), "k-", lw=1, label="exact circuit (noiseless)")
        circ = next((c for c in _columns(table) if c.startswith("G_circuit_N") and not c.endswith("err")), None)
        if circ:
            ax.plot(bt, col(circ), "k-", lw=1, label=f"exact circuit, {circ.split('_N')[1]} spins")
        if "G_experiment" in _columns(table):
            ax.plot(bt, col("G_experiment"), "r^", ms=6, label="experiment (Engelsberg 1973)")
        ax.errorbar(bt, col("G_raw"), col("G_raw_err"), fmt="o", ms=4, capsize=2, alpha=0.6, label="hardware raw")
        if "G_corr" in table[-1]:
            ax.errorbar(bt, col("G_corr"), col("G_corr_err"), fmt="s", ms=4, capsize=2, label="hardware corrected")
        ax.set_ylabel("dipolar FID  G(t)")
    else:
        fine = np.linspace(0, bt.max(), 300)
        ax.plot(fine, j0(2 * fine), "k:", label="J0(2bt), long chain")
        ax.plot(bt, col("S_exact"), "k-", lw=1, label="exact circuit (noiseless)")
        if "S_experiment" in _columns(table):
            ax.errorbar(bt, col("S_experiment"), col("S_experiment_spread"), fmt="r^", ms=6, capsize=2,
                        label="experiment (arXiv:1910.10574)")
        ax.errorbar(bt, col("S_raw"), col("S_raw_err"), fmt="o", ms=4, capsize=2, alpha=0.6, label="hardware raw")
        if "S_corr" in table[-1]:
            ax.errorbar(bt, col("S_corr"), col("S_corr_err"), fmt="s", ms=4, capsize=2, label="hardware corrected")
        ax.set_ylabel("multi-pulse signal")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("dimensionless time  b·t")
    ax.set_title(f"{meta['backend']}, {meta['n']} qubits")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--light-cone", default=None,
                   help="max |j-k| kept in the estimator: an integer, or 'auto' (grows with time)")
    p.add_argument("--n-ref", type=int, default=12)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    lc = args.light_cone
    lc = int(lc) if lc not in (None, "auto") else lc
    for run in args.runs:
        meta, table = analyse(run, lc, args.n_ref)
        print_table(meta, table)
        save_csv(run, table)
        if args.plot:
            plot(run, meta, table)


if __name__ == "__main__":
    main()
