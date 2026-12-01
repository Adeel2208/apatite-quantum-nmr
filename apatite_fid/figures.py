"""Paper figures and agreement statistics, regenerated from saved data only.

  python -m apatite_fid.figures

Writes figures/fig1_model_vs_experiment.png, fig2_xy100_multipulse.png,
fig3_dipolar100_vs_1973.png, fig4_fluoridation.png and figures/summary.csv.
"""
import glob
from pathlib import Path

import numpy as np

from .compare import _read_csv, analyse, experiment_multipulse
from .exact_chain import exact_fid
from .model import B1_FLUORAPATITE

OUT = Path("figures")
DATA = Path("data/experimental")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def col(table, key):
    return np.array([r.get(key, np.nan) for r in table])


def agreement(table, value, err, ref):
    v, e, r = col(table, value), col(table, err), col(table, ref)
    ok = np.isfinite(v) & np.isfinite(r) & (e > 0)
    z = (v[ok] - r[ok]) / e[ok]
    return {"points": int(ok.sum()), "chi2_per_point": float(np.mean(z ** 2)),
            "max_abs_z": float(np.max(np.abs(z))), "rms_diff": float(np.sqrt(np.mean((v[ok] - r[ok]) ** 2)))}


def fig1(plt):
    exp = _read_csv(DATA / "fluorapatite_fid_engelsberg1973.csv")
    t = np.linspace(0, 216e-6, 109)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(exp[:, 0], exp[:, 1], "o", ms=3, color="tab:red", label="experiment (Engelsberg et al. 1973)")
    for rng, style, lab in ((1, "--", "chain, nearest neighbours"), (2, "-", "chain, + next-nearest"),
                            (12, ":", "chain, all couplings")):
        ax.plot(t * 1e6, exact_fid(12, t, B1_FLUORAPATITE, max_range=rng), style, color="k", lw=1, label=f"exact {lab}")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlabel("time (µs)")
    ax.set_ylabel("¹⁹F FID")
    ax.set_title("Fluorapatite FID: first-principles chain model (no fitted parameters)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_model_vs_experiment.png", dpi=200)


def fig2(plt, run):
    meta, tab = analyse(run, "auto")
    bt = col(tab, "bt")
    fine = np.linspace(0, bt.max() + 0.3, 400)
    from scipy.special import j0
    raw = _read_csv(DATA / "fluorapatite_multipulse_1910.10574.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(raw[:, 1] * 1e-6 * 15.5e3, raw[:, 2], ".", ms=2, color="tab:red", alpha=0.35,
            label="experiment, 5 runs (arXiv:1910.10574)")
    ax.plot(fine, j0(2 * fine), ":", color="k", lw=1, label="J₀(2bt), infinite chain")
    ax.plot(bt, col(tab, "S_exact"), "k-", lw=1, label="exact 100-spin circuit")
    ax.errorbar(bt, col(tab, "S_raw"), col(tab, "S_raw_err"), fmt="o", ms=3, capsize=2, alpha=0.5, label="IBM hardware, raw")
    ax.errorbar(bt, col(tab, "S_corr"), col(tab, "S_corr_err"), fmt="s", ms=4, capsize=2, label="IBM hardware, echo-corrected")
    ax.set_xlim(0, bt.max() + 0.3)
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlabel("dimensionless time  b·t  (experiment: D·t)")
    ax.set_ylabel("multi-pulse signal")
    ax.set_title(f"100-qubit flip-flop chain ({meta['backend']})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_xy100_multipulse.png", dpi=200)
    return meta, tab


def fig3(plt, runs):
    exp = _read_csv(DATA / "fluorapatite_fid_engelsberg1973.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(exp[:, 0], exp[:, 1], "o", ms=3, color="tab:red", alpha=0.6, label="experiment (Engelsberg et al. 1973)")
    out = []
    for i, run in enumerate(runs):
        meta, tab = analyse(run, "auto")
        t = col(tab, "t_us")
        if i == 0:
            ref = next(c for c in tab[0] if c.startswith("G_circuit_N") and not c.endswith("err"))
            ax.plot(t, col(tab, ref), "k-", lw=1, label=f"exact circuit ({ref.split('_N')[1]} spins)")
        ax.errorbar(t, col(tab, "G_corr"), col(tab, "G_corr_err"), fmt="sD"[i % 2], ms=4, capsize=2,
                    label=f"IBM {meta['backend']}, 100 qubits, corrected")
        out.append((meta, tab))
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlabel("time (µs)")
    ax.set_ylabel("¹⁹F FID")
    ax.set_title("100-qubit dipolar chain with next-nearest couplings")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_dipolar100_vs_1973.png", dpi=200)
    return out


def fig4(plt, runs):
    """Hardware 19F signal for 100-site columns at several fluoride fractions vs exact theory."""
    colors = {1.0: "tab:blue", 0.75: "tab:orange", 0.5: "tab:green", 0.25: "tab:red"}
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    out = []
    for run in runs:
        meta, tab = analyse(run, "auto")
        fr = meta.get("fluoride_fraction", 1.0) or 1.0
        c = colors.get(fr, "k")
        ref = next(cn for cn in tab[0] if cn.startswith("G_circuit_N") and not cn.endswith("err"))
        bt = col(tab, "bt")
        ax.plot(np.r_[0, bt], np.r_[1, col(tab, ref)], "-", color=c, lw=1)
        ax.errorbar(bt, col(tab, "G_corr"), col(tab, "G_corr_err"), fmt="s", ms=4, capsize=2, color=c,
                    label=f"{fr:.0%} F: IBM hardware (squares), exact same column (line)")
        out.append((meta, tab, ref))
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlabel("dimensionless time  b·t")
    ax.set_ylabel("¹⁹F signal")
    ax.set_title("Fluoridated apatite columns on 100 qubits: signal vs fluoride content")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_fluoridation.png", dpi=200)
    return out


def fig6(plt, runs):
    """Same 100-qubit circuit, three compilations: deviation from the exact solution."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    out = []
    for (label, run), m in zip(runs, "osD"):
        meta, tab = analyse(run, "auto")
        bt, ex = col(tab, "bt"), col(tab, "S_exact")
        axes[0].errorbar(bt, col(tab, "S_raw") - ex, col(tab, "S_raw_err"), fmt=m, ms=4, capsize=2, label=label)
        axes[1].errorbar(bt, col(tab, "S_corr") - ex, col(tab, "S_corr_err"), fmt=m, ms=4, capsize=2, label=label)
        out.append((label, meta, tab))
    for ax, title in zip(axes, ("raw hardware", "after echo correction")):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("b·t")
    axes[0].set_ylabel("hardware − exact")
    axes[0].legend(fontsize=6.5)
    fig.suptitle("Hardware optimisation on ibm_kingston (100-qubit flip-flop chain, same qubits)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_hardware_optimisation.png", dpi=200)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    plt = _plt()
    rows = []
    fig1(plt)
    xy = sorted(glob.glob("results/*xy100_multipulse.npz"))
    if xy:
        meta, tab = fig2(plt, xy[-1])
        rows.append(("xy100 vs exact circuit", meta["backend"], agreement(tab, "S_corr", "S_corr_err", "S_exact")))
        rows.append(("xy100 raw vs exact circuit", meta["backend"], agreement(tab, "S_raw", "S_raw_err", "S_exact")))
    dip = sorted(glob.glob("results/*dipolar100_range2*.npz"))
    if dip:
        for meta, tab in fig3(plt, dip):
            ref = next(c for c in tab[0] if c.startswith("G_circuit_N") and not c.endswith("err"))
            rows.append(("dipolar100 range-2 vs exact circuit", meta["backend"], agreement(tab, "G_corr", "G_corr_err", ref)))
    pure = sorted(glob.glob("results/*ibm_kingston_n100_dipolar100_range2.npz"))
    flu = pure + sorted(glob.glob("results/*fluoridated75.npz")) + sorted(glob.glob("results/*fluoridated50.npz")) \
        + sorted(glob.glob("results/*fluoridated25.npz"))
    for meta, tab, ref in fig4(plt, flu):
        fr = meta.get("fluoride_fraction", 1.0) or 1.0
        rows.append((f"column {fr:.0%} F vs exact circuit", meta["backend"], agreement(tab, "G_corr", "G_corr_err", ref)))
    opt = [("CZ + gate twirling", "results/20261127-131829_ibm_kingston_n100_xy100_multipulse.npz")]
    opt += [(lab, p[0]) for lab, p in (("CZ, no gate twirling", glob.glob("results/*xy100_cz_nogatetwirl.npz")),
                                       ("fractional RZZ, no gate twirling", glob.glob("results/*xy100_fractional_nogatetwirl.npz"))) if p]
    if len(opt) == 3:
        for label, meta, tab in fig6(plt, opt):
            rows.append((f"xy100 [{label}] corrected", meta["backend"], agreement(tab, "S_corr", "S_corr_err", "S_exact")))
            rows.append((f"xy100 [{label}] raw", meta["backend"], agreement(tab, "S_raw", "S_raw_err", "S_exact")))

    with open(OUT / "summary.csv", "w") as f:
        f.write("comparison,backend,points,chi2_per_point,max_abs_z,rms_diff\n")
        for name, backend, a in rows:
            f.write(f"{name},{backend},{a['points']},{a['chi2_per_point']:.2f},{a['max_abs_z']:.2f},{a['rms_diff']:.4f}\n")
            print(f"{name:40s} {backend:14s} points={a['points']}  chi2/point={a['chi2_per_point']:.2f}  "
                  f"max|z|={a['max_abs_z']:.2f}  rms={a['rms_diff']:.4f}")
    print(f"figures written to {OUT}/")


if __name__ == "__main__":
    main()
