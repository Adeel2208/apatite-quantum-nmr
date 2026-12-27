"""Figures of the Supplementary Information (Figs. S1-S3), from the review-check outputs in results/.

  python scripts/paper/make_si_figures.py          (run from the project root after the si_checks commands)
Writes figures/paper/figS1_chain.pdf, figS2_shells.pdf, figS3_zne.pdf (and .png previews).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
from make_paper_figures import BLUE, GREY, ORANGE, VERM, GREEN, W2, csv, label, plt, save  # noqa: E402

R = ROOT / "results"


def figS1():
    """Chain-averaged signal against 1/N, its linear extrapolation and the site-resolved 100-spin value."""
    ch = csv(R / "si_chain.csv")
    rf = csv(R / "si_refs1d.csv")
    site = {round(b, 1): v for b, v, r in zip(rf["bt"], rf["ref_100"], rf["run"]) if r == "dipolar kingston"}
    sizes = np.array([16, 18, 20, 22])
    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.9), gridspec_kw=dict(wspace=0.45))
    for ax, bt in zip(axs, (0.6, 0.9, 1.5, 1.8)):
        i = int(np.argmin(np.abs(ch["bt"] - bt)))
        g = np.array([ch[f"G_N{n}"][i] for n in sizes])
        x = 1 / sizes
        c = np.polyfit(x, g, 1)
        xx = np.linspace(0, 1 / 15, 50)
        ax.plot(xx, np.polyval(c, xx), "-", color="0.6", lw=0.8)
        ax.plot(x, g, "o", color=BLUE, ms=3.5, label="chain average")
        ax.plot([0.01], [ch["G_100_extrap"][i]], "s", mfc="none", color="k", ms=4, label="$1/n$ extrapolation")
        ax.plot([0.01], [site[round(bt, 1)]], "*", color=VERM, ms=6, label="site-resolved")
        ax.set_xlabel("$1/N$"); ax.set_title(f"$bt$ = {bt}", fontsize=7.5)
        ax.set_xlim(0, 0.068)
        if bt == 0.6:
            ax.set_ylabel("chain-averaged $G$")
            ax.legend(fontsize=5.6, loc="upper left", handlelength=1, borderaxespad=0.1)
    save(fig, "figS1_chain")


def figS2():
    """Signed shell residuals against centre-matched references, both classes of bulk centres, three times."""
    sh = csv(R / "si_shellm.csv")
    sm = csv(R / "si_shellm_summary.csv")
    typ_ = sh["centre_type"].astype(str)
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.5))
    for r, (typ, col) in enumerate((("d3", BLUE), ("d2", VERM))):
        for c, bt in enumerate((1.8, 2.4, 3.0)):
            ax = axs[r, c]
            sel = (typ_ == typ) & np.isclose(sh["bt"], bt) & (sh["covered"] == 1)
            d = sh["shell"][sel].astype(int)
            dl, er = sh["delta"][sel], sh["se_total_boot"][sel]
            dref = np.nan_to_num(np.abs(sh["ref_N22_minus_N18"][sel]))
            k = int(np.flatnonzero((sm["centre_type"].astype(str) == typ) & np.isclose(sm["bt"], bt))[0])
            ax.bar(d, 2 * dref, bottom=-dref, width=0.7, color="0.88", lw=0)
            ax.bar(d, dl, width=0.5, color=col, alpha=0.85, lw=0)
            ax.errorbar(d, dl, er, fmt="none", color="k", lw=0.6, capsize=1.2)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(int(d.max()) + 1))
            ax.set_xlim(-0.6, 4.6)
            ax.set_title(f"degree {typ[1]}, $bt$ = {bt}, {int(sm['centres'][k])} centres", fontsize=7.0)
            ax.text(0.98, 0.97, r"$\delta_{\rm tot}$" + f" = {sm['delta_tot'][k]:+.3f}({sm['delta_tot_err'][k] * 1e3:.0f})\n"
                    + r"$\sum|\delta_d|$" + f" = {sm['sum_abs'][k]:.3f}\n" + r"$\mathcal{C}_D$"
                    + f" = {sm['CD'][k]:.2f} [{sm['CD_lo'][k]:.2f}, {sm['CD_hi'][k]:.2f}], $D$ = {int(sm['D'][k])}",
                    transform=ax.transAxes, fontsize=5.8, ha="right", va="top")
            if c == 0:
                ax.set_ylabel(r"$\delta_d$")
            if r == 1:
                ax.set_xlabel("shell $d$")
    save(fig, "figS2_shells")


def figS3():
    """D^2 against 1/f with the fit D^2 = D_inf^2 + a/f and its bootstrap interval at 1/f = 0."""
    zd = csv(R / "si_zne_disagreement.csv")
    fits = csv(R / "si_zne_dinf.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.35))
    pm = zd["pair_or_method"].astype(str)
    frac = zd["fraction"].astype(str)
    for ax, bt in zip(axs, (2.0, 3.0, 3.6)):
        m = np.isclose(zd["bt"], bt) & np.array(["-" in p and "rich" not in p for p in pm]) & (frac != "rms_vs_exact")
        fr = np.array(sorted({float(v) for v in frac[m]}))
        d2 = np.array([np.mean(zd["value"][m & (np.array([float(v) if v != "rms_vs_exact" else -1 for v in frac])
                                                     == f)]) for f in fr])
        x = 1 / fr
        ax.plot(x, d2 * 1e4, "o", color=BLUE, ms=3.2, label="subsamples")
        lab = fits["fractions"].astype(str)
        mf = np.isclose(fits["bt"], bt)
        for key, ls, col in (("all nine", "-", "k"), ("0.2-0.5", "--", GREY), ("0.5-1.0", ":", ORANGE)):
            j = np.where(mf & (lab == key))[0][0]
            xx = np.linspace(0, 5.2, 50)
            ax.plot(xx, (fits["Dinf2"][j] + fits["a"][j] * xx) * 1e4, ls, color=col, lw=0.8,
                    label={"all nine": "fit, all nine $f$", "0.2-0.5": "fit, $f\\leq0.5$",
                           "0.5-1.0": "fit, $f\\geq0.5$"}[key])
        j = np.where(mf & (lab == "all nine"))[0][0]
        lo, hi = fits["boot_lo_Dinf2"][j] * 1e4, fits["boot_hi_Dinf2"][j] * 1e4
        ax.errorbar([0], [fits["Dinf2"][j] * 1e4], [[fits["Dinf2"][j] * 1e4 - lo], [hi - fits["Dinf2"][j] * 1e4]],
                    fmt="D", color=VERM, ms=3, lw=0.9, label="$D_\\infty^2$, 95% interval")
        ax.axhline(0, color="0.8", lw=0.5)
        ax.set_xlim(-0.3, 5.3)
        top = max(hi, np.max(d2) * 1e4)
        ax.set_ylim(min(0.0, lo) - 0.06 * top, 1.08 * top)          # the whole interval stays inside the axes
        ax.set_xlabel("$1/f$"); ax.set_title(f"$bt$ = {bt}", fontsize=7.5)
        if bt == 2.0:
            ax.set_ylabel(r"$D^2$ ($10^{-4}$)")
    # one legend row above the panels, so no entry covers data or the interval at 1/f = 0
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5, fontsize=6, frameon=False,
               handlelength=1.6, columnspacing=1.4)
    save(fig, "figS3_zne")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    for w in which:
        {"1": figS1, "2": figS2, "3": figS3}[w]()
