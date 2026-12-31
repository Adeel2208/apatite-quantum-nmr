"""Publication figures for the manuscript (Physical Review Research format).

Every panel is drawn from the result files in results/ and data/experimental/; nothing is typed in by hand except
the chi^2 summary of Fig. 6(b), which is copied from the zne_analysis outputs recorded in RESULTS.md (Sec. 5.4).

  python scripts/paper/make_paper_figures.py      (run from the project root)
Writes figures/paper/fig*.pdf (vector, for LaTeX) and .png (preview).
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the 'science' styles)
import cmcrameri.cm as cmc
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from apatite_fid.environment import environment_sites, field_matrix, A_AXIS, C_AXIS, GAMMA_P_OVER_F  # noqa: E402
from apatite_fid.analyse_lattice import light_cone  # noqa: E402
from apatite_fid.lattice import distances  # noqa: E402

R, D, OUT = ROOT / "results", ROOT / "data" / "experimental", ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YELLOW, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
                                                         "#56B4E9", "#F0E442", "#7f7f7f")
EXP = "#c0392b"
W1, W2 = 3.375, 7.0   # APS single / double column width (inches)
plt.style.use(["science", "no-latex"])
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "axes.prop_cycle": plt.cycler(color=["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]),
    "xtick.top": False, "ytick.right": False, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "lines.markersize": 3.5, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7, "lines.linewidth": 1.1,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
    "mathtext.fontset": "stix", "errorbar.capsize": 1.8,
})


def csv(path):
    """Columns of a CSV ('#' lines are comments; quoted fields allowed) as numpy arrays keyed by name."""
    import csv as _csv
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    rows = list(_csv.reader(lines))
    out = {}
    for j, name in enumerate(rows[0]):
        col = [r[j] for r in rows[1:]]
        try:
            out[name] = np.array([float(v) if v not in ("", "nan") else np.nan for v in col])
        except ValueError:
            out[name] = np.array(col)
    return out


def render(name):
    """A PyVista render (scripts/paper/render_3d.py) cropped to its non-transparent content."""
    from PIL import Image
    im = Image.open(OUT / name).convert("RGBA")
    bbox = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    return np.asarray(im.crop(bbox))


def label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("saved", name)


def one(pattern):
    hits = sorted(glob.glob(str(R / pattern)))
    if not hits:
        raise SystemExit(f"missing {pattern}")
    return hits[0]


def ref100(run, bt):
    """Exact 100-spin reference of a 1D run (site-resolved assembly, results/si_refs1d.csv) at the sampled bt."""
    r = csv(R / "si_refs1d.csv")
    m = r["run"] == run
    table = {round(float(b), 2): v for b, v in zip(r["bt"][m], r["ref_100"][m])}
    return np.array([table[round(float(b), 2)] for b in bt])


eng = csv(D / "fluorapatite_fid_engelsberg1973.csv")
mp = csv(D / "fluorapatite_multipulse_1910.10574.csv")


# ---------------------------------------------------------------- Fig. 1: system and mapping
def fig1():
    fig = plt.figure(figsize=(W2 * 0.5, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.7, 1.2], wspace=0.08)

    # (a) 3D render of the refined fluorapatite structure (Hughes et al. 1989, COD 9001232)
    ax = fig.add_subplot(gs[0])
    ax.imshow(render("render_crystal.png"), interpolation="lanczos")
    ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=6, color=BLUE, label=r"$^{19}$F"),
               Line2D([], [], marker="^", ls="", ms=6, color=ORANGE, label=r"PO$_4$"),
               Line2D([], [], marker="o", ls="", ms=4.5, color="#9aa3ad", label="Ca")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, handletextpad=0.1,
              columnspacing=0.6, fontsize=6.6)
    ax.text(0.86, 0.36, r"$\mathbf{B}_0\parallel c$", transform=ax.transAxes, ha="left", va="center", fontsize=6.8)
    label(ax, "(a)", x=-0.06, y=1.0)

    # (b) one chain: couplings and the two environment sources (31P, neighbouring F chains) as static fields
    ax = fig.add_subplot(gs[1])
    xs = np.arange(6) * 1.0
    ax.plot([-0.5, 5.5], [0, 0], color=BLUE, lw=0.6, alpha=0.35, zorder=1)            # the column axis
    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, 0), 0.26, color=BLUE, zorder=3))
        up = i % 2 == 0
        ax.annotate("", xy=(x, 0.2 if up else -0.2), xytext=(x, -0.2 if up else 0.2),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="white", mutation_scale=7), zorder=4)
    ax.text(-0.5, 0.42, r"$^{19}$F column", fontsize=6.4, color=BLUE, ha="left")
    ax.annotate("", xy=(xs[3] - 0.02, 0.62), xytext=(xs[2] + 0.02, 0.62),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="k", shrinkA=0, shrinkB=0))
    ax.text((xs[2] + xs[3]) / 2, 0.72, r"$b_1$ (3.42 Å)", ha="center", fontsize=6.6)
    ax.annotate("", xy=(xs[3] - 0.05, -0.4), xytext=(xs[1] + 0.05, -0.4),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=GREY, connectionstyle="arc3,rad=0.35"))
    ax.text(xs[2], -1.02, r"$b_1/8$", ha="center", fontsize=6.6, color=GREY)
    # neighbouring chain (9.37 Å away), drawn faint
    for x in np.arange(6) + 0.5:
        if x < 5.5:
            ax.add_patch(Circle((x, 1.75), 0.15, color=GREEN, alpha=0.55, zorder=3, lw=0))
    ax.plot([0.0, 5.0], [1.75, 1.75], color=GREEN, lw=0.6, alpha=0.3, zorder=1)
    ax.text(5.55, 1.75, "other F\nchains", fontsize=6.0, color=GREEN, ha="left", va="center", linespacing=0.95)
    ax.annotate("", xy=(xs[4] + 0.04, 0.3), xytext=(4.5, 1.58),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=GREEN, linestyle=(0, (2, 1.5)), mutation_scale=7))
    # 31P (triangles, as in Fig. 3a)
    for x, y in ((4.3, -1.2), (5.3, -1.05)):
        ax.plot(x, y, "^", ms=5.5, color=ORANGE, zorder=3)
    ax.annotate("", xy=(xs[5] - 0.03, -0.3), xytext=(5.27, -0.92),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ORANGE, linestyle=(0, (2, 1.5)), mutation_scale=7))
    ax.text(5.6, -1.12, r"$^{31}$P", fontsize=6.4, color=ORANGE, ha="left", va="center")
    # field direction
    ax.annotate("", xy=(0.45, -0.75), xytext=(-0.45, -0.75),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k", mutation_scale=7))
    ax.text(0.0, -1.0, r"$c\parallel\mathbf{B}_0$", fontsize=6.2, ha="center", va="top")
    # Hamiltonian: chain term in black, environment term in the environment colour
    t1 = ax.text(-0.45, -1.95, r"$H=\sum_{i<j} b_{ij}(2I^z_iI^z_j-I^x_iI^x_j-I^y_iI^y_j)$", fontsize=6.4,
                 ha="left", va="baseline")
    t2 = ax.annotate(r"$\,+\sum_j h_jI^z_j$", xy=(1, 0), xycoords=t1, va="bottom", ha="left", fontsize=6.4,
                     color=VERM)
    ax.annotate("chain: exact 3-CZ gates", xy=(0.5, 0), xycoords=t1, xytext=(0, -9), textcoords="offset points",
                fontsize=6.0, color="0.3", ha="center", va="top")
    ax.annotate("environment:\nvirtual $R_z$", xy=(0.6, 0), xycoords=t2, xytext=(0, -9), textcoords="offset points",
                fontsize=6.0, color=VERM, ha="center", va="top", linespacing=0.95)
    ax.set_xlim(-0.55, 6.1); ax.set_ylim(-3.05, 2.05); ax.set_aspect("equal"); ax.axis("off")
    label(ax, "(b)", x=-0.02, y=1.0)

    save(fig, "fig1_system")


# ---------------------------------------------------------------- Fig. 2: one-dimensional validation
def fig2():
    xy = csv(one("*xy100_multipulse.csv"))
    k1 = csv(one("*ibm_kingston_n100_dipolar100_range2.csv"))
    m1 = csv(one("*ibm_marrakesh_n100_dipolar100_range2_repeat.csv"))
    k1["ref"], m1["ref"] = ref100("dipolar kingston", k1["bt"]), ref100("dipolar marrakesh", m1["bt"])
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.75, 0.75], wspace=0.5))

    ax = axs[0]
    fine = np.linspace(0, 6.3, 300)
    from scipy.special import j0
    ax.plot(mp["t_us"] * 1e-6 * 15.5e3, mp["G"], ".", ms=1.6, color=EXP, alpha=0.45, label="experiment (2019)")
    ax.plot(fine, j0(2 * fine), ":", color="k", lw=0.9, label=r"$J_0(2bt)$, infinite chain")
    ax.plot(xy["bt"], xy["S_exact"], "-", color="k", lw=0.9, label="exact, 100 spins")
    ax.errorbar(xy["bt"], xy["S_raw"], xy["S_raw_err"], fmt="o", ms=3.2, mfc="none", color=GREY, lw=0.8, label="hardware, raw")
    ax.errorbar(xy["bt"], xy["S_corr"], xy["S_corr_err"], fmt="s", ms=3.2, color=BLUE, lw=0.8, label="hardware, corrected")
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(0, 6.4); ax.set_xlabel(r"$b\,t$"); ax.set_ylabel("staggered signal")
    ax.legend(loc="upper right", handlelength=1.4)
    ax.set_title("flip-flop chain, 100 qubits", fontsize=7, loc="right")
    label(ax, "(a)")

    ax = axs[1]
    ax.plot(eng["t_us"], eng["G"], ".", ms=2, color=EXP, alpha=0.6, label="experiment (1973)")
    ax.plot(np.r_[0, k1["t_us"]], np.r_[1, k1["ref"]], "-", color="k", lw=0.9, label="100-spin circuit reference")
    ax.errorbar(k1["t_us"], k1["G_corr"], k1["G_corr_err"], fmt="s", ms=3.2, color=BLUE, lw=0.8, label="ibm_kingston")
    ax.errorbar(m1["t_us"] + 2, m1["G_corr"], m1["G_corr_err"], fmt="D", ms=3.0, color=ORANGE, lw=0.8, label="ibm_marrakesh")
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlabel(r"time ($\mu$s)"); ax.set_ylabel(r"$^{19}$F FID  $G(t)$")
    ax.legend(loc="upper right", handlelength=1.2, fontsize=6.0, borderaxespad=0.1, handletextpad=0.3)
    ax.set_xlim(-8, 225); ax.set_ylim(-0.27, 1.3)
    ax.set_title("dipolar chain, 100 qubits", fontsize=7, loc="right")
    label(ax, "(b)")

    ax = axs[2]          # the three references of the dipolar chain where they differ most
    rr = csv(R / "si_refs1d.csv"); ch = csv(R / "si_chain.csv")
    mk = rr["run"] == "dipolar kingston"
    win = lambda bt: (bt > 1.45) & (bt < 2.15)
    bt_r = rr["bt"][mk]
    ax.plot(bt_r[win(bt_r)], rr["ref_N20_published"][mk][win(bt_r)], "--", color=GREY, lw=0.9, label="20-spin average")
    ax.plot(bt_r[win(bt_r)], rr["ref_100"][mk][win(bt_r)], "-", color="k", lw=0.9, label="100-spin, site-resolved")
    ax.plot(ch["bt"][win(ch["bt"])], ch["G_100_extrap"][win(ch["bt"])], ":", color="k", lw=1.1,
            label=r"100-spin, $1/n$ extrap.")
    w1 = win(k1["bt"]); w2 = win(m1["bt"])
    ax.errorbar(k1["bt"][w1] - 0.012, k1["G_corr"][w1], k1["G_corr_err"][w1], fmt="s", ms=3.0, color=BLUE, lw=0.8)
    ax.errorbar(m1["bt"][w2] + 0.012, m1["G_corr"][w2], m1["G_corr_err"][w2], fmt="D", ms=2.8, color=ORANGE, lw=0.8)
    ax.set_xlim(1.42, 2.18); ax.set_xticks([1.5, 1.8, 2.1]); ax.set_xlabel(r"$b\,t$"); ax.set_ylabel(r"$G(t)$")
    ax.legend(loc="upper left", handlelength=1.5, fontsize=5.5, borderaxespad=0.1, handletextpad=0.3)
    ax.set_ylim(-0.17, 0.36)
    ax.set_title("references", fontsize=7, loc="right")
    label(ax, "(c)", x=-0.36)

    ax = axs[3]
    zk = (k1["G_corr"] - k1["ref"]) / k1["G_corr_err"]
    zm = (m1["G_corr"] - m1["ref"]) / m1["G_corr_err"]
    zx = (xy["S_corr"] - xy["S_exact"]) / xy["S_corr_err"]
    ax.axhspan(-2, 2, color="0.93", zorder=0)
    ax.text(6.3, 2.12, r"$\pm2\sigma$", fontsize=6, color=GREY, ha="right", va="bottom")
    ax.plot(xy["bt"], zx, "s", ms=3, color=SKY, label="flip-flop")
    ax.plot(k1["bt"], zk, "s", ms=3, color=BLUE, label="dipolar, kingston")
    ax.plot(m1["bt"] + 0.05, zm, "D", ms=2.8, color=ORANGE, label="dipolar, marrakesh")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-9.0, 5.4); ax.set_xlim(0, 6.4); ax.set_xticks([0, 2, 4, 6]); ax.set_xlabel(r"$b\,t$"); ax.set_ylabel(r"(hardware $-$ reference)/$\sigma$")
    ax.legend(loc="lower right", handlelength=0.8, handletextpad=0.3, fontsize=5.8, borderaxespad=0.2)
    label(ax, "(d)", x=-0.36)
    save(fig, "fig2_validation_1d")


# ---------------------------------------------------------------- Fig. 3: the 3D environment
def fig3():
    ab = csv(R / "env_ab.csv")
    ab["exact_chain"], ab["exact_env"] = ref100("A kingston", ab["bt"]), ref100("B kingston", ab["bt"])
    ab["shift_exact"] = ab["exact_env"] - ab["exact_chain"]
    fig = plt.figure(figsize=(W2, 4.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.85, 1.4], hspace=0.62, wspace=0.28)
    gb = gs[1, :].subgridspec(1, 2, wspace=0.3)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gb[0]), fig.add_subplot(gb[1])]

    ax = axs[0]
    P, F = environment_sites(cells=3)
    r1 = C_AXIS / 2
    o = np.array([0, 0, C_AXIS * 0.25])
    def coup(pts, scale):
        d = pts - o
        r = np.linalg.norm(d, axis=1)
        keep = r > 1e-6
        r, cz = r[keep], d[keep, 2] / r[keep]
        return r, np.abs(scale * (r1 / r) ** 3 * (1 - 3 * cz ** 2) / 2)
    intra = np.array([[0, 0, C_AXIS * (0.25 + j / 2)] for j in range(-12, 13) if j])
    for pts, sc, col, lab, mk in ((intra, 1.0, BLUE, r"$^{19}$F, same chain", "o"),
                                  (P, GAMMA_P_OVER_F, ORANGE, r"$^{31}$P", "^"),
                                  (F, 1.0, GREEN, r"$^{19}$F, other chains", "s")):
        r, b = coup(pts, sc)
        keep = (r < 16) & (b > 1e-3)
        ax.plot(r[keep], b[keep], mk, ms=2.6, color=col, alpha=0.8, label=lab, mec="none")
    ax.set_yscale("log"); ax.set_xlim(2.5, 16.5); ax.set_ylim(1e-3, 2)
    ax.set_xlabel("distance (Å)"); ax.set_ylabel(r"$|b|/b_1$")
    ax.legend(loc="upper right", handletextpad=0.2)
    label(ax, "(a)", x=-0.26)

    ax = axs[1]
    t = ab["t_us"]
    sf = csv(D / "fluorapatite_fid_starkov_fine_simulations.csv")
    for key, ls, lab in (("fine_3d_fluorine_phosphorus", (0, (4, 2)), "Starkov–Fine, 3D F+P"),
                         ("fine_hybrid_full", (0, (1, 1.5)), "Starkov–Fine, + vacancies")):
        m = sf["curve"] == key
        ax.plot(sf["t_us"][m], sf["G"][m], color=PURPLE, lw=0.8, ls=ls, label=lab)
    ax.plot(eng["t_us"], eng["G"], ".", ms=2, color=EXP, alpha=0.55, label="experiment (1973)")
    ax.plot(t, ab["exact_chain"], "-", color=GREY, lw=0.9, label="reference, chain only")
    ax.plot(t, ab["exact_env"], "-", color="k", lw=1.0, label="reference, chain + environment")
    ax.errorbar(t - 1.5, ab["hw_chain"], ab["hw_chain_err"], fmt="o", ms=3.2, mfc="white", color=BLUE, lw=0.8,
                label="hardware, chain only")
    ax.errorbar(t + 1.5, ab["hw_env"], ab["hw_env_err"], fmt="s", ms=3.2, color=GREEN, lw=0.8,
                label="hardware, chain + environment")
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(0, 225); ax.set_xlabel(r"time ($\mu$s)"); ax.set_ylabel(r"$^{19}$F FID  $G(t)$")
    ax.legend(loc="upper right", handlelength=1.8, fontsize=6.0, ncol=2, columnspacing=0.8)
    ax.set_ylim(-0.27, 1.12)
    label(ax, "(b)", x=-0.1)

    ax = axs[2]
    x = np.arange(len(t))
    abm = csv(R / "env_ab_marrakesh.csv")
    ax.bar(x - 0.27, ab["shift_exact"], 0.3, color="0.75", label="reference")
    ax.errorbar(x + 0.02, ab["shift_hw"], ab["shift_hw_err"], fmt="s", ms=3.2, color=GREEN, lw=0.8, label="ibm_kingston")
    ax.errorbar(x + 0.27, abm["shift_hw"], abm["shift_hw_err"], fmt="D", ms=3.0, color=ORANGE, lw=0.8,
                label="ibm_marrakesh")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}" for v in t], fontsize=7)
    ax.set_xlabel(r"time ($\mu$s)"); ax.set_ylabel("environment shift  B $-$ A")
    ax.set_ylim(-0.056, 0.047)
    ax.legend(loc="upper left", ncol=3, handlelength=1.0, handletextpad=0.3, fontsize=6.2, columnspacing=0.8)
    ax.set_title("A/B test, two processors", fontsize=7, loc="right")
    label(ax, "(c)", x=-0.2)

    ax = axs[3]          # same-day compilation control: C has the compilation of B and the physics of A
    ct = csv(R / "si_control.csv")
    pick = lambda name: {k: v[ct["comparison"] == name] for k, v in ct.items()}
    ba, ca, bc = (pick("shift kingston, same day"), pick("compilation control, C - A (exact 0)"),
                  pick("shift kingston, B - C (same compilation)"))
    x = np.arange(len(ba["bt"]))
    ax.bar(x - 0.3, ba["exact"], 0.22, color="0.75", label="reference")
    for d, off, mk, col, lab in ((ba, -0.08, "s", GREEN, "B $-$ A"), (bc, 0.12, "o", BLUE, "B $-$ C"),
                                 (ca, 0.32, "^", VERM, "C $-$ A")):
        ax.errorbar(x + off, d["hw"], d["hw_err"], fmt=mk, ms=3.0, color=col, lw=0.8, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}" for v in ba["t_us"]], fontsize=7)
    ax.set_xlabel(r"time ($\mu$s)"); ax.set_ylabel("difference of runs")
    ax.legend(loc="upper left", ncol=4, handlelength=1.0, handletextpad=0.3, fontsize=6.2, columnspacing=0.8)
    ax.set_title("compilation control, ibm_kingston, one day", fontsize=7, loc="right")
    ax.set_ylim(axs[2].get_ylim())
    label(ax, "(d)", x=-0.2)
    save(fig, "fig3_environment")


# ---------------------------------------------------------------- Fig. 4: fluoride fingerprint
def fig4():
    runs = [(1.00, "*ibm_kingston_n100_dipolar100_range2.csv", BLUE, "dipolar kingston"),
            (0.75, "*fluoridated75.csv", ORANGE, "fluoridated75"), (0.50, "*fluoridated50.csv", GREEN, "fluoridated50"),
            (0.25, "*fluoridated25.csv", VERM, "fluoridated25")]
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.9), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.42))
    fr, hw, he, ex = [], [], [], []
    for f, pat, col, run in runs:
        d = csv(one(pat))
        bt = d["bt"]
        d["ref"] = ref100(run, bt)
        axs[0].plot(np.r_[0, bt], np.r_[1, d["ref"]], "-", color=col, lw=0.9)
        axs[0].errorbar(bt, d["G_corr"], d["G_corr_err"], fmt="s", ms=3, color=col, lw=0.7, label=f"{f:.0%} F")
        i = int(np.argmin(abs(bt - 0.9)))
        fr.append(f); hw.append(d["G_corr"][i]); he.append(d["G_corr_err"][i]); ex.append(d["ref"][i])
    axs[0].axvline(0.9, color=GREY, lw=0.6, ls=":")
    axs[0].text(0.87, -0.22, "cut in (b)", fontsize=6, color=GREY, ha="right", va="center")
    axs[0].axhline(0, color="0.85", lw=0.6, zorder=0)
    axs[0].set_xlabel(r"$b\,t$"); axs[0].set_ylabel(r"$^{19}$F signal")
    from matplotlib.lines import Line2D
    h, l = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=0.9), Line2D([], [], color="0.3", marker="s", ms=3, ls="")]
    l += ["circuit reference", "hardware"]
    axs[0].legend(h, l, loc="upper right", ncol=2, handlelength=1.1, columnspacing=0.8)
    label(axs[0], "(a)", x=-0.17)
    ax = axs[1]
    ax.plot(np.array(fr) * 100, ex, "-", color="k", lw=0.9, label="reference, same column")
    ax.errorbar(np.array(fr) * 100, hw, he, fmt="s", ms=3.5, color=BLUE, lw=0.8, label="hardware, 100 qubits")
    ax.set_xlabel("fluoride content (%)"); ax.set_ylabel(r"$G$ at $b\,t=0.9$ (54 $\mu$s)")
    ax.invert_xaxis(); ax.legend(loc="upper left")
    label(ax, "(b)", x=-0.17)
    save(fig, "fig4_fluoride")


# ---------------------------------------------------------------- Fig. 5: 2D lattice and validity envelope
def heron_coords(layout):
    """Plot coordinates of the physical qubits of a 156-qubit Heron r2 (rows of 16 joined by bridge qubits)."""
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    cm = {tuple(sorted(e)) for e in FakeKingston().coupling_map.get_edges()}
    xy = {}
    for q in range(156):
        b, r = divmod(q, 20)
        if r < 16:
            xy[q] = (r, -2.0 * b)
    for q in range(156):
        b, r = divmod(q, 20)
        if r >= 16:
            nb = [p for p in xy if (min(p, q), max(p, q)) in cm and divmod(p, 20)[0] == b]
            xy[q] = (xy[nb[0]][0], -2.0 * b - 1.0) if nb else (np.nan, np.nan)
    ok = all((min(q, q + 1), q + 1) in cm for b in range(8) for q in range(20 * b, 20 * b + 15))
    return np.array([xy[p] for p in layout]), ok


def fig5():
    lat = csv(one("*n149_heavyhex2d_lattice.csv"))
    env = csv(R / "validity_envelope.csv")
    # lattice: RMS over the shells d <= 4 of both centre classes against centre-matched references (si_shellm.csv)
    shm = csv(R / "si_shellm.csv")
    for i in np.flatnonzero(np.char.startswith(env["system"].astype(str), "2D")):
        m = np.isclose(shm["bt"], round(env["bt"][i], 1)) & (shm["covered"] == 1)
        env["rms_shell_deviation"][i] = np.sqrt(np.mean(shm["delta"][m] ** 2))
    with np.load(one("*ibm_kingston_n149_heavyhex2d.npz")) as z:
        meta = json.loads(str(z["meta"]))
    edges = [tuple(e) for e in meta["edges"]]
    n = meta["n"]
    xy, ok = heron_coords(meta["layout"])
    dist = distances(n, edges)

    fig = plt.figure(figsize=(W2, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], wspace=0.3, hspace=0.42)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axs[0]
    lc = light_cone(2.4)
    deg = Counter(q for e in edges for q in e)
    reach = (dist <= lc).sum(axis=1)
    centre = max((q for q in range(n) if deg[q] == 3), key=lambda q: reach[q])
    inside = dist[centre] <= lc
    ax.imshow(render("render_lattice.png"), interpolation="lanczos")
    ax.axis("off")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, lc), cmap=cmc.batlow_r), ax=ax, orientation="horizontal",
                      fraction=0.05, pad=0.02, aspect=30)
    cb.set_label("graph distance from the starting spin", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.set_title(f"$b t$ = 2.4: {int(inside.sum())} spins in the light cone", fontsize=6.8, loc="right", pad=4)
    label(ax, "(a)", x=-0.02, y=1.12)

    ax = axs[1]
    greys = plt.cm.Greys(np.linspace(0.35, 0.95, 5))
    for m, c in zip((10, 14, 18, 22, 26), greys):
        ax.plot(np.r_[0, lat["bt"]], np.r_[1, lat[f"G_patch_N{m}"]], "-", color=c, lw=0.9, label=f"patch, {m} qubits")
    ax.errorbar(lat["bt"], lat["G_corr"], lat["G_corr_err"], fmt="s", ms=3, color=BLUE, lw=0.8, label="hardware (echo only)")
    ax.axvspan(2.2, 3.75, color="#fdebd0", zorder=0)
    ax.text(2.975, -0.27, "patches\nunconverged", fontsize=5.6, color="#a0522d", ha="center", va="bottom",
            linespacing=0.95)
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(0, 3.75); ax.set_ylim(-0.3, 1.02)
    ax.set_xlabel(r"$b\,t$"); ax.set_ylabel("bulk signal")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.2, bbox_to_anchor=(0.24, 0.99))
    label(ax, "(b)")

    ax = axs[3]
    sysn = env["system"].astype(str)
    for name, short, mk, col in (("1D chain", "1D flip-flop chain", "o", BLUE), ("2D lattice", "2D lattice", "s", VERM)):
        s = np.array([name in v for v in sysn])
        ax.plot(env["echo_fidelity"][s], env["rms_shell_deviation"][s], mk, ms=4, color=col, label=short)
        for x, y, b in zip(env["echo_fidelity"][s], env["rms_shell_deviation"][s], env["bt"][s]):
            off = (-3, -8) if (short.startswith("1D") and abs(b - 4.0) < 1e-6) else (3, 2)
            ax.annotate(f"{b:.1f}", (x, y), xytext=off, textcoords="offset points", fontsize=5.5, color=col,
                        ha="right" if off[0] < 0 else "left")
    ax.axvline(0.6, color="k", lw=0.6, ls=":", zorder=0)
    ax.text(0.615, 0.0555, "illustrative target\n$F = 0.6$ (Discussion)", fontsize=5.8, ha="left", va="top")
    ax.set_xlim(0.15, 0.95); ax.set_ylim(0, 0.058)
    ax.set_xlabel("echo fidelity (signal surviving)"); ax.set_ylabel("RMS error per distance shell")
    ax.legend(loc="upper right", bbox_to_anchor=(1.03, 0.78), handlelength=1, handletextpad=0.3, fontsize=6.2)
    label(ax, "(d)", x=-0.2)

    # (c) signed shell residuals: opposite signs cancel in the total
    ax = axs[2]
    sh = csv(R / "si_shellm.csv")            # centre-matched 22-site references, shells complete in every patch
    sm = csv(R / "si_shellm_summary.csv")
    w = 0.38
    for typ, bt, col, off in (("d3", 2.4, BLUE, -w / 2), ("d2", 3.0, VERM, w / 2)):
        sel = (sh["centre_type"].astype(str) == typ) & np.isclose(sh["bt"], bt) & (sh["covered"] == 1)
        d = sh["shell"][sel].astype(int)
        dl, er = sh["delta"][sel], sh["se_total_boot"][sel]
        dref = np.nan_to_num(np.abs(sh["ref_N22_minus_N18"][sel]))
        k = int(np.flatnonzero((sm["centre_type"].astype(str) == typ) & np.isclose(sm["bt"], bt))[0])
        ax.bar(d + off, 2 * dref, bottom=-dref, width=w, color="0.88", lw=0, zorder=1)
        ax.bar(d + off, dl, width=w * 0.8, color=col, alpha=0.85, lw=0, zorder=2,
               label=(f"degree {typ[1]}, $bt$ = {bt}: " + r"$\delta_{\rm tot}$"
                      + f" = {sm['delta_tot'][k]:+.3f}({sm['delta_tot_err'][k] * 1e3:.0f}), " + r"$\sum|\delta_d|$"
                      + f" = {sm['sum_abs'][k]:.3f}, " + r"$\mathcal{C}_4$"
                      + f" = {sm['CD'][k]:.2f} [{sm['CD_lo'][k]:.2f}, {sm['CD_hi'][k]:.2f}]"))
        ax.errorbar(d + off, dl, er, fmt="none", color="k", lw=0.6, capsize=1.2, zorder=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(5)); ax.set_xlabel("graph distance $d$ from the starting site")
    ax.set_ylabel(r"shell residual $\delta_d = S_d^{\rm HW}-S_d^{\rm ref}$")
    ax.set_ylim(-0.078, 0.15)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.0, borderaxespad=0.2)
    ax.text(0.99, 0.80, "grey: change of the reference between\n18- and 22-site patches ($d\\leq3$)", transform=ax.transAxes,
            fontsize=5.4, ha="right", va="top", color="0.35")
    label(ax, "(c)", x=-0.17)
    save(fig, "fig5_lattice_2d")
    if not ok:
        print("WARNING: Heron row layout assumption failed; panel (a) coordinates may be wrong")


# ---------------------------------------------------------------- Fig. 6: zero-noise extrapolation and pre-registration
def fig6():
    z = csv(R / "zne_shells.csv")
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 0.82], hspace=0.55, wspace=0.5)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    ax = axs[0]
    ex = z["exact"]
    ax.plot(ex, z["hw_fold0.0"], "o", ms=3.2, mfc="none", color=GREY, label=r"$\lambda=1$ (echo)")
    ax.plot(ex, z["hw_fold0.5"], "^", ms=3.2, mfc="none", color=ORANGE, label=r"$\lambda=2$ (echo)")
    ax.errorbar(ex, z["hw_zne"], z["hw_zne_err"], fmt="D", ms=3, color="k", lw=0.8, label=r"$\lambda\to 0$ (ZNE)")
    lim = [-0.42, 0.48]
    ax.plot(lim, lim, "-", color="0.7", lw=0.8, zorder=0)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("exact (converged) near-shell value"); ax.set_ylabel("hardware near-shell value")
    ax.legend(loc="upper left", handlelength=1, fontsize=6.0, handletextpad=0.3)
    ax.set_title(r"$b t$ = 1.8, 2.4", fontsize=7, loc="right")
    label(ax, "(a)", x=-0.3)

    ax = axs[1]
    lam = np.array([1, 2, 3])
    for vals, lab, mk, col in (([0.25, 0.07, np.nan], r"$b t$=3.0, 10 steps", "o", VERM),
                               ([0.386, 0.162, 0.091], r"$b t$=3.0, 6 steps", "s", BLUE),
                               ([0.339, 0.127, 0.071], r"$b t$=3.6, 6 steps", "^", GREEN),
                               ([0.341, 0.124, np.nan], r"$b t$=2.4, 8 steps", "D", GREY)):
        ax.plot(lam, vals, mk + "-", ms=3.5, color=col, lw=0.9, label=lab)
    ax.axhline(0.6, color="k", lw=0.6, ls=":")
    ax.text(2.95, 0.62, "illustrative target $F = 0.6$", fontsize=6, ha="right")
    ax.set_yscale("log"); ax.set_ylim(0.05, 0.8)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    tk = [0.06, 0.1, 0.2, 0.4, 0.6]
    ax.yaxis.set_major_locator(FixedLocator(tk))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tk]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(lam); ax.set_xlabel(r"noise level $\lambda$"); ax.set_ylabel("echo fidelity")
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 0.9), handlelength=1.4, fontsize=6.0)
    label(ax, "(b)", x=-0.22)

    # Six-step circuits: statistics of each extrapolation (columns) at each time (rows), from the analyses fixed in
    # advance with diagonal errors (zne_analysis; RESULTS.md Sec. 5.4). Echo-only RMS for comparison.
    methods = ["lin12", "linfit", "rich", "rawexp"]
    times = ["2.0", "3.0", "3.6"]
    chi = np.array([[2.01, 0.75, 2.77, 1.68],
                    [3.17, 9.33, 0.93, 2.79],
                    [1.93, 0.65, 1.94, np.nan]])
    maxz = np.array([[2.6, 1.1, 2.8, 2.4],
                     [3.2, 5.7, 1.7, 2.8],
                     [2.8, 1.5, 2.9, np.nan]])
    rms = np.array([[0.028, 0.010, 0.080, 0.011],
                    [0.022, 0.023, 0.042, 0.011],
                    [0.020, 0.010, 0.057, np.nan]])
    echo = np.array([0.035, 0.027, 0.028])
    fixed = ((0, 1), (1, 1), (2, 3))       # methods fixed before the data were analysed

    def grid(ax, vals, text, cmap, vmin, vmax, dark, title, cblab, cbticks=None, cblabels=None, cols=methods, off=0):
        cmap = cmap.copy(); cmap.set_bad("0.94")
        nc = len(cols)
        im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(3):
            for j in range(nc):
                if np.isnan(vals[i, j]):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", ec="0.75", lw=0))
                    ax.text(j, i, "undefined\n(sign change)", ha="center", va="center", fontsize=5.8, color="0.25",
                            bbox=dict(fc="0.94", ec="none", pad=0.6))
                    continue
                ax.text(j, i, text(i, j), ha="center", va="center", fontsize=6.6,
                        color="white" if dark(vals[i, j]) else "k")
        for (i, j) in fixed:
            ax.add_patch(Rectangle((j + off - 0.47, i - 0.47), 0.94, 0.94, fill=False, lw=1.5, ec="k"))
        ax.set_xticks(range(nc)); ax.set_xticklabels(cols, fontsize=7.2)
        ax.set_yticks(range(3)); ax.set_yticklabels([f"$b t$ = {t}" for t in times], fontsize=7.2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7.0)
        cax = ax.inset_axes([1.03, 0.0, 0.045, 1.0])
        cb = fig.colorbar(im, cax=cax, ticks=cbticks)
        if cblabels:
            cb.ax.set_yticklabels(cblabels)
        cb.ax.tick_params(length=2, width=0.5, labelsize=6); cb.outline.set_linewidth(0.5)
        cb.set_label(cblab, fontsize=6.4, labelpad=1)

    ax = axs[2]
    grid(ax, np.log10(chi), lambda i, j: f"{chi[i, j]:.2f}\n{maxz[i, j]:.1f}$\\sigma$", cmc.vik, -1.1, 1.1,
         lambda v: abs(v) > 0.65, r"consistency: $\chi^2$/point and largest $|z|$", r"$\chi^2$/point",
         [-1, 0, 1], ["0.1", "1", "10"])
    ax.text(0.5, -0.16, r"boxed: method fixed in advance; pass: $\chi^2$/point $\leq 2$ and $|z|\leq 3$",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.9)
    label(ax, "(c)", x=-0.3)

    ax = axs[3]
    rms5 = np.column_stack([echo, rms])
    grid(ax, rms5, lambda i, j: f"{rms5[i, j]:.3f}", cmc.lajolla_r, 0.0, 0.085, lambda v: v > 0.05,
         "accuracy: near-shell RMS deviation", "RMS deviation", cols=["echo\nonly"] + methods, off=1)
    ax.axvline(0.5, color="w", lw=2.5)
    label(ax, "(d)", x=-0.3)
    save(fig, "fig6_zne")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6}[w]()
