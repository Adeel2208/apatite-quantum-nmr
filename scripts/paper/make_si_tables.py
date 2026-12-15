"""LaTeX tables of the Supplementary Information, generated from the review-check outputs in results/.

  python -m apatite_fid.si_checks <check>      (produces results/si_*.csv)
  python scripts/paper/make_si_tables.py           (writes figures/paper/si_tables_s1.tex ... s6.tex)
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"


def rows(name):
    return list(csv.DictReader(open(R / f"{name}.csv", encoding="utf-8")))


def f(v, d=3, sign=False):
    v = float(v)
    if not np.isfinite(v):
        return "--"
    if abs(v) < 0.5 * 10 ** -d:          # zero is printed unsigned, never "-0.000"
        return f"{0:.{d}f}"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "$-$")


def table(label, caption, cols, body):
    return (f"\\begin{{table}}[h]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")


out = []

# S1: flip-flop chain, Trotter vs continuous time, light-cone truncation
b = "$bt$ & $L$ & hardware & Trotter circuit & continuous time & truncation bias \\\\\n\\midrule\n"
for r in rows("si_flipflop"):
    b += (f"{float(r['bt']):.0f} & {r['L']} & {f(r['hw'])}({float(r['hw_err']) * 1e3:.0f}) & {f(r['trotter'])} & "
          f"{f(r['continuous'])} & {float(r['bias_L']):.0e} \\\\\n")
out.append(table("tab:s_flipflop", "\\textbf{Flip-flop chain, 100 spins.} Echo-corrected hardware (standard error in "
                 "units of $10^{-3}$), exact 100-spin Trotter circuit (free fermions), continuous-time evolution, and "
                 "the change of the exact signal when the estimator is restricted to the light cone of radius $L$.",
                 "cccccc", b))

b = "System & $bt$ & $L$ & $G_{L-2}$ & $G_{L}$ & $G_{L+3}$ & $\\sigma_L$ & $\\sigma_{\\rm all}$ \\\\\n\\midrule\n"
for r in rows("si_cone"):
    b += (f"{r['system']} & {float(r['bt']):.1f} & {r['L']} & {f(r['G_L-2'])} & {f(r['G_L'])} & {f(r['G_L+3'])} & "
          f"{f(r['err_L'])} & {f(r['err_unrestricted'])} \\\\\n")
out.append(table("tab:s_cone", "\\textbf{Light-cone radius on hardware.} Echo-corrected signal of the 100-qubit "
                 "dipolar chain (ibm\\_kingston) and the 149-qubit lattice for estimator radii $L-2$, $L$ and $L+3$, "
                 "and the standard error with the radius $L$ used in the paper ($\\sigma_L$) and with the "
                 "unrestricted sum over all sites ($\\sigma_{\\rm all}$).", "lccccccc", b))

# S2: convergence of the 1D references
b = "$bt$ & $N=16$ & 18 & 20 & 22 & $1/n\\to100$ & site-resolved & centre ($N=22$) & site-resolved bulk \\\\\n\\midrule\n"
ref = {(r["run"], round(float(r["bt"]), 2)): r for r in rows("si_refs1d")}
for r in rows("si_chain"):
    q = ref[("dipolar kingston", round(float(r["bt"]), 2))]
    b += (f"{float(r['bt']):.1f} & {f(r['G_N16'])} & {f(r['G_N18'])} & {f(r['G_N20'])} & {f(r['G_N22'])} & "
          f"{f(r['G_100_extrap'])} & {f(q['ref_100'])} & {f(r['centre_G_N22'])} & {f(q['ref_bulk'])} \\\\\n")
out.append(table("tab:s_chain", "\\textbf{Finite-size convergence of the dipolar-chain reference} (identical gate "
                 "list, $b\\tau = 0.3$). Chain averages of open $N$-spin chains (typicality), their linear "
                 "extrapolation in $1/n$ to $n = 100$, the site-resolved 100-spin assembly used in the paper, and "
                 "bulk values from the central site of a 22-spin chain and from the site-resolved calculation.",
                 "ccccccccc", b))

b = ("Run & $bt$ & hardware & 20-spin & 100-spin & $z_{100}$ \\\\\n\\midrule\n")
for run, lab in (("dipolar kingston", "dipolar, K"), ("dipolar marrakesh", "dipolar, M"), ("fluoridated75", "75\\% F"),
                 ("fluoridated50", "50\\% F"), ("fluoridated25", "25\\% F")):
    for r in rows("si_refs1d"):
        if r["run"] != run:
            continue
        z = (float(r["hw_all"]) - float(r["ref_100"])) / float(r["hw_all_err"])
        b += (f"{lab} & {float(r['bt']):.1f} & {f(r['hw_all'])}({float(r['hw_all_err']) * 1e3:.0f}) & "
              f"{f(r['ref_N20_published'])} & {f(r['ref_100'])} & {f(z, 1, True)} \\\\\n")
    b += "\\midrule\n"
b = b[: -len("\\midrule\n")]
out.append(table("tab:s_refs1d", "\\textbf{One-dimensional runs against 20-spin and 100-spin references.} "
                 "Echo-corrected hardware (standard error in units of $10^{-3}$; K: ibm\\_kingston, M: "
                 "ibm\\_marrakesh), the 20-spin chain or window average, the "
                 "site-resolved 100-spin reference, and the deviation from the latter in standard errors.",
                 "lccccc", b))

# S3: signed shells
b = ("Centres & $bt$ & $\\delta_{\\rm tot}$ & $\\sum_d|\\delta_d|$ & $C$ & $\\max_{d\\le2}|\\delta_d|$ & "
     "$\\Delta$ref ($d\\le2$) & $\\Delta$ref ($d>2$) \\\\\n\\midrule\n")
for r in rows("si_shells_summary"):
    b += (f"degree {r['centre_type'][1]} & {float(r['bt']):.1f} & {f(r['total_residual'], 3, True)} & "
          f"{f(r['sum_abs_residual'])} & {f(r['C'], 2)} & {f(r['max_abs_near'])} & {f(r['max_ref_change_near'])} & "
          f"{f(r['max_ref_change_far'])} \\\\\n")
out.append(table("tab:s_shells", "\\textbf{Signed shell residuals on the 149-qubit lattice} against 22-site "
                 "patches. $\\delta_{\\rm tot}$: residual of the total signal; $C = |\\delta_{\\rm tot}|/"
                 "\\sum_d|\\delta_d|$ (1: no cancellation); largest near-shell residual; largest change of the "
                 "reference shells between 18- and 22-site patches for near and outer shells.", "lccccccc", b))

# S4: ZNE disagreement and leave-one-run-out
zd = rows("si_zne_disagreement")
b = "$bt$ & $D(0.25)$ & $D(0.5)$ & $D(1)$ & $D_\\infty$ & statistical share at $f=1$ & $D(1)$, all four \\\\\n\\midrule\n"
for bt in ("2", "3", "3.6"):
    d, dall = [], []
    for fr in ("0.25", "0.5", "1"):
        v = [float(x["value"]) for x in zd if x["bt"] == bt and x["fraction"] == fr and "-" in x["pair_or_method"]]
        w = [float(x["value"]) for x in zd if x["bt"] == bt and x["fraction"] == fr
             and "-" in x["pair_or_method"] and "rich" not in x["pair_or_method"]]
        d.append(np.mean(w)); dall.append(np.mean(v))
    x = 1 / np.array([0.25, 0.5, 1.0])
    slope, icpt = np.polyfit(x, np.array(d) ** 2, 1)
    dinf = np.sqrt(max(icpt, 0))
    b += (f"{float(bt):.1f} & {d[0]:.3f} & {d[1]:.3f} & {d[2]:.3f} & {dinf:.3f} & {slope / d[2] ** 2:.0%} & "
          f"{dall[2]:.3f} \\\\\n").replace("%", "\\%")
out.append(table("tab:s_zne", "\\textbf{Disagreement between extrapolation methods.} $D(f)$: RMS difference over the "
                 "six near shells, averaged over pairs of \\texttt{lin12}, \\texttt{linfit} and \\texttt{rawexp} "
                 "(where defined), using a random fraction $f$ of the random states (30 subsamples). $D_\\infty$ "
                 "from a least-squares fit $D^2 = D_\\infty^2 + a/f$; statistical share $a/D(1)^2$. Last column: "
                 "including the quadratic extrapolation.", "ccccccc", b))

b = "$bt$ & Method & Runs & RMS & $\\chi^2$/point & max $|z|$ \\\\\n\\midrule\n"
for r in rows("si_zne_loro"):
    und = r["undefined_shells"] != "0"
    b += (f"{float(r['bt']):.1f} & \\texttt{{{r['method']}}} & {r['runs']} & "
          + ("\\multicolumn{3}{c}{undefined (sign change)}" if und else
             f"{f(r['rms'])} & {f(r['chi2_boot'], 2)} & {f(r['maxz_boot'], 1)}") + " \\\\\n")
out.append(table("tab:s_loro", "\\textbf{Leave-one-run-out test of the two extrapolations fixed in advance} "
                 "(bootstrap errors, 300 resamples). Pass: $\\chi^2$ per point $\\le2$ and every shell within "
                 "$3\\sigma$.", "cclccc", b))

# S5: sampling
b = "Experiment & $bt$ & states & $V$ & $W$ & $W/V$ (shots) & state share at 32 shots \\\\\n\\midrule\n"
for r in rows("si_sampling"):
    V, W, m = float(r["V_between"]), float(r["W_within"]), float(r["shots_per_state"])
    b += (f"{r['experiment']} & {float(r['bt']):.1f} & {r['states']} & {V:.4f} & {W:.3f} & {float(r['W_over_V']):.0f} & "
          f"{V / (V + W / m):.0%} \\\\\n").replace("%", "\\%")
out.append(table("tab:s_sampling", "\\textbf{Variance decomposition of the estimator.} $V$: variance of the "
                 "single-state signal between random states; $W$: shot-noise variance of one shot. With $m$ shots "
                 "per state the variance of the mean over $n$ states is $(V + W/m)/n$.", "lcccccc", b))

# S6: environment controls
env = rows("si_env")
b = "$bt$ & time ($\\mu$s) & P + F & P only & F only \\\\\n\\midrule\n"
for r in env:
    if r["quantity"] == "shift":
        b += (f"{float(r['bt']):.1f} & {float(r['bt']) * 60.06:.0f} & {f(r['a'], 4, True)} & {f(r['b'], 4, True)} & "
              f"{f(r['c'], 4, True)} \\\\\n")
out.append(table("tab:s_env", "\\textbf{Origin of the environment shift} (exact 20-spin circuits, identical gate list): "
                 "shift B$-$A with $^{31}$P and neighbouring-column $^{19}$F fields, with $^{31}$P fields only and "
                 "with neighbouring-column fields only.", "ccccc", b))

b = "$bt$ & echo ratio B/A (K) & bound (K) & measured (K) & echo ratio B/A (M) & bound (M) & measured (M) \\\\\n\\midrule\n"
kb = [r for r in env if r["quantity"] == "compile_bound_env_ab"]
mb = [r for r in env if r["quantity"] == "compile_bound_env_ab_marrakesh"]
for k, m in zip(kb, mb):
    b += (f"{float(k['bt']):.1f} & {f(k['c'])} & {f(k['b'], 4, True)} & {f(k['a'], 3, True)} & {f(m['c'])} & "
          f"{f(m['b'], 4, True)} & {f(m['a'], 3, True)} \\\\\n")
out.append(table("tab:s_compile", "\\textbf{Bound on a shift caused by the extra two-qubit gates of the environment "
                 "circuits.} Ratio of the echo fidelities of B and A runs, and the shift $G_A(F_B/F_A - 1)$ that "
                 "would result if the echo correction removed none of the extra damping, against the measured "
                 "shift (K: ibm\\_kingston, M: ibm\\_marrakesh).", "ccccccc", b))

ctrl = {}
if (R / "si_control.csv").exists():      # needs the compilation-control runs (Zenodo version 2)
    for r in rows("si_control"):
        ctrl.setdefault(r["comparison"], []).append(r)
CA, BC, BA = ("compilation control, C - A (exact 0)", "shift kingston, B - C (same compilation)",
              "shift kingston, same day")
b = ("$bt$ & time ($\\mu$s) & C$-$A & B$-$C & B$-$A & exact shift \\\\\n\\midrule\n")
for ca, bc, ba in zip(ctrl.get(CA, []), ctrl.get(BC, []), ctrl.get(BA, [])):
    cell = lambda r: f"{f(r['hw'], 3, True)}({float(r['hw_err']) * 1e3:.0f})"
    b += (f"{float(ca['bt']):.1f} & {float(ca['t_us']):.0f} & {cell(ca)} & {cell(bc)} & {cell(ba)} & "
          f"{f(ba['exact'], 3, True)} \\\\\n")
if ctrl:
    out.append(table("tab:s_control", "\\textbf{Compilation control on ibm\\_kingston.} Three runs on one day on the "
                   "qubits, random states and environment draws of the A/B test: chain only (A), chain with "
                   "environment (B), and the environment circuit with every field bound to zero (C), which has the "
                   "compilation and two-qubit gates of B and the physics of A. Differences of echo-corrected signals, "
                   "standard errors in units of $10^{-3}$ (independent-run errors; pairing by random state lowers "
                   "them by 5--10\\%). C$-$A tests for a shift caused by compilation (exact value 0); B$-$C isolates "
                   "the physical environment at identical compilation.", "cccccc", b))

SECTION = {"tab:s_flipflop": 1, "tab:s_cone": 1, "tab:s_chain": 2, "tab:s_refs1d": 2, "tab:s_shells": 3,
           "tab:s_zne": 4, "tab:s_loro": 4, "tab:s_sampling": 5, "tab:s_env": 6, "tab:s_compile": 6,
           "tab:s_control": 6}
(ROOT / "figures" / "paper").mkdir(parents=True, exist_ok=True)
for sec in range(1, 7):
    text = "".join(t for t in out if SECTION[t.split("\\label{")[1].split("}")[0]] == sec)
    (ROOT / "figures" / "paper" / f"si_tables_s{sec}.tex").write_text(text, encoding="utf-8")
print("wrote figures/paper/si_tables_s1..s6.tex,", len(out), "tables")
