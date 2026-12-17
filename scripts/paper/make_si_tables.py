"""LaTeX tables of the Supplementary Information, generated from the review-check outputs in results/.

  python -m apatite_fid.si_checks <check>      (produces results/si_*.csv)
  python scripts/paper/make_si_tables.py              (writes figures/paper/si_tables_s1.tex ... s6.tex and
                                                    figures/paper/si_table_numbers.json, the number of every table)
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
B1_PER_US = 1.665e4 * 1e-6          # b1 in rad/us: t (us) = bt / B1_PER_US


def rows(name):
    return list(csv.DictReader(open(R / f"{name}.csv", encoding="utf-8")))


def have(name):
    return (R / f"{name}.csv").exists()


def f(v, d=3, sign=False):
    v = float(v)
    if not np.isfinite(v):
        return "--"
    if abs(v) < 0.5 * 10 ** -d:          # zero is printed unsigned, never "-0.000"
        return f"{0:.{d}f}"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "$-$")


def fe(v, e, d=3, sign=False):
    """Value with its standard error in units of the last digit, e.g. 0.123(12)."""
    return f"{f(v, d, sign)}({float(e) * 10 ** d:.0f})"


def table(label, caption, cols, body):
    return (f"\\begin{{table}}[!ht]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize"
            f"\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")


out = []          # (section, label, LaTeX)


def add(sec, label, caption, cols, body):
    out.append((sec, label, table(label, caption, cols, body)))


# ======================================================================= S1: estimator, light cone, Trotter error
b = "$bt$ & $L$ & hardware & Trotter circuit & continuous time & truncation bias \\\\\n\\midrule\n"
for r in rows("si_flipflop"):
    b += (f"{float(r['bt']):.0f} & {r['L']} & {fe(r['hw'], r['hw_err'])} & {f(r['trotter'])} & "
          f"{f(r['continuous'])} & {float(r['bias_L']):.0e} \\\\\n")
add(1, "tab:s_flipflop", "\\textbf{Flip-flop chain, 100 spins.} Echo-corrected hardware (standard error in units of "
    "the last digit), exact 100-spin Trotter circuit (free fermions), continuous-time evolution, and the truncation "
    "bias $G_{\\rm all}-G_L$: the exact signal summed over all pairs minus the signal restricted to $|j-l|\\le L$ "
    "(unrestricted minus restricted).", "cccccc", b)

b = ("System & $bt$ & $L$ & $G_{L}$ & $\\sigma_L$ & $\\sigma_L^{\\rm tot}$ & $\\sigma_{\\rm all}$ & "
     "$G_{L+3}-G_L$ & $G_{L-2}-G_L$ \\\\\n\\midrule\n")
for r in rows("si_cone"):
    b += (f"{r['system']} & {float(r['bt']):.1f} & {r['L']} & {f(r['G_L'])} & {f(r['err_L'])} & "
          f"{f(r['err_L_total'])} & {f(r['err_unrestricted'])} & {fe(r['d_Lp3'], r['d_Lp3_err'], 3, True)} & "
          f"{fe(r['d_Lm2'], r['d_Lm2_err'], 3, True)} \\\\\n")
add(1, "tab:s_cone", "\\textbf{Light-cone radius on hardware.} Echo-corrected signal of the 100-qubit dipolar chain "
    "(ibm\\_kingston) and the 149-qubit lattice with the radius $L$ used in the paper. Standard errors: "
    "$\\sigma_L$, sampling only (spread over random states); $\\sigma_L^{\\rm tot}$, sampling and echo-fit error in "
    "quadrature, as in all other tables and figures; $\\sigma_{\\rm all}$, sampling error of the unrestricted sum. "
    "Differences between radii are computed shot by shot from the same measurement records and carry their paired "
    "sampling error (in units of the last digit); the common echo factor only rescales them.", "lcccccccc", b)

if have("si_refunc"):
    tr = {}
    for r in rows("si_refunc"):
        if r["quantity"].startswith("trotter"):
            tr.setdefault(r["quantity"], []).append(r)
    b = "$b\\tau$ & " + " & ".join(f"$n_{{\\rm T}}={k}$" for k in range(1, 9)) + " \\\\\n\\midrule\n"
    for q, lab in (("trotter_btau0.3", "0.3"), ("trotter_btau0.6", "0.6")):
        v = [f(r["d"], 3, True) for r in tr[q]] + ["--"] * (8 - len(tr[q]))
        b += f"{lab} & " + " & ".join(v) + " \\\\\n"
    add(1, "tab:s_trotter", "\\textbf{Trotter error of the range-2 swap-network circuit.} Exact trace of a 10-spin "
        "open dipolar chain, circuit minus continuous-time signal after $n_{\\rm T}$ steps (an 8-spin chain gives the "
        "same values to 0.003). Odd $n_{\\rm T}$ end on a pass of the swap network that is not paired with its "
        "reverse. References use the identical gate list, so this error cancels between hardware and reference.",
        "ccccccccc", b)

# ======================================================================= S2: one-dimensional references
ref = {(r["run"], round(float(r["bt"]), 2)): r for r in rows("si_refs1d")}
unc = {round(float(r["bt"]), 1): r for r in rows("si_refunc") if r["quantity"] == "chain"} if have("si_refunc") else {}
b = ("$bt$ & $N=16$ & 18 & 20 & 22 & $1/n\\to100$ & site-resolved & extrap.$-$site & centre, $N=22$ & "
     "bulk, site \\\\\n\\midrule\n")
for r in rows("si_chain"):
    bt = round(float(r["bt"]), 1)
    q = ref[("dipolar kingston", round(float(r["bt"]), 2))]
    u = unc.get(bt)
    site = fe(q["ref_100"], u["f"]) if u else f(q["ref_100"])
    b += (f"{bt:.1f} & {f(r['G_N16'])} & {f(r['G_N18'])} & {f(r['G_N20'])} & {f(r['G_N22'])} & "
          f"{f(r['G_100_extrap'])} & {site} & {f(float(r['G_100_extrap']) - float(q['ref_100']), 3, True)} & "
          f"{f(r['centre_G_N22'])} & {f(q['ref_bulk'])} \\\\\n")
add(2, "tab:s_chain", "\\textbf{Finite-size convergence of the dipolar-chain reference} (identical gate list, "
    "$b\\tau = 0.3$). Chain averages of open $N$-spin chains (typicality; two vectors up to $N = 20$, one above), "
    "their linear extrapolation in $1/n$ to $n = 100$, the site-resolved 100-spin reference used in the paper "
    "(typicality standard error from three vectors per site, in units of the last digit), the difference between "
    "the two 100-spin estimates computed from unrounded values, and bulk values from the central site of a 22-spin "
    "chain and from the site-resolved calculation.", "cccccccccc", b)

if unc:
    b = "$bt$ & seed 1 (Table~@@T:s_chain@@) & published (Table~@@T:s_refs1d_a@@) & seed 11 & largest difference \\\\\n\\midrule\n"
    for bt, u in sorted(unc.items()):
        v = [float(u["a"]), float(u["d"]), float(u["b"])]
        b += f"{bt:.1f} & {f(v[0], 4)} & {f(v[1], 4)} & {f(v[2], 4)} & {f(max(v) - min(v), 4)} \\\\\n"
    add(2, "tab:s_n20", "\\textbf{Three independent typicality realizations of the 20-spin chain average} "
        "(identical gate list). Each uses random vectors drawn with a different seed; their spread, at most 0.002, "
        "is the statistical uncertainty of the 20-spin reference and explains the small differences between "
        "Tables~@@T:s_chain@@ and @@T:s_refs1d_a@@.", "ccccc", b)

ext = {round(float(r["bt"]), 1): float(r["G_100_extrap"]) for r in rows("si_chain")}
b = "Run & $bt$ & hardware & 20-spin & 100-spin & $1/n\\to100$ & $\\Delta G$ & $z_{100}$ \\\\\n\\midrule\n"
for run, lab in (("dipolar kingston", "K"), ("dipolar marrakesh", "M")):
    for r in rows("si_refs1d"):
        if r["run"] != run:
            continue
        dg = float(r["hw_all"]) - float(r["ref_100"])
        b += (f"{lab} & {float(r['bt']):.1f} & {fe(r['hw_all'], r['hw_all_err'])} & {f(r['ref_N20_published'])} & "
              f"{f(r['ref_100'])} & {f(ext[round(float(r['bt']), 1)])} & {f(dg, 3, True)} & "
              f"{f(dg / float(r['hw_all_err']), 1, True)} \\\\\n")
    b += "\\midrule\n"
b = b[: -len("\\midrule\n")]
add(2, "tab:s_refs1d_a", "\\textbf{Dipolar chains against the 20-spin and 100-spin references.} Echo-corrected "
    "hardware (K: ibm\\_kingston, M: ibm\\_marrakesh; total standard error in units of the last digit), the published "
    "20-spin chain average, the site-resolved 100-spin reference, the independent $1/n$ extrapolation, "
    "$\\Delta G = G_{\\rm HW}-G_{100}$ and $z_{100} = \\Delta G/\\sigma$.", "lccccccc", b)

b = "Column & $bt$ & hardware & 17-site window & 100-spin & $\\Delta G$ & $z_{100}$ \\\\\n\\midrule\n"
for run, lab in (("fluoridated75", "75\\% F"), ("fluoridated50", "50\\% F"), ("fluoridated25", "25\\% F")):
    for r in rows("si_refs1d"):
        if r["run"] != run:
            continue
        dg = float(r["hw_all"]) - float(r["ref_100"])
        b += (f"{lab} & {float(r['bt']):.1f} & {fe(r['hw_all'], r['hw_all_err'])} & {f(r['ref_N20_published'])} & "
              f"{f(r['ref_100'])} & {f(dg, 3, True)} & {f(dg / float(r['hw_all_err']), 1, True)} \\\\\n")
    b += "\\midrule\n"
b = b[: -len("\\midrule\n")]
add(2, "tab:s_refs1d_b", "\\textbf{Mixed F/H columns on ibm\\_kingston against their references.} One random "
    "100-site column per composition. Echo-corrected hardware (total standard error in units of the last digit), the "
    "published reference from a single window of the column, the site-resolved 100-spin reference of the same column, "
    "$\\Delta G = G_{\\rm HW}-G_{100}$ and $z_{100}$. The pure chain (100\\% F) is in Table~@@T:s_refs1d_a@@.",
    "lcccccc", b)

cmp = {(r["comparison"], r["observable"], r["upto_bt"]): r for r in rows("si_compare1d")}
b = "Processor & Reference & $\\chi^2$/point & max $|z|$ & RMS & max $|\\Delta G|$ \\\\\n\\midrule\n"
for proc in ("kingston", "marrakesh"):
    for key, lab in ((f"dipolar {proc} vs N20 (as published)", "20-spin average"),
                     (f"dipolar {proc}", "100-spin, site-resolved"),
                     (f"dipolar {proc} vs 1/n extrapolation", "100-spin, $1/n$ extrapolation")):
        r = cmp.get((key, "all", "all"))
        if r is None:
            continue
        mx = r.get("extra1") or ""
        b += (f"ibm\\_{proc} & {lab} & {f(r['chi2'], 2)} & {f(r['maxz'], 1)} & {f(r['rms'])} & "
              f"{f(mx) if mx else '--'} \\\\\n")
    b += "\\midrule\n"
b = b[: -len("\\midrule\n")]
add(2, "tab:s_robust", "\\textbf{Dependence of the hardware bias on the reference} (dipolar chains, eight times to "
    "144~$\\mu$s, total errors). The two 100-spin references are constructed independently: site-resolved "
    "assembly from an 18-spin chain, and linear extrapolation of 16- to 22-spin chain averages in $1/n$; they "
    "differ by at most 0.011 (Table~@@T:s_chain@@), small compared with the deviations.", "llcccc", b)

order = [("dipolar kingston", "100"), ("fluoridated75", "75"), ("fluoridated50", "50"), ("fluoridated25", "25")]
b = "$bt$ & " + " & ".join(f"{a}$\\to${c}\\%" for (_, a), (_, c) in zip(order, order[1:])) + " & ref.\\ spread \\\\\n\\midrule\n"
bts = sorted({round(float(r["bt"]), 2) for r in rows("si_refs1d") if r["run"] == "fluoridated50"})
resid_all = []
for bt in bts:
    cells, refs = [], [float(ref[(run, bt)]["ref_100"]) for run, _ in order]
    for (ra, _), (rb, _) in zip(order, order[1:]):
        a, c = ref[(ra, bt)], ref[(rb, bt)]
        hs = float(c["hw_all"]) - float(a["hw_all"])
        rs = float(c["ref_100"]) - float(a["ref_100"])
        er = np.hypot(float(a["hw_all_err"]), float(c["hw_all_err"]))
        resid_all.append(hs - rs)
        cells.append(f"{f(hs, 3, True)} / {f(rs, 3, True)} / {fe(hs - rs, er, 3, True)}")
    b += f"{bt:.1f} & " + " & ".join(cells) + f" & {f(max(refs) - min(refs))} \\\\\n"
fl = ""
if have("si_fluoride"):
    fr = {}
    for r in rows("si_fluoride"):
        fr.setdefault(float(r["fraction"]), []).append(float(r["G_bt0.9"]))
    fracs = [k for k in sorted(fr, reverse=True)]
    wsd = {k: np.std(fr[k], ddof=1) if len(fr[k]) > 1 else 0.0 for k in fracs}
    csd = {k: wsd[k] / np.sqrt(5) for k in fracs}
    ssd = [np.hypot(csd[a], csd[b_]) for a, b_ in zip(fracs[:-1], fracs[1:])]
    nar = max(len(v) for v in fr.values())
    lst = lambda xs: ', '.join(xs[:-1]) + ' and ' + xs[-1]
    pct = [f"{int(round(100 * k))}" for k in fracs if k < 1]
    fl = (f" Arrangement variability: exact 20-spin windows of {nar} random arrangements at {', '.join(pct[:-1])} and "
          f"{pct[-1]}\\% F give standard deviations of "
          f"{lst([f'{wsd[k]:.3f}' for k in fracs if k < 1])} at $bt = 0.9$, which imply "
          f"{lst([f'{csd[k]:.3f}' for k in fracs if k < 1])} between independent 100-site columns (five windows) "
          f"and {lst([f'{x:.3f}' for x in ssd])} for the three steps.")
add(2, "tab:s_steps", "\\textbf{Composition differences at all sampled times} (ibm\\_kingston). For neighbouring "
    "compositions: hardware step / step of the 100-spin references / residual (hardware minus reference, standard "
    "error of independent runs in units of the last digit). Last column: spread of the four references, largest at "
    "$bt = 0.9$." + fl, "ccccc", b)

# ======================================================================= S3: signed shells
b = ("Centres & $bt$ & $\\delta_{\\rm tot}$ & $\\sum_d|\\delta_d|$ & $\\mathcal{C}$ & $\\max_{d\\le2}|\\delta_d|$ & "
     "$\\Delta$ref ($d\\le2$) & $\\Delta$ref ($d>2$) \\\\\n\\midrule\n")
se = {}
if have("si_shells_err"):
    for r in rows("si_shells_err"):
        se[(r["centre_type"], round(float(r["bt"]), 1), r["shell"])] = r
for r in rows("si_shells_summary"):
    k = (r["centre_type"], round(float(r["bt"]), 1), "total")
    tot = fe(r["total_residual"], np.hypot(float(se[k]["hw_err"]), float(se[k]["hw_err_echo"])), 3, True) \
        if k in se else f(r["total_residual"], 3, True)
    b += (f"degree {r['centre_type'][1]} & {float(r['bt']):.1f} & {tot} & "
          f"{f(r['sum_abs_residual'])} & {f(r['C'], 2)} & {f(r['max_abs_near'])} & {f(r['max_ref_change_near'])} & "
          f"{f(r['max_ref_change_far'])} \\\\\n")
add(3, "tab:s_shells", "\\textbf{Cancellation of shell residuals on the 149-qubit lattice} relative to 22-site "
    "reference patches. $\\delta_{\\rm tot} = \\sum_d\\delta_d$: residual of the light-cone total (standard error, "
    "sampling and echo fit, in units of the last digit); $\\mathcal{C} = 1-|\\delta_{\\rm tot}|/\\sum_d|\\delta_d|$, "
    "the cancellation fraction (0: all residuals have the same sign; 1: complete cancellation); the largest "
    "near-shell residual; and the largest change of the reference shells between 18- and 22-site patches for near "
    "and outer shells.", "lccccccc", b)

if se:
    maxd = max(int(k[2]) for k in se if k[2] != "total")
    b = "Centres & $bt$ & " + " & ".join(f"$d={d}$" for d in range(maxd + 1)) + " \\\\\n\\midrule\n"
    for typ in ("d3", "d2"):
        for bt in sorted({k[1] for k in se if k[0] == typ}):
            cells = []
            for d in range(maxd + 1):
                r = se.get((typ, bt, str(d)))
                cells.append(f"{float(r['delta']) * 1e3:+.0f}({float(r['hw_err']) * 1e3:.0f})".replace("-", "$-$")
                             if r else "--")
            b += f"degree {typ[1]} & {bt:.1f} & " + " & ".join(cells) + " \\\\\n"
    add(3, "tab:s_delta", "\\textbf{Signed shell residuals} $\\delta_d = S_d^{\\rm HW}-S_d^{\\rm ref}$ (units of "
        "$10^{-3}$; sampling standard error of the shell in parentheses, all shells of a random state taken jointly) "
        "against 22-site patches around the most central site of each degree. Shells beyond the light-cone radius, or "
        "beyond $d = 6$ where no reference was stored, are omitted.", "ll" + "c" * (maxd + 1), b)

if have("si_shells_centres"):
    b = "$bt$ & bulk centres & degree 3 & degree 2 & weight of degree 3 & random states \\\\\n\\midrule\n"
    for r in rows("si_shells_centres"):
        b += (f"{float(r['bt']):.1f} & {r['n_centres']} & {r['n_degree3']} & {r['n_degree2']} & "
              f"{f(r['weight_degree3'], 2)} & {r['states']} \\\\\n")
    add(3, "tab:s_centres", "\\textbf{Bulk centres of the 149-qubit lattice.} The bulk signal (main text, "
        "Table~6) averages the signal starting on every bulk site, defined as a site whose light cone contains at "
        "least 85\\% of the largest number of sites; degree-3 and degree-2 centres therefore enter with the weights "
        "given. The shell analysis treats the two classes separately.", "cccccc", b)

# ======================================================================= S4: ZNE disagreement, LORO, raw shells
if have("si_zne_dinf"):
    zd = rows("si_zne_disagreement")
    fits = rows("si_zne_dinf")
    show = ("0.2", "0.5", "1")
    b = ("$bt$ & " + " & ".join(f"$D({s})$" for s in show) + " & $D_\\infty^2$ (95\\% interval) & $D_\\infty$ & "
         "$D_\\infty$: $f\\le0.5$ & $D_\\infty$: $f\\ge0.5$ & stat.\\ share \\\\\n\\midrule\n")
    for bt in ("2", "3", "3.6"):
        d = []
        for s in show:
            v = [float(x["value"]) for x in zd if x["bt"] == bt and x["fraction"] == s and "-" in x["pair_or_method"]
                 and "rich" not in x["pair_or_method"]]
            d.append(np.sqrt(np.mean(v)))
        fr = {x["fractions"]: x for x in fits if x["bt"] == bt}
        a = fr["all nine"]
        i2 = lambda v: f"{float(v) * 1e4:+.2f}".replace("-", "$-$")
        b += (f"{float(bt):.1f} & " + " & ".join(f"{v:.3f}" for v in d) +
              f" & {i2(a['Dinf2'])} ({i2(a['boot_lo_Dinf2'])}, {i2(a['boot_hi_Dinf2'])}) & {f(a['Dinf'])} & "
              f"{f(fr['0.2-0.5']['Dinf'])} & {f(fr['0.5-1.0']['Dinf'])} & "
              f"{float(a['stat_share_f1']):.0%} \\\\\n").replace("%", "\\%")
    add(4, "tab:s_zne", "\\textbf{Disagreement between extrapolation methods and its sampling dependence.} $D(f)$: "
        "RMS difference over the six near shells, from the mean of $D^2$ over pairs of \\texttt{lin12}, "
        "\\texttt{linfit} and \\texttt{rawexp} (the pairs defined on the full data), using a random fraction $f$ of "
        "the random states (100 subsamples per fraction; all methods evaluated on the same subsample). $D_\\infty^2$ "
        "(units of $10^{-4}$) from a least-squares fit $D^2 = D_\\infty^2 + a/f$ to nine fractions $f = 0.2, 0.3, "
        "\\dots, 1$; its 95\\% interval from 100 bootstrap resamples of the random states, each repeating the "
        "subsampling (20 subsamples per fraction) and the fit. $D_\\infty = \\max(D_\\infty^2,0)^{1/2}$ from all nine "
        "fractions and from the low and high halves; statistical share $a/D(1)^2$. A negative $D_\\infty^2$ means "
        "that the model attributes the whole disagreement to sampling. At $bt = 3.6$ \\texttt{rawexp} is undefined on the "
        "full data, so only \\texttt{lin12} and \\texttt{linfit} are compared.", "ccccccccc", b)

    und = rows("si_zne_undefined")
    b = "$bt$ & Method & " + " & ".join(f"$f={x}$" for x in ("0.2", "0.4", "0.6", "0.8", "1")) + " \\\\\n\\midrule\n"
    for bt in ("2", "3", "3.6"):
        for m in ("lin12", "linfit", "rich", "rawexp"):
            v = {x["fraction"]: x for x in und if x["bt"] == bt and x["method"] == m}
            if not any(int(x["undefined"]) for x in v.values()):
                continue
            b += (f"{float(bt):.1f} & \\texttt{{{m}}} & " + " & ".join(
                f"{v[s]['undefined']}/{v[s]['subsamples']}" for s in ("0.2", "0.4", "0.6", "0.8", "1")) + " \\\\\n")
    add(4, "tab:s_undef", "\\textbf{Undefined extrapolations in the subsamples} (number of subsamples in which at "
        "least one of the six shells changes sign between noise levels, so that \\texttt{rawexp} is undefined). "
        "Methods not listed were defined in every subsample. A method undefined on the full data (\\texttt{rawexp} "
        "at $bt = 3.6$) is excluded from the pairs at every $f$, so the set of compared pairs does not change with "
        "$f$.", "cccccccc", b)

b = "$bt$ & Method & Runs & RMS & $\\chi^2$/point & max $|z|$ \\\\\n\\midrule\n"
for r in rows("si_zne_loro"):
    und_ = r["undefined_shells"] != "0"
    b += (f"{float(r['bt']):.1f} & \\texttt{{{r['method']}}} & {r['runs']} & "
          + ("\\multicolumn{3}{c}{undefined (sign change)}" if und_ else
             f"{f(r['rms'])} & {f(r['chi2_boot'], 2)} & {f(r['maxz_boot'], 1)}") + " \\\\\n")
add(4, "tab:s_loro", "\\textbf{Leave-one-run-out test of the two extrapolations fixed in advance} (bootstrap errors, "
    "1000 resamples, as in the Methods of the main text). Pass: $\\chi^2$ per point $\\le2$ and every shell within "
    "$3\\sigma$. Run labels are those of the archived data files.", "cclccc", b)

if have("si_zne_bt36_raw"):
    b = ("Centres & $d$ & reference & $\\lambda_1$ & $S(\\lambda_1)$ & $\\lambda_2$ & $S(\\lambda_2)$ & $\\lambda_3$ & "
         "$S(\\lambda_3)$ \\\\\n\\midrule\n")
    raw = rows("si_zne_bt36_raw")
    for r in raw:
        b += (f"degree {r['centre_type'][1]} & {r['shell']} & {f(r['exact'], 3, True)} & "
              + " & ".join(f"{float(r[f'lambda_{i}']):.2f} & {fe(r[f'raw_{i}'], r[f'raw_err_{i}'], 4, True)}"
                           for i in range(3)) + " \\\\\n")
    r = raw[0]
    b += ("\\midrule\necho $F$ & & & " + " & ".join(
        f"{float(r[f'lambda_{i}']):.2f} & {fe(r[f'echo_{i}'], r[f'echo_err_{i}'])}" for i in range(3)) + " \\\\\n")
    add(4, "tab:s_raw36", "\\textbf{Raw near-shell values at $bt = 3.6$} (three merged pre-registered runs; not divided "
        "by the echo) and the exact near-shell reference, at the noise levels $\\lambda$ from gate counts, with sampling "
        "standard errors in units of the last digit, and the echo fidelity of the bulk centres. \\texttt{rawexp} fits "
        "$S_0e^{-\\gamma\\lambda}$ to each row and is undefined when a row changes sign.", "llccccccc", b)

# ======================================================================= S5: sampling
b = "Experiment & $bt$ & states & $V$ & $W$ & $W/V$ (shots) & state share at 32 shots \\\\\n\\midrule\n"
for r in rows("si_sampling"):
    V, W, m = float(r["V_between"]), float(r["W_within"]), float(r["shots_per_state"])
    lab = r["experiment"].replace("1D", "100 qubits:").replace("2D lattice (merged)", "149 qubits: 2D lattice")
    b += (f"{lab} & {float(r['bt']):.1f} & {r['states']} & {V:.4f} & {W:.3f} & {float(r['W_over_V']):.0f} & "
          f"{V / (V + W / m):.0%} \\\\\n").replace("%", "\\%")
add(5, "tab:s_sampling", "\\textbf{Variance decomposition of the estimator.} $V$: variance of the single-state "
    "signal between random states; $W$: shot-noise variance of one shot. With $m$ shots per state the variance of "
    "the mean over $n$ states is $(V + W/m)/n$; the last column is $V/(V+W/32)$.", "lcccccc", b)

# ======================================================================= S6: environment
env = rows("si_env")
er = {float(r["bt"]): r for r in env if r["quantity"] == "shift_err"}
it = {float(r["bt"]): r for r in env if r["quantity"] == "interaction"}
b = "$bt$ & time ($\\mu$s) & P + F & P only & F only & interaction \\\\\n\\midrule\n"
for r in env:
    if r["quantity"] == "shift":
        t = float(r["bt"])
        e = er.get(t)
        cell = (lambda v, k: f"{f(v, 4, True)}({float(e[k]) * 1e4:.0f})") if e else (lambda v, k: f(v, 4, True))
        inter = f"{f(it[t]['a'], 4, True)}({float(it[t]['b']) * 1e4:.0f})" if t in it else "--"
        b += (f"{t:.1f} & {t / B1_PER_US:.0f} & {cell(r['a'], 'a')} & {cell(r['b'], 'b')} & {cell(r['c'], 'c')} & "
              f"{inter} \\\\\n")
add(6, "tab:s_env", "\\textbf{Origin of the environment shift} (exact 20-spin circuits, identical gate list): shift "
    "B$-$A with $^{31}$P and neighbouring-column $^{19}$F fields, with $^{31}$P fields only and with neighbouring-column "
    "fields only, and the interaction term $\\Delta_{\\rm int} = \\Delta_{\\rm P+F}-\\Delta_{\\rm P}-\\Delta_{\\rm F}$. "
    "Standard errors from the averaging over environment configurations and typicality vectors, in units of "
    "$10^{-4}$. The separate contributions need not be additive, because the fields enter the dynamics nonlinearly.",
    "cccccc", b)

b = "$bt$ & echo ratio B/A (K) & estimate (K) & measured (K) & echo ratio B/A (M) & estimate (M) & measured (M) \\\\\n\\midrule\n"
kb = [r for r in env if r["quantity"] == "compile_bound_env_ab"]
mb = [r for r in env if r["quantity"] == "compile_bound_env_ab_marrakesh"]
for k, m in zip(kb, mb):
    b += (f"{float(k['bt']):.1f} & {f(k['c'])} & {f(k['b'], 4, True)} & {f(k['a'], 3, True)} & {f(m['c'])} & "
          f"{f(m['b'], 4, True)} & {f(m['a'], 3, True)} \\\\\n")
add(6, "tab:s_compile", "\\textbf{Estimated compilation-induced shift under a multiplicative damping model.} Ratio of "
    "the echo fidelities of B and A runs, and the shift $G_A(F_B/F_A - 1)$ that would result if the extra two-qubit "
    "gates of B damped the signal by a common factor that the echo correction did not remove, against the measured "
    "shift (K: ibm\\_kingston, M: ibm\\_marrakesh). This estimate assumes the echo model and is not a bound on "
    "arbitrary compilation errors; Table~@@T:s_control@@ tests for such a shift directly.", "ccccccc", b)

ctrl = {}
if have("si_control"):      # needs the compilation-control runs (Zenodo version 2)
    for r in rows("si_control"):
        ctrl.setdefault(r["comparison"], []).append(r)
CA, BC, BA = ("compilation control, C - A (exact 0)", "shift kingston, B - C (same compilation)",
              "shift kingston, same day")
b = ("$bt$ & time ($\\mu$s) & C$-$A & B$-$C & B$-$A & reference shift \\\\\n\\midrule\n")
for ca, bc, ba in zip(ctrl.get(CA, []), ctrl.get(BC, []), ctrl.get(BA, [])):
    cell = lambda r: fe(r["hw"], r["hw_err"], 3, True)
    b += (f"{float(ca['bt']):.1f} & {float(ca['t_us']):.0f} & {cell(ca)} & {cell(bc)} & {cell(ba)} & "
          f"{f(ba['exact'], 3, True)} \\\\\n")
if ctrl:
    add(6, "tab:s_control", "\\textbf{Compilation control on ibm\\_kingston.} Three runs on one day on the qubits, "
        "random states and environment draws of the A/B test: chain only (A), chain with environment (B), and the "
        "environment circuit with every field bound to zero (C), which has the compilation and two-qubit gates of B "
        "and the physics of A. Differences of echo-corrected signals, standard errors in units of the last digit "
        "(independent-run errors; pairing by random state lowers them by 5--10\\%). C$-$A tests for a shift caused by "
        "compilation (exact value 0); B$-$C isolates the physical environment at identical compilation.",
        "cccccc", b)

# ======================================================================= write
numbers = {}
for i, (sec, label, _) in enumerate(sorted(out, key=lambda t: t[0])):
    numbers[label] = f"S{i + 1}"


def resolve(text):
    """Cross-references between Supplementary tables (the main text uses si_table_numbers.json instead)."""
    for k in numbers:
        text = text.replace(f"@@T:{k[4:]}@@", f"\\ref{{{k}}}")
    return text


(ROOT / "figures" / "paper").mkdir(parents=True, exist_ok=True)
for sec in range(1, 7):
    text = "".join(t for s, _, t in sorted(out, key=lambda t: t[0]) if s == sec)
    (ROOT / "figures" / "paper" / f"si_tables_s{sec}.tex").write_text(resolve(text), encoding="utf-8")
(ROOT / "figures" / "paper" / "si_table_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
print("wrote figures/paper/si_tables_s1..s6.tex,", len(out), "tables:", ", ".join(f"{k} {v}" for k, v in numbers.items()))
