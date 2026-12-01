"""A/B test of the 3D crystal environment on hardware (same 100 qubits, same random signs).

Run A: fluorine chain only. Run B: chain + static 31P / neighbouring-chain fields (environment.py).
Each run is echo-corrected as usual (compare.analyse) and compared with the exact circuit reference for its own
model (env_reference.py); the hardware *shift* B - A is compared with the exact shift, and both runs with the 1973
measurement.

  python -m apatite_fid.env_ab_analysis results/<chain-only>.npz results/<environment>.npz
Writes results/env_ab.csv and figures/fig13_environment_hardware.png.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from .compare import analyse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("chain_run")
    p.add_argument("env_run")
    p.add_argument("--reference", default="results/env_reference.csv")
    p.add_argument("--tag", default="", help="suffix for output files (e.g. _marrakesh)")
    args = p.parse_args()

    _, a = analyse(args.chain_run, light_cone="auto")
    _, b = analyse(args.env_run, light_cone="auto")
    ref = {round(float(r["bt"]), 2): {k: float(v) for k, v in r.items()} for r in csv.DictReader(open(args.reference))}

    rows, z_a, z_b, z_d = [], [], [], []
    print(f"{'t(us)':>6s} {'exp':>7s} | {'A chain hw':>15s} {'exact':>7s} | {'B env hw':>15s} {'exact':>7s} | "
          f"{'shift hw':>15s} {'exact':>7s}")
    for ra, rb in zip(a, b):
        bt = round(ra["bt"], 2)
        r = ref[bt]
        ga, ea, gb, eb = ra["G_corr"], ra["G_corr_err"], rb["G_corr"], rb["G_corr_err"]
        ra_ref, rb_ref = r["G_chain"], r["G_env"]
        d, de = gb - ga, np.hypot(ea, eb)
        d_ref, d_ref_e = rb_ref - ra_ref, np.hypot(r["G_env_err"], r["G_chain_err"])
        z_a.append((ga - ra_ref) / np.hypot(ea, r["G_chain_err"]))
        z_b.append((gb - rb_ref) / np.hypot(eb, r["G_env_err"]))
        z_d.append((d - d_ref) / np.hypot(de, d_ref_e))
        exp = ra.get("G_experiment", np.nan)
        print(f"{ra['t_us']:6.1f} {exp:+7.3f} | {ga:+7.3f} ± {ea:.3f} {ra_ref:+7.3f} | {gb:+7.3f} ± {eb:.3f} {rb_ref:+7.3f} | "
              f"{d:+7.3f} ± {de:.3f} {d_ref:+7.3f}")
        rows.append([bt, ra["t_us"], exp, ga, ea, ra_ref, gb, eb, rb_ref, d, de, d_ref, ra.get("echo_fit", np.nan),
                     rb.get("echo_fit", np.nan)])

    chi = lambda z: float(np.mean(np.square(z)))
    print(f"\nHardware vs its own exact circuit: chain-only chi2/pt {chi(z_a):.2f} (max {np.max(np.abs(z_a)):.1f} sigma), "
          f"environment chi2/pt {chi(z_b):.2f} (max {np.max(np.abs(z_b)):.1f} sigma)")
    print(f"Shift B - A vs exact shift: chi2/pt {chi(z_d):.2f} (max {np.max(np.abs(z_d)):.1f} sigma)")
    arr = np.array(rows, dtype=float)
    ok = np.isfinite(arr[:, 2])
    rms = lambda col: float(np.sqrt(np.mean((arr[ok, col] - arr[ok, 2]) ** 2)))
    print(f"RMS vs 1973 crystal: hardware chain-only {rms(3):.4f}, hardware + environment {rms(6):.4f} "
          f"(exact: {rms(5):.4f} -> {rms(8):.4f})")
    late = ok & (arr[:, 1] > 120)
    if late.any():
        rl = lambda col: float(np.sqrt(np.mean((arr[late, col] - arr[late, 2]) ** 2)))
        print(f"  late times (> 120 us): hardware {rl(3):.4f} -> {rl(6):.4f}; exact {rl(5):.4f} -> {rl(8):.4f}")

    out = Path(f"results/env_ab{args.tag}.csv")
    with open(out, "w") as fh:
        fh.write("bt,t_us,G_experiment,hw_chain,hw_chain_err,exact_chain,hw_env,hw_env_err,exact_env,shift_hw,"
                 "shift_hw_err,shift_exact,echo_chain,echo_env\n")
        for r in rows:
            fh.write(",".join(f"{v:.5f}" for v in r) + "\n")
    print(f"saved {out}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .compare import _read_csv, DATA
    e = _read_csv(DATA / "fluorapatite_fid_engelsberg1973.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    ax.plot(e[:, 0], e[:, 1], "o", ms=3, color="tab:red", alpha=0.5, label="experiment 1973")
    t = arr[:, 1]
    ax.plot(t, arr[:, 5], "-", color="0.5", lw=1, label="exact circuit, chain only")
    ax.plot(t, arr[:, 8], "-", color="k", lw=1.2, label="exact circuit, chain + 3D environment")
    ax.errorbar(t, arr[:, 3], arr[:, 4], fmt="o", mfc="none", ms=5, capsize=2, color="tab:blue",
                label="IBM hardware, chain only")
    ax.errorbar(t + 2, arr[:, 6], arr[:, 7], fmt="s", ms=5, capsize=2, color="tab:green",
                label="IBM hardware, chain + 3D environment")
    ax.axhline(0, color="0.85"); ax.set_xlabel("time (µs)"); ax.set_ylabel("¹⁹F FID"); ax.legend(fontsize=7)
    ax.set_title("100 qubits: adding the crystal's 3D environment with error-free Rz gates", fontsize=9)
    fig.tight_layout(); fig.savefig(f"figures/fig13_environment_hardware{args.tag}.png", dpi=200)
    print(f"saved figures/fig13_environment_hardware{args.tag}.png")


if __name__ == "__main__":
    main()
