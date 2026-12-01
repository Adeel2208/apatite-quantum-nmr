"""Recover the measured 19F FID of fluorapatite (Engelsberg, Lowe & Carolan) from a vector figure.

Original measurement: M. Engelsberg, I. J. Lowe, J. L. Carolan, "Nuclear-Magnetic-Resonance
Line Shape of a Linear Chain of Spins", Phys. Rev. B 7, 924 (1973). Single crystal,
B0 parallel to the c-axis (the fluorine chains).

Source of the numbers: arXiv:1911.00990 (Starkov & Fine, "Free induction decays in nuclear
spin-1/2 lattices with small number of interacting neighbors: the cases of silicon and
fluorapatite"), Fig. "fluor_fid2" (file fluorapatite_fid_ver3.pdf in the arXiv source).
It plots the experimental FID together with three of their simulations:
  black = single fluorine chain, green = 3D fluorine lattice, magenta = 3D fluorine + phosphorus.
The figure was written by matplotlib, so every curve point is stored exactly in the PDF.

Checks (printed when run):
  1. tick marks are exactly linear (calibration residual ~ 0)
  2. the experimental curve is identical in a second figure of the same paper
     (fluorapatite_fid_ver4.pdf), which has a different page layout

Run:  python data/experimental/extract_engelsberg.py
Output: data/experimental/fluorapatite_fid_engelsberg1973.csv
        data/experimental/fluorapatite_fid_starkov_fine_simulations.csv
"""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pymupdf

HERE = Path(__file__).parent
RAW = HERE / "raw" / "arXiv_1911.00990.tar.gz"
OUT_EXP = HERE / "fluorapatite_fid_engelsberg1973.csv"
OUT_SIM = HERE / "fluorapatite_fid_starkov_fine_simulations.csv"

COLORS = {
    "experiment": (1.0, 0.65, 0.0),
    "fine_single_chain": (0.0, 0.0, 0.0),
    "fine_3d_fluorine": (0.0, 0.5, 0.0),
    "fine_3d_fluorine_phosphorus": (0.78, 0.08, 0.52),
    "fine_hybrid_full": (0.0, 0.0, 1.0),
}
X_TICKS = [0, 50, 100, 150, 200]                # us
Y_TICKS = [-0.25, 0.0, 0.25, 0.5, 0.75, 1.0]    # normalised signal


def load_pdf(name):
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request("https://arxiv.org/e-print/1911.00990",
                                     headers={"User-Agent": "research-script"})
        RAW.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    with tarfile.open(RAW) as tar:
        return pymupdf.open(stream=tar.extractfile(name).read(), filetype="pdf")[0]


def calibrate(page):
    """Linear maps page -> data from the tick marks (short black lines outside the frame)."""
    xt, yt = [], []
    for d in page.get_drawings():
        if len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        p, q = d["items"][0][1], d["items"][0][2]
        length = abs(p.x - q.x) + abs(p.y - q.y)
        if 1.5 < length < 2.5 and d["type"] == "fs":
            (xt if abs(p.x - q.x) < 1e-6 else yt).append(p.x if abs(p.x - q.x) < 1e-6 else p.y)
    xt, yt = sorted(set(xt)), sorted(set(yt), reverse=True)
    fx, fy = np.polyfit(xt, X_TICKS, 1), np.polyfit(yt, Y_TICKS, 1)
    res = max(np.abs(np.polyval(fx, xt) - X_TICKS).max(), np.abs(np.polyval(fy, yt) - Y_TICKS).max())
    return fx, fy, res


def curves(page, fx, fy):
    out = {}
    for d in page.get_drawings():
        col = tuple(round(c, 2) for c in (d.get("color") or ()))
        for name, c in COLORS.items():
            if col == c and len(d["items"]) > 10:
                pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
                xy = np.array([(np.polyval(fx, p.x), np.polyval(fy, p.y)) for p in pts])
                out[name] = xy
    return out


def main():
    page3 = load_pdf("fluorapatite_fid_ver3.pdf")
    fx, fy, res = calibrate(page3)
    print(f"tick calibration residual: {res:.2e}")
    c3 = curves(page3, fx, fy)

    page4 = load_pdf("fluorapatite_fid_ver4.pdf")
    fx4, fy4, res4 = calibrate(page4)
    c4 = curves(page4, fx4, fy4)
    exp3, exp4 = c3["experiment"], c4["experiment"]
    diff = np.abs(np.interp(exp4[:, 0], exp3[:, 0], exp3[:, 1]) - exp4[:, 1]).max()
    print(f"experiment curve: {len(exp3)} points; max difference between the two figures = {diff:.4f}")
    print(f"experiment at t=0: G = {exp3[0, 1]:.3f}; time range {exp3[0, 0]:.1f}-{exp3[-1, 0]:.1f} us")

    with open(OUT_EXP, "w") as f:
        f.write("# Engelsberg, Lowe & Carolan, PRB 7, 924 (1973): 19F FID of fluorapatite, B0 || c\n")
        f.write("# recovered from arXiv:1911.00990 (fluorapatite_fid_ver3.pdf, matplotlib vector data)\n")
        f.write("t_us,G\n")
        for t, g in exp3:
            f.write(f"{t:.3f},{g:.5f}\n")
    with open(OUT_SIM, "w") as f:
        f.write("# Starkov & Fine, arXiv:1911.00990: simulated 19F FIDs of fluorapatite (B0 || c)\n")
        f.write("curve,t_us,G\n")
        for name, xy in {**c3, **{k: v for k, v in c4.items() if k == "fine_hybrid_full"}}.items():
            if name != "experiment":
                for t, g in xy:
                    f.write(f"{name},{t:.3f},{g:.5f}\n")
    print(f"saved {OUT_EXP}\nsaved {OUT_SIM} (curves: {', '.join(k for k in COLORS if k != 'experiment')})")


if __name__ == "__main__":
    main()
