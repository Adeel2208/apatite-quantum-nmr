"""Recover the measured fluorapatite multi-pulse FID from the authors' own vector figure.

Source: arXiv:1910.10574, "The exact solution for the free induction decay in a
quasi-one-dimensional system in a multi-pulse NMR experiment" (published in
Phys. Lett. A, 2019). Fig. 3 (file multipulse_fid_3.eps in the arXiv source) shows the
19F signal of a fluorapatite single crystal (Bruker Avance III, 9.4 T, 376.6 MHz) for
five pulse spacings tau = 0.8, 0.82, 0.84, 0.88, 1.0 us, 64 points each.

The EPS was written by Mathematica: every marker is drawn at an exact position, so the
points are recovered from the file itself, not traced by eye. Axes are calibrated from the
drawn tick marks. Checks (printed when run):
  1. point spacing in each series equals the paper's cycle time 12 (tau + t_p), t_p = 0.76 us
  2. the paper's theory curve, recovered the same way, matches J0(2 D t), D = 15.5e3 s^-1

Run:  python data/experimental/extract_multipulse.py
Output: data/experimental/fluorapatite_multipulse_1910.10574.csv
"""
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy.special import j0

HERE = Path(__file__).parent
RAW = HERE / "raw" / "arXiv_1910.10574.tar.gz"
OUT = HERE / "fluorapatite_multipulse_1910.10574.csv"
NUM = r"(-?[\d.]+)"

# Axis calibration from the tick marks drawn in the figure (page points; y grows downward).
X0, X_PER_US = 77.16, (352.079 - 77.16) / 1200.0    # t = 0 tick and 1200 us tick
Y0, Y_PER_UNIT = 166.679, (166.679 - 33.403) / 1.0   # G = 0 axis and G = 1.0 tick

# Marker glyph -> pulse spacing tau (us), assigned by the cycle-time check below.
GLYPH_TAU = {"\\346": 0.80, "\\340": 0.82, "\\354": 0.84, "\\362": 0.88, "\\364": 1.00}
T_PULSE = 0.76  # us, 90-degree pulse length stated in the paper
D_PAPER = 15.5e3  # s^-1, value fitted in the paper


def load_eps():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request("https://arxiv.org/e-print/1910.10574",
                                     headers={"User-Agent": "research-script"})
        RAW.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    with tarfile.open(RAW) as tar:
        data = tar.extractfile("multipulse_fid_3.eps").read().decode("latin-1")
    data = re.sub(r"%%BeginResource: font.*?%%EndResource", "", data, flags=re.S)
    return [line.strip() for line in data.splitlines()]


def markers(lines):
    """(glyph, x, y) for every marker: translation + centre of its clip box."""
    out, cur = [], None
    for k, line in enumerate(lines):
        m = re.match(rf"^\[1 0 0 1 {NUM} {NUM} \]\s+concat$", line)
        if m:
            cur = (float(m.group(1)), float(m.group(2)), k)
            continue
        t = re.match(r"^\((.*)\)\s*N$", line)
        if t and cur and t.group(1) in GLYPH_TAU:
            for j in range(cur[2], k):
                a = re.match(rf"^np {NUM} {NUM} m$", lines[j])
                c = re.match(rf"^{NUM} {NUM} L$", lines[j + 2]) if a else None
                if c:
                    cx = cur[0] + (float(a.group(1)) + float(c.group(1))) / 2
                    cy = cur[1] + (float(a.group(2)) + float(c.group(2))) / 2
                    out.append((t.group(1), cx, cy))
                    break
    return out


def theory_curve(lines):
    """Longest polyline in the figure = the paper's theory curve J0(2Dt)."""
    best, run = [], []
    for line in lines:
        m = re.match(rf"^{NUM} {NUM} (m|L)$", line)
        if m and m.group(3) == "L" and run:
            run.append((float(m.group(1)), float(m.group(2))))
        elif m:
            run = [(float(m.group(1)), float(m.group(2)))]
        else:
            best = run if len(run) > len(best) else best
            run = []
    return np.array(best)


def to_data(x, y):
    return (np.asarray(x) - X0) / X_PER_US, (Y0 - np.asarray(y)) / Y_PER_UNIT


def main():
    lines = load_eps()
    pts = markers(lines)
    rows = []
    print("series  points  spacing(us)  expected 12(tau+tp)")
    for glyph, tau in GLYPH_TAU.items():
        xy = np.array([(x, y) for g, x, y in pts if g == glyph])
        t, g = to_data(xy[:, 0], xy[:, 1])
        spacing = np.polyfit(np.arange(len(t)), t, 1)[0]
        print(f"tau={tau:4.2f}  {len(t):5d}   {spacing:9.2f}    {12 * (tau + T_PULSE):9.2f}")
        rows += [(tau, ti, gi) for ti, gi in zip(t, g)]

    curve = theory_curve(lines)
    tc, gc = to_data(curve[:, 0], curve[:, 1])
    keep = (tc > 0) & (tc < 1400)
    rms = np.sqrt(np.mean((gc[keep] - j0(2 * D_PAPER * tc[keep] * 1e-6)) ** 2))
    print(f"theory curve: {keep.sum()} points, RMS difference from J0(2Dt) = {rms:.4f} (calibration check)")

    with open(OUT, "w") as f:
        f.write("# Recovered from arXiv:1910.10574 Fig. 3 (multipulse_fid_3.eps), fluorapatite 19F, 9.4 T\n")
        f.write("# tau_us = pulse spacing; t_us = irradiation time; G = normalised signal\n")
        f.write("# position precision: +/-0.5 pt => +/-2.2 us in t and +/-0.004 in G\n")
        f.write("tau_us,t_us,G\n")
        for tau, t, g in rows:
            f.write(f"{tau:.2f},{t:.2f},{g:.4f}\n")
    print(f"saved {OUT} ({len(rows)} measured points)")


if __name__ == "__main__":
    main()
