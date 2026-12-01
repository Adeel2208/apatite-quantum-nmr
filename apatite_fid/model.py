"""Dipolar spin-chain model shared by the classical references and the quantum circuits.

Spins sit on a straight line: an apatite column along the crystal c-axis. In pure
fluorapatite every site is 19F. In fluoridated hydroxyapatite (e.g. treated enamel),
sites are a random mix of 19F and 1H (from OH-).

Coupling between sites i and j, at distance r = |i - j| lattice spacings:
    b_ij = b1 * g_i * g_j / r^3,   g = gyromagnetic ratio relative to 19F

* same species (F-F or H-H), secular homonuclear:
      H_ij = b_ij (2 Iz Iz - Ix Ix - Iy Iy) = (b_ij / 4)(2 ZZ - XX - YY)
* different species (F-H), secular heteronuclear (Larmor frequencies differ, so the
  flip-flop part averages out):
      H_ij = 2 b_ij Iz Iz = (b_ij / 2) ZZ

Simplification: sites are equally spaced (c/2 = 3.44 Angstrom). Real OH protons are
displaced from the F positions by about 1 Angstrom along c.
"""
from dataclasses import dataclass

import numpy as np

# Physical constants (SI) and fluorapatite structure.
MU0_OVER_4PI = 1e-7                 # T m / A
HBAR = 1.054571817e-34              # J s
GAMMA_F = 2 * np.pi * 40.0776e6     # rad s^-1 T^-1, 19F
GAMMA_H = 2 * np.pi * 42.5774e6     # rad s^-1 T^-1, 1H
C_AXIS = 6.849e-10                  # m, fluorapatite lattice constant c (Starkov & Fine, arXiv:1911.00990)
F_SPACING = C_AXIS / 2              # m, F-F distance along a chain


def dipolar_b1(spacing=F_SPACING, theta=0.0, gamma=GAMMA_F):
    """Nearest-neighbour secular coupling b (rad/s) for H = b (3 Iz Iz - I.I), from first principles.

    b = (mu0/4pi) gamma^2 hbar / r^3 * |1 - 3 cos^2 theta| / 2, theta = angle between chain and B0.
    The overall sign does not change the FID, so the magnitude is used.
    """
    return MU0_OVER_4PI * gamma ** 2 * HBAR / spacing ** 3 * abs(1 - 3 * np.cos(theta) ** 2) / 2


# Fluorapatite with B0 along the c-axis (the setting of Engelsberg et al., PRB 7, 924 (1973)).
B1_FLUORAPATITE = dipolar_b1()      # ~1.665e4 rad/s

# Gyromagnetic ratios relative to 19F.
GAMMA_RATIO = {"F": 1.0, "H": GAMMA_H / GAMMA_F}


@dataclass(frozen=True)
class Coupling:
    i: int
    j: int
    b: float          # rad/s
    flip: bool = True  # True: homonuclear (flip-flop kept); False: heteronuclear (ZZ only)


def make_species(n, fluoride_fraction=1.0, seed=0):
    """Random F/H column with the given fluoride fraction, e.g. 'FFHF...'."""
    if fluoride_fraction >= 1.0:
        return "F" * n
    rng = np.random.default_rng(seed)
    n_f = int(round(fluoride_fraction * n))
    sites = np.array(["F"] * n_f + ["H"] * (n - n_f))
    rng.shuffle(sites)
    return "".join(sites)


def chain_couplings(n, b1=B1_FLUORAPATITE, max_range=1, species=None):
    """Open-chain couplings up to `max_range` neighbours (1 = nearest only)."""
    species = species or "F" * n
    out = []
    for i in range(n):
        for j in range(i + 1, min(n, i + max_range + 1)):
            b = b1 * GAMMA_RATIO[species[i]] * GAMMA_RATIO[species[j]] / (j - i) ** 3
            out.append(Coupling(i, j, b, species[i] == species[j]))
    return out


def observed_sites(species, n):
    """Sites whose signal is recorded: the 19F spins."""
    species = species or "F" * n
    return [q for q, sp in enumerate(species) if sp == "F"]


def layers(couplings):
    """Split couplings into layers where no qubit appears twice (greedy edge colouring).

    Gates inside one layer commute and run in parallel. For nearest-neighbour chains
    this gives the usual even/odd bond layers.
    """
    remaining = sorted(couplings, key=lambda c: (c.j - c.i, c.i % 2, c.i))
    out = []
    while remaining:
        used, layer, rest = set(), [], []
        for c in remaining:
            if c.i in used or c.j in used:
                rest.append(c)
            else:
                layer.append(c)
                used.update((c.i, c.j))
        out.append(layer)
        remaining = rest
    return out


def pair_angles(b, tau, zz=True, flip=True):
    """Rotation angles so that RXX(ax) RYY(ay) RZZ(az) = exp(-i tau H_ij).

    Qiskit uses R_PP(theta) = exp(-i theta/2 PP), and XX, YY, ZZ commute on one pair,
    so the product is exact. Both homonuclear and heteronuclear pairs have ZZ weight b/2.
    zz=False drops ZZ (free-fermion XX check); flip=False drops XX and YY (heteronuclear).
    """
    ax = ay = -b * tau / 2.0 if flip else 0.0
    az = b * tau if zz else 0.0
    return ax, ay, az


def pair_unitary(c, tau, zz=True):
    """4x4 matrix exp(-i tau H_ij) in the basis |q_i q_j> = |00>,|01>,|10>,|11> (0 = up)."""
    from scipy.linalg import expm

    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0 + 0j, -1.0])
    h = np.zeros((4, 4), dtype=complex)
    if c.flip:
        h += -(c.b / 4.0) * (np.kron(x, x) + np.kron(y, y))
    if zz:
        h += (c.b / 2.0) * np.kron(z, z)
    return expm(-1j * tau * h)
