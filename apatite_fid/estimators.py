"""Turn measured bits into the physical signals, with statistical error bars.

Notation: s[r, j] = +/-1 is the random sign prepared on qubit j for row r,
x[r, k] = +/-1 is the measured outcome on qubit k (one or more shots per row).
"""
import numpy as np


def random_signs(rows, n, rng):
    """Random +/-1 signs and the matching circuit parameters (0 -> +1, pi -> -1)."""
    s = rng.choice([1, -1], size=(rows, n))
    return s, np.where(s > 0, 0.0, np.pi)


def bits_to_spins(bool_bits):
    """Bits (shots, n) with qubit k in column k -> spins +/-1 (0 -> +1, 1 -> -1)."""
    return 1 - 2 * np.asarray(bool_bits, dtype=int)


def _mean_and_error(samples, shots_per_state=1):
    """Mean and standard error. Shots of the same random state are averaged first,
    because they are not independent (the state itself is part of the randomness)."""
    samples = np.asarray(samples, dtype=float)
    if shots_per_state > 1:
        samples = samples.reshape(-1, shots_per_state).mean(axis=1)
    return samples.mean(), samples.std(ddof=1) / np.sqrt(len(samples))


def to_spin_order(x, order):
    """Reorder measured columns from qubit positions to spins (order[p] = spin at position p)."""
    out = np.empty_like(x)
    out[:, order] = x
    return out


def fid_estimate(s, x, light_cone=None, shots_per_state=1, sites=None):
    """G(t) = (1/N) sum_j s_j sum_k x_k, averaged over shots.

    Its mean is Tr[Ix(t) Ix] / Tr[Ix^2], with G(0) = 1. With light_cone = L, only pairs with
    |j - k| <= L are kept. Pairs further apart have no correlation yet and only add noise,
    so this lowers the error bar a lot on long chains. `sites` restricts the sum to the
    observed spins (the 19F sites of a mixed F/H chain).
    """
    idx = np.arange(s.shape[1]) if sites is None else np.asarray(sites)
    s, x = s[:, idx], x[:, idx]
    n = len(idx)
    if light_cone is None:
        samples = s.sum(axis=1) * x.sum(axis=1) / n
    else:
        mask = (np.abs(idx[:, None] - idx[None, :]) <= light_cone).astype(float)
        samples = np.einsum("rj,jk,rk->r", s, mask, x) / n
    return _mean_and_error(samples, shots_per_state)


def local_fid(s, x, dist, light_cone, centres, shots_per_state=1):
    """Average over `centres` j of  s_j * sum_{k: dist[j,k] <= light_cone} x_k  (any graph).

    Its mean is (1/|centres|) sum_j sum_k C_jk(t): the signal that starts on site j,
    collected from every site its light cone has reached. On a 2D lattice, choosing
    centres far from the chip's edge gives the bulk (infinite-lattice) value.
    """
    centres = np.asarray(centres)
    mask = (dist[centres] <= light_cone).astype(float)          # (centres, n)
    samples = np.einsum("rj,jk,rk->r", s[:, centres], mask, x) / len(centres)
    return _mean_and_error(samples, shots_per_state)


def echo_fidelity(s, x, shots_per_state=1, sites=None):
    """(1/N) sum_j s_j x_j. Ideal value is exactly 1 for every shot, so any loss is noise."""
    idx = slice(None) if sites is None else np.asarray(sites)
    return _mean_and_error((s[:, idx] * x[:, idx]).mean(axis=1), shots_per_state)


def autocorrelation(s, x, shots_per_state=1):
    """(1/N) sum_j z_j <Z_j(t)> for the XX-chain check (same formula as echo_fidelity)."""
    return echo_fidelity(s, x, shots_per_state)


def staggered_signal(s, x, shots_per_state=1, light_cone=None):
    """(1/N) sum_jk (-1)^(j+k) z_j <Z_k(t)> on the XY chain.

    This equals the measured multi-pulse NMR signal Tr[Iz(t) Iz] / Tr[Iz^2] of the
    double-quantum Hamiltonian used in arXiv:1910.10574: rotating every second spin by pi
    about x maps that Hamiltonian onto the XY chain and Iz onto the staggered magnetization.
    """
    sign = (-1) ** np.arange(s.shape[1])
    return fid_estimate(s * sign, x * sign, light_cone, shots_per_state)


def corrected(value, err, cal, cal_err):
    """Divide the signal by the echo fidelity measured at the same gate count."""
    v = value / cal
    e = abs(v) * np.sqrt((err / value) ** 2 + (cal_err / cal) ** 2) if value != 0 else err / cal
    return v, e
