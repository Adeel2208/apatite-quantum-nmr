"""Exact classical references for the dipolar chain (ground truth for every other result).

* exact_fid:   continuous-time infinite-temperature FID, G(t) = Tr[Ix(t) Ix] / Tr[Ix^2]
* trotter_fid: the same quantity for the exact Trotter circuit that runs on hardware,
               so hardware error and Trotter error can be separated.

H conserves total Iz, so every calculation is done per magnetization sector.
Ix only links sectors k and k+1. Practical up to N ~ 14-16 on a laptop.
"""
import argparse
from itertools import combinations
from math import comb

import numpy as np

from .model import B1_FLUORAPATITE, chain_couplings, layers


def sector_states(n, k):
    """All n-bit integers with k bits set (k = number of 'up' spins)."""
    states = []
    for ups in combinations(range(n), k):
        s = 0
        for q in ups:
            s |= 1 << q
        states.append(s)
    return np.array(states, dtype=np.int64)


def sector_hamiltonian(states, couplings, zz=True):
    """Real symmetric H in one Iz sector (rad/s). zz=False keeps only flip-flop terms."""
    index = {int(s): a for a, s in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    for a, s in enumerate(states):
        s = int(s)
        for c in couplings:
            zi = 0.5 if (s >> c.i) & 1 else -0.5
            zj = 0.5 if (s >> c.j) & 1 else -0.5
            if zz:
                h[a, a] += 2.0 * c.b * zi * zj
            if zi != zj:  # -(b/2) between |up,down> and |down,up>
                t = s ^ ((1 << c.i) | (1 << c.j))
                h[index[t], a] += -0.5 * c.b
    return h


def raising_block(n, lower, upper):
    """I+ = sum_j I+_j as a matrix from sector k (lower) to sector k+1 (upper)."""
    index = {int(s): a for a, s in enumerate(upper)}
    m = np.zeros((len(upper), len(lower)))
    for a, s in enumerate(lower):
        s = int(s)
        for q in range(n):
            if not (s >> q) & 1:
                m[index[s | (1 << q)], a] = 1.0
    return m


def second_moment(n, couplings):
    """Van Vleck second moment M2 = (9 / 4N) sum_{j != k} b_jk^2, so G(t) ~ 1 - M2 t^2 / 2."""
    return 9.0 / (4.0 * n) * 2.0 * sum(c.b ** 2 for c in couplings)


def exact_fid(n, times, b1=B1_FLUORAPATITE, max_range=None):
    """Continuous-time G(t), normalised so G(0) = 1."""
    couplings = chain_couplings(n, b1, max_range or n)
    states = [sector_states(n, k) for k in range(n + 1)]
    eig = [np.linalg.eigh(sector_hamiltonian(s, couplings)) for s in states]

    # Tr[Ix(t) Ix] = (1/2) sum_k sum_{a,b} |<b|I+|a>|^2 cos((E_b - E_a) t)
    signal = np.zeros(len(times))
    for k in range(n):
        (e_lo, v_lo), (e_hi, v_hi) = eig[k], eig[k + 1]
        w = (v_hi.T @ raising_block(n, states[k], states[k + 1]) @ v_lo) ** 2
        de = e_hi[:, None] - e_lo[None, :]
        keep = w > 1e-14
        signal += 0.5 * np.cos(np.outer(times, de[keep])) @ w[keep]
    return signal / (n * 2 ** n / 4.0)


def _sector_step(states, layer_list, tau):
    """Second-order Trotter step in one sector: layers forward with tau/2, then backward."""
    def layer_unitary(layer):
        e, v = np.linalg.eigh(sector_hamiltonian(states, layer))
        return (v * np.exp(-1j * e * tau / 2.0)) @ v.T

    us = [layer_unitary(layer) for layer in layer_list]
    step = np.eye(len(states), dtype=complex)
    for u in us + us[::-1]:  # applied right-to-left: first layer acts first
        step = u @ step
    return step


def trotter_fid(n, tau, steps, b1=B1_FLUORAPATITE, max_range=1):
    """G after k second-order Trotter steps of size tau, for each k in `steps`.

    This is exactly what the noiseless quantum circuit computes.
    """
    layer_list = layers(chain_couplings(n, b1, max_range))
    states = [sector_states(n, k) for k in range(n + 1)]
    step_u = [_sector_step(s, layer_list, tau) for s in states]
    raise_ops = [raising_block(n, states[k], states[k + 1]) for k in range(n)]

    out = []
    for k_steps in steps:
        u = [np.linalg.matrix_power(s, k_steps) for s in step_u]
        # Tr[U^dag Ix U Ix] = (1/2) Re sum_k Tr[U_{k+1}^dag R_k U_k R_k^T]
        tr = sum(np.trace(u[k + 1].conj().T @ raise_ops[k] @ u[k] @ raise_ops[k].T)
                 for k in range(n))
        out.append(0.5 * tr.real / (n * 2 ** n / 4.0))
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, nargs="+", default=[6, 8, 10, 12])
    p.add_argument("--b1", type=float, default=B1_FLUORAPATITE, help="rad/s")
    p.add_argument("--max-range", type=int, default=None, help="coupling range (default: all pairs)")
    p.add_argument("--tmax-us", type=float, default=600.0)
    p.add_argument("--points", type=int, default=301)
    p.add_argument("--out", default=None, help="optional CSV output path")
    args = p.parse_args()

    t = np.linspace(0, args.tmax_us * 1e-6, args.points)
    cols = {"t_us": t * 1e6}
    for n in args.n:
        couplings = chain_couplings(n, args.b1, args.max_range or n)
        g = exact_fid(n, t, args.b1, args.max_range)
        dt = 1e-8
        m2_numeric = 2.0 * (1.0 - exact_fid(n, np.array([dt]), args.b1, args.max_range)[0]) / dt ** 2
        print(f"N={n:2d} (sector dim {comb(n, n // 2)}): G(0)={g[0]:.6f}  "
              f"M2 formula={second_moment(n, couplings):.4e}  M2 numeric={m2_numeric:.4e}")
        cols[f"G_N{n}"] = g

    if args.out:
        np.savetxt(args.out, np.column_stack(list(cols.values())), delimiter=",",
                   header=",".join(cols), comments="")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
