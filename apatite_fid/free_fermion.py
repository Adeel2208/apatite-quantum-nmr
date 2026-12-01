"""Exact reference for the large-chain hardware check (any N, including 100+ qubits).

Dropping the ZZ part leaves a nearest-neighbour XX chain, which maps to free fermions.
Preparing random Z-basis states and measuring Z gives the infinite-temperature
autocorrelation

    C(t) = (1/N) sum_j <Z_j(t) Z_j>_inf = (1/N) sum_j |U_jj|^2

where U is the N x N single-particle propagator. Building U from the same Trotter
layers as the circuit makes the match exact, Trotter error included. That lets us test
the hardware at full scale against an exact answer.
"""
import numpy as np
from scipy.linalg import expm

from .model import B1_FLUORAPATITE, chain_couplings, layers


def _layer_matrix(n, layer):
    """Single-particle hopping for -(b/4)(XX+YY) = -(b/2)(s+ s- + h.c.) on each pair."""
    h = np.zeros((n, n))
    for c in layer:
        h[c.i, c.j] = h[c.j, c.i] = -c.b / 2.0
    return h


def _propagators(n, tau, steps, b1):
    layer_list = layers(chain_couplings(n, b1, max_range=1))
    us = [expm(-1j * _layer_matrix(n, layer) * tau / 2.0) for layer in layer_list]
    step = np.eye(n, dtype=complex)
    for u in us + us[::-1]:
        step = u @ step
    return [np.linalg.matrix_power(step, k) for k in steps]


def xx_autocorrelation(n, tau, steps, b1=B1_FLUORAPATITE):
    """C after k second-order Trotter steps (nearest-neighbour XX chain), for each k."""
    return np.array([np.mean(np.abs(np.diag(u)) ** 2) for u in _propagators(n, tau, steps, b1)])


def xy_staggered(n, tau, steps, b1=B1_FLUORAPATITE):
    """(1/N) sum_jk (-1)^(j+k) <Z_j(t) Z_k>_inf = (1/N) sum_jk (-1)^(j+k) |U_jk|^2 (exact, Trotterized).

    For a long chain and small steps this tends to J0(2 b t), the multi-pulse FID formula
    of arXiv:1910.10574 with D = b.
    """
    sign = (-1) ** np.arange(n)
    stag = np.outer(sign, sign)
    return np.array([np.sum(stag * np.abs(u) ** 2) / n for u in _propagators(n, tau, steps, b1)])
