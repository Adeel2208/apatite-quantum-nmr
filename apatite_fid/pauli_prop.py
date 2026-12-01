"""Approximate classical baseline: Pauli propagation with coefficient truncation.

The operator X_j is evolved, O(t) = U X_j U^dag, as a sum of Pauli strings over the full
lattice (any size). Each two-qubit gate maps a Pauli string to a combination of at most 16;
after every gate layer, strings with |coefficient| < eps are dropped. The single-site signal
is then G_j(t) = sum_k [coefficient of X_k in O(t)] (same quantity as typicality site mode).

This is the method used to classically re-simulate IBM's 2023 "utility" experiment, so it
is the fair approximate competitor. Shrinking eps should converge the answer; if the answer
keeps moving while the number of strings explodes, the problem is hard for this method.
"""
import numpy as np

from .circuits import schedule_steps
from .model import B1_FLUORAPATITE, pair_unitary

_P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]  # I X Y Z
_P2 = [np.kron(a, b) for a in _P1 for b in _P1]   # index 4*a + b, a on first qubit of the pair


def _transfer(u):
    """T[b, a] with u P_a u^dag = sum_b T[b, a] P_b (real for Hermitian Paulis)."""
    t = np.zeros((16, 16))
    for a in range(16):
        m = u @ _P2[a] @ u.conj().T
        for b in range(16):
            t[b, a] = np.real(np.trace(_P2[b] @ m)) / 4.0
    return t


# single-qubit Pauli code from bits (x, z): I=0, X=1, Y=2, Z=3 is [0, 3, 1, 2][2x + z]
_BITS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}   # code -> (x, z)


def propagate(n, tau, steps, couplings, site, eps=1e-3, max_terms=2_000_000, b1=B1_FLUORAPATITE):
    """G_site at each k in steps (sorted). Returns (values, terms_after_each_step, truncated_flag)."""
    steps = sorted(steps)
    sched = schedule_steps(n, max(steps), b1, 1, None, couplings)
    cache = {}
    terms = {(1 << site, 0): 1.0}          # X on `site`: (x mask, z mask) -> coefficient
    out, sizes, k_done, overflow = [], [], 0, False
    for k in steps:
        for step in sched[k_done:k]:
            for op in step:
                key = (op.coupling, op.weight)
                if key not in cache:
                    tm = _transfer(pair_unitary(op.coupling, tau * op.weight))
                    cache[key] = [[(b, tm[b, a]) for b in range(16) if abs(tm[b, a]) > 1e-12] for a in range(16)]
                tm = cache[key]
                p, q = op.p, op.q
                mp, mq = 1 << p, 1 << q
                new = {}
                for (x, z), c in terms.items():
                    a = 4 * [0, 3, 1, 2][2 * ((x >> p) & 1) + ((z >> p) & 1)] + \
                        [0, 3, 1, 2][2 * ((x >> q) & 1) + ((z >> q) & 1)]
                    if a == 0:
                        new[(x, z)] = new.get((x, z), 0.0) + c
                        continue
                    xb, zb = x & ~(mp | mq), z & ~(mp | mq)
                    for b, w in tm[a]:
                        xp, zp = _BITS[b >> 2]
                        xq, zq = _BITS[b & 3]
                        kk = (xb | (mp if xp else 0) | (mq if xq else 0), zb | (mp if zp else 0) | (mq if zq else 0))
                        new[kk] = new.get(kk, 0.0) + c * w
                terms = {kk: v for kk, v in new.items() if abs(v) >= eps}
                if len(terms) > max_terms:
                    overflow = True
                    terms = dict(sorted(terms.items(), key=lambda kv: -abs(kv[1]))[:max_terms])
        k_done = k
        g = sum(v for (x, z), v in terms.items() if z == 0 and x and (x & (x - 1)) == 0)
        out.append(g)
        sizes.append(len(terms))
    return np.array(out), sizes, overflow
