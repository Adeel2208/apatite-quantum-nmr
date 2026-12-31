"""Classical reference for the exact hardware circuits at 16-24 spins (dynamical typicality).

For a random state |psi> drawn uniformly from the full Hilbert space,
    <psi| A |psi>  ~  Tr[A] / 2^N   with error ~ 2^(-N/2),
so one state vector gives the infinite-temperature FID
    G(t) = Tr[U^dag Ix_F U Ix_F] / Tr[Ix_F^2]
for the *same gate list* that runs on hardware (Trotter steps or the range-2 swap network),
including mixed F/H chains. Several random vectors give an error bar.

With exact_trace=True the average runs over all 2^N basis states instead (exact; small N only).
"""
import numpy as np

from .circuits import schedule_steps
from .model import B1_FLUORAPATITE, observed_sites, pair_unitary


def _apply_pair(psi, u, p, q):
    psi = np.moveaxis(psi, (p, q), (0, 1))
    shape = psi.shape
    psi = (u @ psi.reshape(4, -1)).reshape(shape)
    return np.moveaxis(psi, (0, 1), (p, q))


def _apply_field(psi, p, angle):
    """Rz(angle) on position p: phase exp(-i angle/2) on |0>, exp(+i angle/2) on |1> (Qiskit convention)."""
    shape = [1] * psi.ndim
    shape[p] = 2
    return psi * np.array([np.exp(-0.5j * angle), np.exp(0.5j * angle)], dtype=psi.dtype).reshape(shape)


def _apply_ix(psi, positions):
    """sum_{p in positions} (1/2) X_p |psi>."""
    out = np.zeros_like(psi)
    for p in positions:
        out += 0.5 * np.flip(psi, axis=p)
    return out


def _ix_dot(a, b, positions):
    """<a| Ix(positions) |b>."""
    return np.vdot(a, _apply_ix(b, positions))


def fid(n, tau, steps, b1=B1_FLUORAPATITE, max_range=1, species=None, vectors=2, seed=0,
        exact_trace=False, couplings=None, site=None, dtype=np.complex128, per_site=False, fields=None):
    """G at each k in `steps` (sorted), for the hardware gate schedule. Returns (mean, std_error).

    couplings: any native graph (overrides the chain). site: start from Ix on that one site
    only, giving G_site(t) = sum_k C_site,k(t) (used for patch checks of 2D lattices).
    dtype=np.complex64 halves memory (reaches ~27 spins on 16 GB).
    fields: static local fields h_j (rad/s, per spin), applied exactly as circuits.evolution(fields=True) does.
    per_site=True returns, instead of G, the contribution of every final site k (array of shape
    (len(steps), n), spins in original order); summing a subset gives a light-cone-restricted G.
    """
    steps = sorted(steps)
    sched = schedule_steps(n, max(steps), b1, max_range, species, couplings)
    unitaries = {}
    obs = observed_sites(species, n)
    start = obs if site is None else [site]
    norm = len(start) / 4.0

    def run(psi0):
        a, b = psi0, _apply_ix(psi0, start)
        order = list(range(n))
        out, k_done = [], 0
        for k in steps:
            for step in sched[k_done:k]:
                if fields is not None:
                    for pos in range(n):
                        ang = fields[order[pos]] * tau / 2
                        a, b = _apply_field(a, pos, ang), _apply_field(b, pos, ang)
                for op in step:
                    if op.coupling is not None:
                        key = (op.coupling, op.weight)
                        if key not in unitaries:
                            unitaries[key] = pair_unitary(op.coupling, tau * op.weight).astype(dtype)
                        a = _apply_pair(a, unitaries[key], op.p, op.q)
                        b = _apply_pair(b, unitaries[key], op.p, op.q)
                    if op.swap:
                        a, b = np.swapaxes(a, op.p, op.q), np.swapaxes(b, op.p, op.q)
                        order[op.p], order[op.q] = order[op.q], order[op.p]
                if fields is not None:
                    for pos in range(n):
                        ang = fields[order[pos]] * tau / 2
                        a, b = _apply_field(a, pos, ang), _apply_field(b, pos, ang)
            k_done = k
            spin_at = {spin: pos for pos, spin in enumerate(order)}
            if per_site:
                row = np.zeros(n)
                for s_ in obs:
                    row[s_] = _ix_dot(a, b, [spin_at[s_]]).real
                out.append(row)
            else:
                out.append(_ix_dot(a, b, [spin_at[s] for s in obs]).real)
        return np.array(out)

    if exact_trace and n <= 12:
        # all basis states at once, as a trailing batch axis: every helper acts on the spin axes only, and the final
        # vdot sums over the batch, i.e. it takes the trace (identical to the loop below, much faster)
        psi = np.eye(2 ** n, dtype=complex).reshape((2,) * n + (2 ** n,))
        return run(psi) / 2 ** n / norm, np.zeros(len(steps))
    if exact_trace:
        total = np.zeros((len(steps), n) if per_site else len(steps))
        for idx in range(2 ** n):
            psi = np.zeros(2 ** n, dtype=complex)
            psi[idx] = 1.0
            total += run(psi.reshape((2,) * n))
        return total / 2 ** n / norm, np.zeros(len(steps))

    rng = np.random.default_rng(seed)
    results = []
    for _ in range(vectors):
        psi = (rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)).astype(dtype)
        psi /= np.linalg.norm(psi)
        results.append(run(psi.reshape((2,) * n)) / norm)
        del psi
    results = np.array(results)
    err = results.std(axis=0, ddof=1) / np.sqrt(vectors) if vectors > 1 else np.zeros(results.shape[1:])
    return results.mean(axis=0), err
