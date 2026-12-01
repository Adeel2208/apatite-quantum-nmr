"""Qiskit circuits for the dipolar-chain FID (written for Qiskit 2.x).

Circuit kinds (same gates per time step within each pair of kinds):

* "fid":     random |+>/|-> product state -> k time steps -> measure in X basis (signal G(t)).
* "echo":    random |+>/|-> state -> k/2 steps forward, then the same k/2 steps backward.
             Ideal result is the initial state, and the two-qubit gate count matches "fid",
             so it measures hardware noise (estimators.echo_fidelity).
* "xx":      random |0>/|1> state -> k steps of the flip-flop (XY) chain -> measure Z.
             Exact answer known at any size (free_fermion.py); its staggered form is the
             multi-pulse NMR signal measured in fluorapatite (arXiv:1910.10574).
* "xx_echo": the matching noise calibration for "xx" (XY gates use 2 CZ, not 3).

Time evolution ("schedule"):
* max_range = 1: second-order Trotter, nearest-neighbour bond layers (even/odd).
* max_range = 2: a swap network. Every pair up to two sites apart meets exactly once per
  pass through a combined "interaction + SWAP" gate (at most 3 CZ, the cost of the
  interaction alone). Passes alternate forward / mirror order, so each pair of passes is a
  symmetric (second-order) product and the chain returns to its original order. The qubit
  order after an odd number of passes is stored, and the estimators undo it.

The random sign of each qubit is a circuit parameter (0 or pi), so one transpiled circuit
covers many random states via parameter binding.
"""
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from .model import B1_FLUORAPATITE, chain_couplings, layers, pair_angles

# Shortest swap network covering all |i-j| <= 2 pairs (found by exhaustive search):
# (bond parity, swap on bond class 0, swap on bond class 1); class = (position // 2) % 2.
NETWORK_RANGE2 = [(0, False, False), (1, False, True), (0, False, False), (1, True, True), (0, False, False)]


@dataclass(frozen=True)
class Op:
    """One two-qubit gate on positions (p, p+1): optional interaction, optional SWAP."""
    p: int
    q: int
    coupling: object  # model.Coupling or None
    weight: float     # fraction of the time step applied (0.5 or 1.0)
    swap: bool


def _network_pass(n, couplings):
    """Ops for one forward pass of the range-2 network, plus the final qubit order."""
    by_pair = {frozenset((c.i, c.j)): c for c in couplings}
    order, done, ops = list(range(n)), set(), []
    for parity, sw0, sw1 in NETWORK_RANGE2:
        for p in range(parity, n - 1, 2):
            pair = frozenset((order[p], order[p + 1]))
            c = by_pair.get(pair) if pair not in done else None
            swap = (sw0, sw1)[(p // 2) % 2]
            if c is not None:
                done.add(pair)
            if c is not None or swap:
                ops.append(Op(p, p + 1, c, 1.0, swap))
            if swap:
                order[p], order[p + 1] = order[p + 1], order[p]
    missing = set(by_pair) - done
    if missing:
        raise RuntimeError(f"swap network missed pairs {sorted(tuple(sorted(m)) for m in missing)}")
    return ops, order


def schedule_steps(n, steps, b1=B1_FLUORAPATITE, max_range=1, species=None, couplings=None):
    """Ops for each time step (list of lists). Positions equal spins at the start.

    `couplings` overrides the chain with any graph whose edges are hardware-native
    (e.g. the 2D heavy-hex lattice, lattice.py); it then uses second-order Trotter layers.
    """
    if couplings is not None:
        layer_list = layers(couplings)
        one = [Op(c.i, c.j, c, 0.5, False) for layer in layer_list + layer_list[::-1] for c in layer]
        return [one for _ in range(steps)]
    couplings = chain_couplings(n, b1, max_range, species)
    if max_range == 1:
        layer_list = layers(couplings)
        one = [Op(c.i, c.j, c, 0.5, False) for layer in layer_list + layer_list[::-1] for c in layer]
        return [one for _ in range(steps)]
    if max_range != 2:
        raise ValueError("max_range must be 1 or 2")
    forward, _ = _network_pass(n, couplings)
    return [forward if k % 2 == 0 else forward[::-1] for k in range(steps)]


def final_order(n, ops):
    order = list(range(n))
    for op in ops:
        if op.swap:
            order[op.p], order[op.q] = order[op.q], order[op.p]
    return order


def schedule(n, steps, b1=B1_FLUORAPATITE, max_range=1, species=None, couplings=None):
    """Flat list of Ops for `steps` time steps, and the final order (order[p] = spin at position p)."""
    ops = [op for step in schedule_steps(n, steps, b1, max_range, species, couplings) for op in step]
    return ops, final_order(n, ops)


def _apply(qc, op, tau, zz):
    if op.coupling is not None:
        ax, ay, az = pair_angles(op.coupling.b, tau * op.weight, zz, op.coupling.flip)
        if ax:
            qc.rxx(ax, op.p, op.q)
            qc.ryy(ay, op.p, op.q)
        if az:
            qc.rzz(az, op.p, op.q)
    if op.swap:
        qc.swap(op.p, op.q)   # merged with the interaction by the transpiler: still <= 3 CZ


def evolution(n, steps, tau, b1=B1_FLUORAPATITE, max_range=1, species=None, zz=True, couplings=None,
              fields=False):
    """Time-evolution circuit only, and the final qubit order.

    fields=True adds static local fields h_j Iz_j (the 3D crystal environment, environment.py): parameter hfield[j]
    is the half-step angle h_j * tau / 2, applied as Rz before and after every step on the qubit that currently holds
    spin j (spins move through the swap network). Rz is a virtual, error-free gate on IBM hardware."""
    if not fields:
        ops, order = schedule(n, steps, b1, max_range, species, couplings)
        qc = QuantumCircuit(n)
        for op in ops:
            _apply(qc, op, tau, zz)
        return qc, order
    hf = ParameterVector("hfield", n)
    qc = QuantumCircuit(n)
    order = list(range(n))
    for step in schedule_steps(n, steps, b1, max_range, species, couplings):
        for p in range(n):
            qc.rz(hf[order[p]], p)
        for op in step:
            _apply(qc, op, tau, zz)
            if op.swap:
                order[op.p], order[op.q] = order[op.q], order[op.p]
        for p in range(n):
            qc.rz(hf[order[p]], p)
    return qc, order


def build_circuit(n, steps, tau, kind="fid", b1=B1_FLUORAPATITE, max_range=1, species=None, couplings=None,
                  fields=False):
    """Return (circuit, final_order) for one time point t = steps * tau. fields: see evolution()."""
    if kind not in ("fid", "echo", "xx", "xx_echo"):
        raise ValueError(f"unknown circuit kind {kind!r}")
    z_basis = kind in ("xx", "xx_echo")
    rng = 1 if z_basis else max_range
    sp = None if z_basis else species
    phi = ParameterVector("phi", n)
    qc = QuantumCircuit(n, name=f"{kind}_n{n}_k{steps}")

    for q in range(n):                  # phi = 0 or pi chooses the sign of each qubit
        if z_basis:
            qc.rx(phi[q], q)            # |0> or |1>
        else:
            qc.h(q)
            qc.rz(phi[q], q)            # |+> or |-> (rz is a free virtual gate on IBM)
    qc.barrier()

    if kind in ("echo", "xx_echo"):
        # ceil(k/2) steps forward, then the exact inverse. The barrier stops the transpiler
        # from cancelling the two halves into an empty circuit.
        half, _ = evolution(n, (steps + 1) // 2, tau, b1, rng, sp, zz=not z_basis,
                            couplings=None if z_basis else couplings, fields=fields and not z_basis)
        qc.compose(half, inplace=True)
        qc.barrier()
        qc.compose(half.inverse(), inplace=True)
        order = list(range(n))
    else:
        body, order = evolution(n, steps, tau, b1, rng, sp, zz=not z_basis,
                                couplings=None if z_basis else couplings, fields=fields and not z_basis)
        qc.compose(body, inplace=True)
    qc.barrier()

    if not z_basis:
        qc.h(range(n))                  # rotate X basis to Z for readout
    qc.measure_all(add_bits=True)
    return qc, order
