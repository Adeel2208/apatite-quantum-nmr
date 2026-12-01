"""Backend selection, qubit-chain layout and transpilation (Qiskit 2.x / qiskit-ibm-runtime).

Backend strings:
  "aer"            ideal simulator (small N only)
  "fake:kingston"  offline noisy copy of the real Heron r2 chip (calibration snapshot);
                   also fake:fez, fake:marrakesh, fake:torino, ...
  "ibm:<name>"     real hardware, e.g. ibm:ibm_kingston, or "ibm:least_busy"

Real hardware uses a saved account (see README): each person saves their own token on
their own machine with a name, and passes --account <name>. Never share tokens.
"""
import numpy as np
from qiskit.transpiler import generate_preset_pass_manager


def get_backend(spec, account=None, min_qubits=1, fractional=False):
    """fractional=True (real hardware only) adds Heron's native RZZ(theta) and RX(theta) gates:
    each small-angle interaction then compiles to RZZ pulses instead of CZ + single-qubit gates
    (measured offline on ibm_kingston: 24-49% shallower circuits, ~19% lower predicted error)."""
    if spec == "aer":
        from qiskit_aer import AerSimulator
        return AerSimulator()
    if spec.startswith("fake:"):
        from qiskit_ibm_runtime import fake_provider
        name = "Fake" + spec.split(":", 1)[1].capitalize()
        return getattr(fake_provider, name)()
    if spec.startswith("ibm:"):
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(name=account) if account else QiskitRuntimeService()
        name = spec.split(":", 1)[1]
        if name == "least_busy":
            return service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)
        return service.backend(name, use_fractional_gates=fractional)
    raise ValueError(f"unknown backend {spec!r}")


def _edge_errors(backend):
    """Two-qubit gate error for each undirected edge, from the backend target."""
    target = backend.target
    errors = {}
    for gate in ("cz", "ecr", "cx", "rzz"):
        if gate in target.operation_names:
            for qargs, props in target[gate].items():
                if qargs is None or len(qargs) != 2:
                    continue
                err = props.error if props is not None and props.error is not None else 1e-2
                key = tuple(sorted(qargs))
                errors[key] = min(err, errors.get(key, 1.0))
    return errors


def _readout_errors(backend):
    target = backend.target
    out = {}
    for q in range(backend.num_qubits):
        props = target["measure"].get((q,)) if "measure" in target.operation_names else None
        out[q] = props.error if props is not None and props.error is not None else 2e-2
    return out


def best_chain(backend, n, tries=400, seed=0):
    """Find a line of n connected qubits with low total gate + readout error.

    Randomised greedy depth-first search over the coupling graph. Heavy-hex chips have
    many long paths, so a good one turns up quickly.
    """
    edges = _edge_errors(backend)
    if not edges:  # ideal simulator: any order works
        return list(range(n))
    readout = _readout_errors(backend)
    nbrs = {}
    for a, b in edges:
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)

    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    nodes = list(nbrs)
    for _ in range(tries):
        start = nodes[rng.integers(len(nodes))]
        path, seen, stack = [start], {start}, [iter(sorted(nbrs[start], key=lambda _: rng.random()))]
        expansions = 0
        while stack and len(path) < n and expansions < 20 * n:
            nxt = next(stack[-1], None)
            expansions += 1
            if nxt is None:
                stack.pop()
                seen.discard(path.pop())
                continue
            if nxt in seen:
                continue
            path.append(nxt)
            seen.add(nxt)
            # prefer low-error edges, with some randomness
            stack.append(iter(sorted(nbrs[nxt], key=lambda q: edges[tuple(sorted((nxt, q)))] * rng.uniform(0.7, 1.3))))
        if len(path) == n:
            cost = sum(edges[tuple(sorted(p))] for p in zip(path, path[1:])) + sum(readout[q] for q in path)
            if cost < best_cost:
                best, best_cost = list(path), cost
    if best is None:
        raise RuntimeError(f"no {n}-qubit chain found on {backend.name}")
    return best


def transpile_for(backend, circuits, layout, optimization_level=2, seed=1234):
    """Transpile with the qubit chain fixed, so nearest-neighbour gates need no SWAPs."""
    pm = generate_preset_pass_manager(
        optimization_level=optimization_level,
        backend=backend,
        initial_layout=layout,
        seed_transpiler=seed,
    )
    return pm.run(circuits)


def fold_cz(circuit, fraction, seed=0):
    """Noise amplification for zero-noise extrapolation, applied to a transpiled circuit.

    A random `fraction` of the CZ gates become CZ . CZ . CZ (ideally identical, since CZ.CZ = I).
    Noise on those gates triples, so the two-qubit noise scales by lambda = 1 + 2*fraction.
    No barriers are added: IBM's primitives do not re-optimise already-transpiled (ISA)
    circuits, and barriers make the client-side twirling build extremely slow.
    Returns (folded circuit, measured lambda = CZ count after / before).
    """
    if fraction <= 0:
        return circuit, 1.0
    rng = np.random.default_rng(seed)
    out = circuit.copy_empty_like()
    before = after = 0
    for inst in circuit.data:
        if inst.operation.name == "cz":
            before += 1
            if rng.random() < fraction:
                q = inst.qubits
                out.append(inst.operation, q)
                out.append(inst.operation, q)
                out.append(inst.operation, q)
                after += 3
                continue
            after += 1
        out.append(inst.operation, inst.qubits, inst.clbits)
    return out, (after / before if before else 1.0)


def two_qubit_count(circuit):
    ops = circuit.count_ops()
    return sum(ops.get(g, 0) for g in ("cz", "ecr", "cx", "rzz"))
