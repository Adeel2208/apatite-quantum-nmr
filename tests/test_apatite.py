"""Checks every layer against an independent calculation. Run: python -m pytest -q"""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp
from scipy.linalg import expm

from apatite_fid import circuits as C
from apatite_fid.exact_chain import exact_fid, second_moment, trotter_fid
from apatite_fid.free_fermion import xx_autocorrelation
from apatite_fid.model import B1_FLUORAPATITE as B1, chain_couplings, layers

TAU = 0.3 / B1


def _dense_hamiltonian(n, max_range):
    terms = []
    for c in chain_couplings(n, B1, max_range):
        for p, w in (("ZZ", 2.0), ("XX", -1.0), ("YY", -1.0)):
            terms.append((p, [c.i, c.j], w * c.b / 4.0))
    return SparsePauliOp.from_sparse_list(terms, n).to_matrix()


def _total(n, p):
    return SparsePauliOp.from_sparse_list([(p, [k], 0.5) for k in range(n)], n).to_matrix()


def _evolution_unitary(n, steps, zz=True, max_range=1, species=None):
    qc, _ = C.evolution(n, steps, TAU, B1, max_range, species, zz=zz)
    return Operator(qc).data


def _ix(n, sites):
    return SparsePauliOp.from_sparse_list([("X", [k], 0.5) for k in sites], n).to_matrix()


def test_swap_network_covers_all_pairs_once_and_restores_order():
    for n in (5, 8, 13):
        ops, order = C.schedule(n, 2, B1, max_range=2)
        assert order == list(range(n))                       # two passes restore the order
        one, _ = C.schedule(n, 1, B1, max_range=2)
        met = [frozenset((op.coupling.i, op.coupling.j)) for op in one if op.coupling]
        need = {frozenset((i, j)) for i in range(n) for j in range(i + 1, min(n, i + 3))}
        assert len(met) == len(set(met)) and set(met) == need


def test_typicality_engine_exact_trace_matches_references():
    from apatite_fid import typicality
    n = 6
    # nearest neighbour: equals the sector-based exact Trotter reference
    g, _ = typicality.fid(n, TAU, [1, 3], B1, 1, exact_trace=True)
    assert np.allclose(g, trotter_fid(n, TAU, [1, 3], B1, 1), atol=1e-10)
    # range-2 swap network and a mixed F/H chain: equals the circuit's own unitary
    for species in (None, "FFHFHF"):
        sites = [q for q in range(n) if species is None or species[q] == "F"]
        for k in (1, 2, 3):
            u = _evolution_unitary(n, k, max_range=2, species=species)
            _, order = C.schedule(n, k, B1, 2, species)
            pos = [order.index(s) for s in sites]                # where each F spin ends up
            direct = np.trace(u.conj().T @ _ix(n, pos) @ u @ _ix(n, sites)).real / (2 ** n * len(sites) / 4)
            g, _ = typicality.fid(n, TAU, [k], B1, 2, species, exact_trace=True)
            assert np.isclose(g[0], direct, atol=1e-10)


def test_graph_lattice_single_site_signal_matches_unitary():
    """2D code path: arbitrary native graph + signal starting on one site."""
    from apatite_fid import typicality
    from apatite_fid.lattice import graph_couplings, patch, distances
    # a heavy-hex fragment: a 6-ring with one extra 'bridge' site on two edges
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (2, 6)]
    n, cpl = 7, graph_couplings(edges, B1)
    for k in (1, 3):
        qc, _ = C.evolution(n, k, TAU, B1, couplings=cpl)
        u = Operator(qc).data
        direct = np.trace(u.conj().T @ _ix(n, range(n)) @ u @ _ix(n, [2])).real / (2 ** n / 4)
        g, _ = typicality.fid(n, TAU, [k], B1, couplings=cpl, site=2, exact_trace=True)
        assert np.isclose(g[0], direct, atol=1e-10)
    sites, local = patch(n, edges, centre=2, size=4)
    assert sites[0] == 2 and len(local) == 3 and distances(n, edges)[2, 6] == 1


def test_pauli_propagation_without_truncation_is_exact():
    from apatite_fid import typicality
    from apatite_fid.lattice import graph_couplings
    from apatite_fid.pauli_prop import propagate
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (2, 6)]
    cpl = graph_couplings(edges, B1)
    g_pp, _, _ = propagate(7, TAU, [1, 2, 4], cpl, site=2, eps=0.0)
    g_ex, _ = typicality.fid(7, TAU, [1, 2, 4], B1, couplings=cpl, site=2, exact_trace=True)
    assert np.allclose(g_pp, g_ex, atol=1e-10)


def test_cz_folding_is_logically_identity():
    """ZNE folding (CZ -> CZ.CZ.CZ) must not change the ideal circuit."""
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from apatite_fid.backends import best_chain, fold_cz, transpile_for, two_qubit_count
    backend = FakeKingston()
    qc, _ = C.build_circuit(5, 2, TAU, "fid")
    isa = transpile_for(backend, [qc.assign_parameters([0.0] * 5)], best_chain(backend, 5))[0]
    folded, lam = fold_cz(isa, 0.5, seed=3)
    assert 1.5 < lam < 2.5 and two_qubit_count(folded) > two_qubit_count(isa)

    def compact(c):   # keep only the qubits the circuit touches (ISA circuits span all 156)
        c = c.remove_final_measurements(inplace=False)
        used = sorted({c.find_bit(q).index for inst in c.data for q in inst.qubits})
        out = QuantumCircuit(len(used))
        pos = {u: i for i, u in enumerate(used)}
        for inst in c.data:
            if inst.operation.name != "barrier":
                out.append(inst.operation, [pos[c.find_bit(q).index] for q in inst.qubits])
        return out

    assert np.allclose(Operator(compact(isa)).data, Operator(compact(folded)).data, atol=1e-9)


def test_range2_network_approaches_continuous_dynamics():
    from apatite_fid import typicality
    n, t = 7, 120e-6
    g, _ = typicality.fid(n, t / 60, [60], B1, 2, exact_trace=True)
    assert np.isclose(g[0], exact_fid(n, np.array([t]), B1, max_range=2)[0], atol=2e-3)


def test_exact_fid_matches_brute_force():
    n, ts = 5, np.linspace(0, 500e-6, 9)
    h, ix = _dense_hamiltonian(n, n), _total(n, "X")
    brute = [np.trace(expm(1j * h * t) @ ix @ expm(-1j * h * t) @ ix).real / np.trace(ix @ ix).real for t in ts]
    assert np.allclose(exact_fid(n, ts), brute, atol=1e-12)


def test_second_moment():
    n, dt = 8, 1e-8
    g = exact_fid(n, np.array([dt]))[0]
    assert np.isclose(2 * (1 - g) / dt ** 2, second_moment(n, chain_couplings(n, B1, n)), rtol=1e-4)


def test_trotter_reference_matches_circuit_unitary():
    n, ix = 5, _total(5, "X")
    for k in (1, 3):
        u = _evolution_unitary(n, k)
        direct = np.trace(u.conj().T @ ix @ u @ ix).real / np.trace(ix @ ix).real
        assert np.isclose(trotter_fid(n, TAU, [k])[0], direct, atol=1e-10)


def test_trotter_converges_to_exact():
    n, t = 6, 200e-6
    fine = trotter_fid(n, t / 200, [200], max_range=1)[0]
    assert np.isclose(fine, exact_fid(n, np.array([t]), max_range=1)[0], atol=1e-5)


def test_free_fermion_matches_circuit_unitary():
    n = 5
    for k in (1, 4):
        u = _evolution_unitary(n, k, zz=False)
        vals = []
        for j in range(n):
            z = SparsePauliOp.from_sparse_list([("Z", [j], 1.0)], n).to_matrix()
            vals.append(np.trace(u.conj().T @ z @ u @ z).real / 2 ** n)
        assert np.isclose(xx_autocorrelation(n, TAU, [k])[0], np.mean(vals), atol=1e-10)


def test_staggered_reference_matches_circuit_unitary():
    from apatite_fid.free_fermion import xy_staggered
    n = 5
    zs = [SparsePauliOp.from_sparse_list([("Z", [j], 1.0)], n).to_matrix() for j in range(n)]
    for k in (1, 3):
        u = _evolution_unitary(n, k, zz=False)
        direct = sum((-1) ** (j + l) * np.trace(u.conj().T @ zs[j] @ u @ zs[l]).real
                     for j in range(n) for l in range(n)) / 2 ** n / n
        assert np.isclose(xy_staggered(n, TAU, [k])[0], direct, atol=1e-10)


def test_echo_circuit_is_identity():
    # H prep -> forward -> backward -> H readout should send |0000> back to |0000>
    qc, _ = C.build_circuit(4, 5, TAU, "echo")
    body = qc.remove_final_measurements(inplace=False).assign_parameters([0.0] * 4)
    sv = Operator(body).data[:, 0]
    assert np.isclose(abs(sv[0]), 1.0, atol=1e-9)


def test_chain_layout_and_gate_count_on_heron():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from apatite_fid.backends import best_chain, transpile_for, two_qubit_count

    backend = FakeKingston()
    chain = best_chain(backend, 100)
    assert len(set(chain)) == 100
    cmap = {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}
    assert all(tuple(sorted(p)) in cmap for p in zip(chain, chain[1:]))

    # One step on 4 qubits = 5 merged pair blocks (A, B, A), each at most 3 CZ, no SWAPs.
    qc, _ = C.build_circuit(4, 1, TAU, "fid")
    isa = transpile_for(backend, [qc], best_chain(backend, 4))[0]
    assert two_qubit_count(isa) <= 15

    # Range-2 network: every op (interaction and/or SWAP) costs at most 3 CZ, no extra routing.
    n = 10
    ops, _ = C.schedule(n, 1, B1, max_range=2)
    qc, _ = C.build_circuit(n, 1, TAU, "fid", max_range=2)
    isa = transpile_for(backend, [qc], best_chain(backend, n))[0]
    assert two_qubit_count(isa) <= 3 * len(ops)


def test_error_bars_group_shots_of_same_state():
    from apatite_fid.estimators import _mean_and_error
    # 100 states x 10 identical shots: only 100 independent samples, not 1000
    samples = np.repeat(np.random.default_rng(0).normal(size=100), 10)
    _, err_grouped = _mean_and_error(samples, shots_per_state=10)
    _, err_naive = _mean_and_error(samples)
    assert err_grouped > 2.5 * err_naive


@pytest.mark.parametrize("kind", ["fid", "fid_range2", "echo", "xx", "xx_echo"])
def test_end_to_end_ideal_simulator(kind):
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2
    from apatite_fid import typicality
    from apatite_fid.estimators import (autocorrelation, bits_to_spins, echo_fidelity, fid_estimate,
                                        random_signs, to_spin_order)

    n, k, rows = 6, 3, 4000          # odd k: the range-2 network ends with permuted qubits
    rng_ = 2 if kind == "fid_range2" else 1
    qc, order = C.build_circuit(n, k, TAU, kind.replace("_range2", ""), max_range=rng_)
    s, phi = random_signs(rows, n, np.random.default_rng(3))
    res = SamplerV2(mode=AerSimulator(seed_simulator=11)).run([(qc, phi, 1)]).result()[0]
    x = bits_to_spins(res.data.meas.to_bool_array(order="little")).reshape(rows, n)
    x = to_spin_order(x, order)

    if kind == "fid":
        value, err = fid_estimate(s, x)
        assert abs(value - trotter_fid(n, TAU, [k])[0]) < 4 * err
    elif kind == "fid_range2":
        assert order != list(range(n))
        value, err = fid_estimate(s, x, light_cone=2)
        exact, _ = typicality.fid(n, TAU, [k], B1, 2, exact_trace=True)
        full, err_full = fid_estimate(s, x)
        assert abs(full - exact[0]) < 4 * err_full
    elif kind in ("echo", "xx_echo"):
        value, _ = echo_fidelity(s, x)
        assert np.isclose(value, 1.0)
    else:
        value, err = autocorrelation(s, x)
        assert abs(value - xx_autocorrelation(n, TAU, [k])[0]) < 4 * err


def test_environment_fields_typicality_matches_continuum():
    """Static local fields in the gate schedule reproduce exact continuous-time dynamics (small steps)."""
    from apatite_fid import typicality
    from apatite_fid.environment import fid_with_fields
    n, steps, small = 6, 50, 0.02 / B1
    f = np.random.default_rng(3).normal(0.0, 0.3 * B1, n)
    g_circ = typicality.fid(n, small, [steps], B1, max_range=2, exact_trace=True, fields=f)[0][0]
    g_exact = fid_with_fields(n, [steps * small], f, max_range=2)[0]
    assert abs(g_circ - g_exact) < 2e-3


def test_environment_field_circuit_matches_typicality():
    """The Qiskit circuit with hfield parameters (Rz following each spin through the swap network) equals the
    simulator's gate list, as an exact unitary."""
    from apatite_fid import typicality
    n, steps = 4, 2
    f = np.random.default_rng(4).normal(0.0, 0.3 * B1, n)
    qc, _ = C.evolution(n, steps, TAU, B1, 2, fields=True)
    hp = {p.name: p for p in qc.parameters}
    qc = qc.assign_parameters({hp[f"hfield[{j}]"]: f[j] * TAU / 2 for j in range(n)})
    u, x = Operator(qc).data, _total(n, "X")
    g_circ = np.trace(u.conj().T @ x @ u @ x).real / np.trace(x @ x).real
    g_typ = typicality.fid(n, TAU, [steps], B1, max_range=2, exact_trace=True, fields=f)[0][0]
    assert abs(g_circ - g_typ) < 1e-9
