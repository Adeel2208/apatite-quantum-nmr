"""Tensor-network baseline: matrix-product-state (MPS) simulation of the 2D lattice dynamics.

Same estimator as the hardware: random |+>/|-> product states s, evolved by the identical
Trotter gates, then  G_j = E_s[ s_j * sum_{k in light cone} <X_k(t)> ].  Product states start
with no entanglement, so an MPS can follow them; the bond dimension chi caps how much
entanglement it may build up. If G converges as chi grows, this classical method can
reproduce the hardware; if it keeps moving, the dynamics are too entangled for it.

Only the region the signal can reach is simulated (sites within graph distance R of the
centre), ordered with reverse Cuthill-McKee to keep the MPS bonds short. Runs at low CPU
priority with a limited number of threads, so the laptop stays usable.

  python -m apatite_fid.tn_baseline results/<2D run>.npz --chi 16 64 --samples 150
"""
import argparse
import ctypes
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .analyse_lattice import light_cone
from .circuits import evolution
from .compare import load
from .lattice import distances, graph_couplings


def low_priority():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def region(n, edges, dist, centre, radius):
    """Sites within `radius` of centre, ordered for short MPS bonds; returns (sites, local edges)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    sites = [q for q in range(n) if dist[centre, q] <= radius]
    idx = {q: i for i, q in enumerate(sites)}
    loc = [(idx[a], idx[b]) for a, b in edges if a in idx and b in idx]
    m = len(sites)
    adj = csr_matrix((np.ones(2 * len(loc)), ([a for a, b in loc] + [b for a, b in loc],
                                               [b for a, b in loc] + [a for a, b in loc])), shape=(m, m))
    perm = reverse_cuthill_mckee(adj, symmetric_mode=True)
    order = [sites[i] for i in perm]
    pos = {q: i for i, q in enumerate(order)}
    local = sorted(tuple(sorted((pos[a], pos[b]))) for a, b in edges if a in pos and b in pos)
    return order, local


def convergence(args, meta):
    """Same few random states at growing bond dimension: how much does each answer move?

    This measures the MPS truncation error directly (no statistical averaging needed) and the
    cost of each bond dimension. Writes results/<run>_tn_convergence.csv.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    n, tau, b1, edges = meta["n"], meta["tau"], meta["b1"], [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    ball7 = (dist <= 7).sum(axis=1)
    pool = [q for q in range(n) if ball7[q] >= 0.85 * ball7.max()]
    c = next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 3)
    order, local = region(n, edges, dist, c, args.radius)
    m, j = len(order), order.index(c)
    cpl = graph_couplings(local, b1)
    out = Path(args.run).with_name(Path(args.run).stem + "_tn_convergence.csv")
    f = open(out, "w")
    f.write("state,steps,bt,chi,value,seconds,region_qubits\n")
    rng = np.random.default_rng(11)
    states = rng.choice([1, -1], size=(args.convergence, m))
    print(f"centre {c}: region of {m} qubits; {args.convergence} fixed random states", flush=True)
    for k in args.steps:
        lc = light_cone(k * tau * b1)
        cone = [i for i, q in enumerate(order) if dist[c, q] <= lc]
        obs = SparsePauliOp.from_sparse_list([("X", [i], 1.0) for i in cone], m)
        body, _ = evolution(m, k, tau, b1, couplings=cpl)
        for si, s in enumerate(states):
            qc = QuantumCircuit(m)
            for q in range(m):
                qc.h(q)
                if s[q] < 0:
                    qc.z(q)
            qc.compose(body, inplace=True)
            qc.save_expectation_value(obs, list(range(m)), label="o")
            line = []
            for chi in args.chi:
                if chi > args.chi_limit and si > 0:
                    continue          # the largest bond dimension only for the first state (cost)
                sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi,
                                   max_parallel_threads=args.threads, max_memory_mb=10 ** 9)
                t0 = time.time()
                v = s[j] * float(np.real(sim.run(qc).result().data()["o"]))
                sec = time.time() - t0
                f.write(f"{si},{k},{k * tau * b1:.2f},{chi},{v:.5f},{sec:.1f},{m}\n")
                f.flush()
                line.append(f"chi={chi}: {v:+.4f} ({sec:.0f}s)")
            print(f"  b*t={k * tau * b1:.1f} state {si}: " + "  ".join(line), flush=True)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--chi", type=int, nargs="+", default=[16, 64])
    p.add_argument("--steps", type=int, nargs="+", default=[8, 10, 12])
    p.add_argument("--samples", type=int, default=150)
    p.add_argument("--radius", type=int, default=9)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--convergence", type=int, default=0,
                   help="N > 0: bond-dimension convergence test on N fixed random states instead of sampling")
    p.add_argument("--chi-limit", type=int, default=32, help="convergence mode: larger chi only for state 0")
    args = p.parse_args()
    low_priority()
    if args.convergence:
        meta, _ = load(args.run)
        return convergence(args, meta)

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    meta, _ = load(args.run)
    n, tau, b1, edges = meta["n"], meta["tau"], meta["b1"], [tuple(e) for e in meta["edges"]]
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    ball7 = (dist <= 7).sum(axis=1)                     # same patch centres as analyse_lattice
    pool = [q for q in range(n) if ball7[q] >= 0.85 * ball7.max()]
    centres = {"d3": next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 3),
               "d2": next(q for q in sorted(pool, key=lambda q: -ball7[q]) if deg[q] == 2)}

    out = Path(args.run).with_name(Path(args.run).stem + "_tn.csv")
    new_file = not out.exists()
    f = open(out, "a")
    if new_file:
        f.write("centre_type,chi,steps,bt,G,G_err,samples,region_qubits,seconds\n")
    rng = np.random.default_rng(7)
    for label, c in centres.items():
        order, local = region(n, edges, dist, c, args.radius)
        m, j = len(order), order.index(c)
        cpl = graph_couplings(local, b1)
        print(f"{label} centre {c}: region of {m} qubits, {len(local)} couplings", flush=True)
        for k in args.steps:
            lc = light_cone(k * tau * b1)
            cone = [i for i, q in enumerate(order) if dist[c, q] <= lc]
            obs = SparsePauliOp.from_sparse_list([("X", [i], 1.0) for i in cone], m)
            body, _ = evolution(m, k, tau, b1, couplings=cpl)
            for chi in args.chi:
                # Aer's pre-check assumes an untruncated MPS; with chi capped the real memory is
                # ~ m * chi^2 * 16 bytes (tiny), so the pre-check limit is lifted.
                sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi,
                                   max_parallel_threads=args.threads, max_memory_mb=10 ** 9)
                t0, vals = time.time(), []
                signs = rng.choice([1, -1], size=(args.samples, m))
                for s in signs:
                    qc = QuantumCircuit(m)
                    for q in range(m):
                        qc.h(q)
                        if s[q] < 0:
                            qc.z(q)
                    qc.compose(body, inplace=True)
                    qc.save_expectation_value(obs, list(range(m)), label="o")
                    ev = sim.run(qc).result().data()["o"]
                    vals.append(s[j] * float(np.real(ev)))
                g, e = float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                sec = time.time() - t0
                f.write(f"{label},{chi},{k},{k * tau * b1:.2f},{g:.5f},{e:.5f},{len(vals)},{m},{sec:.0f}\n")
                f.flush()
                print(f"  {label} b*t={k * tau * b1:.1f} chi={chi:4d}: G = {g:+.4f} +/- {e:.4f}  ({sec:.0f}s)", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
