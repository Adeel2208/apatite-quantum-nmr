"""2D spin networks on the chip's native heavy-hex lattice.

Every hardware edge becomes a dipolar coupling, so the full 2D network runs with no SWAPs.
Classical checks use patches: the k sites nearest (in graph distance) to a chosen centre.

Why 2D matters: the signal at time t depends on all spins within the light cone (graph
distance ~ L(t)). In 1D that region has ~2L spins; on a 2D lattice it grows ~L^2, so exact
classical simulation (2^size memory) runs out while the hardware size stays fixed.
"""
from collections import deque

import numpy as np

from .model import Coupling


def device_graph(backend, max_gate_error=0.02, max_readout_error=0.08):
    """(physical qubits, edges in local indices) of the largest connected well-calibrated region."""
    target = backend.target
    gate = next(g for g in ("cz", "ecr", "cx") if g in target.operation_names)
    good_edges = set()
    for qargs, props in target[gate].items():
        if qargs and len(qargs) == 2 and props is not None and props.error is not None \
                and props.error < max_gate_error:
            good_edges.add(tuple(sorted(qargs)))
    bad_q = {q for q in range(backend.num_qubits)
             if target["measure"].get((q,)) is None or target["measure"][(q,)].error is None
             or target["measure"][(q,)].error > max_readout_error}
    edges = [e for e in good_edges if e[0] not in bad_q and e[1] not in bad_q]
    nbrs = {}
    for a, b in edges:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    best = set()
    seen = set()
    for start in nbrs:
        if start in seen:
            continue
        comp, queue = {start}, deque([start])
        while queue:
            q = queue.popleft()
            for r in nbrs[q]:
                if r not in comp:
                    comp.add(r)
                    queue.append(r)
        seen |= comp
        best = comp if len(comp) > len(best) else best
    phys = sorted(best)
    index = {q: i for i, q in enumerate(phys)}
    local = sorted((index[a], index[b]) for a, b in edges if a in best and b in best)
    return phys, local


def graph_couplings(edges, b):
    return [Coupling(i, j, b, True) for i, j in edges]


def distances(n, edges):
    """All-pairs graph distance (BFS)."""
    nbrs = [[] for _ in range(n)]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    dist = np.full((n, n), 10 ** 6, dtype=int)
    for s in range(n):
        dist[s, s] = 0
        queue = deque([s])
        while queue:
            q = queue.popleft()
            for r in nbrs[q]:
                if dist[s, r] > dist[s, q] + 1:
                    dist[s, r] = dist[s, q] + 1
                    queue.append(r)
    return dist


def patch(n, edges, centre, size):
    """The `size` sites closest to `centre` (BFS order) and their edges, relabelled 0..size-1.

    Returns (sites, local_edges); the centre becomes local site 0.
    """
    d = distances(n, edges)[centre]
    order = sorted(range(n), key=lambda q: (d[q], q))[:size]
    index = {q: i for i, q in enumerate(order)}
    local = [(index[a], index[b]) for a, b in edges if a in index and b in index]
    return order, local


def bulk_sites(n, edges, radius):
    """Sites whose ball of the given radius is as large as any (i.e. far from the edge)."""
    d = distances(n, edges)
    ball = (d <= radius).sum(axis=1)
    return [q for q in range(n) if ball[q] == ball.max()], int(ball.max())
