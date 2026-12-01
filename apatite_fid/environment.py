"""The 3D crystal environment of one fluorine chain, from first principles.

A 19F chain in fluorapatite also feels (i) 31P nuclei (heteronuclear: only Iz Sz survives, so each fluorine sees a
local field set by the up/down states of nearby phosphorus spins) and (ii) fluorines in the six neighbouring chains
(2.4% of the intra-chain coupling each). Both are added here as *static random local fields* h_j Iz_j, re-drawn for
every environment configuration (infinite temperature: each environment spin is up or down with probability 1/2).
The neighbouring-chain flip-flop terms are neglected (0.3% of the second moment; quasi-static approximation).

On hardware a field h_j for time tau is one Rz(h_j tau) per qubit per step: no extra qubits and no two-qubit gates.

  python -m apatite_fid.environment            # exact 12-spin chain with / without the environment vs the 1973 FID
"""
import argparse
from pathlib import Path

import numpy as np

from .exact_chain import raising_block, sector_hamiltonian, sector_states
from .model import B1_FLUORAPATITE, C_AXIS as _C_AXIS_M, chain_couplings

C_AXIS = _C_AXIS_M * 1e10       # Angstrom

A_AXIS = 9.37                  # Angstrom, fluorapatite
GAMMA_P_OVER_F = 10.8394 / 25.1815
P_XY = (0.3987, 0.3685)        # 6h Wyckoff position of P (z = 1/4)


def _cart(u, v, w):
    a, c = A_AXIS, C_AXIS
    return np.array([a * (u + v / 2), a * v * np.sqrt(3) / 2, c * w])


def environment_sites(cells=3, zcells=(-7, 8)):
    """Cartesian positions (Angstrom) of P nuclei and of F nuclei in neighbouring chains, around the chain at (0,0).
    cells: lateral range in unit cells; zcells: (first, last + 1) unit cells along c."""
    x, y = P_XY
    p_frac = [(x, y, .25), (-y, x - y, .25), (-x + y, -x, .25), (-x, -y, .75), (y, -x + y, .75), (x - y, x, .75)]
    P, F = [], []
    for i in range(-cells, cells + 1):
        for j in range(-cells, cells + 1):
            for k in range(*zcells):
                P += [_cart(i + p[0], j + p[1], k + p[2]) for p in p_frac]
                if (i, j) != (0, 0):
                    F += [_cart(i, j, k + .25), _cart(i, j, k + .75)]
    return np.array(P), np.array(F)


def field_matrix(n, include=("P", "F"), b1=B1_FLUORAPATITE, cells=3):
    """M[j, s]: field on chain site j (rad/s) per unit environment spin S_z = +1/2 of environment spin s.

    In the project convention a homonuclear pair contributes 2 b Iz Iz with b = b1 (r1/r)^3 (1 - 3cos^2)/(-2);
    a heteronuclear pair contributes 2 b_het Iz Sz with an extra factor gamma_P / gamma_F."""
    P, F = environment_sites(cells, zcells=(-cells - 4, (n + 1) // 2 + cells + 5))   # covers the whole chain
    r1 = C_AXIS / 2
    chain = np.array([_cart(0, 0, .25 + j / 2) for j in range(n)])
    cols, scale = [], []
    if "P" in include:
        cols.append(P); scale += [GAMMA_P_OVER_F] * len(P)
    if "F" in include:
        cols.append(F); scale += [1.0] * len(F)
    env = np.vstack(cols)
    d = env[None, :, :] - chain[:, None, :]
    r = np.linalg.norm(d, axis=2)
    cos = d[:, :, 2] / r
    b = b1 * (r1 / r) ** 3 * (1 - 3 * cos ** 2) / (-2.0) * np.array(scale)[None, :]
    return 2.0 * b * 0.5        # field per environment spin pointing up (S_z = +1/2)


def fid_with_fields(n, times, fields, b1=B1_FLUORAPATITE, max_range=None):
    """Exact G(t) of an n-spin chain (all couplings up to max_range) with static local fields h_j Iz_j."""
    couplings = chain_couplings(n, b1, max_range or n)
    states = [sector_states(n, k) for k in range(n + 1)]
    eig = []
    for s in states:
        h = sector_hamiltonian(s, couplings)
        z = np.array([[0.5 if (int(st) >> q) & 1 else -0.5 for q in range(n)] for st in s])
        h[np.diag_indices_from(h)] += z @ fields
        eig.append(np.linalg.eigh(h))
    sig = np.zeros(len(times))
    for k in range(n):
        (e_lo, v_lo), (e_hi, v_hi) = eig[k], eig[k + 1]
        w = (v_hi.T @ raising_block(n, states[k], states[k + 1]) @ v_lo) ** 2
        de = e_hi[:, None] - e_lo[None, :]
        keep = w > 1e-14
        sig += 0.5 * np.cos(np.outer(times, de[keep])) @ w[keep]
    return sig / (n * 2 ** n / 4.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--configs", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    data = np.loadtxt(Path("data/experimental/fluorapatite_fid_engelsberg1973.csv"), delimiter=",", comments="#",
                      skiprows=3)
    t_us, g_exp = data[:, 0], data[:, 1]
    t = t_us * 1e-6
    rng = np.random.default_rng(args.seed)
    rms = lambda g: float(np.sqrt(np.mean((g - g_exp) ** 2)))

    base = fid_with_fields(args.n, t, np.zeros(args.n))
    out = {"chain only": base}
    for label, inc in (("chain + 31P fields", ("P",)), ("chain + 31P + neighbouring-chain F fields", ("P", "F"))):
        M = field_matrix(args.n, inc)
        acc = np.zeros(len(t))
        for _ in range(args.configs):
            s = rng.choice([-1.0, 1.0], size=M.shape[1])       # environment spins up / down
            acc += fid_with_fields(args.n, t, M @ s)
        out[label] = acc / args.configs
        rms_field = np.sqrt(np.mean(np.sum(M ** 2, axis=1))) / B1_FLUORAPATITE
        print(f"{label}: rms local field = {rms_field:.3f} b1", flush=True)

    print(f"\n{args.n}-spin chain (all intra-chain couplings) vs the 1973 FID, no fitted parameters:")
    for k, g in out.items():
        late = t_us > 60
        print(f"  {k:45s} RMS {rms(g):.4f}   (t > 60 us: {np.sqrt(np.mean((g[late] - g_exp[late]) ** 2)):.4f})")
    np.savez("results/environment_fid.npz", t_us=t_us, g_exp=g_exp, **{k.replace(' ', '_'): v for k, v in out.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6.5, 3.5))
    plt.plot(t_us, g_exp, "o", ms=3, color="tab:red", label="experiment 1973")
    for k, g in out.items():
        plt.plot(t_us, g, lw=1.3, label=f"{k} (RMS {rms(g):.3f})")
    plt.axhline(0, color="0.85"); plt.xlabel("time (µs)"); plt.ylabel("signal"); plt.legend(fontsize=7)
    plt.title("adding the 3D crystal environment (first principles, no fitted parameters)", fontsize=9)
    plt.tight_layout(); plt.savefig("figures/fig12_environment.png", dpi=200)
    print("saved figures/fig12_environment.png")


if __name__ == "__main__":
    main()
