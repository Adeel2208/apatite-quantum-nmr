"""Build, run and save one experiment (local simulator, offline noisy chip, or IBM hardware).

Examples
--------
  # check gate counts and shot totals only (no execution)
  python -m apatite_fid.run_experiment --backend fake:kingston --n 100 --kinds fid echo --dry-run

  # noisy offline test on a snapshot of the real Heron r2 chip
  python -m apatite_fid.run_experiment --backend fake:kingston --n 8 --kinds fid echo

  # real hardware with a saved IBM Quantum account named "my_account" (submit, then wait for results)
  python -m apatite_fid.run_experiment --backend ibm:ibm_kingston --account my_account --n 50 --kinds fid echo

  # results of an earlier hardware job, if the run was interrupted
  python -m apatite_fid.run_experiment --retrieve results/<run>.npz --account my_account

Every run writes results/<run>.npz with the random signs, raw measured spins and all
settings, so the analysis can be redone later (compare.py) without spending QPU time.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from .backends import best_chain, fold_cz, get_backend, transpile_for, two_qubit_count
from .circuits import build_circuit
from .estimators import bits_to_spins, random_signs
from .lattice import device_graph, graph_couplings
from .model import B1_FLUORAPATITE, make_species


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="aer")
    p.add_argument("--account", default=None, help="saved IBM account name (each person uses their own)")
    p.add_argument("--n", type=int, default=8, help="number of spins / qubits in the chain")
    p.add_argument("--kinds", nargs="+", default=["fid", "echo"], choices=["fid", "echo", "xx", "xx_echo"])
    p.add_argument("--steps", type=int, nargs="+", default=list(range(0, 13)),
                   help="Trotter step counts; time t = steps * tau")
    p.add_argument("--bdt", type=float, default=0.3, help="Trotter step tau in units of 1/b1")
    p.add_argument("--b1", type=float, default=B1_FLUORAPATITE)
    p.add_argument("--max-range", type=int, default=1, choices=[1, 2],
                   help="coupling range: 1 = nearest neighbours, 2 = also next-nearest (swap network)")
    p.add_argument("--environment", default="none", choices=["none", "P", "PF", "zero"],
                   help="3D crystal environment as static random fields (environment.py): 31P, and 31P + "
                        "neighbouring-chain 19F; a new environment configuration is drawn for every random state. "
                        "zero: the environment circuit with all fields bound to zero (compilation control)")
    p.add_argument("--fluoride-fraction", type=float, default=1.0,
                   help="fraction of F sites; below 1 the column is a random F/H mix (fluoridated hydroxyapatite)")
    p.add_argument("--species-seed", type=int, default=0)
    p.add_argument("--lattice", default="chain", choices=["chain", "heavyhex"],
                   help="heavyhex: run on the chip's full 2D lattice (largest well-calibrated region)")
    p.add_argument("--states", type=int, default=500, help="random initial states per time point")
    p.add_argument("--shots-per-state", type=int, default=32)
    p.add_argument("--twirls", type=int, default=2,
                   help="random twirls per state. IBM runs states x twirls circuit versions per "
                        "circuit; above ~1000 versions per circuit a 100-qubit job hits the time limit")
    p.add_argument("--optimization-level", type=int, default=2)
    p.add_argument("--max-seconds", type=int, default=None, help="hardware only: cap QPU seconds for this job")
    p.add_argument("--fractional", action="store_true",
                   help="hardware only: compile with Heron's native fractional RZZ gates")
    p.add_argument("--dd-sequence", default="XpXm", choices=["XX", "XpXm", "XY4"],
                   help="dynamical decoupling sequence")
    p.add_argument("--layout-from", default=None, help="reuse the physical qubits of an earlier results/*.npz")
    p.add_argument("--fold-fractions", type=float, nargs="+", default=[0.0],
                   help="zero-noise extrapolation: e.g. 0 0.5 adds copies with half the CZs tripled (lambda ~ 2)")
    p.add_argument("--no-twirl", action="store_true", help="hardware only: disable Pauli twirling")
    p.add_argument("--no-dd", action="store_true", help="hardware only: disable dynamical decoupling")
    p.add_argument("--no-gate-twirl", action="store_true",
                   help="hardware only: twirl measurements but not gates (needed with --fractional: "
                        "IBM's standard twirling rejects non-Clifford RZZ angles)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tag", default="", help="free text added to the file name")
    p.add_argument("--outdir", default="results")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-wait", action="store_true", help="submit to IBM and exit; use --retrieve later")
    p.add_argument("--retrieve", default=None, help="results/<run>.npz of a submitted IBM job")
    p.add_argument("--retrieve-all", action="store_true",
                   help="download all finished jobs that were submitted with --no-wait")
    p.add_argument("--attach", default=None,
                   help="IBM job id to recover (same settings and --seed as when it was submitted)")
    return p.parse_args()


def sampler_for(backend, args, is_hardware):
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    if is_hardware and args.max_seconds:
        sampler.options.max_execution_time = args.max_seconds  # hard cap on QPU time for this job
    if is_hardware:
        sampler.options.dynamical_decoupling.enable = not args.no_dd
        sampler.options.dynamical_decoupling.sequence_type = args.dd_sequence
        sampler.options.twirling.enable_gates = not (args.no_twirl or args.no_gate_twirl)
        sampler.options.twirling.enable_measure = not args.no_twirl
        if not args.no_twirl:
            # Set explicitly: IBM's "auto" forces >= 64 shots per state (seen in the pilot).
            if args.shots_per_state % args.twirls:
                raise SystemExit("--shots-per-state must be a multiple of --twirls")
            sampler.options.twirling.num_randomizations = args.twirls
            sampler.options.twirling.shots_per_randomization = args.shots_per_state // args.twirls
    return sampler


def collect(result, signs_list):
    """Measured spins per pub, with signs repeated so rows line up shot by shot.

    The shot count per state is read from the data, because IBM's twirling can run more
    shots per parameter set than requested.
    """
    s_out, x_out = [], []
    for pub_result, s in zip(result, signs_list):
        bits = pub_result.data.meas.to_bool_array(order="little")  # (rows, shots, n)
        x = bits_to_spins(bits).reshape(-1, s.shape[1])
        s_out.append(np.repeat(s, len(x) // len(s), axis=0).astype(np.int8))
        x_out.append(x.astype(np.int8))
    return s_out, x_out


def save(path, meta, s_list, x_list):
    arrays = {f"s_{i}": s for i, s in enumerate(s_list)}
    arrays.update({f"x_{i}": x for i, x in enumerate(x_list)})
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
    print(f"saved {path}")


def _usage_seconds(job):
    """QPU seconds billed for a hardware job (informative only)."""
    try:
        return job.metrics().get("usage", {}).get("quantum_seconds")
    except Exception:
        return None


def attach(args, backend, layout, edges, tau, species, pubs_meta, signs_list, params):
    """Recover a submitted job whose local process was stopped before saving.

    The random signs are regenerated from the same seed and settings; before saving, they
    are checked against the parameter values IBM actually received (job inputs).
    """
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(name=args.account) if args.account else QiskitRuntimeService()
    job = service.job(args.attach)
    print(f"job {args.attach}: {job.status()} on {job.backend().name}")
    if job.backend().name != backend.name:
        raise SystemExit("job ran on a different backend than --backend")
    inputs = job.inputs
    if "quantum_program" in inputs:   # newer IBM format (samplex items)
        sent = [np.asarray(it.samplex_arguments["parameter_values"]) for it in inputs["quantum_program"].items]
    else:                             # classic Sampler pubs
        sent = [np.asarray(p[1] if isinstance(p, (tuple, list)) else p.parameter_values.as_array())
                for p in inputs.get("pubs", [])]
    if len(sent) != len(params):
        raise SystemExit(f"job has {len(sent)} circuits, settings give {len(params)}: wrong settings")
    for i, (values, phi) in enumerate(zip(sent, params)):
        if values.shape != phi.shape or not np.allclose(values, phi):
            raise SystemExit(f"circuit {i}: regenerated random states differ from those sent; wrong seed/settings")
    print("regenerated random states match the job inputs exactly")
    result = job.result()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "backend": backend.name, "account_label": args.account or "default", "n": args.n,
        "b1": args.b1, "tau": tau, "bdt": args.bdt, "max_range": args.max_range,
        "states": args.states, "shots_per_state": args.shots_per_state, "twirls": args.twirls,
        "layout": layout, "seed": args.seed, "pubs": pubs_meta, "created": stamp, "species": species,
        "fluoride_fraction": args.fluoride_fraction, "lattice": args.lattice, "edges": edges,
        "twirling": not args.no_twirl, "dd": not args.no_dd,
        "gate_twirling": not (args.no_twirl or args.no_gate_twirl),
        "fractional": bool(args.fractional), "dd_sequence": args.dd_sequence,
        "job_id": args.attach, "status": "done", "recovered": True, "usage_seconds": _usage_seconds(job),
    }
    s_list, x_list = collect(result, signs_list)
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    save(outdir / f"{stamp}_{backend.name}_n{args.n}{'_' + args.tag if args.tag else ''}.npz", meta, s_list, x_list)


def retrieve(args):
    from qiskit_ibm_runtime import QiskitRuntimeService

    with np.load(args.retrieve) as data:   # close the file before overwriting it (Windows)
        meta = json.loads(str(data["meta"]))
        signs = [data[f"s_{i}"].copy() for i in range(len(meta["pubs"]))]
    service = QiskitRuntimeService(name=args.account) if args.account else QiskitRuntimeService()
    job = service.job(meta["job_id"])
    print(f"job {job.job_id()} status: {job.status()}")
    result = job.result()
    meta["usage_seconds"] = _usage_seconds(job)
    meta["status"] = "done"
    s_list, x_list = collect(result, signs)
    save(args.retrieve, meta, s_list, x_list)


def retrieve_all(args):
    """Download every finished job saved with --no-wait (status 'submitted'), using its own account."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    for path in sorted(Path(args.outdir).glob("*.npz")):
        with np.load(path) as data:
            if "meta" not in data.files:      # e.g. classical patch caches
                continue
            meta = json.loads(str(data["meta"]))
        if meta.get("status") != "submitted":
            continue
        account = None if meta["account_label"] == "default" else meta["account_label"]
        job = (QiskitRuntimeService(name=account) if account else QiskitRuntimeService()).job(meta["job_id"])
        status = str(job.status())
        if status != "DONE":
            print(f"{path.name}: {status}")
            continue
        args.retrieve, args.account = str(path), account
        retrieve(args)


def main():
    args = parse_args()
    if args.retrieve_all:
        return retrieve_all(args)
    if args.retrieve:
        return retrieve(args)

    is_hardware = args.backend.startswith("ibm:")
    backend = get_backend(args.backend, args.account, min_qubits=args.n, fractional=args.fractional)
    couplings, edges = None, None
    if args.lattice == "heavyhex":
        # the chip's own 2D lattice: every native edge is a coupling, no SWAPs
        if args.layout_from:   # identical qubits and couplings as an earlier run (for merging)
            ref = json.loads(str(np.load(args.layout_from)["meta"]))
            layout, edges = ref["layout"], [tuple(e) for e in ref["edges"]]
        else:
            layout, edges = device_graph(backend)
        args.n = len(layout)
        couplings = graph_couplings(edges, args.b1)
        if any(k not in ("fid", "echo") for k in args.kinds):
            raise SystemExit("--lattice heavyhex supports --kinds fid echo")
    elif args.layout_from:
        # same physical qubits as an earlier run (fair A/B comparisons)
        layout = json.loads(str(np.load(args.layout_from)["meta"]))["layout"]
        if len(layout) != args.n:
            raise SystemExit("--layout-from run has a different number of qubits")
    else:
        layout = best_chain(backend, args.n)
    tau = args.bdt / args.b1
    rng = np.random.default_rng(args.seed)

    species = make_species(args.n, args.fluoride_fraction, args.species_seed)
    env = args.environment != "none"
    if env:
        if args.lattice != "chain" or args.fluoride_fraction != 1.0 or any(k not in ("fid", "echo") for k in args.kinds):
            raise SystemExit("--environment needs a pure fluorine chain and --kinds fid echo")
        from .environment import field_matrix
        # "zero": the environment circuit (same field parameters, same compilation) with every field bound to 0,
        # a control that isolates effects of the different compilation from the physical environment
        env_m = field_matrix(args.n, ("P", "F") if args.environment == "zero" else tuple(args.environment), args.b1)
        if args.environment == "zero":
            env_m = np.zeros_like(env_m)
        env_rng = np.random.default_rng(args.seed + 100003)                   # separate stream: signs unchanged

    def values_for(qc, phi):
        """Parameter values in the circuit's own parameter order (phi, plus hfield with an environment)."""
        if not env:
            return phi
        spins = env_rng.choice(np.array([-1.0, 1.0]), size=(len(phi), env_m.shape[1]))
        half = (spins @ env_m.T) * tau / 2                                     # Rz half-step angle per spin
        cols = {f"phi[{j}]": phi[:, j] for j in range(args.n)}
        cols.update({f"hfield[{j}]": half[:, j] for j in range(args.n)})
        return np.column_stack([cols[p.name] for p in qc.parameters])

    pubs_meta, circuits, signs_list, params = [], [], [], []
    for kind in args.kinds:
        for k in args.steps:
            qc, order = build_circuit(args.n, k, tau, kind, args.b1, args.max_range, species, couplings,
                                      fields=env)
            s, phi = random_signs(args.states, args.n, rng)
            circuits.append(qc)
            signs_list.append(s)
            params.append(values_for(qc, phi))
            pubs_meta.append({"kind": kind, "steps": k, "t_us": k * tau * 1e6, "order": order})

    if args.attach:
        return attach(args, backend, layout, edges, tau, species, pubs_meta, signs_list, params)

    isa = transpile_for(backend, circuits, layout, args.optimization_level)
    for c0, c1 in zip(circuits, isa):       # values are ordered by parameter name: compilation must keep them all
        if [q.name for q in c0.parameters] != [q.name for q in c1.parameters]:
            raise SystemExit(f"{c0.name}: compilation changed the circuit parameters")
    for m, c in zip(pubs_meta, isa):
        m["two_qubit_gates"] = two_qubit_count(c)
        m["depth"] = c.depth()
        m["fold"], m["lambda"] = 0.0, 1.0

    # zero-noise extrapolation: noise-amplified copies of every circuit, in the same job
    extra = [f for f in args.fold_fractions if f > 0]
    if extra:
        base = list(zip(pubs_meta, isa))
        for fr in extra:
            for i, (m, c) in enumerate(base):
                folded, lam = fold_cz(c, fr, seed=args.seed * 1000 + i)
                s, phi = random_signs(args.states, args.n, rng)
                mm = dict(m, fold=fr, **{"lambda": lam, "two_qubit_gates": two_qubit_count(folded),
                                         "depth": folded.depth()})
                pubs_meta.append(mm)
                isa.append(folded)
                signs_list.append(s)
                params.append(values_for(circuits[i % len(circuits)], phi))

    total_shots = len(isa) * args.states * args.shots_per_state
    print(f"backend={backend.name}  n={args.n}  chain={layout[:6]}{'...' if args.n > 6 else ''}")
    print(f"{len(isa)} circuits, {total_shots:,} shots in total, "
          f"{args.states * (1 if args.no_twirl else args.twirls)} circuit versions per circuit; "
          f"max two-qubit gates per circuit = {max(m['two_qubit_gates'] for m in pubs_meta)}")
    if args.dry_run:
        for m in pubs_meta:
            print(f"  {m['kind']:4s} k={m['steps']:2d}  t={m['t_us']:6.1f} us  lambda={m['lambda']:.2f}  "
                  f"2q gates={m['two_qubit_gates']:5d}  depth={m['depth']}")
        return

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{backend.name}_n{args.n}{'_' + args.tag if args.tag else ''}"
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    meta = {
        "backend": backend.name, "account_label": args.account or "default", "n": args.n,
        "b1": args.b1, "tau": tau, "bdt": args.bdt, "max_range": args.max_range,
        "states": args.states, "shots_per_state": args.shots_per_state, "twirls": args.twirls,
        "layout": layout,
        "seed": args.seed, "pubs": pubs_meta, "created": stamp, "species": species,
        "fluoride_fraction": args.fluoride_fraction, "lattice": args.lattice, "edges": edges,
        "twirling": is_hardware and not args.no_twirl, "dd": is_hardware and not args.no_dd,
        "gate_twirling": is_hardware and not (args.no_twirl or args.no_gate_twirl),
        "fractional": bool(args.fractional), "dd_sequence": args.dd_sequence,
        "environment": args.environment,
    }

    sampler = sampler_for(backend, args, is_hardware)
    pubs = [(c, p, args.shots_per_state) for c, p in zip(isa, params)]
    job = sampler.run(pubs)
    meta["job_id"] = job.job_id() if callable(getattr(job, "job_id", None)) else None
    path = outdir / f"{name}.npz"

    if is_hardware and args.no_wait:
        meta["status"] = "submitted"
        save(path, meta, signs_list, [np.zeros((0, args.n), np.int8)] * len(signs_list))
        print(f"submitted job {meta['job_id']}; later run: --retrieve {path} --account {args.account}")
        return

    print("waiting for results...")
    result = job.result()
    meta["status"] = "done"
    if is_hardware:
        meta["usage_seconds"] = _usage_seconds(job)
    s_list, x_list = collect(result, signs_list)
    save(path, meta, s_list, x_list)


if __name__ == "__main__":
    main()
