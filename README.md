# apatite-quantum-nmr

Quantum simulation of solid-state <sup>19</sup>F NMR in fluorapatite, the fluoridated mineral of bone and tooth enamel, on IBM superconducting processors.

The code maps the secular dipolar Hamiltonian of the fluorine columns in fluorapatite onto hardware-native circuits, estimates the infinite-temperature free-induction decay (FID) from random product states, applies error mitigation (Pauli twirling, dynamical decoupling, depth-matched echo correction, zero-noise extrapolation), and checks every hardware result against exact classical references and published experiments. Couplings come from the crystal structure, with no fitted parameters.

## What it does

- **Model** (`model.py`, `environment.py`): first-principles dipolar couplings for <sup>19</sup>F chains, mixed F/OH columns, and the three-dimensional environment (<sup>31</sup>P nuclei and neighbouring chains) as static local fields from lattice sums.
- **Circuits** (`circuits.py`): exact two-spin propagators (3 CZ each), second-order Trotter steps, a range-2 swap network for next-nearest couplings, echo circuits, and environment fields as virtual `Rz` rotations that follow spins through the swaps.
- **Estimator** (`estimators.py`): light-cone-restricted infinite-temperature estimator with per-state error bars; echo fidelity; shell decomposition.
- **Hardware runs** (`run_experiment.py`, `backends.py`): IBM Runtime `SamplerV2`, layouts from live calibration data, explicit twirling settings, CZ folding for zero-noise extrapolation, job submission and retrieval.
- **Classical references**: sector exact diagonalization (`exact_chain.py`), free fermions (`free_fermion.py`), dynamical typicality on the identical gate list up to 26 spins (`typicality.py`), Pauli propagation (`pauli_prop.py`) and matrix-product states (`tn_baseline.py`).
- **Analysis**: one-dimensional comparisons (`compare.py`), two-dimensional lattice and shell tests (`analyse_lattice.py`, `shell_analysis.py`, `shell_convergence.py`), multi-level zero-noise extrapolation with pre-registered method selection (`zne_analysis.py`), and the environment A/B test (`env_reference.py`, `env_ab_analysis.py`).

## Installation

Python 3.11 or later.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Quick start

```bash
# run the test suite (22 tests: every layer against an independent calculation)
python -m pytest -q tests

# exact FID of fluorine chains of 8-12 spins (no quantum hardware needed)
python -m apatite_fid.exact_chain --n 8 10 12 --max-range 2

# the 3D crystal environment: exact 12-spin chain with and without 31P / neighbouring-chain fields,
# compared with the 1973 measurement
python -m apatite_fid.environment --n 12 --configs 40

# a full circuit run on the ideal simulator (12 qubits, range-2 chain, with the crystal environment)
python -m apatite_fid.run_experiment --backend aer --n 12 --kinds fid echo --steps 0 2 4 6 --max-range 2 --environment PF
```

To run on IBM hardware, save your own IBM Quantum account with `QiskitRuntimeService.save_account(...)` and pass `--backend ibm:<backend_name>` (and `--account <name>` for a named account). Never commit API keys; `apikey*.json` is ignored by `.gitignore`.

## Data

- `data/experimental/`: two published fluorapatite measurements and published simulations, recovered from the authors' vector figures by the included scripts (Engelsberg, Lowe & Carolan, Phys. Rev. B 7, 924 (1973), via arXiv:1911.00990; Bochkin, Fel'dman & Vasil'ev, Phys. Lett. A 383, 2993 (2019)). The scripts download the arXiv sources and check the extraction.
- `data/structure/`: refined fluorapatite structure (Hughes, Cameron & Crowley, Am. Mineral. 74, 870 (1989)), Crystallography Open Database entry 9001232.
- Raw hardware results (random-state signs, measurement samples, job metadata) will be released in a separate data archive together with the manuscript.

## Repository layout

```
apatite_fid/        simulation, hardware and analysis package
tests/              automated tests
data/experimental/  published reference data and extraction scripts
data/structure/     fluorapatite crystal structure (CIF)
scripts/paper/      figure generation and 3D renders (need the hardware data archive)
docs/               pre-registration of the b*t = 3.6 test
```

## Status

Results are being prepared for publication. A citation will be added here.

## License

MIT, see [LICENSE](LICENSE).
