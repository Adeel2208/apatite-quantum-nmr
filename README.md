# apatite-quantum-nmr

[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24929364.svg)](https://doi.org/10.5281/zenodo.24929364)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Quantum simulation of solid-state <sup>19</sup>F NMR in fluorapatite, the fluoridated mineral of bone and tooth enamel, on IBM superconducting processors.

The code maps the secular dipolar Hamiltonian of the fluorine columns in fluorapatite onto hardware-native circuits, estimates the infinite-temperature free-induction decay (FID) from random product states, applies error mitigation (Pauli twirling, dynamical decoupling, depth-matched echo correction, zero-noise extrapolation), and checks every hardware result against exact classical references and published experiments. Couplings come from the crystal structure, with no fitted parameters.

## What it does

- **Model** (`model.py`, `environment.py`): first-principles dipolar couplings for <sup>19</sup>F chains, mixed F/OH columns, and the three-dimensional environment (<sup>31</sup>P nuclei and neighbouring chains) as static local fields from lattice sums.
- **Circuits** (`circuits.py`): exact two-spin propagators (3 CZ each), second-order Trotter steps, a range-2 swap network for next-nearest couplings, echo circuits, and environment fields as virtual `Rz` rotations that follow spins through the swaps.
- **Estimator** (`estimators.py`): light-cone-restricted infinite-temperature estimator with per-state error bars; echo fidelity; shell decomposition.
- **Hardware runs** (`run_experiment.py`, `backends.py`): IBM Runtime `SamplerV2`, layouts from live calibration data, explicit twirling settings, CZ folding for zero-noise extrapolation, job submission and retrieval.
- **Classical references**: sector exact diagonalization (`exact_chain.py`), free fermions (`free_fermion.py`), dynamical typicality on the identical gate list up to 26 spins (`typicality.py`), Pauli propagation (`pauli_prop.py`) and matrix-product states (`tn_baseline.py`).
- **Analysis**: one-dimensional comparisons (`compare.py`), two-dimensional lattice and shell tests (`analyse_lattice.py`, `shell_analysis.py`, `shell_convergence.py`), multi-level zero-noise extrapolation with pre-registered method selection (`zne_analysis.py`), a bootstrap robustness check of every extrapolation test (`zne_robustness.py`: correlated shell errors, echo-fidelity error, significance of the gain over echo correction, echo-calibrated noise levels), the environment A/B test (`env_reference.py`, `env_ab_analysis.py`), and the checks of the Supplementary Information (`si_checks.py`): estimator and light cone, convergence of the one-dimensional references and site-resolved 100-spin references, signed shell residuals, disagreement between extrapolation methods and leave-one-run-out tests, variance decomposition of the sampling, environment controls, a periodic-ring comparison with the 1973 measurement, the Trotter error of the range-2 circuits, the typicality uncertainty of the references, the spread between random F/H arrangements on 100-site columns, the observed Trotter order, centre-matched shell references with a joint bootstrap of the cancellation fraction, and a 1000-resample interval for the disagreement between extrapolation methods.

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
- **Hardware results** are archived at Zenodo: version 3, [doi:10.5281/zenodo.25327391](https://doi.org/10.5281/zenodo.25327391) (157.9 MB, CC BY 4.0; all versions: [doi:10.5281/zenodo.24929364](https://doi.org/10.5281/zenodo.24929364)). The archive holds the 51 IBM Quantum runs (27 November to 15 December 2026, on ibm_kingston, ibm_marrakesh and ibm_fez) with random-state signs, measurement samples and job metadata, the analysed tables, the exact classical references, the outputs of the Supplementary Information checks and the analysis plan for the b·t = 3.6 test. Version 3 adds the outputs of the second-round Supplementary Information checks; versions 2 and 3 keep every file of version 1 ([doi:10.5281/zenodo.24929365](https://doi.org/10.5281/zenodo.24929365)) unchanged and adds the 100-spin 1D references, the SI check outputs and the three compilation-control runs of 15 December 2026. Its own README describes every file, and `SHA256SUMS.txt` lets you verify them.

## Reproducing the figures

```bash
# 1. download the data archive from Zenodo (md5 35b49ea9a2b8e5a579d911d15d6c57b4)
curl -L -o apatite_qnmr_data_v3.zip "https://zenodo.org/records/25327391/files/apatite_qnmr_data_v3.zip?download=1"

# 2. unpack it into its own folder, then copy the run files into results/
unzip apatite_qnmr_data_v3.zip -d zenodo_data
cp zenodo_data/results/* results/

# 3. render the 3D panels (PyVista), then draw Figs. 1-6 into figures/paper/
python scripts/paper/render_3d.py
python scripts/paper/make_paper_figures.py

# 4. robustness of the zero-noise-extrapolation tests (bootstrap, ~2 min; uses only the archived exact references)
python -m apatite_fid.zne_robustness      # writes results/zne_robustness.csv

# 5. checks of the Supplementary Information (each writes results/si_<check>.csv), then its tables
python -m apatite_fid.si_checks flipflop   # likewise: cone, chain, shells, shellerr, zne, sampling, env, ring
python -m apatite_fid.si_checks refs1d     # site-resolved 100-spin references; resumable, repeat until complete
python -m apatite_fid.si_checks compare1d  # hardware against them; writes results/si_refs1d.csv (used by Figs. 2-4)
python -m apatite_fid.si_checks refunc     # typicality uncertainty of the 1D references, Trotter error of range-2 circuits
python -m apatite_fid.si_checks fluoride   # spread between random F/H arrangements (about 40 min)
python -m apatite_fid.si_checks trotter    # Trotter error of the range-2 circuits at three step sizes (observed order)
python -m apatite_fid.si_checks fluoride100  # site-resolved references of random 100-site F/H columns
python -m apatite_fid.si_checks shellrefs  # centre-matched 18/22/26-site lattice references; resumable, slow
python -m apatite_fid.si_checks shellstat  # shell residuals, cancellation fractions, joint bootstrap (needs shellrefs)
python -m apatite_fid.si_checks zneboot    # 1000-resample interval of the extrapolation-method disagreement
python scripts/paper/make_si_tables.py     # writes figures/paper/si_tables_s1.tex ... s6.tex (Tables S1-S20)
python scripts/paper/make_si_figures.py    # writes figures/paper/figS1_chain.pdf, figS2_shells.pdf, figS3_zne.pdf
```

`refunc`, `shellerr`, `fluoride` and the extended `zne`, `cone`, `compare1d` and `env` checks were added for the second review round; they need only the version-2 data and this code, and their outputs are included in version 3.

`trotter`, `fluoride100`, `shellrefs`, `shellstat` and `zneboot` were added for the third review round. Their inputs are already in version 3, so the version-3 data and this code are enough to run them. `shellrefs` saves its progress in `results/si_shells_matched.npz`, so it can be stopped and restarted; `shellstat` reads that file. Step 3 (Figs. 5 and 6) and `make_si_figures.py` (Fig. S2) need the `shellstat` outputs.

`refs1d` simulates every site of the 100-site chains and columns (typicality on up to 18 spins) and takes several hours on a laptop; it saves its progress in `results/si_refs1d_cache.npz` after each call. Figs. 2-4 need `results/si_refs1d.csv`, so run step 5 before step 3 if you start from the raw data.

Unpack into a separate folder as shown: the archive has its own `README.md` at the top level. `zenodo_data/` and the zip are ignored by git. A single run loads with `numpy.load("results/<run>.npz", allow_pickle=True)`.

## Repository layout

```
apatite_fid/        simulation, hardware and analysis package
tests/              automated tests
data/experimental/  published reference data and extraction scripts
data/structure/     fluorapatite crystal structure (CIF)
scripts/paper/      figures, 3D renders and supplementary tables (need the hardware data archive)
docs/               pre-registration of the b*t = 3.6 test
```

## Citation

The manuscript describing this work, A. Mukhtar, U. Ali and S. M. Shah, "Solid-state NMR of fluorapatite on superconducting qubits and distance-resolved tests of error mitigation", is being submitted for publication; its reference will be added here. Until then, please cite the data archive:

> A. Mukhtar, Data for "Solid-state NMR of fluorapatite on superconducting qubits and distance-resolved tests of error mitigation", version 3, Zenodo (2026), [doi:10.5281/zenodo.25327391](https://doi.org/10.5281/zenodo.25327391).

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
