# Pre-registration: per-shell exponential ZNE at b·t = 3.6

Written and committed **before** any b·t = 3.6 hardware data existed: commit 3a03bf9 of the authors' working
repository, 2026-11-28 22:27:36 +0500. That commit time is the registration time; this public repository was
created later from a curated copy, so the hash does not appear in its history.

## Background
At b·t = 3.0 (2D heavy-hex lattice, 149 qubits, ibm_kingston), the method chosen in advance at b·t = 2.0
(`linfit`: weighted straight line through echo-corrected values at noise levels λ = 1, 2, 3) failed shell validation
(χ²/point 9.3, worst shell 5.7σ). Diagnosis: the echo correction divides every shell by one global survival
fraction, while near shells (low operator weight) are damped less than average. The method `rawexp` (weighted
exponential fit of each shell's *raw*, not echo-divided, values against λ) was added **after** seeing the b·t = 3.0
data. On data it was not tuned on (old 10-step b·t = 3.0 runs) it gave χ²/point 1.53; in old b·t = 2.4 data one
shell has the wrong sign at all noise levels, where `rawexp` is undefined.

## Hypothesis
`rawexp` validates the hardware shell by shell at a time it has never seen: b·t = 3.6 (light cone ≈ 60 spins).

## Data (fixed in advance)
- ibm_kingston, the same 149 qubits and couplings as all earlier 2D runs (`--layout-from` run 601).
- 6 Trotter steps of b·τ = 0.6 (same gate count as the b·t = 3.0 runs; Trotter error ≈ 0.003 on an 18-spin patch).
- Noise levels λ = 1, 2, 3 (`--fold-fractions 0 0.5 1.0`), kinds `fid` and `echo`.
- 3 runs, seeds 801, 802, 803, 1,000 random states each, 32 shots per state, Pauli twirling, dynamical decoupling.
- All three runs are analysed together. If a run fails for technical reasons it is resubmitted with the same seed.

## Analysis (fixed in advance)
`python -m apatite_fid.zne_analysis <the three runs> --method rawexp` (code as committed with this file).
Shells d = 0, 1, 2 around degree-3 and degree-2 bulk centres: 6 values.

Reference: exact shells from 18-site patches (identical gate list). Their convergence is checked with
`apatite_fid.shell_convergence` at 18, 22 and 26 sites for 4 centres. If any shell changes by more than 0.005 between
18 and 26 sites, the reference is recomputed with 26-site patches before the comparison is made.

## Criteria
- **Primary (pass/fail):** all 6 shells defined (same sign at every λ), χ²/point ≤ 2, and every shell within 3σ.
- **Secondary:** RMS deviation ≤ 0.02.
- `linfit` and `lin12` are reported alongside for comparison; they do not change the verdict.

Whatever the outcome, it is reported.
