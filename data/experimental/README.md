# Experimental reference data

Two real measurements on fluorapatite single crystals, recovered **exactly** from the authors' own vector figures in the arXiv source files (not traced by eye). No open downloadable dataset of these FIDs exists.

| File | Measurement | Source | Extraction script and checks |
|---|---|---|---|
| `fluorapatite_multipulse_1910.10574.csv` | ¹⁹F multi-pulse FID, Bruker Avance III, 9.4 T; 5 runs (τ = 0.80–1.00 µs), 320 points | arXiv:1910.10574, Fig. 3 (Mathematica EPS) | `extract_multipulse.py`: point spacing = stated cycle time 12(τ+0.76 µs) to 0.01 µs; recovered theory curve = J₀(2Dt) to RMS 0.0000 |
| `fluorapatite_fid_engelsberg1973.csv` | ¹⁹F free-induction decay, B₀ ∥ c, 107 points, 0–216 µs | Engelsberg, Lowe & Carolan, PRB 7, 924 (1973), as plotted in arXiv:1911.00990 (matplotlib PDF) | `extract_engelsberg.py`: tick calibration residual 1.7×10⁻⁶; identical in two figures of that paper |
| `fluorapatite_fid_starkov_fine_simulations.csv` | Published simulations of the same FID (single chain, 3D lattice, + ³¹P) | arXiv:1911.00990 | same script |

`raw/` caches the downloaded arXiv source archives so the extraction is reproducible offline.

Re-run: `python data/experimental/extract_multipulse.py` and `python data/experimental/extract_engelsberg.py`.
