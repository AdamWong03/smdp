# Corrected physical-analysis implementation and recomputed comparisons

Reference: commit `1cb372c`. All previous 8 Å RDF and naive-COM MSD screens are
superseded by this implementation.

## A. Molecular COM and periodic boundaries

`code/analysis_v2.py:molecule_com` chooses a per-molecule anchor, maps every
atom to the nearest image of that anchor with minimum-image displacements, then
forms the mass-weighted COM. The COM trajectory is unwrapped across time with
minimum-image steps. This is applied separately to oxygen atoms and molecular
COMs for MSD.

Regression test `code/test_analysis_v2.py`:

- water molecule with one H crossing the +x boundary: COM recovered to
  `1e-10 Å`;
- translated/wrapped second frame: COM step unwrapped to exactly `0.3 Å`;
- ballistic MSD: FFT MSD matches the analytic `(vt)²` to `1e-10`.

Run: `python code/test_analysis_v2.py` → `analysis_v2 regression tests passed`.

## B. RDF normalization range

For the 12.4172 Å cubic cell, the maximum minimum-image radius is 6.2086 Å.
All corrected RDF comparisons use **rmax = 6.2 Å**, 155 bins. The previous 8 Å
RDF RMSE values are invalid and are not used.

Recomputed 100 ps NVT RDF RMSE against the official source-data MD
(`fig4d_rdf.csv`), common range 1.2–5.99 Å:

| model | O–O | O–H | H–H |
|---|---:|---:|---:|
| published 100 ps | 0.0261 | 0.0138 | 0.0203 |
| DSRT 4.5 100 ps | 0.0260 | 0.0134 | 0.0209 |
| DSRT 6 Å unweighted 100 ps | 0.1768 | 0.1004 | 0.0930 |
| DSRT 4.5 stable 20–200 ps, val0 | 0.0349 | 0.0183 | 0.0195 |
| DSRT 4.5 stable 20–200 ps, val600 | 0.0283 | 0.0138 | 0.0176 |

Against the official source-data TrajCast RDF (`fig4d_rdf.csv`, `tc`), the
published and 4.5 Å 100 ps values are 0.0217/0.0094/0.0220 and
0.0209/0.0093/0.0220 respectively.

Recomputed 10 ps NVE RDF RMSE (official source MD reference):

| model | O–O | O–H | H–H |
|---|---:|---:|---:|
| published | 0.0525 | 0.0335 | 0.0317 |
| DSRT 4.5 | 0.0861 | 0.0594 | 0.0493 |
| DSRT 6 Å unweighted | 0.0720 | 0.0412 | 0.0347 |

## C. Diffusion

Two definitions are reported separately:

- **oxygen-atom MSD**: each O atom unwrapped in time; FFT time-origin average;
- **molecular COM MSD**: corrected COM unwrapped in time.

For rigid water the two are numerically identical, as expected. Fits use
`MSD = 6 D t`; block estimates use non-overlapping 50 ps blocks with a 10–40 ps
fit. Thermalization frames are excluded.

Under the mandated 50 fs CSVR protocol:

| trajectory | O D 50–400 ps (Å²/ps) | block D mean ± std |
|---|---:|---:|
| published 0.5 ns, val0 | 0.0632 | 0.0704 ± 0.0117 |
| DSRT 4.5 100 ps | 0.0653 (2–8 ps fit) | — |
| DSRT 4.5 stable 20–200 ps, val0 | 0.0809 | first-four median 0.0765 |
| DSRT 4.5 stable 20–200 ps, val600 | 0.0800 | first-four median 0.0952 |
| DSRT 6 Å unweighted 100 ps | 0.0104 (2–8 ps fit) | — |

The official `fig4c_msd.csv` source data give D `0.186` (MD) and `0.219`
(TrajCast) over 2–8 ps, about 3× higher than the 50 fs protocol runs. The
source-data thermostat/equilibration metadata are unavailable. Therefore
MSD/diffusion is treated as a **model-to-model comparison under the stated
50 fs protocol**, not as a reference-accuracy claim. The same applies to the
source-data MSD blocks.

## D. Spectral evaluation

`code/compare_official_source.py` uses one AML-style `reference_vdos` estimator
for every model, converts the official source frequency from cm⁻¹ to THz with
`1 THz = 33.356 cm⁻¹`, and normalizes both spectra by their trapezoidal area.

100 ps NVT VDOS spectral overlap with official source data:

| model | H vs MD | O vs MD | H vs TC | O vs TC |
|---|---:|---:|---:|---:|
| published | 0.988 | 0.991 | 0.990 | 0.989 |
| DSRT 4.5 | 0.985 | 0.984 | 0.986 | 0.990 |
| DSRT 6 Å unweighted | 0.860 | 0.914 | 0.852 | 0.904 |

The independent official endpoint snapshots are never treated as a contiguous
trajectory for VACF/VDOS. Only generated NVT/NVE trajectories are used for
spectra; the official snapshot ensemble is used for RDF only.

## Consequences

- Published and 4.5 Å DSRT 100 ps NVT are structurally and spectrally
  indistinguishable against the official source data.
- The 6 Å unweighted NVT is structurally and spectrally worse.
- The 4.5 Å model's 20–200 ps stable window remains close to the official
  source RDF/VDOS; its failure after ~220 ps is a dynamical instability, not a
  static-structure deficit.
- No converged diffusion coefficient is claimed from 10 ps or 100 ps.
