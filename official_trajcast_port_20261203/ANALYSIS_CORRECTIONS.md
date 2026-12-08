# Corrected physical-analysis implementation and recomputed comparisons

Reference: base commit `1cb372c`; corrected implementation and results
published in commit `b642164` (2026-12-08). All previous 8 Å RDF and naive-COM
MSD screens are superseded by this implementation.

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

### A2. Single-frame multi-molecule COM

The single-frame branch of `molecule_com` returned only the first molecule
(`com[0, 0]`). It now returns all molecular COMs (`com[0]`, shape `[M,3]`), and
the regression suite includes a two-molecule single-frame test plus a
trajectory-consistency check. The endpoint evaluator (`eval_endpoint_metrics.py`)
therefore now sums COM errors over all 64 water molecules instead of one.

Corrected official TEST COM errors:

| model | COM d RMSE (Å) | COM v RMSE (Å/fs) |
|---|---:|---:|
| published | 2.681e-5 | 1.154e-5 |
| DSRT 4.5 mass | 8.115e-5 | 3.014e-5 |
| DSRT 6 Å unweighted | 1.628e-4 | 5.819e-5 |
| DSRT 6 Å mass | 7.092e-5 | 2.679e-5 |

The earlier values were ~8× smaller because only molecule 0 contributed. The
relative ordering and the DSRT/published ratios are unchanged.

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

The original implementation averaged squared displacements over the three
Cartesian components but then divided by the 3D factor `6`. The paper's Figure 4
MSD is the **3D oxygen MSD** and the diffusion coefficient is fitted over
**1–10 ps** (`D = slope/6`). The corrected implementation adds `msd_3d`, which
returns `3 ×` the per-component MSD; the regression test checks
`msd_3d = 3 (v t)^2` for isotropic ballistic motion.

Recomputed 3D oxygen/COM diffusion:

| trajectory | O D (Å²/ps) | block D mean ± std |
|---|---:|---:|
| published 100 ps, fit 1–10 ps | **0.2032** | 0.1865 ± 0.0360 (5 ps blocks) |
| DSRT 4.5 100 ps, fit 2–8 ps | **0.1959** | 0.2064 ± 0.0556 |
| DSRT 6 Å unweighted 100 ps | **0.0311** | 0.0393 |
| DSRT 6 Å mass 100 ps | **0.1379** | 0.1512 ± 0.0641 |
| published 0.5 ns, fit 50–400 ps | **0.1896** | 0.2111 ± 0.0351 |
| DSRT 4.5 stable 20–200 ps, val0 | **0.212–0.243** | first-four median 0.2295 |
| DSRT 4.5 stable 20–200 ps, val600 | **0.240–0.261** | first-four median 0.2857 |
| DSRT 6 Å mass 0.5 ns val0 | **0.1567** | 0.1476 ± 0.0416 |
| DSRT 6 Å mass 0.5 ns val600 | **0.1481** | 0.1454 |
| DSRT 6 Å mass 1.43 ns val0 | **0.153–0.188** | 0.1332 (100 ps blocks) |
| DSRT 6 Å mass 2.5 ns val0, 1–10 ps | **0.1327** | 0.1285 ± 0.0189 (22 × 100 ps) |
| DSRT 6 Å mass 2.5 ns val0, 50–400 ps | **0.1357** | — |
| DSRT 6 Å mass 2.5 ns val0, 1000–2250 ps | **0.1608** | — |
| published paper-protocol A 100 ps | **0.2471** | 0.2506 ± 0.0743 |
| published paper-protocol B 100 ps | **0.2403** | 0.2403 ± 0.0953 |
| DSRT 6 Å mass paper-protocol A 100 ps | **0.135–0.145** | 0.1423 ± 0.0549 |

The official `fig4c_msd.csv` gives 3D oxygen MSD and D `0.1845` (MD) and
`0.2175` (TrajCast) over 1–10 ps (paper: `1.84 ± 0.03` and
`2.18 ± 0.19 × 10⁻⁹ m² s⁻¹`). The corrected published-checkpoint values are
`0.203` under the main protocol and `0.240–0.247` under the paper-matched A/B
protocol, bracketing the source range. The earlier ~3× discrepancy was the MSD
normalization, not a thermostat difference. The paper explicitly specifies
50 fs CSVR for water, matching our setting.

Paper protocol details relevant to the comparison:

- temperature DOF `3N−3` for water, not `3N−6`;
- no per-step angular-momentum removal for water (only paracetamol is zeroed
  every 100 passes);
- initial velocities Gaussian at 300 K with zero net linear and angular
  momentum;
- every roll-out is equilibrated for the first 10% of forward passes
  (50,000 steps = 250 ps for the 2.5 ns water run);
- Figure 4 MSD is the 3D oxygen MSD, fit over 1–10 ps, D = slope/6;
- official source D: MD `0.186`, TrajCast `0.219 Å²/ps`
  (`1.84 ± 0.03`, `2.18 ± 0.19 × 10⁻⁹ m² s⁻¹`).

Our main long-time protocol used `3N−6`, angular removal every 100 steps and
stored frame velocities. Matched protocol A/B tests (3N−3, no angular removal,
with stored or Gaussian initial velocities) are reported separately.

The historical 10 ps `analysis.json` files already used a 3D MSD and are not
rescaled; only outputs of the later `analysis_v2.py` per-component routine were
affected. For the collapsed 6 Å unweighted 100 ps trajectory the old
`analysis.py` value (`0.061`) was also inflated by periodic-boundary handling;
the corrected v2 value is `0.031 Å²/ps`.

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
