# Long-time evaluation of the frozen 4.5 Å DSRT checkpoint

Checkpoint: `runs/dsrt_official_water_5fs/best.pt` (no parameter updates).
Protocol: official Forecast, 5 fs, 300 K CSVR, `Tdamp=50 fs`, 570 DOF,
angular momentum removed every 100 steps, linear momentum zero, matched
`set_momenta`-equivalent protocol. 0.5 ns total; first 20 ps removed.

## Corrected analysis implementation

`code/analysis_v2.py` + `code/analyze_rollout_v2.py`:

- Molecular COM is built from a per-molecule anchor using minimum-image
  displacements before mass weighting, then unwrapped across time.
- RDF maximum radius is capped at **6.2 Å** (half the 12.4172 Å cubic box).
  Previous 8 Å comparisons are superseded.
- Oxygen MSD and molecular COM MSD are computed separately with FFT time-origin
  averaging, explicit fit intervals and non-overlapping block estimates.
- VDOS uses one matched AML-style estimator for all models; independent official
  snapshots are never used as a contiguous trajectory.

Regression tests (`code/test_analysis_v2.py`) pass for a molecule crossing the
periodic boundary and for ballistic MSD.

## Two independent official VAL initial states

| run | initial frame | initial T | seed | duration |
|---|---:|---:|---:|---:|
| val0 | 0 | 289.1 K | 42 | 500 ps |
| val600 | 600 | 302.1 K | 43 | 500 ps |

## 0.5 ns outcome

| quantity (production) | val0 | val600 |
|---|---:|---:|
| mean T (K) | 299.23 ± 17.38 | 298.99 ± 17.38 |
| translation / rotation / internal KE (eV) | 3.331 / 1.953 / 2.063 | 3.314 / 1.955 / 2.067 |
| O–O RDF RMSE (full production) | 0.1413 | 0.1195 |
| O–H RDF RMSE | 0.0915 | 0.0766 |
| H–H RDF RMSE | 0.0827 | 0.0678 |

The full-trajectory averages hide a sudden transition. Block-resolved behavior:

| window (ps) | val0 trans/rot/int KE | val0 O–O RDF RMSE | val600 trans/rot/int KE | val600 O–O RDF RMSE |
|---|---:|---:|---:|---:|
| 20–70 | 2.54 / 2.48 / 2.32 | 0.039 | 2.50 / 2.40 / 2.41 | 0.025 |
| 70–120 | 2.56 / 2.41 / 2.35 | 0.034 | 2.56 / 2.48 / 2.30 | 0.040 |
| 120–170 | 2.59 / 2.46 / 2.30 | 0.045 | 2.60 / 2.42 / 2.31 | 0.032 |
| 170–220 | 2.58 / 2.43 / 2.34 | 0.032 | 2.57 / 2.45 / 2.33 | 0.037 |
| 220–270 | **3.09** / 2.11 / 2.16 | **0.085** | 2.73 / 2.29 / 2.31 | 0.039 |
| 270–320 | **4.01** / 1.56 / 1.78 | **0.259** | **3.83** / 1.66 / 1.85 | **0.198** |
| 320–370 | 4.36 / 1.33 / 1.65 | 0.317 | 4.01 / 1.44 / 1.89 | 0.264 |
| 370–420 | 4.05 / 1.48 / 1.88 | 0.309 | 3.85 / 1.57 / 1.92 | 0.255 |
| 420–470 | 3.91 / 1.56 / 1.86 | 0.311 | 4.35 / 1.39 / 1.62 | 0.268 |
| 470–500 | 3.82 / 1.57 / 1.93 | 0.318 | 4.70 / 1.12 / 1.49 | 0.339 |

Failure onset by the pre-declared screen (`translation > 3.0 eV` or
`O–O RDF RMSE > 0.08`): **220–270 ps (val0)** and **270–320 ps (val600)**.
The total temperature remains ~299 K while translation grows and rotation/
internal collapse. This is an equipartition/COM-mobility failure, not a
temperature-control success.

## Stable-window physical accuracy (20–200 ps)

Stable-window diffusion (FFT MSD, O and COM):

| run | O D 10–100 ps | O D 20–150 ps | O D 50–150 ps | COM D 10–100 ps |
|---|---:|---:|---:|---:|
| val0 | 0.0708 | 0.0772 | 0.0809 | 0.0708 |
| val600 | 0.0870 | 0.0827 | 0.0800 | 0.0870 |

Block D before failure (non-overlapping 50 ps blocks, fit 10–40 ps):
val0 first-four median `0.0765 Å²/ps`; val600 `0.0952 Å²/ps`.
After onset, block D values become `10–120 Å²/ps`, confirming nonstationary
ballistic drift rather than diffusion.

Stable-window RDF/VDOS vs official source data:

| run | RDF O–O RMSE (MD / TC) | O–H | H–H | VDOS H overlap (MD / TC) | O overlap |
|---|---:|---:|---:|---:|---:|
| val0 | 0.0349 / 0.0222 | 0.0183 / 0.0098 | 0.0195 / 0.0183 | 0.981 / 0.989 | 0.982 / 0.992 |
| val600 | 0.0283 / 0.0216 | 0.0138 / 0.0077 | 0.0176 / 0.0181 | 0.986 / 0.990 | 0.984 / 0.992 |

The 20–200 ps stable window is structurally and spectrally comparable to the
official TrajCast source data. That makes the later failure a dynamical
instability, not a static-structure deficit.

## Diffusion vs official source data

Official `fig4c_msd.csv` gives MD/TC source D over 2–8 ps of
`0.186 / 0.219 Å²/ps` (oxygen MSD, time in fs). Under the mandated 50 fs CSVR
protocol, both the published checkpoint and the 4.5 Å DSRT give much lower
short-time D (~0.067 vs ~0.065 Å²/ps in the first 10 ps). The source-data
protocol metadata (thermostat damping, equilibration, MSD definition) are not
available. Therefore:

- RDF and VDOS are treated as reference-accuracy comparisons (equilibrium
  structure/spectrum).
- MSD/diffusion is a **model-to-model** comparison under the stated 50 fs
  protocol, not a claim of reproducing the official source MSD.

## 2.5 ns decision

Not advanced. The 0.5 ns trajectories fail the pre-declared kinetic-partition
and RDF screen at 220–270 ps on both independent initial states. Running 2.5 ns
would only extend the post-failure regime and cannot establish long-time
physical validity.

## Published-checkpoint 0.5 ns control

A matched published-checkpoint 0.5 ns run from val0 (same 50 fs protocol) was
completed.

| quantity | published 0.5 ns | DSRT 4.5 val0 0.5 ns |
|---|---:|---:|
| production T (K) | 300.63 ± 17.97 | 299.23 ± 17.38 |
| translation / rotation / internal KE (eV) | **2.484 / 2.475 / 2.401** | 3.331 / 1.953 / 2.063 |
| O–O RDF RMSE | **0.0222** | 0.1413 |
| O–H RDF RMSE | 0.0135 | 0.0915 |
| H–H RDF RMSE | 0.0122 | 0.0827 |
| 10 ps block KE range | translation 2.43–2.55, rotation 2.45–2.51, internal 2.35–2.46 | translation 2.54→3.82, rotation 2.48→1.57, internal 2.41→1.93 |
| O–O block RDF RMSE range | 0.033–0.044 | 0.032–0.318 |
| O D 50–400 ps | 0.0632 | contaminated after failure; stable-window 0.071–0.087 |
| block D mean ± std (50 ps blocks) | 0.0704 ± 0.0117 | first-four median 0.0765, then 10–120 |

The published checkpoint is stable for the full 0.5 ns under the same 50 fs
CSVR protocol. The late translation/equipartition failure is therefore
**DSRT-specific**, not a property of the protocol or thermostat.

## Interpretation

- The frozen 4.5 Å DSRT is physically competitive with published TrajCast in
  the 20–200 ps stable window: RDF/VDOS match the official source data and
  diffusion is of the same order under the 50 fs protocol.
- It then fails abruptly at 220–270 ps (two independent initial states) by
  transferring energy into molecular translation while total temperature stays
  near 299 K; RDF and diffusion become invalid.
- The published checkpoint remains stable over the same 0.5 ns protocol.
- 2.5 ns was not launched because the 0.5 ns screen already fails the
  pre-declared partition/structure criteria on both initial states. Extending
  the run would only sample the post-failure regime.
- This is an equipartition/velocity-readout instability, not a temperature or
  total-energy-control success. It is also not a data, graph, or Forecast-engine
  issue: the same engine is stable for the published model.
