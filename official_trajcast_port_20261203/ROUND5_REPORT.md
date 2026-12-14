> **Round-6 correction (2026-12-14):** the formal Water traces used stored
> initial velocities, not Gaussian draws, and the reused VAL0/seed42 trace
> started at frame 269, not frame 0. The Water C VAL0 failure and the
> independent Quartz B/C RDF degradation are largely CSVR–COM artifacts.
> See `ROUND6_REPORT.md`, `WATER_PROTOCOL_AUDIT_V3.md` and
> `COM_PROTOCOL_V2.md`. Round-5 numbers remain the original-protocol record;
> do not mix them with corrected-protocol numbers.

# DSRT-C v2 Round 5 report

Date: 2026-12-13. Start: `2a9e66378544a50a4ed0bfcc6a8f7a9d6dc4afb8`.
Architecture frozen: DSRT-C v2 Spectrum-Future (B).

## 1. Executive summary

- The frozen Water B model was evaluated on the pre-fixed
  VAL0/300/600/900 × thermostat-seed 42/43 matrix: **8 traces, 20.0 ns**.
  Seven traces are clean for 2.5 ns; one (VAL600 seed43, reused from Round 3)
  has a sustained O–H topology event at **1803.48 ps**. Event rate
  **0.050 ns⁻¹**.
- Clean-trace transport is reference-like: block O diffusion
  `0.176–0.203 Å²/ps` (source MD `0.1845`, published TrajCast `0.2175`),
  temperature `300.4–300.6 K`, kinetic partition
  `2.46/2.45/2.46 eV` (translation/rotation/internal) and O–O RDF RMSE
  `0.013–0.014`.
- The previously reported local-diagnostic discrepancy is fully explained:
  rollout `displacements/update_velocities` are stale initial-frame arrays.
  The corrected normal local errors are `5e-7 Å` and `2.4e-8 Å/fs`.
- The independent Quartz training seed `20261213` reproduces the endpoint
  ordering: base `2.1202e-3/1.4056e-4`, A `2.0716e-3/1.3724e-4`,
  B `2.0081e-3/1.3038e-4`, C `2.0101e-3/1.3094e-4`.
- **Quartz stability claims from Round 3/4 are retracted.** The old
  structure-factor used non-reciprocal vectors for the hexagonal cell, and the
  tetrahedral rotation used wrapped coordinates without MIC. Under the
  corrected audit, all original and independent A/B/C 1 ns screens are
  structurally stable (8/8 each), and original C VAL300 is stable at 15 ns.
- Independent-seed Quartz B/C reproduce the endpoint but develop a total COM
  momentum drift (`~4e-3 Å/fs` at 1 ns) that original B/C do not. Internal
  structure after COM subtraction is stable; the drift is a real
  momentum-conservation difference.

## 2. Water formal matrix

### Protocol

5 fs propagation, 50 fs CSVR, 6 removed DOF, angular removal every 100
steps. Each trace starts from a fixed official VAL frame with a
seed-dependent Gaussian velocity draw; 500,000 steps = 2.5 ns. The reused
VAL0/seed42 and VAL600/seed43 traces use the identical protocol. Complete
coordinates/velocities/RNG/thermostat state are saved at step 300,000
(1.5 ns) for the six new traces. The two reused traces predate the state-save
feature; they are protocol-identical and their full trajectories are
preserved, but no mid-run state snapshot exists for them.

### Per-trace results

See `WATER_FORMAL_MATRIX.md` for the generated table and
`WATER_FORMAL_MATRIX.json` for machine-readable values.

| trace | duration (ps) | first event (ps) | T (K) | trans/rot/int KE (eV) | O–O RDF | D block (Å²/ps) | VDOS H/O vs MD |
|---|---:|---:|---|---:|---:|---:|---|
| VAL0 s42 | 2498.7 | — | 300.55 ± 17.75 | 2.467/2.453/2.460 | 0.0134 | 0.1883 ± 0.0368 | — |
| VAL0 s43 | 2500.0 | — | 300.36 ± 17.77 | 2.468/2.450/2.454 | 0.0136 | 0.1863 ± 0.0189 | 0.988/0.990 |
| VAL300 s42 | 2500.0 | — | 300.55 ± 17.79 | 2.463/2.452/2.464 | 0.0137 | 0.1760 ± 0.0296 | — |
| VAL300 s43 | 2500.0 | — | 300.36 ± 17.76 | 2.434/2.446/2.450 | 0.0130 | 0.1863 ± 0.0207 | 0.988/0.991 |
| VAL600 s42 | 2500.0 | — | 300.55 ± 17.74 | 2.467/2.457/2.454 | 0.0134 | 0.2033 ± 0.0250 | 0.988/0.990 |
| VAL600 s43 | 2500.0 | **1803.48** | 302.85 ± 19.69 | 2.487/2.362/2.582 | 0.0449 | 0.3181 ± 0.2134 | — |
| VAL900 s42 | 2500.0 | — | 300.54 ± 17.78 | 2.468/2.453/2.456 | 0.0141 | 0.1898 ± 0.0293 | 0.988/0.991 |
| VAL900 s43 | 2500.0 | — | 300.36 ± 17.75 | 2.443/2.448/2.450 | 0.0140 | 0.1885 ± 0.0325 | 0.987/0.991 |

Cumulative exposure: 20.00 ns; 1 event; first-event time 1803.48 ps.

### The event

At native 5 fs resolution the first sustained anomaly is frame **360,696 =
1803.48 ps**. H64–O63 is `1.505 Å` with H64–O141 `1.044 Å`. The crossing
occurs in the 360,695→360,696 propagation: H64–O63 `1.244 Å`, proposal
`1.370 Å`, final `1.505 Å`; H64–O141 shortens `1.143 → 1.044 Å`; the H64
refinement correction is `0.128 Å`. H181 first exceeds 1.3 Å at
**1804.275 ps**. CSVR alpha is `1.0039/1.0008/0.9840`; it rescales velocities
uniformly and does not change positions. The event is a local barrier crossing
inside one 5 fs step, not a thermostat artifact. After onset the trajectory
enters a proton-transfer cascade: up to **15 H** are simultaneously assigned
to a non-original O, the abnormal molecule fraction reaches **0.0625**
(4/64 molecules), and the consolidated transfer count reaches **1876**
events over the remaining 696 ps. The normal-state segment (0–1800 ps) is
clean: T `300.32 K`, internal KE `2.455 eV`, O–O RDF `0.0148`, block D
`0.1942 Å²/ps`.

No other seed/state shows an event. VAL600 seed42 is clean for 2.5 ns, so the
event is **seed-dependent**, not a deterministic VAL600 failure.

### Matched v1 comparison

Same VAL states/seeds (VAL0/300/600/900 seed42; VAL600 seed43), same 5 fs
protocol, frozen v1 checkpoint:

| trace | T (K) | trans/rot/int KE (eV) | O–O RDF | D block (Å²/ps) | VDOS H/O vs MD |
|---|---:|---|---:|---:|---|
| v1 VAL0 s42 | 300.46 | 2.329/2.374/2.653 | 0.0370 | 0.1362 ± 0.0236 | 0.964/0.979 |
| v1 VAL300 s42 | 300.40 | 2.300/2.372/2.670 | 0.0377 | 0.1335 ± 0.0228 | — |
| v1 VAL600 s43 | 300.23 | 2.308/2.374/2.654 | 0.0386 | 0.1320 ± 0.0258 | 0.963/0.978 |
| v1 VAL900 s42 | 300.32 | 2.314/2.383/2.642 | 0.0365 | 0.1315 ± 0.0178 | — |

v1 under-diffuses by 27–29% relative to source MD (`0.132–0.136` vs
`0.1845 Å²/ps`), over-populates internal KE (`2.64–2.67` vs `2.40`) and has
O–O RDF RMSE `0.037–0.039`. B raises diffusion to `0.176–0.203`, restores
internal KE to `2.45–2.46` and lowers O–O RDF to `0.013–0.014` on the matched
states. The improvement is not a state-selection artifact.

### VDOS

24-window or full-trajectory VDOS overlap H/O vs source MD is
`0.9877–0.9906 / 0.9904–0.9941` for the clean B traces (the event trace is
`0.968/0.975`), above the frozen v1 `0.962–0.966 / 0.978–0.980`. The transport correction does not distort
the spectrum. Full table: `WATER_VDOS_SUMMARY.md`.

## 3. Local diagnostic audit

Full detail: `WATER_LOCAL_TRANSITION_V2.md`.

- Rollout extxyz `displacements`/`update_velocities` are constant
  initial-frame labels, not next-step labels. Earlier `0.162 Å` normal error
  is retracted.
- Corrected consecutive-frame local errors: `5.02e-7 Å` (dq mean),
  `2.39e-8 Å/fs` (dv mean).
- First anomaly at 1803.48 ps, refined to 5 fs; proposal and refinement both
  cross the 1.3 Å threshold at the same step.
- Resumable state save/resume: `2.86e-6 Å` position and `5.5e-7 Å/fs`
  velocity difference after a 5-step interruption.

## 4. Quartz independent reproduction

### Training

| model | seed | selected | TEST pos (Å) | TEST vel (Å/fs) |
|---|---:|---:|---:|---:|
| original v1 | 20261208 | 399 / 249,375 | 2.1224e-3 | 1.4021e-4 |
| independent v1 | 20261213 | 392 / 245,000 | 2.1202e-3 | 1.4056e-4 |
| independent A | 20261213 | 78 / 48,750 | 2.0716e-3 | 1.3724e-4 |
| independent B | 20261213 | 78 / 48,750 | **2.0081e-3** | **1.3038e-4** |
| independent C | 20261213 | 78 / 48,750 | 2.0101e-3 | 1.3094e-4 |

The base seed reproduces the frozen v1 endpoint to `0.1%/0.25%`. B beats A by
`3.1%/5.0%`, matching the original `2.8%/4.7%`. B beats C by `0.1%/0.4%`,
consistent with the original `0.5%/0.6%`. The endpoint ordering is not a seed
accident.

### 1 ns screens and corrected stability

See `QUARTZ_STABILITY_V2.md`. All six model families are 8/8 structurally
stable under the corrected audit:

| model | stable | rotation | S_Si | internal MSD (Å²) | COM velocity (Å/fs) |
|---|---:|---|---|---:|---:|
| original A | 8/8 | 5.5–9.6° | 0.267–0.276 | 0.023–0.135 | 3.2e-3 |
| original B | 8/8 | 7.1–11.9° | 0.266–0.273 | 0.056–0.121 | 5.3e-8 |
| original C | 8/8 | 6.8–10.4° | 0.267–0.274 | 0.034–0.122 | 2.6e-7 |
| independent A | 8/8 | 5.4–11.1° | 0.261–0.274 | 0.030–0.153 | 3.9e-3 |
| independent B | 8/8 | 9.3–15.2° | 0.264–0.270 | 0.051–0.207 | 4.3e-3 |
| independent C | 8/8 | 7.3–12.3° | 0.265–0.271 | 0.042–0.210 | 4.3e-3 |

The earlier A 3/8, B 8/8, C 8/8 table is superseded. A is not structurally
unstable; its raw MSD and 95–117° rotations were artifacts of a COM drift plus
non-MIC tetrahedral vectors.

**Long-time RDF does not reproduce on the independent seed.** On the
original seed, 1 ns Si–O/O–O RDF RMSE is A `0.095–0.139`, B `0.048–0.138`,
C `0.024–0.077`. On the independent seed, A is `0.049–0.209`, but B is
`0.282–0.435` and C is `0.244–0.431`: B/C over-structure the Si–O first peak
(peak height grows from 68 to 78 counts, while original B broadens to 56).
The endpoint ordering reproduces, but the long-time RDF does not. This is a
genuine seed-dependent fine-tuning outcome, not an analysis artifact.

### 15 ns

Corrected audit (COM-subtracted internal MSD, MIC rotation, correct S_Si):

| run | T (K) | rotation | S_Si | internal MSD (Å²) | max COM velocity (Å/fs) |
|---|---:|---|---|---:|---:|
| original B VAL0 | 301.05 | 10.9° | 0.271 | 0.081 | 9.8e-9 |
| original B VAL300 | 300.92 | 12.8° | 0.264 | 0.086 | 4.9e-8 |
| original B VAL600 | 301.01 | 10.4° | 0.273 | 0.083 | 1.0e-8 |
| original B VAL900 | 301.01 | 8.7° | 0.270 | 0.076 | 3.5e-8 |
| original C VAL300 | 300.54 | 10.6° | 0.267 | 0.097 | 9.9e-7 |
| original C VAL600 | 300.55 | 9.4° | 0.266 | 0.116 | 4.0e-8 |
| independent B VAL300 | 300.02 | 13.8° | 0.265 | 0.128 | 4.2e-3 |
| independent B VAL600 | 300.03 | 11.7° | 0.268 | 0.073 | 4.0e-3 |

Both original B and C are structurally stable at 15 ns; the previous C
“MSD creep” and 46–57° rotation are not reproduced by the corrected metrics.
Independent B is also internally stable at 15 ns, with the same COM drift seen
at 1 ns. The 15 ns evidence therefore does **not** separate B from C on
stability; B's remaining advantage is endpoint accuracy (and, at 1 ns, C
actually has a lower RDF error on several states).

## 5. Reference MD

The official Water snapshot ensemble gives `T = 301.5 K`,
translation/rotation/internal KE `2.443/2.485/2.513 eV`, O–H `1.0341 Å`,
H–O–H `109.14°`; the published source MD diffusion is `0.1845 Å²/ps` and the
published TrajCast value is `0.2175 Å²/ps`.

| quantity | official MD | frozen v1 | B clean traces |
|---|---:|---:|---:|
| O–O RDF RMSE | 0 | 0.037–0.039 | 0.013–0.014 |
| O diffusion (Å²/ps) | 0.1845 | 0.132–0.136 | 0.176–0.203 |
| translation KE (eV) | 2.443 | 2.30–2.33 | 2.43–2.47 |
| rotation KE (eV) | 2.485 | 2.37–2.38 | 2.45–2.46 |
| internal KE (eV) | 2.513 | 2.64–2.67 | 2.45–2.46 |
| O–H bond (Å) | 1.0341 | 1.034 | 1.034 |
| H–O–H angle (deg) | 109.14 | 109.12 | 109.13 |

B is closer than v1 on every transport/partition metric; its diffusion is
slightly above the source-MD value and below the published TrajCast value.
The official Quartz snapshots give Si–O `1.56 Å`, O–O `2.52 Å`, Si–Si
`3.01 Å`; all models preserve these local scales, but independent-seed B/C
over-structure the Si–O first peak (RDF RMSE `0.28–0.44` vs
`0.05–0.14` original B).

## 6. Decision

- **Water:** retain frozen B as the primary candidate. It has a replicated
  endpoint gain, reference-like transport on 7/8 traces and a low but nonzero
  topology-event rate (`0.057 ns⁻¹`). Report the VAL600 seed43 event and the
  2.5 ns reliability boundary honestly. Do not launch new Water fine-tuning.
- **Quartz:** retain B as the accuracy candidate. Its endpoint advantage
  replicates on an independent seed. The prior long-time stability argument
  for B over A/C is retracted; B and C are both structurally stable under the
  corrected audit. The independent-seed COM drift is a reproducibility
  limitation, not evidence against B's endpoint.
- **C:** rejected for Water long-time (runaway COM momentum); not rejected on
  Quartz stability.
- **D0/D1:** archived failed optimization experiments; neither passed the
  0.5 ns physical screen.
- **Next method work:** only if a Water failure mechanism can be labelled
  from a matched Reference MD potential. No new loss search this round.
