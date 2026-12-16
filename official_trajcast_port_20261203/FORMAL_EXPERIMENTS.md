# FORMAL_EXPERIMENTS

Status: Round 9, 2026-12-15. Frozen DSRT-C v2 Spectrum-Future architecture.
Starting commit: `2a9e66378544a50a4ed0bfcc6a8f7a9d6dc4afb8`.

This document separates **formal experiments** (pre-fixed states, seeds,
protocols and analysis) from **development experiments** (method iteration),
**independent seeds/states**, **Reference MD comparison**, **ablations**,
**failed experiments** and **limitations**. A result is formal only when the
initial state, thermostat seed, checkpoint and analysis rule are fixed before
the trajectory is read, and no run is selected on its outcome.

## 1. Freeze and scope

Frozen:

- DSRT-C v2 `spectral_future` collective context (model B).
- Water B checkpoint `runs/dsrt_c_v2_water_B_50k/best.pt`.
- Original Quartz B checkpoint `runs/dsrt_c_v2_quartz_B_50k/best.pt`.
- Water protocol: 5 fs propagation, 50 fs CSVR, 6 removed DOF, angular
  momentum removal every 100 steps, 500,000 steps = 2.5 ns, seed-dependent
  Gaussian initial velocities from the official VAL frames.
- Quartz protocol: 30 fs propagation, 75 fs CSVR, 3 removed DOF, no angular
  removal, Gaussian 300 K initial velocities, 500,000 steps = 15 ns.
- Water VAL states 0/300/600/900 and Quartz VAL states 0/150/300/450/600/750/
  900/1050 (1 ns) and 0/300/600/900 (15 ns).

Not allowed in Round 5: new Water fine-tuning, new Water loss functions, new
hyperparameter search, replacing the frozen B checkpoint.

## 2. Model lineage

| model | system | initialization | training | collective context | status |
|---|---|---|---|---|---|
| v1 | Water/Quartz | official data | 250k, seed 20261204/20261208 | off | frozen reference |
| A | Water/Quartz | v1 | 50k matched continuation | off | ablation |
| B | Water/Quartz | v1 | 50k matched continuation | spectral_future | selected |
| C | Water/Quartz | v1 | 50k matched continuation | spectral_current | control |
| D0 | Water | B | 20k, endpoint-only | spectral_future | archived failure |
| D1 | Water | B | 20k, + relative motion | spectral_future | archived failure |

Independent Quartz base: new training seed `20261213`, same data order,
250k budget, 400 epochs, batch 8, LR 3e-4, same checkpoint selection rule.
A/B/C independent continuations use seed `20261213`, 50k steps, identical
initialization and schedule.

## 3. Formal experiment registry

| ID | system | experiment | states / seeds | length | status |
|---|---|---|---|---|---|
| W-F1 | Water | frozen B reliability matrix | VAL0/300/600/900 × seed 42/43 | 2.5 ns each | complete |
| W-F2 | Water | matched v1 control | VAL0/300/600/900, matched seed | 2.5 ns each | complete |
| W-F3 | Water | native 5 fs first-anomaly audit | VAL600 seed43 | 1.5 ps window | complete |
| W-F4 | Water | rollout label audit | VAL600 / VAL0 | — | complete |
| W-F5 | Water | resumable state save/resume | VAL0 | 10+5 steps | complete |
| W-F6 | Water | independent B/C matched long extension | VAL0/600 | 2.5 ns (two 1.25 ns segments) | complete |
| Q-F1 | Quartz | independent base seed | seed 20261213 | 250k | complete |
| Q-F2 | Quartz | independent A/B/C | seed 20261213 | 50k each | complete |
| Q-F3 | Quartz | independent 1 ns screens | 8 VAL × A/B/C | 1 ns | complete |
| Q-F4 | Quartz | independent B long-time | VAL300/600 | 15 ns | complete |
| Q-F5 | Quartz | original-seed B long-time | VAL0/300/600/900 | 15 ns | complete |
| Q-F6 | Quartz | corrected stability audit | all screens/long runs | — | complete |
| Q-F7 | Quartz | B/C paired long-time | VAL300/600 × original/independent seeds | 15 ns | complete |
| X-F1 | both | endpoint vs long-time synthesis | v1/A/B/C/D0/D1 | — | complete |

## 4. Independent seeds and independent states

Three different independence axes are reported separately:

1. **Independent training seed (Quartz).** The base v1 model was retrained
   from scratch with seed `20261213`; A/B/C were then continued from that
   base. This tests whether the reported endpoint ordering is a seed
   accident.
2. **Independent thermostat seed (Water).** The eight-trace matrix uses two
   thermostat seeds per VAL state. The reused VAL0/seed42 and VAL600/seed43
   traces are protocol-identical to the new traces.
3. **Independent initial state (both).** Four Water and eight Quartz VAL
   frames were fixed before running. No state was dropped after seeing a
   failure; the VAL600 seed43 event is reported in the denominator.

## 5. Reference MD comparison

### Water

The official release (`ibm-research/trajcast.datasets-arxiv2025`) provides
5,000/1,250/1,000 independent NVE snapshots at 300 K, 5 fs, 64 H2O in a
12.4172 Å cubic cell. It is **not** a contiguous trajectory, so RDF, kinetic
partition, bond/angle and velocity distributions are compared directly, while
MSD/diffusion and VDOS use the published source-data curves (`fig4c_msd.csv`,
`fig4b_vdos.csv`, `fig4d_rdf.csv`).

| quantity | official MD | published TrajCast | frozen v1 | B |
|---|---:|---:|---:|---:|
| O–O RDF reference | fig4d | fig4d | 0.037–0.039 | 0.013–0.014 |
| O diffusion (Å²/ps) | 0.1845 | 0.2175 | 0.132–0.136 | 0.176–0.203 |
| translation KE (eV) | 2.463 | — | 2.33 | 2.47 |
| rotation KE (eV) | 2.478 | — | 2.36 | 2.45 |
| internal KE (eV) | 2.398 | — | 2.64–2.67 | 2.45–2.46 |

The historical self-generated SPC/Fw set is **not** treated as equivalent:
its VAL/TEST replicas are ~277–278 K and its H–O–H angle is ~107.6–107.8°
versus ~109.1° official. It is retained only as historical evidence.

### Quartz

Official Quartz: 54 Si + 108 O, hexagonal cell
`a=(14.7402,0,0)`, `b=(-4.9134,8.510258,0)`, `c=(0,0,16.2156) Å`,
30 fs, 300 K snapshots. RDF and local coordination are compared directly.
The release has no contiguous reference trajectory, so long-time MSD plateau
and tetrahedral/structure-factor evolution are model-internal comparisons
against the initial crystal, not against a reference MD trajectory.

| quantity | official snapshots | original B (15 ns) | independent B (1 ns) |
|---|---:|---:|---:|
| Si–O nearest (Å) | 1.56 | 1.56 | 1.56 |
| O–O nearest (Å) | 2.52 | 2.52 | 2.52 |
| Si–Si nearest (Å) | 3.01 | 3.01 | 3.01 |
| RDF Si–O RMSE | 0 | 0.06–0.07 | 0.29–0.44 |
| tetrahedral rotation | 0 | 7–13° | 9–15° |
| structure factor S_Si | 0.276 | 0.264–0.273 | 0.264–0.270 |
| internal MSD at 1 ns (Å²) | 0 | 0.056–0.121 | 0.051–0.207 |

No new classical MD was run. The paper documents the generating potentials
and protocols (Quartz: BKS with truncated Coulomb; Water: flexible SPC /
SPC-Fw family; LAMMPS, 300 K), so a matched long reference MD is in principle
reproducible; see `REFERENCE_MD_POTENTIAL.md`. The official snapshot ensemble
and published source curves remain the reference in this round. The published
TrajCast endpoint is quoted as the external accuracy reference; no external
baseline rollout is added.

## 6. Endpoint vs long-time synthesis

The frozen v1, A, B and C endpoint results are tabulated below. D0/D1 are
endpoint-improved Water failures at 20k.

| model | Water TEST pos/vel | Quartz TEST pos/vel | Water long-time | Quartz long-time |
|---|---|---|---|---|
| v1 | 4.5063e-4 / 1.6022e-4 | 2.1224e-3 / 1.4021e-4 | under-diffusion | stable |
| A | 4.4472e-4 / 1.5799e-4 | 2.0755e-3 / 1.3675e-4 | degraded | stable (corrected) |
| B | 4.2592e-4 / 1.5147e-4 | 2.0165e-3 / 1.3032e-4 | stable 7/8 | stable (corrected) |
| C | 4.2303e-4 / 1.5044e-4 | 2.0268e-3 / 1.3111e-4 | fails (~250 ps) | stable (corrected) |
| D0 | 4.1865e-4 / 1.4733e-4 | — | fails 0.5 ns | — |
| D1 | 4.1286e-4 / 1.4772e-4 | — | fails 0.5 ns | — |

Key statements:

- Endpoint accuracy and long-time fidelity are not monotone. A improves the
  endpoint but degrades Water transport; D1 improves the endpoint further but
  fails the physical screen. C has the best Water endpoint; its old VAL0
  failure was a COM artifact (corrected VAL0 is stable), but C still fails
  VAL600 at 309.5 ps via an H-transfer cascade.
- B is the only Water model both stable and close to source-MD transport on
  the two corrected states; it also has the replicated 2.5 ns original-
  protocol matrix and the best overall VDOS.
- Quartz B's endpoint gain replicates on the independent base seed
  (`2.0081e-3 / 1.3038e-4` vs A `2.0716e-3 / 1.3724e-4`).
- **Quartz stability correction:** under the corrected audit
  (`QUARTZ_ANALYSIS_CORRECTION_V2.md`) all original and independent A/B/C
  1 ns screens are structurally stable (8/8 each). The Round-3/4 claim that
  A collapses and B/C uniquely stabilize Quartz is retracted as an analysis
  artifact. The remaining B evidence on Quartz is endpoint accuracy and RDF,
  not a stability separation.
- Independent-seed Quartz B/C reproduce the endpoint. Under the **original**
  protocol they develop a COM momentum drift (~4e-3 Å/fs at 1 ns) absent in
  the original B/C (<1e-6 Å/fs); the Round-6 unified protocol removes it and
  gives `K_COM=0`. The drift was a CSVR–COM feedback, not a network defect.
- Under the original protocol, independent-seed Quartz B/C over-structure the
  1 ns Si–O RDF (`0.28–0.44` vs `0.05–0.14` original). Under the Round-6
  unified protocol the degradation largely disappears: independent B
  `0.077–0.100`, independent C `0.127–0.131`. A residual seed-dependent RDF
  difference remains, but it is much smaller than the original-protocol
  artifact.

## 7. Ablations

- **A (off) vs B (future):** B improves Water endpoint by 4.2%/4.1% and
  Quartz by 2.8%/4.7% on the original seed; independent Quartz reproduces
  3.1%/5.0%. A is not a stable long-time Water propagator.
- **C (current) vs B (future):** C is competitive on endpoint (Water 0.7%
  better, Quartz 0.5% worse) and on corrected 1 ns structure, but fails Water
  long-time via total linear momentum. The Quartz long-time C “collapse” is
  retracted under the corrected audit (C VAL300 is stable 15 ns); C is not
  rejected on Quartz stability grounds.
- **D0/D1:** endpoint-only 20k and relative-motion 20k both fail the 0.5 ns
  Water screen; local relative-motion gains do not translate into long-time
  stability at this budget.
- **Current-Only control:** parameter-matched current-state-only model is
  worse than Full/B on RDF and diffusion, supporting a role for
  predicted-future conditioning, but that control predates the frozen B.

## 8. Failures, retractions and limitations

1. **Water VAL600 seed43 event.** First sustained O–H topology anomaly at
   frame 360,696 = 1803.48 ps; H64 transfers O63→O141; H181 follows at
   1804.275 ps. After onset, up to 15 H have a non-original nearest O
   (abnormal molecule fraction 0.0625) and 1,876 consolidated transfers
   follow. One of eight formal traces (1/8; 20 ns total exposure) shows this
   rare event. The other seven traces are clean for 2.5 ns.
2. **Stale rollout labels.** `displacements/update_velocities` in rollout
   extxyz are initial-frame constants, not next-step labels. The earlier
   0.162 Å normal local error is retracted; consecutive-frame errors are
   `5e-7 Å` and `2.4e-8 Å/fs`. Formal cache labels are genuine.
3. **Quartz analysis bugs.** The old reciprocal-vector and tetrahedral-vector
   construction produced drift-correlated structure factors and spurious
   90–115° rotations. Corrected metrics and retractions are in
   `QUARTZ_ANALYSIS_CORRECTION_V2.md`. All Quartz stability claims in this
   document use the corrected audit.
4. **COM drift (original protocol).** Original Quartz A and all independent
   Quartz models develop a total linear momentum drift under the original
   protocol; raw absolute-position MSD is not a valid structural metric for
   them. The Round-6 unified protocol removes it (`K_COM=0`).
5. **Independent-seed long-time RDF.** Independent B/C reproduce the endpoint.
   The original-protocol `0.28–0.44` Si–O RMSE was mostly the COM artifact;
   corrected values are `0.077–0.131`. A residual seed-dependent difference
   remains (`B 0.077–0.100` vs original `0.068–0.070`), which is the main
   Quartz reproducibility caveat; it is much smaller than the old numbers.
6. **Reference MD.** The official release contains independent snapshots, not
   a contiguous trajectory; VDOS/diffusion comparisons rely on published
   source curves. No new classical MD was run, and the generating potential
   is not documented in the release.
7. **Statistical power.** Water has 8 traces × 2.5 ns and one event; the
   failure-rate estimate is correspondingly uncertain. Quartz has 8 states
   per model at 1 ns and 2–4 states at 15 ns.
8. **Independent seed scope.** One independent Quartz training seed is a
   reproducibility check, not a seed ensemble. The COM-drift difference
   between original and independent B/C is not yet attributed to seed,
   checkpoint selection or optimizer trajectory.

## 9. Artifacts and reproduction

- Code: `code/run_dsrt_rollout.py`, `code/analyze_rollout_v2.py`,
  `code/detect_water_events.py`, `code/analyze_water_topology.py`,
  `code/analyze_local_transition_corrected.py`,
  `code/analyze_quartz_stability_v2.py`, `code/build_water_formal_matrix.py`,
  `code/build_quartz_stability_table.py`.
- Protocols: `results/*/trajectory.protocol.json`; Water state/RNG sidecars
  `state_300k.json`, `rng_300k.pt`.
- Matrices: `WATER_FORMAL_MATRIX.md`, `WATER_FORMAL_MATRIX.json`,
  `WATER_VDOS_SUMMARY.md`, `QUARTZ_STABILITY_V2.md`,
  `QUARTZ_STABILITY_V2.json`, `QUARTZ_SCREEN_SUMMARY.md`.
- Corrections: `WATER_LOCAL_TRANSITION_V2.md`,
  `QUARTZ_ANALYSIS_CORRECTION_V2.md`, `PROTOCOL_AUDIT_V2.md`.
- Raw trajectories and checkpoints are large artifacts listed in
  `LARGE_ARTIFACTS.json` and are not copied into Git.

## 10. Round 6 (2026-12-14): COM–thermostat causality and protocol correction

Round 6 adds no model, loss or training change. It audits the propagation
chain and replaces the long-time protocol.

### New formal registry

| ID | system | experiment | states / seeds | length | status |
|---|---|---|---|---|---|
| R6-M1 | Quartz | stage-by-stage momentum audit | 6 checkpoints, NVE/NVT, injected COM | 200 steps | complete |
| R6-M2 | Quartz | COM/internal-T coupling | existing original/independent A/B/C | 1–15 ns | complete |
| R6-P1 | both | unified COM protocol | `ZeroMomentum` linear every step | — | adopted |
| R6-Q1 | Quartz | corrected A/B/C comparison | original/independent × VAL300/600 | 1 ns | complete |
| R6-W1 | Water | corrected A/B/C mechanism check | VAL0/600, seed 42 | 0.5 ns | complete |
| R6-W2 | Water | original vs corrected C | VAL0, seed 42 | 0.5 ns | complete |
| R6-A1 | Water | protocol JSON audit | all 8 B traces | — | complete |
| R6-R1 | both | physics regression tests | 9 known-answer tests | — | pass |
| R6-R2 | both | Reference-MD potential provenance | paper / dataset card | — | complete |

### Causal result

`K_total = K_COM + K_internal`. The official CSVR thermostat computes
temperature from `K_total` and rescales all velocities by one scalar. With
nonzero `P`, it drives `K_int = K_target − K_COM`, cooling internal modes, and
multiplies `P` each step. The DSRT model itself conserves `P` to float32
precision through proposal, refinement, target encode/decode, adapter and
Forecast write; NVE preserves an injected `P` exactly. The drift is therefore
a multi-step thermostat feedback, not a single-step numerical leak or an
interface conversion error.

### Protocol

Adopted: official `ZeroMomentum` linear removal every step, after the
thermostat; Water angular removal every 100 steps; Quartz no angular removal.
With `P=0` at every thermostat call, `T_internal=T_total`, and the `3N−3`
(Quartz) / `3N−6` (Water) DOF are correct. See `COM_PROTOCOL_V2.md`.

### Corrected Quartz result

`ROUND6_QUARTZ_TABLE.md`. All 12 corrected A/B/C runs are structurally stable
with `K_COM=0`. Independent B Si–O RDF RMSE falls from `0.379/0.374` to
`0.100/0.077` (VAL300/600); independent C from `0.311/0.355` to
`0.127/0.131`. B is consistently better than A (`0.068–0.100` vs
`0.122–0.228`). C is better than A on the original seed (`0.041–0.046`) but
not on the independent seed (`0.127–0.131` vs `0.122–0.128`). B vs C is
seed-dependent: C is better on the original seed, B on the independent seed.
There is no consistent structural advantage of B over C, and the C > A gain
does not reproduce.

### Corrected Water result

`ROUND6_WATER_COMPARISON.md`. The old C VAL0 failure is retracted: corrected
C VAL0 is stable and reference-like. C VAL600 still fails at 309.5 ps via an
H-transfer cascade, while B is stable on both states. A is stable but has the
wrong transport (`D≈0.07`, internal KE `≈2.95`). B is the only model both
stable and reference-like on the two states.

### Protocol audit and retractions

- All eight formal B traces used stored initial velocities, not Gaussian
  draws; the reused VAL0/seed42 trace started at frame 269, not 0. The matrix
  is not fully matched at VAL0.
- The Round-5 “Gaussian” description is corrected.
- The old “C fails at 250 ps” evidence for Future-vs-Current conditioning is
  retracted. The remaining C VAL600 failure is a genuine state-specific
  H-transfer event.
- The old Quartz A “collapse” remains retracted; A is structurally stable but
  structurally inaccurate.

## 11. Round 7 (2026-12-14): formal protocol, energy and staged matrices

### Formal protocol (frozen)

- Water: 5 fs, 50 fs CSVR, linear removal every step, angular every 100,
  stored official VAL velocities, 20 ps analysis cut.
- Quartz: 30 fs, 75 fs CSVR, linear removal every step, no angular removal,
  Gaussian 300 K velocities generated once per frame and shared.
- The internal-velocity thermostat and per-step linear removal agree to
  `5.72e-6 Å / 2.65e-6 Å/fs` over 20 Water steps at zero initial COM.
- All comparisons in this section use this protocol unless explicitly marked
  “original protocol”.

### Completed formal comparisons

- Water A/B/C 0.5 ns, VAL0/VAL600, seed 42: B stable and reference-like on
  both; C stable on VAL0 but fails VAL600 at 309.5 ps; A stable but wrong
  transport. Table: `results/formal_round7/water_abc_05ns.md`.
- Quartz A/B/C 1 ns, VAL300/VAL600, original and independent seeds: all
  structurally stable with `K_COM=0`; B is consistently better than A; C > A
  only on the original seed. Table:
  `results/formal_round7/quartz_abc_1ns.md`.
- Quartz **eight-state 1 ns matrices complete for both training seeds**
  (`ROUND7_QUARTZ_8STATE.md`). Original: B Si–O `0.042–0.155`, rotation
  `6.9–12.2°`, MSD `0.043–0.170 Å²`; C `0.035–0.188`, rotation `6.4–26.7°`,
  MSD `0.035–0.377 Å²`. Independent: B `0.077–0.129`, rotation `8.5–12.9°`;
  C `0.067–0.133`, rotation `8.3–13.9°`. Original C VAL150/VAL750 are
  distorted; B is the more robust model, C often more accurate on individual
  states; on the independent seed both are stable and comparable.
- Energy: NVT PE distributions and 10 ps NVE drift in
  `results/formal_round7/energy_nvt.md`, `energy_nve.md`.

### Reference MD status (unit-corrected)

- The first Water Reference inputs used `units real` with `timestep 0.0005`
  (0.0005 fs, not 0.5 fs); those outputs are preserved in
  `reference_md/bad_units/` and retracted.
- Corrected Water 10 ps NVT + 50 ps NVE: O–O peak `2.729 Å / g 3.17` vs
  source `2.728 / 3.18`, RDF RMSE `0.028`; PE `-28.176 eV`, KE `7.331 eV`;
  angle `107.7°` vs official `109.9°` (unresolved). Water is a usable
  matched structural/energetic reference with the angle caveat.
- Quartz `buck/coul/long + PPPM` is a candidate BKS approximation, not the
  exact official truncated-Coulomb implementation; `buck/coul/cut` is worse
  (`Si–O 1.625 Å`, RMSE `2.48`). No exact Quartz reference claim.
- Long 2.5 ns NVT Water reference was stopped before completion (partial
  trajectory preserved); 15 ns Quartz reference is not claimed.

### Energy result (unit-corrected)

- Water NVT reference `PE = -28.176 ± 0.343 eV`; B `-28.165/-28.063 eV`,
  C VAL0 `-28.175 eV`: B/C match to `<0.12 eV`. A is `-28.802 eV`, `0.63 eV`
  too low. C VAL600 is excluded because of its H-transfer collapse.
- Quartz neural PE is `0.8–1.5 eV` above the short PPPM-BKS reference; A/B/C
  are not separated by energy.
- NVE drift is large: Water B `+0.21/+0.12 eV/ps`, C `−0.35/−0.42 eV/ps`;
  original Quartz B/C `+0.18/+0.11 eV/ps`, independent Quartz B/C
  `−0.46/−0.47 eV/ps`. NVE conservation remains unresolved and is not
  presented as an NVT success.

### Staged / incomplete (not used for claims)

- Water B/C corrected 2.5 ns: restart reached `1.39 ns` (VAL0) / `0.86 ns`
  (VAL600), then was stopped at `~8 step/s` external contention. Partial,
  not converged.
- Water extra 0.5 ns states/seeds (seed 43 and VAL300/900) were partial.
- Independent Quartz B/C eight-state 1 ns matrix is complete.
- Water independent training seed **completed 400/400** (selected epoch 398,
  248,750 optimizer steps). TEST pos RMSE `4.539e-4 Å`, vel RMSE
  `1.606e-4 Å/fs`. A/B/C 50k continuations and the 0.5 ns matrix are still
  pending; do not start a second writer on the same run directory.
- Quartz B/C 15 ns pairs and long Quartz reference MD were not completed.

Absolute per-process throughput varied from `~2` to `~70 step/s` with
external GPU load. The report preserves partial assets and logs but does not
present them as converged experiments.

### RQ status (legacy numbering; paper RQ1–RQ4 ledger: `PAPER_EVIDENCE.md`)

- RQ1: supported for B vs A (Water transport/RDF; Quartz RDF on both seeds).
- RQ2: no uniform B > C accuracy advantage. C VAL0 failure retracted; C
  VAL600 and Quartz VAL150 are genuine state-specific C distortions. B is
  more robust across the eight Quartz states and on Water VAL600; C is
  sometimes more accurate. The predicted-future-specific contribution is
  therefore **state-dependent, not a general long-time requirement**.
- RQ3: supported for Quartz (endpoint and B>A RDF across both seeds and all
  eight states, with C robustness caveat); not established for the independent
  Water seed or the full corrected Water 2.5 ns matrix.

## 12. Round 8 (2026-12-15): independent Water, reference-MD fixes, Quartz A, size audit

This section is the authoritative progress registry; it supersedes earlier
staged/incomplete notes where they conflict.

### Completed and valid

- **Water independent seed 20261214:** base training resumed from verified
  `last.pt` (epoch 255 0-based = 256/400; optimizer 160k/250k) and completed
  400 epochs; TEST `4.5392e-4 / 1.6056e-4` Å/Å/fs. A/B/C 50k matched
  continuations completed with exact original recipe; TEST endpoints
  A `4.2514e-4/1.5042e-4`, B `4.1998e-4/1.4811e-4`,
  C `4.3203e-4/1.5239e-4`. Matched 0.5 ns VAL0/VAL600 screens plus VDOS
  completed (`ROUND7_WATER_INDEPENDENT.md/.json`,
  `results/round7_water_ind05/`): B block D `0.115–0.116`, O–O RDF
  `0.055–0.065`, internal KE `2.72–2.75 eV`; A/C low D `0.014–0.031` and
  wrong partition/KE. B>A and B>C long-time advantages reproduce on the
  independent seed; B absolute D remains below reference magnitude.
- **Quartz A remaining states:** all 12 remaining 1 ns runs (orig + ind,
  VAL0/150/450/750/900/1050) completed and analyzed; full A/B/C eight-state
  table in `QUARTZ_ABC_8STATE.md/.json` (B/C 8-state 1 ns not rerun). B>A
  Si–O 7/8 states both seeds; C>A Si–O 7/8 both seeds but C>A mean RDF mixed
  on independent seed; A has largest mean Si–O error and an independent
  VAL150 distortion (rotation 27.5°, MSD 0.407 Å²).
- **Quartz B/C uniform statistics:** `QUARTZ_FORMAL_STATS.md/.json` generated
  (mean/median/std/max and paired B−C over 16 state pairs; no consistent
  average B>C ordering; B was more robust on the original-seed matrix but
  independent-seed 15 ns B/C are mixed, so robustness is not general).
- **Reference-MD tooling:** `in.water_nvt_2p5ns` production now retains CSVR
  (removed erroneous `unfix 2`); separate `in.water_nve_2p5ns` added;
  `analyze_reference_md.py` now uses passed `extra_dof`, inverts restricted-
  triclinic bounds, derives time axis/VDOS dt from step/dump stride, splits
  equilibration/production thermo, streams long dumps. Added 3 reference
  regression tests; total 17/17 pass.
- **Size generalization:** `SIZE_GENERALIZATION_AUDIT.md/.json` proves the
  relative reciprocal cutoff changes physical k coverage (`k_max` halves,
  mode count fixed 32/18) and batch/local-graph isolation is sound.
  Independently equilibrated 2×2×2 Water (1536) and Quartz (1296) references
  built with candidate potentials; size-matched Water reference
  `D=0.2249±0.0163 Å²/ps` (0.5 ns production). Single-step (50 frames) and
  short zero-shot rollouts (200 steps: 1 ps Water, 6 ps Quartz) for A/B/C
  completed (`SIZE_GENERALIZATION_RESULTS.md`, `size_generalization/`).
- **Paper assets:** `PAPER_EVIDENCE.md` (RQ1–RQ4 ledger),
  `METHODS_NMI.md` (Methods-ready equations, symmetries, params, flow).

### Completed in Round 8 / early Round 9

- Water B/C VAL0/VAL600 corrected **2.5 ns matrix complete** (resumed from
  verified 300k states; 500,001 frames; `ROUND8_WATER_2P5NS.md/.json`,
  `results/formal_round7/water_bc_2p5ns.*`). B VAL0/VAL600 stable full
  2.5 ns: no H exchange; O–O RDF `0.0136/0.0158`; block D `0.194±0.026 /
  0.179±0.025 Å²/ps`; KE trans/rot/int ~`2.44/2.45/2.46 eV`; T ~300.6 K.
  C VAL0 fails at `864.8 ps` (max 128 exchanges; full T mean 476 K, max
  1856 K; full O–O RDF `0.233`, block D `4.36`), while its normal state
  20–800 ps is reference-like (O–O RDF `0.0153`, block D `0.204±0.033`,
  KE equal). C VAL600 is stable in this 2.5 ns realization (T 298.5 K,
  O–O RDF `0.0128`, block D `0.189±0.029`); the separate 0.5 ns
  realization failed at 309.5 ps (realization sensitivity reported, not
  conflated).
- **Quartz B/C VAL300/VAL600 15 ns paired runs complete (8/8)** under
  `round6-com-v1`: every resumed trajectory has 500,001 frames / 15.000 ns;
  duplicate/continuation boundaries QC'd; all start from the same
  pre-fixed VAL initial states and saved RNG; same frozen checkpoints.
  `ROUND8_QUARTZ_15NS.md/.json`. Summary (official snapshot RDF):
  orig_B `Si–O 0.053/0.094`, orig_C `0.041/0.033`; ind_B `0.104/0.110`,
  ind_C `0.060/0.073`; all runs have min neighbor persistence `1.000`.
  Original C is structurally persistent at 15 ns on these corrected runs;
  independent B/C show larger tetrahedral rotation (up to 25.5°/28.3°) and
  internal MSD (0.13–0.36 Å²) than original seed. B-vs-C remains
  state/seed-dependent, not a uniform ordering.
- Corrected Water 2.5 ns NVT CSVR reference completed on CPU (4 MPI, 0.5 fs,
  5 fs dump, 500,001 frames): T 299.9 K, PE -28.149 eV, KE 7.403 eV,
  O-O peak 2.729 Å/g 3.16, RDF RMSE 0.030 vs source; oxygen diffusion
  `D = 0.1895 ± 0.0291 Å²/ps` (25×100ps blocks), COM identical. Quartz exact
  truncated-Coulomb still unresolved (candidate PPPM-BKS only; no long
  Quartz absolute reference claim).
- **Independent Water seed 20261214** 0.5 ns screens and endpoint matrix
  complete (`WATER_TWO_SEED_SYNTHESIS.md/.json`). B>A/C relative gains
  reproduce; independent B block D `0.115–0.116 Å²/ps` is ~37% below official
  source MD `0.1845` and ~39% below corrected NVT `0.1895±0.0291`; do not call
  it consistent. A/C collapse to low D and excess internal KE.
- **Supercell evaluation corrections** (`SUPERCELL_EVALUATION_AUDIT.md`):
  `update_velocities` verified as absolute endpoint velocity v(t+h), not an
  increment; old velocity RMSEs retracted; corrected single-step values
  Water pos `0.00773–0.00776 Å` / vel `0.00263–0.00264 Å/fs`, Quartz
  `0.02119–0.02135 Å` / `0.00119–0.00121 Å/fs`. Original-size candidate
  Reference MD controls show size effect only ~5.6% Water / ~0.6% Quartz;
  Quartz MSD PBC continuity fixed; legacy Quartz RDF reference verified as
  official TEST snapshot and candidate PPPM-BKS control separated.
### Retractions / claim updates

- C VAL600 309.5 ps is a realization-specific failure in the 0.5 ns run,
  not a deterministic property of all runs; never report without the
  repeated-run caveat.
- Old Water reference bad units, old energy kcal/mol comparisons, old C VAL0
  COM artifact, old Quartz collapse/S_Si claims remain retracted.
- RQ1 supported (endpoint accuracy insufficient); RQ2 supported for B>A with
  reference/NVE/magnitude caveats; RQ3 not established as general
  future-vs-current advantage (state/seed-dependent robustness only); RQ4
  unverified for long-time size transfer, short stability only, spectral
  module proved non-size-invariant.


## 13. Round 9 (2026-12-15): closing core evidence and testing spectral scale consistency

### 13.1 Completed formal experiments

- Water B/C VAL0/VAL600 2.5 ns matrix, full + normal-state statistics
  (`ROUND8_WATER_2P5NS.md/.json`; `results/round7_water_2p5ns/`).
- Water independent training seed 20261214 A/B/C endpoints and 0.5 ns
  VAL0/VAL600 screens (`WATER_TWO_SEED_SYNTHESIS.md/.json`;
  `ROUND7_WATER_INDEPENDENT.md/.json`).
- Corrected Water 2.5 ns NVT CSVR reference (`reference_md/analysis.water.nvt_2p5ns*.json`),
  D `0.1895 ± 0.0291 Å²/ps`.
- Quartz original/independent B/C VAL300/VAL600 15 ns paired matrix, 8/8
  complete, 500,001 frames each, `ROUND8_QUARTZ_15NS.md/.json`.
- 48 Quartz A/B/C 1 ns eight-state trajectories rescored against both the
  official TEST snapshot RDF and the candidate PPPM-BKS MD RDF
  (`QUARTZ_RDF_REFERENCE_AUDIT.md/.json`).
- Corrected supercell single-step labels and six supercell results; original
  size candidate-potential controls (`SUPERCELL_EVALUATION_AUDIT.md`).
- Independent Water B/C VAL0/VAL600 matched 2.5 ns runs complete (4/4;
  500,001 frames each; two 1.25 ns segments with boundary QC; no H-exchange
  events). `ROUND9_WATER_IND_2P5NS.md/.json`.
- Training-free `spectral_fixed_physical` candidate: explicit configs,
  implementation, 7/7 mathematical tests, complete 1000-frame TEST
  equivalence, supercell single-step, 1 ps/6 ps short and 50 ps/100 ps medium
  rollouts, collective wavevector correlations, residual strength and cost
  (`SPECTRAL_SCALE_VALIDATION.md/.json`).

### 13.2 Quartz 15 ns final result

All eight runs completed under `round6-com-v1` and use the same frozen
checkpoints, initial VAL states, thermostat seed and saved RNG at segment
boundaries. The three resumed trajectories were checked for duplicate
boundaries (seg2→seg3 duplicate position/velocity difference `0.0`) and
actual frame counts (`500001`), not just nominal duration.

| model | VAL | T (K) | Si–O / O–O / Si–Si RDF RMSE | rotation | internal MSD (Å²) | persistence |
|---|---:|---:|---|---:|---:|---:|
| orig_B | 300 | 300.86 | 0.053 / 0.020 / 0.078 | 13.3° | 0.146 | 1.000 |
| orig_B | 600 | 301.06 | 0.094 / 0.023 / 0.071 | 11.6° | 0.036 | 1.000 |
| orig_C | 300 | 300.72 | 0.041 / 0.023 / 0.046 | 13.9° | 0.149 | 1.000 |
| orig_C | 600 | 300.68 | 0.033 / 0.011 / 0.029 | 10.1° | 0.032 | 1.000 |
| ind_B | 300 | 298.48 | 0.104 / 0.052 / 0.132 | 13.0° | 0.129 | 1.000 |
| ind_B | 600 | 298.60 | 0.110 / 0.054 / 0.156 | 25.5° | 0.316 | 1.000 |
| ind_C | 300 | 298.15 | 0.060 / 0.030 / 0.061 | 23.6° | 0.363 | 1.000 |
| ind_C | 600 | 298.41 | 0.073 / 0.025 / 0.052 | 28.3° | 0.297 | 1.000 |

All runs remain structurally persistent (min neighbor persistence 1.000) and
finite. Original-seed C is not structurally unstable on these corrected 15 ns
runs; prior C long-time instability statements must be tied to their original
protocol/state and are not reused. **C has lower Si–O RDF error than B in all
four 15 ns pairings** (orig/ind x VAL300/600). B/C trade off other metrics;
independent B has lower mean internal MSD than C but is not therefore closer
to Reference MD, and all B/C runs preserve crystal nearest-neighbor structure.
No general B>C long-time advantage is claimed.

### 13.3 Supercell label and reference corrections

The verified target contract is `displacements = q(t+h) − q(t)` and
`update_velocities = absolute v(t+h)`, not a velocity increment. The old
supercell predictions/labels are preserved only in
`size_generalization/legacy_wrong_velocity_labels/` and retracted. Corrected
supercell single-step RMSEs are Water `0.00773–0.00776 Å /
0.00263–0.00264 Å/fs` and Quartz `0.02119–0.02135 Å /
0.00119–0.00121 Å/fs`.

Potential-matched original-size candidate Reference MD samples give
supercell/original position-error ratios `1.055–1.057` (Water) and
`1.006–1.007` (Quartz): size expansion alone changes single-step error by only
~5.6%/~0.6%; the earlier large gap against in-distribution endpoints is mostly
candidate-potential mismatch. Quartz Si MSD now unwraps continuous PBC
coordinates; the regression suite is 17/17. Legacy
`results/quartz_reference_rdf.json` is verified to be the official Quartz TEST
snapshot RDF, not a candidate PPPM-BKS MD RDF; both controls are now generated
and all 48 trajectories rescored against each.

### 13.4 `spectral_fixed_physical` candidate

Explicit training-cell configuration (`configs/spectral_fixed_physical.json`):
Water cutoff `1.012013 Å⁻¹`, `K_train=32`, 2×2×2 modes `256`; Quartz cutoff
`0.774956 Å⁻¹`, `K_train=18`, modes `142`. Learned parameters are unchanged;
no layers or retraining. Safe integer enumeration uses
`|n_i| <= cutoff·||a_i||/(2π)` without a fixed max-index cap; mode-cache keys
include operator and cutoff.

Verification: training-cell module outputs agree `<1e-12`; complete official
TEST (1000 frames × B/C × two systems) max position difference `2.4e-7 Å` and
velocity difference `7.1e-8 Å/fs`; exact 2×2×2 tiling gives equal spectral
residuals `<1e-8` and equal full-model outputs `<1e-5`; E(3), translation,
periodicity and batch-isolation tests pass (`code/test_spectral_fixed_physical.py`,
7/7).

Supercell physics: single-step errors essentially unchanged. Water 50 ps:
fixed_B improves O–O RDF `0.033` vs orig_B `0.056`, kinetic partition
`20.89/20.17/18.59` vs `21.63/20.61/17.10 eV` (reference ~`19.91/19.88/19.63`),
MSD(50 ps) `79.3` vs `112.1 Å²`, and shared-k density/velocity correlation
error `0.026` vs `0.045`. Quartz 100 ps: fixed_B improves Si–O RDF
`0.859` vs `1.009` but has worse shared-k correlation error `0.158` vs `0.027`
and larger Si MSD `0.086` vs `0.059 Å²`; mixed. No long-time diffusion claim
is based on 50 ps Water or 1/6 ps rollouts. The candidate is retained as a
mathematically clean scale-consistency mechanism; it is not automatically
substituted for frozen B/C.

### 13.5 Independent Water matched long runs

The independent-seed Water B/C VAL0/VAL600 2.5 ns matched extension is
complete (4/4 runs; 500,001 frames each; `ROUND9_WATER_IND_2P5NS.md/.json`).
Each run consists of two 1.25 ns segments with state+RNG saved at 250k; part1
and part2 have 250,001 frames each, the duplicate boundary frame matches
exactly (dpos/dvel 0.0), and `state_250k`/`state_500k` match segment endpoints.
No H-exchange event was detected in any run (max exchange count 0).

| run | T (K) | O–O/O–H/H–H RDF | block D (Å²/ps) | KE trans/rot/int (eV) | VDOS H/O |
|---|---:|---|---:|---|---:|
| independent B VAL0 | 302.0 | 0.0711/0.0398/0.0354 | 0.102 ± 0.032 | 2.207/2.403/2.771 | 0.949/0.966 |
| independent B VAL600 | 301.9 | 0.0610/0.0339/0.0313 | 0.113 ± 0.028 | 2.228/2.408/2.750 | 0.953/0.969 |
| independent C VAL0 | 303.9 | 0.1928/0.1067/0.0891 | 0.021 ± 0.013 | 1.854/2.362/3.227 | 0.883/0.903 |
| independent C VAL600 | 304.4 | 0.2419/0.1336/0.1112 | 0.012 ± 0.009 | 1.759/2.361/3.333 | 0.858/0.873 |

B>A/C relative gains persist through 2.5 ns on both states: B has far lower
RDF error, higher diffusion and more balanced kinetic partition than C. C's
failure is transport/kinetic-partition collapse without a topology exchange
event. Absolute caveat remains: independent B block D `0.102–0.113 Å²/ps` is
~39–45% below official source MD `0.1845` and ~40–46% below corrected NVT
`0.1895 ± 0.0291`; B is NOT consistent with those reference magnitudes, and
only the relative ranking and reference-like RDF/partition trend reproduce.
B internal KE (`2.75–2.77 eV`) is also moderately above the ~2.44 eV
near-equipartition reference.

### 13.6 Claim boundary

- Supported: training-cell equivalence and exact tiling consistency of the
  fixed operator; Water medium-time improvement; no parameters/extra layers.
- Mixed: Quartz medium-time and collective wavevector behavior.
- Unverified: long-time diffusion and general size transfer from short or
  independently equilibrated supercell runs.
- Retracted: old wrong-label supercell velocity RMSEs; candidate-PPPM label of
  the legacy Quartz RDF; any claim that fixed mode count or short stability
  alone proves scale generalization.


## 14. Round 10 (2026-12-16): NMI core evidence补强 and final method check

### 14.1 Registry

| ID | system | experiment | design | status |
|---|---|---|---|---|
| R10-W1 | Water | 2×2×2 supercell 500 ps A/orig_B/fixed_B | 1536 atoms, fixed initial state, seed 42, `round6-com-v1` | complete (A, orig_B, fixed_B) |
| R10-W2 | Water | fixed_B 2.5 ns + independent initial state 500 ps | 1536 atoms, extension after 500 ps benefit | running/not complete |
| R10-C1 | Water/Quartz | collective dynamics v2 | shell/direction averages, F_conn, CL/CT, spectrum, block/window fluctuation | complete (updated with 500 ps supercell when A finishes) |
| R10-T1 | Water | training-seed stage diagnostics | original vs independent B; VAL single-step + 50 ps NVT stages epoch20/40/60/best | complete |
| R10-L1 | Water | local relation ablation audit | historical matched Full vs Current-Only (250k) | complete (reused; no new training) |
| R10-Q1 | Quartz | final corrections | 15 ns pairing/reference/provenance audit | complete |
| R10-F1 | Water | B/C VAL300/VAL900 2.5 ns controls | matched initial states, seed 42, `round6-com-v1` | running/partial (not mixed into completed stats) |
| R10-E1 | both | fixed-operator efficiency accounting | modes, residual, forward/full-step timing, O(NK) complexity | complete |

### 14.2 Training-seed sensitivity (task 3)

`ROUND10_TRAINING_SEED_REPORT.md/.json`; official VAL only, no TEST
selection. Selected VAL epoch 76 (original, 47,500 steps, loss 9.57e-5) and
epoch 79 (independent, 49,375 steps, 9.20e-5). Late-stage single-step VAL
errors are nearly identical (original best pos/vel 4.29e-4/1.52e-4;
independent 4.24e-4/1.49e-4 Å, Å/fs), while original retains larger spectral
relative residual (0.0183 vs 0.0072) and slightly higher refinement gain
(0.767/0.773 vs 0.737/0.755). Molecular mode errors: translation ~2.3–2.5e-5,
rotation ~1.11–1.13e-4, internal ~9.5–9.8e-5 Å/fs at best. One-step kinetic
bias per mode is <0.003 eV; it does not explain the long-time internal-KE seed
gap. Matched 50 ps NVT shows epoch20 not converged; best original block D
0.194±0.045, O–O RDF 0.023, internal KE 2.55 eV; independent best block D
0.135±0.088, O–O RDF 0.072, internal KE 2.76 eV, directionally consistent with
the 2.5 ns seed difference but 50 ps errors are large. Stage correlations are
descriptive (2 seeds × 4 stages, not independent seeds); no production
checkpoint was selected/changed.

### 14.3 Local relation ablation audit (task 4)

`ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md`. Historical Full vs Current-Only
is parameter-matched (2,357,616), same data/seed/250k budget/loss/selection,
config diff only `relation_conditioning`; it is strictly comparable to itself
and to the frozen base from which final A/B/C were continued. Final A/B/C all
use `predicted_future` local conditioning and test only spectral collective
context. No new training was needed; a 50k-continuation current-only sibling
would be the minimal extension if a reviewer demands continuation-level
ablation.

### 14.4 Quartz final corrections (task 5)

`ROUND10_QUARTZ_FINAL.md`. C has lower Si–O RDF error than B in all four
15 ns pairings; B/C trade off rotation/internal-MSD; independent B lower mean
internal MSD than C is not evidence of closer Reference MD; all original and
independent B/C retain crystal nearest-neighbor structure (persistence 1.000).
Official TEST snapshot RDF and candidate PPPM-BKS MD control remain separate;
truncated-Coulomb limitation is retained without arbitrary potential fitting.

### 14.5 Efficiency and formal controls (task 6)

`ROUND10_EFFICIENCY.md`: fixed operator modes Water 32→256 (8×), Quartz
18→142 (7.89×); theoretical cost O(NK)/O(NKC), not linear because K grows
with volume at fixed cutoff; forward benchmarks and full-step timings include
shared-GPU contention. B/C VAL300/VAL900 2.5 ns initial-state controls are
running; if incomplete they are labeled running/partial and are not merged
into the completed VAL0/VAL600 statistics.

### 14.6 Supercell 500 ps (task 1)

`ROUND10_WATER_SUPER_500PS.md/.json`; all three configurations complete
(500 ps = 100,000 steps, same initial state/seed/protocol):

- **A** (collective off): T 420.45±61.87 K, first sustained exchange/overlap
  event 43.0 ps (max 1019), bond 9.37 Å, O–O RDF RMSE 0.578, KE partition
  55.80/14.44/13.64 eV, block D 4.666±1.620 Å²/ps — catastrophic collapse.
- **orig_B** (relative cutoff): T 316.18±39.96 K, first event 408.8 ps
  (max 832), bond 2.04 Å, O–O/O–H/H–H RDF RMSE 0.091/0.059/0.106, KE
  26.28/20.10/16.07 eV, block D 1.018±1.357 Å²/ps — collapse.
- **fixed_B** (`spectral_fixed_physical`): T 300.12±6.35 K, no events, bond
  1.034 Å / angle 109.17°, RDF RMSE 0.033/0.021/0.107, KE
  20.77/20.13/18.43 eV (reference 19.91/19.88/19.63), block D
  0.284±0.020 Å²/ps (reference 0.226±0.016; 26% high), COM VACF integral
  0.034 ps (reference 0.031).
- 500 ps collective dynamics: fixed_B F RMSE 0.036 vs orig_B 0.083/A 0.104,
  CL 0.014 vs 0.017/0.046, CT 0.011 vs 0.039/0.102, spectrum 0.005 vs
  0.008/0.009; fixed_B lower in all four shells; Reference 50 ps natural
  window std 0.027.
- Efficiency: modes 32→256; benchmark forward 77.5 ms vs 97.3 ms (noisy),
  peak ~1.12 GB unchanged; full-step log timing 0.108 s vs 0.120/0.141 s.
  O(NK)/O(NKC) cost, not linear scaling because K grows with cell volume.
- Extension (`fixed_B` 2.5 ns supercell and independent initial state
  frame-250ps 500 ps) is running/not complete. Recommendation: adopt fixed
  physical wavevector cutoff + K_train normalization as final operator
  definition, with bounded 500 ps evidence and residual D/internal-KE gaps;
  do not claim completed 2.5 ns supercell confirmation yet.
