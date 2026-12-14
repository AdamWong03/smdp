# FORMAL_EXPERIMENTS

Status: Round 5, 2026-12-13. Frozen DSRT-C v2 Spectrum-Future architecture.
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
| Q-F1 | Quartz | independent base seed | seed 20261213 | 250k | complete |
| Q-F2 | Quartz | independent A/B/C | seed 20261213 | 50k each | complete |
| Q-F3 | Quartz | independent 1 ns screens | 8 VAL × A/B/C | 1 ns | complete |
| Q-F4 | Quartz | independent B long-time | VAL300/600 | 15 ns | complete |
| Q-F5 | Quartz | original-seed B long-time | VAL0/300/600/900 | 15 ns | complete |
| Q-F6 | Quartz | corrected stability audit | all screens/long runs | — | complete |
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
- Water independent training seed stopped at epoch 218/400; no A/B/C
  continuation or rollout is available.
- Quartz B/C 15 ns pairs and long Quartz reference MD were not completed.

Absolute per-process throughput varied from `~2` to `~70 step/s` with
external GPU load. The report preserves partial assets and logs but does not
present them as converged experiments.

### RQ status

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
  VAL0/150/450/750/900/1050) completed; analysis running/complete per
  `results/round7_quartz_1ns/` and `QUARTZ_ABC_8STATE.md`. B/C 8-state 1 ns
  matrices were not rerun.
- **Quartz B/C uniform statistics:** `QUARTZ_FORMAL_STATS.md/.json` generated
  (mean/median/std/max and paired B−C over 16 state pairs; no consistent
  average B>C ordering; B worst-case robustness preliminary).
- **Reference-MD tooling:** `in.water_nvt_2p5ns` production now retains CSVR
  (removed erroneous `unfix 2`); separate `in.water_nve_2p5ns` added;
  `analyze_reference_md.py` now uses passed `extra_dof`, inverts restricted-
  triclinic bounds, derives time axis/VDOS dt from step/dump stride, splits
  equilibration/production thermo, streams long dumps. Added 3 reference
  regression tests; total 16/16 pass.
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

### Running (not yet formal results)

- Water B/C VAL0/VAL600 corrected 2.5 ns: resumed from verified 300k states
  (`state_300k.extxyz` + `rng_300k.pt`, state/diagnostic T match) with 200k
  steps remaining, diagnostics/save at 100k. Pre-resume part1 findings:
  B stable through 1.5 ns; C VAL0 failed (first sustained exchange 865 ps,
  O–O collapse, T spike 1074 K by 1.5 ns); C VAL600 separate 2.5 ns
  realization exchange-free through 1.5 ns (contrast with 0.5 ns realization
  failure at 309.5 ps; realization sensitivity reported).
- Quartz B/C VAL300/VAL600 15 ns paired runs (8 runs: orig/ind B/C ×
  VAL300/600) launched under bounded GPU assignment with 250k state/RNG
  save; partial.
- Corrected Water 2.5 ns NVT CSVR reference running on CPU (4 MPI, 0.5 fs,
  5 fs dump); Quartz exact truncated-Coulomb still unresolved (candidate
  PPPM-BKS only; no long Quartz absolute reference claim).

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
