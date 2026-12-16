# RESEARCH_STATUS_V2

## Completed

- v1 Water and Quartz artifacts preserved.
- Spectral collective-context module implemented and integrated.
- Exact v1 recovery at initialization: displacement/velocity max diff `0.0`.
- Invariance tests: translation `1e-9` module / `2.98e-8 Å` integrated;
  rotation, reflection, periodic image, permutation, batch isolation,
  nonorthogonal reciprocal modes and finite gradients pass.
- Water v1: two 2.5 ns states; 22-window VDOS; COM Green–Kubo VAL0
  `0.140–0.149 Å²/ps` vs MSD `0.136`; under-diffusion confirmed.
- Quartz v1: 100 fs val0 amorphization diagnosed; 75 fs val0 stable 15 ns;
  VAL300/600 early failure; VAL900 stable 1 ns and 15 ns extension completed;
  historical lower-density checkpoint stable 15 ns.
- Water A/B 50k training complete. Endpoint: A `4.4472e-4/1.5799e-4`, B
  `4.2592e-4/1.5147e-4` vs frozen v1 `4.5063e-4/1.6022e-4`.
- Quartz A/B 50k training complete. Endpoint: A `2.0755e-3/1.3675e-4`, B
  `2.0165e-3/1.3032e-4` vs frozen v1 `2.1224e-3/1.4021e-4`.
- Water B 100 ps VAL0: T `300.64`, translation/rotation/internal KE
  `2.483/2.486/2.423`, O–O RDF `0.0318`, D `0.2056–0.2105`, block
  `0.2145 ± 0.0671`; A is much worse (`0.0872`, `0.090–0.091`). The spectral
  context restores near-reference partition and diffusion.
- Water B 0.5 ns: VAL0 T `300.58`, KE `2.446/2.444/2.487`, RDF
  `0.0141/0.0079/0.0098`, D block `0.1816 ± 0.0210`; VAL600 T `300.19`, KE
  `2.460/2.467/2.444`, RDF `0.0145/0.0089/0.0087`, D block `0.1911 ± 0.0310`.
  Both are stable and inside the 0.17–0.20 target on block D.
- Quartz 1 ns 75 fs screen: B stable 8/8 VAL states (rotation 9–19°,
  structure factor >0.96); A stable 4/8 (150/300/600/1050 fail at 0.2–0.5 ns).
- Quartz v1 VAL900 extension reached 13.1 ns and stayed intact
  (persistence 1.00, tetrahedra intact, structure factor 1.01–1.28).
- Efficiency optimization complete: batched equal-size aggregation,
  vectorized mode generation, eval mode/filter caching. End-to-end MD overhead
  is now 4.4% Water / 8.2% Quartz, inside the <10% target; batched model
  forward is at parity for Water and 1.11× for Quartz. The isolated
  single-graph forward is still 1.33–1.36× and is not the simulation claim.
- C (`spectral_current`) 50k Quartz training complete: TEST pos
  `2.0268e-3 Å`, vel `1.3111e-4 Å/fs`, selected 77 / 48,125. It beats A but
  is slightly worse than B (2.0165e-3 / 1.3032e-4), so B remains selected.
- Water B 2.5 ns VAL0 complete: T `300.55 ± 17.75 K`, trans/rot/int
  `2.467/2.453/2.460`, RDF `0.0134/0.0080/0.0090`, D 1–10/50–400/
  100–1000/500–2000 ps `0.1923/0.1911/0.1820/0.1815`, 100 ps block
  `0.1883 ± 0.0368`. This is inside the target and close to source MD.
- Water B 2.5 ns VAL600 does **not** replicate the clean state: first 1.7 ns
  has D `0.15–0.24 Å²/ps`, then the last 7 × 100 ps blocks jump to
  `0.40–0.93`; T rises from `298.75` to `307.33 K`, RDF
  `0.0449/0.0198/0.0408`, block mean `0.3181 ± 0.2134`. The 0.5 ns VAL600
  result was pre-transition. Water long-time stability remains
  state-dependent.
- Water B VDOS (4 × 100 ps windows, 0.5 ns): H/O vs MD `0.9868/0.9909`
  (VAL0) and `0.9902/0.9920` (VAL600), better than v1
  `0.9637/0.9787` and `0.9627/0.9781`; VACF integrals `1.24/1.34 fs`.
  The transport fix does not distort the spectrum.

- Quartz B VAL600 15 ns complete: T `301.42 ± 19.14 K`, persistence 1.00,
  tetrahedra intact, structure factor `1.04–1.42`, Si/O MSD at 5 ns
  `0.059/0.109 Å²` with D ≈ 0. B is stable on **2/2** 15 ns states
  (VAL300, VAL600) in addition to 8/8 1 ns states.
- Water C 100 ps VAL0: T `298.67`, trans/rot/int `2.480/2.408/2.444`, RDF
  `0.0244/0.0144/0.0159`, D `0.1733/0.1706`, block `0.1904 ± 0.0681`.
- Water C 0.5 ns VAL0 **fails after ~250 ps**: 1 ps-origin MSD is normal
  (`1.5–1.9 Å²`) through 200 ps, then jumps to `16–25 Å²`; full-window D
  `597–651 Å²/ps`, RDF `0.1081/0.0659/0.0546`, T `299.22`. C is rejected as a
  long-time candidate; its 100 ps result was pre-transition. B remains
  selected.

## Round 3 (2026-12-12)

- Water VAL600 2.5 ns late transition diagnosed: normal through 1.70 ns,
  first sustained anomaly at 1803.5 ps. H atoms remain ~1.0 Å from the nearest
  O but exchange oxygens (2 at 1806 ps, 8 at 1820 ps, 10 at 1900 ps). This is
  a spurious hydrogen identity/proton-transfer cascade, not free-H
  dissociation.
- COM momentum stays below 2.7e-5 through the event; thermostat is not the
  trigger. Proposal norm is normal; refinement correction jumps 0.043→0.187
  at 1806 ps and collective Δs norm 3.7→7.7 at 1820 ps.
- Exact RNG replay diverged at 0.5 ps due to non-bitwise process/GPU
  determinism; the event is a rare stochastic escape. RNG save/load and
  per-step thermostat diagnostics were added.
- B0–B3 controlled branches from 1.500 ns, 800 ps each, all remained normal;
  no event was reproduced. Longer damping reduced CSVR noise but slightly
  raised T; linear-momentum removal suppressed COM momentum 30–300× but did
  not change structure. No protocol fix is validated.
- Full-model audit passed translation/rotation/reflection/permutation, batch
  isolation, interleaved fallback, nonorthogonal cell, cache, old/new
  numerical consistency and collective gradients. `max_index=4` is complete
  for Water (32 modes) and Quartz (18).
- Quartz A/B/C 1 ns, 8 VAL states: A strict stable 3/8 (0/450/900; VAL750
  shows a 62.7° late rotation), B 8/8, C 8/8. C also stabilizes Quartz at
  1 ns, with lower RDF RMSE than B on most states; B retains the endpoint
  advantage.
- Quartz C 15 ns on VAL300/600 complete: T `300.91/300.82 K`, rotation
  `48.5–56.7° / 46.5–46.7°` at 15 ns, Si/O MSD `1.58/1.62` and `1.64/1.68 Å²`.
  C is stable at 1 ns but not at 15 ns; B remains uniquely long-time stable.
  Predicted-future conditioning is required for the Quartz 15 ns plateau.

## Round 4 (2026-12-13)

- Relative Motion Loss implemented with initial-geometry O–H edges, PBC
  discovery, TRAIN-only relative RMS (`0.122177 Å / 0.028098 Å/fs`) and
  `λ=0.3578028` selected from a 15% gradient-share target. PBC, λ=0,
  gradient and empty-edge tests pass.
- D0/D1 20k matched training from B complete. D0 TEST `4.1865e-4/1.4733e-4`;
  D1 `4.1286e-4/1.4772e-4`. D1 has the best VAL endpoint position and local
  O–H bond error, but local velocity is unchanged.
- 0.5 ns VAL0/VAL600 screen: D0/D1 lose the B transport/kinetic basin
  (D `0.12–0.15`, internal KE `2.67–2.80 eV`, RDF 2–3× worse, VDOS
  `0.958–0.981`). No H exchange occurred in these screens. Neither candidate
  passed, so no D0/D1 2.5 ns expansion was launched. B remains the Water
  long-time reference.
- Local transition diagnosis: first exchanged H is bounded to 1803–1806 ps;
  H64 original O63 / new O141 and H181 original O180 / new O63. Proposal and
  final already carry the exchange at 1806; H64 refinement correction jumps to
  0.099 Å and new-edge future relation norm 1.94→18.4. This separates a local
  proposal crossing from refinement amplification.
- Quartz B VAL0/VAL900 new 15 ns runs complete: T `300.96/300.93 K`,
  rotation `22–24°` / `20–22°`, structure factor `1.02–1.30` / `1.01–1.20`,
  Si/O MSD at 5 ns `0.054/0.103` and `0.053/0.101 Å²`. B now has **4/4
  stable 15 ns states** (VAL0/300/600/900). Protocol audit corrected historical
  75 fs wording and records all duration checks.

## Active

- None.

## Pending

- Round-4 snapshot/push.
- Water remains unfrozen; next round should test parameter isolation or a
  lower-LR preservation constraint, not another broad hyperparameter sweep.
- Preserve all failed/partial experiments, including the replay divergence.

## Decision rule

- Architecture claim only if B beats A on VAL endpoint and at least one
  long-time physical metric without losing structural/spectral accuracy.
- A/B training-budget effect must be separated from architecture: both start
  from the same frozen checkpoint and use the same 50k schedule.
- `spectral_current` isolates whether the gain depends on future collective
  conditioning.
- Quartz claim requires ≥7/8 stable 1 ns states plus multi-state 15 ns.

## Round 5 (2026-12-13)

- Architecture frozen; original Water/Quartz B checkpoints retained. D0/D1
  archived as failed optimization experiments; no new Water fine-tuning.
- Water formal matrix launched: VAL0/300/600/900 × thermostat seeds 42/43,
  2.5 ns each. Six new traces plus reused VAL0/seed42 and VAL600/seed43;
  cumulative exposure 20.0 ns.
- Seven of eight traces are clean. VAL600/seed43 has the known sustained
  O–H topology event at frame 360,696 = 1803.48 ps; VAL600/seed42 is clean,
  so the event is seed-dependent. Event rate `0.050 ns⁻¹`.
- Clean-trace B transport: block D `0.176–0.203 Å²/ps`, T
  `300.36–300.55 K`, translation/rotation/internal KE `~2.46/2.45/2.46 eV`,
  O–O RDF RMSE `0.013–0.014`, VDOS overlap H/O vs MD `0.987–0.991`.
- Matched v1 2.5 ns: VAL300 block D `0.1335`, VAL900 `0.1315`, internal KE
  `2.67/2.64 eV`, O–O RDF `0.038/0.037`. B restores reference-like
  partition, RDF and diffusion.
- Rollout label audit: `displacements/update_velocities` are stale
  initial-frame arrays. The earlier 0.162 Å normal local error is retracted;
  corrected consecutive-frame errors are `5e-7 Å` and `2.4e-8 Å/fs`.
- Resumable state implemented and tested: position/velocity resume error
  `2.86e-6 Å / 5.5e-7 Å/fs`. Six new Water traces save state/RNG at 1.5 ns.
- Independent Quartz base seed `20261213` completed: TEST
  `2.1202e-3/1.4056e-4` vs original `2.1224e-3/1.4021e-4`. Independent
  A `2.0716e-3/1.3724e-4`, B `2.0081e-3/1.3038e-4`, C
  `2.0101e-3/1.3094e-4`; endpoint ordering replicates.
- Quartz analysis correction: old structure factor used non-reciprocal
  vectors; old tetrahedral rotation used wrapped vectors and was corrupted by
  COM drift. Corrected audit: all original and independent A/B/C 1 ns screens
  are 8/8 structurally stable; original C VAL300 is stable at 15 ns. The
  Round-3/4 A/B/C stability separation is retracted.
- Independent Quartz B/C develop COM momentum drift `~4e-3 Å/fs` at 1 ns;
  original B/C stay `<1e-6`. Internal structure after COM subtraction is
  stable; the drift is a momentum-conservation reproducibility limitation.
- Independent B VAL300/600 15 ns completed. Corrected audit: internal MSD
  `0.073–0.128 Å²`, rotation `11.7–13.8°`, S_Si `0.265–0.268`, COM drift
  `4.0–4.2e-3 Å/fs`. Original B VAL900 and C VAL600 corrected audits also
  completed (stable; COM `<1e-6 Å/fs`).
- Independent-seed B/C 1 ns Si–O RDF RMSE `0.28–0.44` vs original B
  `0.05–0.14`: endpoint reproduces, long-time RDF does not.

## Round 6 (2026-12-14)

- No model/training change. Audited the full propagation chain and the
  CSVR–COM coupling.
- The DSRT model conserves input total linear momentum to `~1e-7` through
  proposal, refinement, normalized target, adapter and Forecast write. NVE
  preserves an injected COM exactly; NVT amplifies/damps it through the
  CSVR scalar.
- Mechanism: the thermostat uses total KE and rescales all velocities, so a
  growing K_COM cools the internal modes (`K_int = K_target − K_COM`).
  Independent Quartz B VAL0: `T_total 298.7 K`, `T_int 217.4 K`,
  `K_COM 1.69 eV`, Si–O RDF peak `26.1→28.1`. Water C VAL0:
  `T_int 243 K` at 400 ps, O–O peak `3.15→4.26`.
- Unified protocol adopted: official `ZeroMomentum` linear removal every step
  after the thermostat; Water angular every 100, Quartz none. All corrected
  runs have `K_COM=0` and `T_int=T_total`.
- Corrected Quartz: independent B Si–O RDF RMSE `0.379/0.374 → 0.100/0.077`
  (VAL300/600); independent C `0.311/0.355 → 0.127/0.131`. All 12 A/B/C runs
  structurally stable; A is genuinely worse (`0.21–0.23` vs `0.04–0.13`).
  B vs C is seed-dependent; no consistent B > C structural advantage.
- Corrected Water: old C VAL0 failure retracted; corrected C VAL0 stable
  (`D 0.2015`, O–O RDF `0.0144`). C VAL600 still fails at 309.5 ps via an
  H-transfer cascade; B VAL600 stable. A stable but wrong transport
  (`D≈0.07`, internal KE `≈2.95`).
- Water protocol audit: all eight B traces used stored initial velocities,
  not Gaussian; reused VAL0/seed42 started at frame 269, not 0. The matrix is
  not fully matched at VAL0. A matched VAL0/seed42 frame-0 2.5 ns trace is
  running to repair the matrix.
- Reference-MD potentials confirmed: Quartz BKS/truncated Coulomb, Water
  flexible SPC (SPC/Fw family), both LAMMPS. No new long reference MD run.
- 9 known-answer physics regression tests pass.

## Round 7 (2026-12-14)

- Formal protocol frozen: `round6-com-v1` for Water and Quartz. Per-step
  linear removal after CSVR; Water angular every 100; Quartz none. Verified
  equivalence with an internal-velocity thermostat to `5.7e-6 Å / 2.6e-6
  Å/fs` over 20 steps.
- Water protocol audit: all eight Round-5 B traces used stored velocities;
  the old VAL0/seed42 `initial_frame=269` is a partial/resume index, not an
  official VAL index (first frame matches neither VAL0 nor VAL269). The new
  frame-0 2.5 ns trace repairs the matrix.
- Completed formal Water comparison: A/B/C 0.5 ns, VAL0/VAL600. B stable and
  reference-like; C VAL0 ties B but C VAL600 fails at 309.5 ps; A stable but
  D `~0.07`, internal KE `~2.95`.
- Completed formal Quartz comparison: A/B/C 1 ns, VAL300/VAL600, both seeds.
  B > A consistently; C > A only on the original seed; B/C seed-dependent.
- Energy: NVT PE distributions reasonable for B/C; A Water is ~23 eV too low.
  NVE drift is large: Water B `+2.7–4.9 eV/ps`, C `−8.2–−9.6 eV/ps`;
  independent Quartz B/C `−0.47 eV/ps`. NVE conservation remains unresolved.
- Reference MD: BKS/flexible-SPC parameters confirmed, but short validation
  does not match official RDF/angle within tolerance; labelled independent
  reference. Long runs not completed.
- Staged/incomplete: Water B/C corrected 2.5 ns matrix, Water independent
  training seed, Quartz remaining 1 ns states and B/C 15 ns, long reference
  MD. Shared GPU throughput fell to 2–3 step/s; partial assets preserved but
  not used for claims.

## Round 7 continuation (2026-12-14)

- **Critical unit correction:** old Water LAMMPS inputs used
  `units real` with `timestep 0.0005` = 0.0005 fs; all old Water reference
  outputs moved to `reference_md/bad_units/` and retracted. Corrected
  Water: 0.5 fs timestep, 10 ps NVT (20k steps), 50 ps NVE (100k steps),
  DOF 3N−3.
- Corrected Water reference matches source O–O RDF (`2.729 Å/g 3.17` vs
  `2.728/3.18`, RMSE `0.034`), PE `-28.176 eV`, KE `7.331 eV`; angle
  `107.8°` vs official `109.9°` remains unresolved.
- Energy unit correction: Water LAMMPS kcal/mol divided by `23.060548` to
  eV. B/C NVT PE match the reference to `<0.12 eV`; A is `0.63 eV` low.
  Quartz neural PE is `0.8–1.5 eV` above the PPPM-BKS candidate.
- NVE drift corrected: Water B `+0.21/+0.12 eV/ps`, C `-0.35/-0.42`;
  original Quartz B/C `+0.18/+0.11`, independent `-0.46/-0.47`. NVE
  conservation remains unresolved.
- Quartz original-seed B/C **eight-state 1 ns matrix complete**: B Si–O
  `0.042–0.155`, rotation `6.9–12.2°`, MSD `0.043–0.170 Å²`; C
  `0.035–0.188`, rotation `6.4–26.7°`, MSD `0.035–0.377 Å²`. C VAL150 is
  distorted; B is more robust, C often more accurate.
- Independent Quartz B/C **eight-state 1 ns matrix complete**: B Si–O
  `0.077–0.129`, rotation `8.5–12.9°`; C `0.067–0.133`, rotation `8.3–13.9°`.
  Both stable and comparable on the independent seed.
- Water B/C corrected 2.5 ns reached `~0.9 ns` only; extra 0.5 ns states
  partial. Water independent training reached epoch 107/400.
- Quartz 15 ns pairs and long reference MD incomplete.

## Round 8 (2026-12-15) status update

- Water independent seed 20261214: base 400 epochs complete (TEST
  `4.5392e-4/1.6056e-4`); A/B/C 50k complete (A `4.2514e-4/1.5042e-4`,
  B `4.1998e-4/1.4811e-4`, C `4.3203e-4/1.5239e-4`); matched 0.5 ns
  VAL0/VAL600 screens + VDOS complete (`ROUND7_WATER_INDEPENDENT.md`).
  B block D `0.115–0.116` and reference-like RDF/KE; A/C collapse to
  `0.014–0.031` and wrong partition. B>A/B>C gains reproduce across
  training seeds.
- Water B/C 2.5 ns: resumed from verified 300k state/RNG (T match to
  diagnostics); running 200k remaining steps. Pre-resume C VAL0 failure at
  865 ps; C VAL600 1.5 ns exchange-free (realization-dependent vs 309.5 ps
  old 0.5 ns run); B stable.
- Quartz A remaining 12 states complete; full A/B/C 8-state table generated
  after analysis. B/C 8-state unchanged. B/C uniform statistics published.
- Reference MD: Water NVT script CSVR bug fixed; separate NVE input added;
  analyzer extra_dof/triclinic/time/VDOS/thermo/streaming fixed; 17/17
  regression tests (now 17/17); corrected Water 2.5 ns NVT reference complete.
- Size generalization: audit complete (cutoff halves, K fixed, batch/graph
  sound); independent 1536 Water/1296 Quartz references built; Water
  size-matched D `0.2249±0.0163`; single-step and 1 ps/6 ps zero-shot A/B/C
  results complete (`SIZE_GENERALIZATION_RESULTS.md`).
- Paper assets: `PAPER_EVIDENCE.md`, `METHODS_NMI.md`.
- Quartz B/C 15 ns pairs (8 runs) completed and analyzed in Round 9.

## Round 8 Water 2.5 ns completion (2026-12-15)

- Water B/C VAL0/VAL600 2.5 ns complete with full + normal-state statistics
  (`ROUND8_WATER_2P5NS.md/.json`). B stable both states, block D
  `0.194/0.179` (matched 192-atom NVT reference `0.1895±0.0291`). C VAL0
  fails at `864.8 ps` (normal 20–800 ps reference-like; full T mean 476 K,
  block D 4.36). C VAL600 stable in this realization (T 298.5 K, D 0.189);
  old 0.5 ns realization failure at 309.5 ps noted as realization sensitivity.
- Corrected Water 2.5 ns NVT reference complete: T 299.9 K, PE -28.149 eV,
  KE 7.403 eV, O–O RMSE 0.030, oxygen D `0.1895 ± 0.0291 Å²/ps`.
- Quartz 15 ns: all 8 B/C runs completed (see Round 9); original C is
  structurally persistent on these corrected runs, independent B/C show
  larger rotation/MSD; B-vs-C remains state/seed-dependent.
- Final Quartz A/B/C 8-state 1 ns table (`QUARTZ_ABC_8STATE.md`) done.


## Round 9 (2026-12-15) final status

- **Quartz 15 ns matrix complete (8/8)**: orig/ind B/C × VAL300/VAL600,
  500,001 frames each, 15.000 ns; duplicate/segment QC and actual frame
  counts verified. All runs have min neighbor persistence 1.000. Summary in
  `ROUND8_QUARTZ_15NS.md/.json`. C has lower Si–O RDF error than B in all
  four 15 ns pairings; B/C trade off rotation/internal MSD (independent B
  lower mean internal MSD than C, but not therefore closer to Reference MD)
  and all B/C preserve crystal nearest-neighbor structure. Original C is not
  structurally unstable in these corrected-protocol 15 ns runs.
- **Supercell evaluation fixed**: `update_velocities` is absolute `v(t+h)`;
  old wrong-label velocity RMSEs retracted. Corrected single-step Water
  `0.00773–0.00776 Å` / `0.00263–0.00264 Å/fs`; Quartz `0.02119–0.02135 Å` /
  `0.00119–0.00121 Å/fs`. Original-size candidate-potential controls show
  size effect only ~5.6% Water / ~0.6% Quartz.
- **Quartz RDF provenance**: legacy `results/quartz_reference_rdf.json` is
  the official TEST snapshot RDF (verified exact), not candidate PPPM-BKS MD;
  both references/controls and 48-trajectory rescoring are in
  `QUARTZ_RDF_REFERENCE_AUDIT.md/.json`.
- **Quartz MSD PBC fixed** with multi-boundary wrap regression; physics suite
  17/17.
- **`spectral_fixed_physical` candidate**: explicit training-cell cutoff and
  K_train; no new parameters/layers; training-cell module `<1e-12`, complete
  TEST `max|Δpos| 2.4e-7 Å`, `max|Δvel| 7.1e-8 Å/fs`; exact tiling residual
  `<1e-8` and full-model tiling consistency `<1e-5`; tests 7/7.
  Supercell/medium results: Water 50 ps improves RDF/KE partition/MSD/shared-k
  correlations over original B; Quartz 100 ps mixed (better Si–O RDF, worse
  shared-k correlation and larger Si MSD). Retain as mechanism/candidate, not
  automatic replacement; no long-diffusion claim from 50 ps.
- **Independent Water matched 2.5 ns runs complete (4/4)**:
  `ROUND9_WATER_IND_2P5NS.md/.json`; 500,001 frames each; boundary QC and
  state/RNG checks exact (dpos/dvel 0.0); no H-exchange events. B block D
  `0.102 ± 0.032` / `0.113 ± 0.028 Å²/ps` persists above C `0.021 ± 0.013` /
  `0.012 ± 0.009`; B O–O RDF `0.061–0.071` vs C `0.193–0.242`; B internal KE
  `2.75–2.77 eV` vs C `3.23–3.33 eV`; VDOS B `0.949–0.969` vs C `0.858–0.903`.
  Relative B>A/C gains persist, but B absolute D remains ~39–45% below
  official `0.1845` and ~40–46% below corrected NVT `0.1895±0.0291`; do not
  call it consistent.
- **Two-seed Water**: B>A/C relative gains reproduce; independent B block D
  `0.115–0.116` is ~37% below official `0.1845` (and ~39% below corrected
  NVT `0.1895±0.0291`), so absolute magnitude is NOT matched.


## Round 10 (2026-12-16/17) status

- **1536-atom Water supercell 500 ps matched runs complete (A/orig_B/fixed_B)**
  (`ROUND10_WATER_SUPER_500PS.md/.json`). A and orig_B collapse
  (A first event 43.0 ps, O–O RDF RMSE 0.578, T 420 K; orig_B first event
  408.8 ps, RDF RMSE 0.091, T 316 K); fixed_B remains stable (T 300.1 K,
  no events, RDF 0.033/0.021/0.107, KE 20.77/20.13/18.43 vs ref
  19.91/19.88/19.63, block D 0.284±0.020 vs ref 0.226±0.016). Shared-k
  collective F RMSE fixed_B 0.036 vs orig_B 0.083/A 0.104; fixed_B lower in
  all four shells; Reference 50 ps natural window std 0.027.
- **Extension running/not complete:** fixed_B 2.5 ns supercell and
  independent initial state (Reference MD frame 250 ps, 500 ps) launched.
- **Collective dynamics v2 complete** (`ROUND10_COLLECTIVE_DYNAMICS.md/.json`);
  shell/direction averages, F_conn/CL/CT/spectrum, block and same-length
  Reference window fluctuations; Quartz anisotropic shells/connected density
  background reported.
- **Training-seed stage diagnostics complete**
  (`ROUND10_TRAINING_SEED_REPORT.md/.json`): late-stage VAL single-step nearly
  identical; original higher refinement gain/spectral residual; 50 ps NVT
  confirms independent best higher RDF/lower D directionally, early epoch20
  unstable; one-step KE bias does not explain long-run partition gap.
- **Local relation ablation audit complete** (`ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md`):
  historical Full vs Current-Only strictly matched at 250k; reused; no new
  training branch.
- **Quartz corrections complete** (`ROUND10_QUARTZ_FINAL.md`): C lower Si–O
  RDF in all four 15 ns pairings; tradeoffs/MD caveat; all B/C retain
  nearest-neighbor structure; snapshot vs candidate PPPM references distinct;
  truncation ambiguity retained.
- **Efficiency and controls:** `ROUND10_EFFICIENCY.md` documents mode growth
  32→256 / 18→142 and O(NK) cost; Water B/C VAL300/VAL900 2.5 ns controls
  running/partial, not merged into completed VAL0/VAL600 statistics.
- **Final recommendation:** adopt fixed physical wavevector cutoff + K_train
  normalization as final spectral operator definition, bounded to 500 ps
  supercell evidence and residual D/internal-KE deviations; 2.5 ns extension
  not yet claimed complete.
