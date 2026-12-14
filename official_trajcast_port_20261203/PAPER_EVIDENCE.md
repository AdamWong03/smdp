# PAPER_EVIDENCE — NMI submission evidence map (RQ1–RQ4)

Project: DSRT-C v2 Spectrum-Future for data-efficient neural molecular
dynamics on official TrajCast Water and Quartz data.
Frozen architecture/loss/hyperparameters/checkpoints; no method search in
Round 7/8. Target: complete NMI draft before Spring Festival 2027.
This file is the claim ledger; exact implementation details are in
`METHODS_NMI.md`, technical proofs/tests in `INVARIANCE_TESTS_V2.md`,
`PHYSICS_REGRESSION_TESTS.md`, `SIZE_GENERALIZATION_AUDIT.md`.

## Evidence rules and status labels

- **Supported**: reproduced across the stated configurations with formal
  statistics and code/results paths.
- **Partially supported**: directionally supported but with seed/state,
  magnitude, or reference-alignment caveats.
- **Unverified / limited**: only short/partial or qualitative evidence.
- **Retracted / invalid**: old results kept only for provenance; must not be
  cited as evidence.

Every formal comparison uses the frozen `round6-com-v1` protocol
(`COM_PROTOCOL_V2.md`) unless marked otherwise:
Water 5 fs / 50 fs CSVR, linear momentum removal every step, angular every
100 steps, stored official VAL velocities, `3N−6` neural thermostat DOF;
Quartz 30 fs / 75 fs CSVR, linear every step, no angular removal,
`3N−3`, Gaussian 300 K initial velocities generated once per VAL frame and
shared across models. Reference MD uses `3N−3` DOF.

## Formal result inventory

| artifact | content |
|---|---|
| `results/formal_round7/water_abc_05ns.md/.json` | original Water A/B/C 0.5 ns VAL0/VAL600 |
| `ROUND7_WATER_INDEPENDENT.md/.json` | independent Water seed 20261214 A/B/C 0.5 ns VAL0/VAL600 |
| `ROUND7_QUARTZ_8STATE.md/.json` | Quartz B/C 8-state 1 ns, original + independent seeds |
| `QUARTZ_FORMAL_STATS.md/.json` | Quartz B/C mean/median/std/max and paired B−C differences |
| `ROUND7_QUARTZ_ABC_8STATE.md/.json` (predictions after A completion) | Quartz A/B/C 8-state 1 ns both seeds |
| `results/round7_water_2p5ns/` | in-progress B/C VAL0/VAL600 2.5 ns matched runs (resumed from verified 300k states) |
| `results/round7_quartz_15ns/` | in-progress B/C VAL300/VAL600 15 ns paired runs both seeds |
| `ENERGY_ANALYSIS_V2.md/.json`, `NVE_ENERGY_DRIFT.md/.json` | unit-corrected NVT energy distributions and NVE drift |
| `REFERENCE_MD_POTENTIAL.md`, `reference_md/` | corrected Water reference and candidate Quartz reference |
| `SIZE_GENERALIZATION_AUDIT.md/.json` | mathematical/implementation audit of spectral module under supercells |
| `SIZE_GENERALIZATION_RESULTS.md`, `size_generalization/` | independently equilibrated 2×2×2 references, single-step and short rollouts |
| `EFFICIENCY_ROUND7.md`, `COMPUTATIONAL_EFFICIENCY.md` | parameter/FLOP/memory/throughput accounting |
| `configs/`, `runs/*/test_metrics.json` | frozen configs, selected checkpoints, TEST endpoints |
| `code/`, `code/h1h2/` | model, training, rollout, analysis, and regression tests |

## Endpoint accuracy (TEST, read once after VAL selection)

| system / seed | A pos/vel (Å, Å/fs) | B pos/vel | C pos/vel |
|---|---|---|---|
| Water original 20261204 | 4.447e-4 / 1.580e-4 | 4.259e-4 / 1.515e-4 | 4.230e-4 / 1.504e-4 |
| Water independent 20261214 | 4.251e-4 / 1.504e-4 | 4.200e-4 / 1.481e-4 | 4.320e-4 / 1.524e-4 |
| Quartz original 20261208 | 2.0755e-3 / 1.367e-4 | 2.0165e-3 / 1.303e-4 | 2.0268e-3 / 1.311e-4 |
| Quartz independent 20261213 | 2.0716e-3 / 1.372e-4 | 2.0081e-3 / 1.304e-4 | 2.0101e-3 / 1.309e-4 |

Independent Water base: 250k steps from scratch, seed 20261214, TEST
`4.5392e-4 / 1.6056e-4`; A/B/C 50k continuations reuse the exact recipe.
Endpoint differences among A/B/C are small (sub-percent to ~2%), while
long-time physical differences are large — central to RQ1.

## RQ1 — Is accurate local state prediction sufficient for long-time physics?

**Answer: No (supported).** Endpoint accuracy alone does not determine
long-time transport, kinetic partition, or stability.

| evidence | result |
|---|---|
| Original Water 0.5 ns VAL0/VAL600 | A endpoint within ~5% of B/C, but A block D `0.072–0.078 Å²/ps`, internal KE `2.93–2.96 eV`, O–O RDF `0.089–0.093`; B/C block D `0.178–0.202` (C VAL0 `0.202`), internal KE `2.44–2.49`, O–O RDF `0.014–0.019`. |
| Independent Water 0.5 ns | B endpoint best (`4.200e-4`), but endpoint spread A/C `4.251–4.320e-4` is small; long-time B block D `0.115–0.116`, O–O RDF `0.055–0.065`, internal KE `2.72–2.75 eV`; A/C collapse to D `0.014–0.031`, O–O RDF `0.174–0.217`, internal KE `3.19–3.27`. |
| Quartz 1 ns | A endpoint only ~3–6% worse than B/C while across eight states A Si–O RDF is `0.121–0.228` (orig) / `0.110–0.172` (ind) vs B `0.042–0.155` / `0.077–0.129`; B>A Si–O on 7/8 states both seeds. |
| Long Water 2.5 ns partial | B VAL0/VAL600 stable through `1.5 ns` (B VAL0/VAL600 diagnostics T mean `300.0/299.5 K`); C VAL0 develops topology breakdown (first sustained exchange `865 ps`, 34 O–O pairs `<2 Å`, T spike to `1074 K` by `1.5 ns`). Full completion tracked in `results/round7_water_2p5ns/`. |

**Interpretation:** local endpoint error is necessary but not sufficient. A
model can have near-optimal one-step RMSE and still produce wrong water
diffusion, kinetic partition, and structure. This motivates collective/
long-time verification and is why physical diagnostics (RDF, MSD, VACF,
VDOS, KE partition, topology events) are required alongside endpoint RMSE.

## RQ2 — Do periodic spectral collective relations improve long-time fidelity?

**Answer: Supported for adding the spectral collective context (B vs A),
with magnitude/NVE caveats; partially supported across seeds.**

| evidence | result |
|---|---|
| Original Water 0.5 ns | B vs A: block D `0.178–0.202` vs `0.072–0.078`; O–O RDF `0.015–0.019` vs `0.089–0.093`; internal KE `2.44–2.49` vs `2.93–2.96`; VDOS overlap B `0.987–0.993` vs A `0.922–0.955`. |
| Independent Water 0.5 ns | B vs A/C: block D `0.115–0.116` vs `0.014–0.031`; O–O RDF `0.055–0.065` vs `0.174–0.217`; internal KE `2.72–2.75` vs `3.19–3.27`; VDOS H/O B `0.956–0.971` vs A/C `0.870–0.909`. |
| Quartz 1 ns both seeds (8 states) | B vs A Si–O RDF mean `0.090/0.108` vs `0.179/0.132`; paired B−A Si–O better on 7/8 states both seeds. C also lowers Si–O vs A on 7/8 both seeds (`0.065/0.107`) but C>A mean RDF is mixed on the independent seed (O–O/Si–Si trade-off); B>C not uniform. |
| Causal controls | `spectral_current` C removes future-phase advantage; `EFFICIENCY_ROUND7.md`: spectral module +8,026 parameters (`+0.34%`), step overhead `+5.4%` Water / `+8.9%` Quartz, physical throughput `1.40 ns/h` Water, `8.60 ns/h` Quartz (L40S, matched protocol). |
| Magnitude caveat | B absolute Water D is `0.178–0.202` (original seed; source 192-atom MD `~0.1845`) but `0.115–0.116` on independent seed — relative ranking reproduces, absolute magnitude is training-seed dependent. |
| NVE caveat | NVT PE distributions match reference for B/C (Water B `-28.165/-28.063 eV` vs ref `-28.176 eV`), but 10 ps NVE drift is large: Water B `+0.212/+0.116 eV/ps`, C `-0.354/-0.418`; this is not a conservative force field. |
| Reference caveat | Water angle `107.8°` vs official `109.9°`; Quartz reference is candidate PPPM-BKS, not exact truncated Coulomb. Energy matching is to candidate reference. |

**Interpretation:** the spectral collective module has a genuine, large
long-time effect over the local-only continuation A on both NVT physics and
independent training seeds. The claim is bounded to the current candidate
reference potentials and NVT protocol; NVE conservation is not solved.

## RQ3 — What independent value does predicting future collective relations add over current-state relations?

**Answer: Not established as a general advantage; partially supported only
as a state/seed-dependent robustness difference.**

Evidence:
- **Water original**: C endpoint was marginally best on TEST
  (`4.230e-4` vs B `4.259e-4`), but the original C VAL600 0.5 ns realization
  develops an H-transfer cascade at `309.5 ps`; C VAL0 was initially
  competitive with B (`block D 0.202`). A separate 2.5 ns restart realization
  from C VAL600 remains exchange-free through 1.5 ns, while C VAL0 breaks
  down (`865 ps` first sustained exchange); B VAL0/VAL600 remain stable
  through 1.5 ns. Rollout outcomes are sensitive to early FP32 differences
  (see `METHODS_NMI.md` §10), so state-specific rare events must be reported
  per realization.
- **Water independent seed**: B is best on endpoint and long-time
  (block D `0.115–0.116` vs C `0.019–0.031`); here B > C is consistent on
  both endpoint and physics. C endpoint is worst.
- **Quartz B/C 8-state both seeds** (`QUARTZ_FORMAL_STATS.md`): no consistent
  average B>C accuracy ordering. Original seed C has lower typical Si–O RDF
  (`mean 0.0645` vs B `0.0904`; B−C paired mean `+0.0259 Å`, B better only
  `1/8` states), but C has distorted VAL150 (`Si–O 0.188`, rotation `26.7°`,
  MSD `0.377 Å²`) and marginal VAL750; B is structurally stable on all
  eight original states. Independent seed: B/C comparable; Si–O paired mean
  `+0.0004 Å` (B better `4/8`), B rdf_mean `0.0941` vs C `0.1018`, both stable.
  Pooled 16 paired states: Si–O B−C `+0.0132 Å`, B better `5/16`; rotation
  `-0.97°`, B better `10/16`; internal MSD `-0.008 Å²`, B better `9/16`.
  Worst-case: C has larger max Si–O (`0.188` vs B `0.155`) and max rotation
  (`26.7°` vs `12.2°`) on original seed.
- **Full Quartz A/B/C eight-state:** B reduces Si–O vs A on 7/8 states on
  both seeds (`mean Si–O 0.090/0.108` vs A `0.179/0.132`); C also reduces
  Si–O vs A on 7/8 both seeds (`0.065/0.107`) but C−A `rdf_mean` is not
  consistently better on the independent seed. A has an independent-seed
  VAL150 distortion (rotation 27.5°, MSD 0.407 Å²); all 1 ns runs stay finite.
- **What C changes**: only spectral phases/velocity input (`spectral_current`
  vs `spectral_future`); local relation encoder remains `predicted_future`
  in both (`METHODS_NMI.md` §6). So the comparison isolates the *spectral
  future vs current* condition.

**Interpretation:** B is the robust default checkpoint; C has state-specific
failures and no reproducible accuracy edge. The independent contribution of
future spectral conditioning is **not** demonstrated as uniformly better
than current-state conditioning; report B-vs-C as state/training-seed
dependent, with preliminary worst-case robustness evidence for B (16 paired
Quartz states, not a fully powered robustness proof).

## RQ4 — Can multiscale relation modeling generalize across system sizes?

**Answer: Unverified for long-time size transfer; short zero-shot tests are
numerically stable but the frozen spectral module is not size-invariant.**

### Mathematical/implementation audit (`SIZE_GENERALIZATION_AUDIT.md`)

- Reciprocal cutoff is defined relative to the current cell:
  `0 < |k| <= 2 k_min(cell)`. For Water 12.4172 Å cubic, primitive
  `k_min=0.5060`, `k_max=1.0120 Å⁻¹`, 32 modes; 2×2×2 supercell
  `k_min=0.2530`, `k_max=0.5060 Å⁻¹`, still 32 modes. Quartz primitive
  `0.3875–0.7750 Å⁻¹`, 18 modes; supercell `0.1937–0.3875 Å⁻¹`, still 18.
  Physical `k_max` ratio is exactly `0.500`; physical wavelength coverage
  doubles and mode density per volume drops 8×.
- `max_index=4` is exact for these primitive/supercell geometries (needs 2),
  but is a fixed implementation cap rather than a physical cutoff.
- Fourier aggregation uses per-graph mass weights and divides reconstruction
  by mode count `K` (not N/cell volume). Under exact 2×2×2 tiling of a
  primitive structure, primitive modes map to even supercell indices; the
  supercell shell keeps only primitive `|n|=1` (supercell `|n|=2`) and drops
  primitive `|n|=2`, while odd supercell modes cancel. Measured relative
  residual change from primitive to tiled supercell: Water scalar/vector
  `0.875/0.931`, Quartz `0.937/0.961`.
- Batch isolation and unequal-batch fallback agree with individual-graph
  evaluation to `~1e-15`; periodic neighbor-list local graphs are tiling
  consistent (edge ratio `8.0`, max per-atom neighbor count difference 0,
  max neighbor distance difference `<1e-14 Å` for 6/4.5 Å cutoff).
- Parameters unchanged (`2,365,642` B/C; spectral module `8,026` = 0.34%).

### Independent supercell Reference MD and zero-shot tests

- Independently equilibrated 2×2×2 cells in LAMMPS with the candidate
  references: Water 1536 atoms (20 ps NVT equilibration + 1 ps high-freq +
  0.5 ns production), Quartz 1296 atoms (20 ps NVT + 6 ps high-freq +
  0.2 ns production). Temperature/velocity checks: Water 300.0 K, O/H
  velocity std / Maxwell `1.000/0.998`; Quartz 300.3 K, Si/O `1.001/0.999`.
- Water size-matched reference diffusion (1536 atoms, 5×100 ps blocks):
  **`D = 0.2249 ± 0.0163 Å²/ps`**, vs 192-atom source MD `~0.1845 Å²/ps`;
  the finite-size shift confirms the requirement to use a size-matched
  reference, not the 192-atom value.
- **Reference-mismatch caveat:** supercell single-step targets come from the
  candidate reference potentials (Water flexible SPC candidate with the
  unresolved angle difference; Quartz candidate PPPM-BKS, not the exact
  truncated-Coulomb scheme). The larger supercell target RMSE therefore mixes
  candidate-potential mismatch with any size effect and cannot isolate a pure
  size-generalization error; the mathematical cutoff audit above is
  independent of this caveat.
- Single-step zero-shot on 50 reference transitions per system:
  Water A/B/C position RMSE `0.00774/0.00776/0.00774 Å`, velocity RMSE
  `0.01290/0.01290/0.01290 Å/fs` (reference disp/vel RMS `0.0572 Å`,
  `0.0165 Å/fs`); Quartz A/B/C `0.02119/0.02135/0.02133 Å`,
  `0.00383/0.00384/0.00383 Å/fs` (reference `0.0719 Å`, `0.0051 Å/fs`).
- Short zero-shot rollouts (`200` steps: 1 ps Water, 6 ps Quartz) from the
  independently equilibrated states:
  Water all models stable (T `297–301 K`, max COM speed `<5e-9 Å/fs`, O–O/O–H
  RDF RMSE `0.022–0.028/0.016–0.019`, internal KE `18.8–20.3 eV`, bond
  `1.033–1.034 Å`, angle `109.1°`). Quartz all stable (T `301–304 K`,
  min Si–O `1.46–1.50 Å`, Si nearest O `1.564–1.566 Å`, Si MSD `0.033–0.043
  Å²`); Quartz Si–O RDF RMSE versus the 200 ps supercell reference is
  `0.73–0.84` because the reference peak is thermally broadened (`g 22.3`
  vs short-rollout peak `25.6–26.7` at the same `1.575 Å`), not because of
  peak shift or collapse.
- Computational cost: Water 1536 atoms `0.195–0.199 s/step`; Quartz 1296
  atoms `0.203–0.207 s/step` (shared GPU, model step); vertex/graph cost
  scales roughly linearly in edges/atoms; spectral module phase matrix
  `[G, 2K, N]` remains `O(N)` with constant K at fixed mode set.

**Interpretation:** local short-time propagation is numerically stable on
the 2×2×2 cells and velocity/kinetic statistics remain physical, but the
audit proves the spectral collective representation changes physical cutoff
and mode coverage with cell size. Therefore true size generalization for
long-time dynamics is **not established**; 1 ps/6 ps stability is only a
necessary sanity check. No architecture change or retraining was performed
to rescue supercell behavior (frozen-model validation only).

## Retracted / invalid results (do not cite)

1. Old Water Reference MD with `timestep 0.0005` under `units real`
   (actual 0.0005 fs): all old Water short/100 ps/spc109/long outputs are in
   `reference_md/bad_units/` and invalid.
2. Old Round-7 NVT energy table comparing Water kcal/mol with eV reference:
   retracted; use `ENERGY_ANALYSIS_V2.md` (Water ÷23.060548 to eV).
3. Old C VAL0 “failure” from CSVR–COM artifact: retracted as a protocol
   artifact (the newer 2.5 ns C VAL0 failure at `865 ps` is a real separate
   topology collapse with O–O `<2 Å` and must not be conflated with it).
4. Old Quartz crystal-collapse and structure-factor (`S_Si`) claims:
   retracted; do not use `S_Si`/collapse language for Quartz conclusions.
5. Old statement that C VAL600 is a uniquely deterministic 309.5 ps failure:
   the 0.5 ns realization fails at 309.5 ps, but a separate 2.5 ns restart
   realization is exchange-free through 1.5 ns; report as rare-event
   realization sensitivity rather than a deterministic property.
6. Any claim that Quartz PPPM-BKS is the official truncated-Coulomb
   reference, or that Water angle mismatch is resolved: not supported.

## Open items before NMI submission

- Complete the 4 in-progress Water B/C VAL0/VAL600 2.5 ns continuations and
  run full/event/normal-state analysis; then VAL300/VAL900 and second
  thermostat-seed matrices per priority.
- Complete the 8 in-progress Quartz B/C 15 ns pairs (original + independent
  seeds, VAL300/VAL600) and add formal statistics/event analysis.
- Finalize Quartz A/B/C 8-state table once the 12 remaining A 1 ns runs are
  analyzed (`ROUND7_QUARTZ_ABC_8STATE`); do not rerun B/C 1 ns matrices.
- Keep Reference MD ambiguity explicit: Water angle mismatch; Quartz
  truncated Coulomb unresolved; candidate vs official Reference MD
  distinction in every Methods/Results mention.
- Re-check registry/report consistency (`FORMAL_EXPERIMENTS.md`,
  `ROUND7_REPORT.md`, `RESEARCH_STATUS_V2.md`, `RESEARCH_DECISION.md`) when
  long runs complete, rebuild snapshot checksums, commit and push.
