# PAPER_EVIDENCE — NMI submission evidence map (RQ1–RQ4)

Project: DSRT-C v2 Spectrum-Future for data-efficient neural molecular
dynamics on official TrajCast Water and Quartz data.
Frozen architecture/loss/hyperparameters/checkpoints; no method search in
Rounds 7–10. Target: complete NMI draft before Spring Festival 2027.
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
| `QUARTZ_ABC_8STATE.md/.json` | Quartz A/B/C 8-state 1 ns both seeds |
| `ROUND8_WATER_2P5NS.md/.json`, `results/round7_water_2p5ns/` | completed B/C VAL0/VAL600 2.5 ns matched runs (resumed from verified 300k states), full + normal-state statistics |
| `ROUND9_WATER_IND_2P5NS.md/.json`, `results/round9_water_ind_2p5ns/` | independent-seed Water B/C VAL0/VAL600 matched 2.5 ns extension (two 1.25 ns segments, boundary QC exact) |
| `ROUND8_QUARTZ_15NS.md/.json`, `results/round7_quartz_15ns/` | B/C VAL300/VAL600 15 ns paired runs both seeds, complete 8/8 |
| `ENERGY_ANALYSIS_V2.md/.json`, `NVE_ENERGY_DRIFT.md/.json` | unit-corrected NVT energy distributions and NVE drift |
| `REFERENCE_MD_POTENTIAL.md`, `reference_md/` | corrected Water reference and candidate Quartz reference |
| `SIZE_GENERALIZATION_AUDIT.md/.json` | mathematical/implementation audit of spectral module under supercells |
| `SIZE_GENERALIZATION_RESULTS.md`, `size_generalization/` | independently equilibrated 2×2×2 references, single-step and short rollouts |
| `SUPERCELL_EVALUATION_AUDIT.md`, `QUARTZ_RDF_REFERENCE_AUDIT.md` | label-semantics fix, original-size candidate Reference controls, PBC MSD fix, RDF reference provenance/controls |
| `SPECTRAL_SCALE_VALIDATION.md`, `configs/spectral_fixed_physical.json` | training-free scale-consistent spectral operator: math/tiling tests, full TEST equivalence, supercell short/medium rollouts, collective wavevector dynamics and cost |
| `WATER_TWO_SEED_SYNTHESIS.md`, `MEDIUM_ROLLOUT_RESULTS.md`, `COLLECTIVE_WAVEVECTOR_RESULTS.md` | two-seed Water synthesis and Round-9 medium/collective results |
| `ROUND10_WATER_SUPER_500PS.md/.json` | 1536-atom Water supercell matched 500 ps A/orig_B/fixed_B rollouts, RDF/KE/MSD-D/VACF/events/collective/cost |
| `ROUND10_COLLECTIVE_DYNAMICS.md/.json` | shell/direction-resolved collective F/CL/CT/spectrum, block & reference-window fluctuations, Quartz connected density |
| `ROUND10_TRAINING_SEED_REPORT.md/.json` | original vs independent B checkpoint validation curves, VAL single-step/motion decomposition and 50 ps NVT stage diagnostics |
| `ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md` | comparability audit and reuse decision for historical matched Full vs Current-Only local ablation |
| `ROUND10_QUARTZ_FINAL.md` | corrected Quartz 15 ns pairings, MSD/Reference caveat, provenance and truncation limitation |
| `ROUND10_EFFICIENCY.md` | fixed operator mode growth, residual strength, forward/full-step cost and O(NK) complexity |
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
| Water 2.5 ns completed | B VAL0/VAL600 stable full 2.5 ns (no H exchange; O–O RDF `0.0136/0.0158`; block D `0.194 ± 0.026 / 0.179 ± 0.025 Å²/ps`; KE partition `2.44/2.45/2.46 eV`; T `300.6 K`). C VAL0 fails at `864.8 ps` (max 128 exchanges; full T mean `476 K`, max `1856 K`; O–O RDF `0.233`, block D `4.36`), but its pre-failure normal state (20–800 ps) is reference-like (`O–O RDF 0.0153`, block D `0.204 ± 0.033`, KE equal). C VAL600 is stable in this realization (`T 298.5 K`, `O–O RDF 0.0128`, block D `0.189 ± 0.029`). |

| Training-seed stage diagnostics | Original/independent B VAL best losses `9.57e-5/9.20e-5` and single-step pos `4.29e-4/4.24e-4 Å` are nearly identical; original retains larger spectral relative residual `0.0183` vs `0.0072` and slightly higher refinement gain `0.767/0.773` vs `0.737/0.755`. Matched 50 ps NVT best: original block D `0.194±0.045`, O–O RDF `0.023`, internal KE `2.55 eV`; independent `0.135±0.088`, `0.072`, `2.76 eV`, directionally matching the 2.5 ns seed difference. One-step KE biases are <0.003 eV and do not explain the long-time internal-KE gap. |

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
| Water 2.5 ns | B stable on both VAL0/VAL600 with block D `0.194/0.179` close to the corrected 192-atom NVT reference `0.1895 ± 0.0291`; C VAL0 fails at 864.8 ps, C VAL600 stable in this realization (`0.189`). |
| Independent Water 2.5 ns complete | B vs C: block D `0.102–0.113` vs `0.012–0.021 Å²/ps`; O–O RDF `0.061–0.071` vs `0.193–0.242`; internal KE `2.75–2.77` vs `3.23–3.33 eV`; VDOS H/O `0.949–0.969` vs `0.858–0.903`; no H events. B relative gain persists, absolute D still ~39–45% below official `0.1845`. |
| Causal controls | `spectral_current` C removes future-phase advantage; `EFFICIENCY_ROUND7.md`: spectral module +8,026 parameters (`+0.34%`), step overhead `+5.4%` Water / `+8.9%` Quartz, physical throughput `1.40 ns/h` Water, `8.60 ns/h` Quartz (L40S, matched protocol). |
| Magnitude caveat | B absolute Water D is `0.178–0.202` on original seed (2.5 ns B `0.194/0.179`; corrected 192-atom NVT reference `0.1895 ± 0.0291`) but `0.115–0.116` on independent 0.5 ns screens (~37% below official source MD `0.1845`, ~39% below corrected NVT reference). Relative ranking reproduces; absolute magnitude is training-seed dependent and NOT matched. |
| Local relation ablation (matched 250k Full vs Current-Only) | Full pos/vel `4.506e-4/1.602e-4`, Current-Only `4.724e-4/1.768e-4`; refinement gain `77.0/77.0%` vs `74.4/71.8%`; 0.5 ns val600 block D `0.1454` vs `0.1069±0.0179`; O–O RDF `0.0326` vs `0.0541`. Removing local predicted-future conditioning degrades long-time RDF/transport. |
| Supercell collective dynamics 500 ps | Water fixed_B has lowest shell-averaged F/CL/CT/spectrum error vs 1536-atom Reference MD: F `0.036` vs orig_B `0.083`/A `0.104`; CL `0.014` vs `0.017/0.046`; CT `0.011` vs `0.039/0.102`; spectrum `0.005` vs `0.008/0.009`; fixed_B lower in all four shells. Reference 50 ps-window natural F fluctuation is `0.027`. |

| NVE caveat | NVT PE distributions match reference for B/C (Water B `-28.165/-28.063 eV` vs ref `-28.176 eV`), but 10 ps NVE drift is large: Water B `+0.212/+0.116 eV/ps`, C `-0.354/-0.418`; this is not a conservative force field. |
| Reference caveat | Water angle `107.7°` vs official `109.9°`; Quartz reference is candidate PPPM-BKS, not exact truncated Coulomb. Energy matching is to candidate reference. |

**Interpretation:** the spectral collective module has a genuine, large
long-time effect over the local-only continuation A on both NVT physics and
independent training seeds. The claim is bounded to the current candidate
reference potentials and NVT protocol; NVE conservation is not solved.

## RQ3 — What independent value does predicting future collective relations add over current-state relations?

**Answer: Not established as a general advantage; partially supported only
as a state/seed-dependent robustness difference.**

Evidence:
- **Water original completed 2.5 ns**: B VAL0/VAL600 are stable for the full
  2.5 ns (no exchange; block D `0.194/0.179`, O–O RDF `0.014/0.016`,
  KE near equal); C VAL0 has a genuine topology collapse starting at
  `864.8 ps` (normal-state 20–800 ps block D `0.204`, full D `4.36`, full
  T mean `476 K`). C VAL600 is stable in this 2.5 ns realization
  (`T 298.5 K`, O–O RDF `0.0128`, block D `0.189`), whereas a separate 0.5 ns
  realization from the same initial state/seed/protocol failed via an
  H-transfer cascade at `309.5 ps`. Rollout outcomes are realization-sensitive
  under GPU FP32 nondeterminism (`METHODS_NMI.md` §10); report both
  realizations, not a single deterministic event.
- **Water independent seed**: B is best on endpoint and long-time
  (0.5 ns block D `0.115–0.116` vs C `0.019–0.031`); the matched 2.5 ns
  extension confirms B > C persists (`0.102–0.113` vs `0.012–0.021`,
  O–O RDF `0.061–0.071` vs `0.193–0.242`, internal KE `2.75–2.77` vs
  `3.23–3.33 eV`, no H events), while B absolute D remains below reference
  (~39–45% below official `0.1845`). C endpoint is worst.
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
- **Quartz B/C 15 ns final (corrected protocol, 8/8):** all runs 500,001
  frames / 15.000 ns, min neighbor persistence 1.000. Original seed:
  Si–O RDF B `0.053/0.094`, C `0.041/0.033`; rotation B `13.3/11.6°`,
  C `13.9/10.1°`; internal MSD B `0.146/0.036`, C `0.149/0.032 Å²`.
  Independent seed: Si–O B `0.104/0.110`, C `0.060/0.073`; rotation
  B `13.0/25.5°`, C `23.6/28.3°`; MSD B `0.129/0.316`, C `0.363/0.297 Å²`.
  **C has lower Si–O RDF error than B in all four 15 ns pairings**; B/C
  trade off rotation/internal-MSD (independent B lower mean internal MSD
  `0.222` vs C `0.330 Å²`, but not therefore closer to Reference MD). All
  original/independent B/C preserve crystal nearest-neighbor structure
  (persistence 1.000); no uniform B>C ordering, original C is stable on these
  corrected runs.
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
dependent. B was more robust in the original-seed 1 ns eight-state matrix and
original-seed 15 ns runs, but independent-seed 15 ns B/C are mixed (C lower
Si–O RDF and slightly lower VAL600 MSD; B lower rotation); no general B
robustness claim is made.

## RQ4 — Can multiscale relation modeling generalize across system sizes?

**Answer: The frozen relative-cutoff spectral operator is mathematically not
size-invariant and catastrophically fails in the independently equilibrated
1536-atom Water supercell over 500 ps. The training-free
`spectral_fixed_physical` operator restores training-cell equivalence,
exact tiling consistency and stable 500 ps supercell physics, while retaining
residual quantitative deviations (higher diffusion, lower internal KE). It is
recommended as the final operator definition, with the 2.5 ns supercell
extension still running and long-time size-transfer claims bounded to the
available 500 ps result.**

### Mathematical/implementation audit (`SIZE_GENERALIZATION_AUDIT.md`)

- Relative cutoff `|k| <= 2 k_min(current cell)`: Water primitive
  `k_min=0.5060`, `k_max=1.0120 Å⁻¹`, 32 modes; 2×2×2 supercell
  `k_max=0.5060`, still 32 modes. Quartz primitive `0.3875–0.7750`, 18 modes;
  supercell `0.1937–0.3875`, still 18. Physical `k_max` halves and mode
  density per volume drops 8×.
- `spectral_fixed_physical` explicit config (`configs/spectral_fixed_physical.json`):
  Water cutoff `1.012013 Å⁻¹`, `K_train=32`, 2×2×2 modes `256`; Quartz
  cutoff `0.774956 Å⁻¹`, `K_train=18`, modes `142`; no new parameters/layers.
- Training-cell module outputs agree `<1e-12`; complete TEST max diff
  `2.4e-7 Å / 7.1e-8 Å/fs`, endpoint metrics unchanged; exact tiling residual
  `<1e-8` and full-model `<1e-5`; 7/7 mathematical tests, 2/2 label tests,
  17/17 physics regressions.

### Supercell evaluation audit (`SUPERCELL_EVALUATION_AUDIT.md`)

- Label contract fixed: `displacements=q(t+h)-q(t)`,
  `update_velocities=absolute v(t+h)`; old velocity RMSEs retracted.
  Corrected single-step Water `0.00773–0.00776 Å / 0.00263–0.00264 Å/fs`;
  Quartz `0.02119–0.02135 Å / 0.00119–0.00121 Å/fs`.
- Original-size candidate-potential controls show only ~5.6% Water / ~0.6%
  Quartz size effect; earlier large gap vs in-distribution endpoints is mostly
  candidate-potential mismatch.
- Quartz MSD PBC fixed; legacy Quartz RDF verified as official TEST snapshot
  RDF, candidate PPPM-BKS control separate (`QUARTZ_RDF_REFERENCE_AUDIT.md`).

### Matched 1536-atom Water supercell 500 ps (`ROUND10_WATER_SUPER_500PS.md`)

Same equilibrated initial state, Water `round6-com-v1` protocol, seed 42;
reference is length-matched 1536-atom Reference MD, not 192-atom diffusion.

| config | T (K) | O–O/O–H/H–H RDF RMSE | KE trans/rot/int (eV) | block D ± std (Å²/ps) | H events | bond/angle |
|---|---:|---|---:|---|---:|---|
| Reference MD | 300.20±6.24 | 0.0109/0.0066/0.0065 | 19.91/19.88/19.63 | 0.2259±0.0164 | none | 1.031 Å / 107.7° |
| A | 420.45±61.87 | 0.578/0.266/0.723 | 55.80/14.44/13.64 | 4.666±1.620 | first 43.0 ps (max 1019) | 9.37 Å / 91.7° |
| orig_B | 316.18±39.96 | 0.091/0.059/0.106 | 26.28/20.10/16.07 | 1.018±1.357 | first 408.8 ps (max 832) | 2.04 Å / 106.7° |
| fixed_B | 300.12±6.35 | 0.033/0.021/0.107 | 20.77/20.13/18.43 | 0.284±0.020 | none | 1.034 Å / 109.2° |

- A and B-relative suffer catastrophic collapse/overlap in the 1536-atom cell,
  while fixed_B remains stable for 500 ps with no topology events.
- 500 ps collective dynamics: fixed_B F RMSE `0.036` vs orig_B `0.083`/A
  `0.104`, CL `0.014` vs `0.017/0.046`, CT `0.011` vs `0.039/0.102`,
  spectrum `0.005` vs `0.008/0.009`; fixed_B lower than orig_B/A in all four
  reciprocal shells; reference 50 ps-window natural F std `0.027`.
- Remaining fixed_B deviations: block D `0.284` is 26% above Reference MD
  `0.226`; internal KE `18.43` is 1.20 eV below `19.63` with translation
  `0.86 eV` high; H–H RDF RMSE `0.107` remains.
- Cost: modes 32→256 (8×); benchmark forward median fixed_B `77.5 ms` vs
  orig_B `97.3 ms` (shared-GPU noisy); peak allocation unchanged ~1.12 GB;
  full-step log timing fixed_B `0.108 s` vs orig_B `0.120 s`/A `0.141 s`
  (noisy). Theoretical Fourier work is O(NK)/O(NKC), not linearly scaling
  because K grows with cell volume at fixed cutoff; constant parameter count or
  two-size timing is not a linear-scaling proof (`ROUND10_EFFICIENCY.md`).
- **Running/not yet complete:** fixed_B 2.5 ns supercell extension and a
  second independent initial state (Reference MD frame 250 ps, 500 ps
  fixed_B) were launched after the 500 ps benefit was confirmed; they are
  labeled running and not claimed as completed results.

### Contribution judgment

- Supported: training-cell exact compatibility, exact periodic tiling
  consistency, stable 500 ps 1536-atom Water supercell physics with fixed_B
  where A and orig_B collapse; Water 50 ps medium improvement; no new
  parameters/layers; Quartz mixed at 100 ps.
- Supported but bounded: fixed_B absolute D and kinetic partition still
  deviate from Reference MD; 2.5 ns supercell extension not complete.
  Recommend adopting `spectral_fixed_physical` as the final spectral operator
  definition, while reporting the residual quantitative gaps and not claiming
  universal long-time/general-size transfer beyond the tested 500 ps result.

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
7. Old supercell single-step velocity RMSEs computed with the wrong
   `update_velocities=v1-v0` labels (Water ~0.0129, Quartz ~0.0038 Å/fs) are
   retracted; corrected values are Water `0.00263–0.00264`, Quartz
   `0.00119–0.00121 Å/fs` (old files in `legacy_wrong_velocity_labels/`).
8. Description of legacy `results/quartz_reference_rdf.json` as a candidate
   PPPM-BKS MD RDF was a mislabel; it is the official TEST snapshot RDF.

## Open items before NMI submission

- Water B/C VAL0/VAL600 2.5 ns and full/normal-state analysis are complete;
  complete VAL300/VAL900 and second thermostat-seed matrix (staged; use same
  unified protocol) and add to formal statistics.
- Quartz B/C VAL300/VAL600 15 ns paired matrix is complete (8/8) and
  summarized in `ROUND8_QUARTZ_15NS.md/.json`; original C is structurally
  persistent on these corrected runs.
- Independent Water B/C VAL0/VAL600 matched 2.5 ns runs are complete with
  exact boundary/state QC (`ROUND9_WATER_IND_2P5NS.md/.json`). B>A/C relative
  gains persist through 2.5 ns, but B absolute D remains ~39–45% below
  official `0.1845` and ~40–46% below corrected NVT `0.1895±0.0291`; do not
  describe B as absolute-reference-consistent.
- Round-10 fixed-operator 2.5 ns supercell extension and independent initial
  state are running; Water B/C VAL300/VAL900 2.5 ns controls are running/
  partial. Do not merge them into completed statistics until finished.
- Quartz A/B/C eight-state 1 ns is finalized (`QUARTZ_ABC_8STATE.md`); do
  not rerun B/C 1 ns matrices.
- Keep Reference MD ambiguity explicit: Water angle mismatch; Quartz
  truncated Coulomb unresolved; candidate vs official Reference MD
  distinction in every Methods/Results mention.
- Re-check registry/report consistency (`FORMAL_EXPERIMENTS.md`,
  `ROUND7_REPORT.md`, `RESEARCH_STATUS_V2.md`, `RESEARCH_DECISION.md`) when
  long runs complete, rebuild snapshot checksums, commit and push.
