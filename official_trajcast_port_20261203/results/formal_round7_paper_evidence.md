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
  No uniform B>C ordering; original C is stable on these corrected runs.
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

**Answer: Unverified for long-time size transfer. The frozen relative-cutoff
spectral operator is mathematically NOT size-invariant. A training-free
fixed-physical operator fixes the mathematical scale consistency and improves
Water medium-time physics, while Quartz medium collective dynamics remain
mixed. No long-time diffusion conclusion is drawn from 50 ps Water or 1/6 ps
rollouts.**

### Mathematical/implementation audit (`SIZE_GENERALIZATION_AUDIT.md`)

- Frozen relative cutoff `0 < |k| <= 2 k_min(current cell)`: Water primitive
  `k_min=0.5060`, `k_max=1.0120 Å⁻¹`, 32 modes; 2×2×2 supercell
  `k_min=0.2530`, `k_max=0.5060 Å⁻¹`, still 32 modes. Quartz primitive
  `0.3875–0.7750 Å⁻¹`, 18 modes; supercell `0.1937–0.3875 Å⁻¹`, still 18.
  Physical `k_max` ratio is exactly 0.5; mode density per volume drops 8×.
- Batch isolation/unequal-size fallback agree to `~1e-15`; periodic neighbor
  graphs are tiling-consistent. Parameters unchanged (`2,365,642` B/C;
  spectral module 8,026 = 0.34%).
- Exact tiling test: relative operator changes spectral residual between
  primitive and 2×2×2 tiled cell (Water scalar/vector relative change
  0.875/0.931, Quartz 0.937/0.961).

### Corrected supercell evaluation (`SUPERCELL_EVALUATION_AUDIT.md`)

- **Label bug fixed:** `update_velocities` is absolute `v(t+h)`, not
  `v(t+h)-v(t)`; old supercell velocity RMSEs are retracted. Numerical tests
  against raw continuous Reference MD frames and `AtomicGraphDataset` pass.
- **Potential mismatch separated from size effect:** original-size candidate
  Reference MD single-step samples built with the identical potential/label/
  analysis pipeline. Corrected supercell vs original-size candidate-reference
  position RMSE ratio: Water `1.056` (A/origB/fixedB), Quartz `1.006–1.007`;
  size expands single-step error by only ~5.6% Water / ~0.6% Quartz against
  the matched candidate potential. The larger gap versus in-distribution
  official endpoints is mainly reference-potential mismatch.
- **Quartz RDF reference verified:** legacy `quartz_reference_rdf.json` is the
  official TEST snapshot RDF (not candidate PPPM-BKS MD). Candidate PPPM-BKS
  MD control is regenerated; all 48 1 ns trajectories rescored against both
  (`QUARTZ_RDF_REFERENCE_AUDIT.md`).
- Quartz supercell MSD now unwraps PBC-continuous coordinates; multi-boundary
  wrap regression test passes (physics suite 17/17).

### `spectral_fixed_physical` candidate (`SPECTRAL_SCALE_VALIDATION.md`)

Explicit config values (`configs/spectral_fixed_physical.json`), reused B/C
weights, no new layers: Water cutoff `1.012013 Å⁻¹` = 2×k_min(training cell),
`K_train=32`, supercell modes `256`; Quartz cutoff `0.774956 Å⁻¹`,
`K_train=18`, supercell modes `142`. Safe integer enumeration
`|n_i| <= cutoff||a_i||/(2π)` (no fixed max_index), cache keys include operator
and cutoff, mass-normalized Fourier aggregation unchanged, reconstruction
divides by `K_train`.

Verification:
- training-cell module output identical `<1e-12`; full model on complete
  official TEST (1000 frames × B/C × both systems) max |Δpos| `2.4e-7 Å`,
  max |Δvel| `7.1e-8 Å/fs`, endpoint RMSE unchanged to 6 digits;
- exact 2×2×2 tiling: primitive modes map to even supercell indices, extra
  odd modes cancel, spectral residual equal `<1e-8`, full-model + neighbor
  graph outputs equal `<1e-5`; rotation/translation/periodic/batch tests pass
  (`code/test_spectral_fixed_physical.py`, 7/7);
- supercell single-step errors essentially unchanged: Water fixed_B
  `0.00775/0.00264` vs orig_B `0.00776/0.00264`; Quartz fixed_B
  `0.02133/0.00120` vs orig_B `0.02135/0.00121`.

Short (1 ps Water / 6 ps Quartz) rollouts:
- Water fixed_B vs orig_B: RDF `0.026/0.016/0.103` vs `0.028/0.017/0.106`;
  internal KE `19.25` vs `19.31 eV` (ref partition ~19.63); MSD(1 ps)
  `1.76` vs `1.94 Å²` (reference 2.06).
- Quartz fixed_B vs orig_B: Si–O RDF `0.739` vs `0.820`; Si MSD `0.039` vs
  `0.043 Å²` (ref 0.032); both stable, no peak shift/collapse.

Medium (Water 50 ps, Quartz 100 ps; no long-diffusion claim):
- Water fixed_B improves over orig_B in O–O RDF `0.033` vs `0.056`,
  kinetic partition `20.89/20.17/18.59` vs `21.63/20.61/17.10 eV`
  (reference ~`19.91/19.88/19.63`), MSD(50 ps) `79.3` vs `112.1 Å²`, and
  shared-k collective wavevector correlation error `0.026` vs `0.045`; A has
  wrong partition (`18.71/18.78/22.38`).
- Quartz fixed_B vs orig_B: Si–O RDF `0.859` vs `1.009` (A `0.747`) but
  collective wavevector correlation error `0.158` vs `0.027` and Si MSD
  `0.086` vs `0.059 Å²`; mixed.
- Cost: no new parameters; GPU peak allocation ~1.1 GB Water / ~0.34 GB
  Quartz including local graph; spectral modes increase 8× (Water) / 7.9×
  (Quartz) and residual strength increases ~2×; total step time overhead is
  small relative to local message passing (`spectral_operator_benchmark.json`).

**Judgment:** fixed operator is mathematically preferable for non-training
cells and shows meaningful Water medium-time physics improvement, but Quartz
is mixed and long-time size generalization is not established. Retain as
scale-consistency candidate/mechanism result; do not automatically replace
frozen B/C in the main method claim. Fixed mode count, local graph support or
short temperature stability alone are explicitly not counted as evidence of
long-time scale generalization.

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
- Quartz A/B/C eight-state 1 ns is finalized (`QUARTZ_ABC_8STATE.md`); do
  not rerun B/C 1 ns matrices.
- Keep Reference MD ambiguity explicit: Water angle mismatch; Quartz
  truncated Coulomb unresolved; candidate vs official Reference MD
  distinction in every Methods/Results mention.
- Re-check registry/report consistency (`FORMAL_EXPERIMENTS.md`,
  `ROUND7_REPORT.md`, `RESEARCH_STATUS_V2.md`, `RESEARCH_DECISION.md`) when
  long runs complete, rebuild snapshot checksums, commit and push.
