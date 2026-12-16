# DSRT-C v2 Round 7 report

Date: 2026-12-14. Start: `46735ef0356593c35b5edf1a04be82214537e24a`.
Architecture, training objective, hyperparameters and checkpoints are frozen.
No new training, loss or architecture search.

## 1. Formal protocol

### Water

- 5 fs propagation, 50 fs CSVR damping.
- Linear momentum removed **every step** with the official `ZeroMomentum`
  module, after the thermostat.
- Angular momentum removed every 100 steps (mixed module).
- Stored initial velocities from the official VAL frame; 6 removed DOF
  (neural protocol, angular removal). The Reference MD uses the official
  `3N−3` DOF; this ~1% difference is documented in `COM_PROTOCOL_V2.md`.
- Production analysis cut: first 20 ps (4,000 frames).
- Unified protocol version: `round6-com-v1` (`COM_PROTOCOL_V2.md`).

### Quartz

- 30 fs propagation, 75 fs CSVR damping.
- Linear momentum removed every step; **no** angular removal.
- Gaussian 300 K initial velocities, generated once per VAL frame with seed 42
  and shared by all checkpoints; 3 removed DOF.
- Unified protocol version: `round6-com-v1`.

### Equivalence and momentum order

- With zero initial COM momentum, per-step linear removal after the thermostat
  and an internal-velocity thermostat (subtract COM, rescale internal
  velocities, restore COM) agree to `5.72e-6 Å` position and
  `2.65e-6 Å/fs` velocity over 20 Water steps.
- Stage audit: model + adapter preserve input `P` to `~1e-7`; NVE preserves
  an injected `P` exactly; NVT changes `P` only through the CSVR scalar.
- The thermostat uses `3N−N_extra` DOF and total KE; with `P=0` this equals
  the internal temperature.
- Order: model → decode/write positions and velocities → CSVR → linear/angular
  momentum removal → neighbor rebuild.

## 2. Reference MD: corrected units and validation

`REFERENCE_MD_POTENTIAL.md` and `reference_md/` document the parameters.

### Water: unit-corrected matched reference

The previous Water inputs used `units real` with `timestep 0.0005`, which is
0.0005 **fs**, not 0.5 fs; all old Water outputs are preserved under
`reference_md/bad_units/` and are **not used**. Corrected protocol:

- `units real`, `timestep 0.5` fs, CSVR/Nose–Hoover damping in fs.
- 10 ps NVT equilibration (20,000 steps), then 50 ps NVE production
  (100,000 steps), 300 K, DOF `3N−3`.
- Flexible SPC/SPC-Fw parameters: `σ=3.165 Å`, `ε=0.1553 kcal/mol`,
  `q=±0.82/0.41`, `r_OH=1.012 Å`, `θ=113.24°`,
  `k_OH=529.581 kcal/mol/Å²`, `k_θ=37.95 kcal/mol/rad²`,
  `lj/cut/coul/long 9 Å`, PPPM.

Validation over the 50 ps NVE production:

| quantity | corrected reference | official source |
|---|---:|---:|
| O–O first peak | `2.729 Å`, g `3.17` | `2.728 Å`, g `3.18` |
| O–O RDF RMSE vs source | **0.028** | — |
| O–H bond | `1.031 ± 0.024 Å` | `1.034 Å` |
| H–O–H angle | `107.7 ± 5.3°` | `109.9°` |
| T | `297.6 K` (3N−3) | ~300 K |
| PE / KE | `-28.176 eV / 7.331 eV` | — |

The O–O structure and energy match the source; the angle is `~2°` lower than
the official average, which remains an unresolved force-field/definition
difference. The Water reference is therefore usable as a **matched structural
and energetic reference**, with the angle caveat stated.

Round-8 long corrected NVT Water reference (CSVR retained, 2.5 ns, 500,001
frames): T `299.9 K`, PE `-28.149 eV`, KE `7.403 eV`, O–O peak `2.729 Å/g
3.16`, RDF RMSE `0.030`; oxygen/COM diffusion `D = 0.1895 ± 0.0291 Å²/ps`
(25 × 100 ps blocks). This is an NVT reference, distinct from the 50 ps NVE
short reference and from the 1536-atom supercell reference
(`D = 0.2249 ± 0.0163 Å²/ps`).

### Quartz: candidate BKS, not exact truncated Coulomb

- BKS `Si-O 18003.7572/0.205205/133.5381`, `O-O 1388.7730/0.362319/175.0`,
  charges `+2.4/-1.2`, 1 fs, DOF `3N−3`.
- `buck/coul/long 10 Å` + PPPM gives Si–O peak `1.575 Å`, g `28.35` vs
  official g `26.62`, RMSE `1.28`.
- `buck/coul/cut 10 Å` (truncated Coulomb) gives a worse peak `1.625 Å`,
  RMSE `2.48`; it is not the official truncation scheme.
- The official “truncated Coulomb” implementation detail is not recoverable
  from the paper alone. Quartz is therefore a **candidate reference**, not an
  exact reproduction. Long Quartz reference MD is not claimed.

Old Water short/100 ps/spc109/long assets are retained only as wrong-protocol
records.

## 3. Water A/B/C under the unified protocol

Matched 0.5 ns, VAL0/VAL600, stored velocities, thermostat seed 42. Full
table: `results/formal_round7/water_abc_05ns.md`.

| model | VAL | T_int (K) | O–O / O–H / H–H RDF | block D (Å²/ps) | internal KE (eV) | H event |
|---|---:|---:|---|---:|---:|---|
| A | 0 | 301.0 | 0.0933/0.0539/0.0491 | 0.072 ± 0.008 | 2.960 | none |
| B | 0 | 299.3 | 0.0151/0.0095/0.0101 | 0.178 ± 0.016 | 2.490 | none |
| C | 0 | 297.4 | 0.0144/0.0094/0.0086 | 0.202 ± 0.031 | 2.437 | none |
| A | 600 | 301.2 | 0.0890/0.0523/0.0453 | 0.078 ± 0.020 | 2.931 | none |
| B | 600 | 299.6 | 0.0187/0.0117/0.0124 | 0.202 ± 0.012 | 2.443 | none |
| C | 600 | 305.7 | 0.0690/0.0429/0.0559 | 0.345 ± 0.225 | 2.342 | **309.5 ps** |

- A is stable but physically wrong on both states (D `~0.07`, internal KE
  `~2.95`, RDF `~0.09`).
- B is stable and reference-like on both states (D `0.178–0.202`).
- C is stable on VAL0 and ties B; C VAL600 fails at 309.5 ps via an H-transfer
  cascade. The old C VAL0 failure is a COM artifact and is retracted.
- Full VDOS overlap with source MD: B `0.988–0.990 / 0.991–0.993` (H/O),
  C VAL0 `0.991/0.993`, C VAL600 `0.959/0.936`, A `0.922–0.926/0.955`.
- **B/C 2.5 ns corrected matrix (Round 8 update).** The current 2.5 ns runs
  were resumed from verified 300k-step states (`state_300k.extxyz` +
  `rng_300k.pt`, state/diagnostic temperature match) with 200k steps
  remaining. Pre-resume part1 through 1.5 ns: B VAL0/VAL600 stable; C VAL0
  failed (865 ps first sustained exchange, O–O collapse, T spike 1074 K);
  C VAL600 of this realization is exchange-free through 1.5 ns (the old
  0.5 ns realization had a 309.5 ps cascade; realization sensitivity is
  documented in `PAPER_EVIDENCE.md`). Full results are reported in Round 8
  files after completion; no premature long-time claim is made here.

## 4. Quartz A/B/C under the unified protocol

Matched 1 ns, VAL300/VAL600, Gaussian initial velocities, seed 42. Full table:
`results/formal_round7/quartz_abc_1ns.md`.

| model | VAL | T (K) | RDF Si–O / O–O / Si–Si | rotation | S_Si | internal MSD (Å²) |
|---|---:|---:|---|---:|---:|---:|
| orig A | 300 | 297.5 | 0.228/0.032/0.153 | 6.5° | 0.267 | 0.030 |
| orig A | 600 | 297.9 | 0.210/0.032/0.151 | 5.9° | 0.268 | 0.033 |
| orig B | 300 | 300.4 | 0.070/0.016/0.033 | 12.2° | 0.267 | 0.088 |
| orig B | 600 | 301.8 | 0.068/0.019/0.031 | 8.6° | 0.273 | 0.082 |
| orig C | 300 | 301.4 | 0.041/0.023/0.010 | 11.2° | 0.267 | 0.066 |
| orig C | 600 | 300.4 | 0.046/0.016/0.046 | 9.6° | 0.273 | 0.105 |
| ind A | 300 | 298.8 | 0.128/0.020/0.027 | 11.3° | 0.267 | 0.120 |
| ind A | 600 | 298.0 | 0.122/0.019/0.069 | 8.7° | 0.273 | 0.087 |
| ind B | 300 | 297.1 | 0.100/0.052/0.134 | 12.9° | 0.267 | 0.158 |
| ind B | 600 | 297.0 | 0.077/0.031/0.046 | 11.0° | 0.270 | 0.186 |
| ind C | 300 | 298.6 | 0.127/0.068/0.195 | 13.9° | 0.267 | 0.162 |
| ind C | 600 | 298.3 | 0.131/0.064/0.205 | 11.7° | 0.266 | 0.182 |

- All 12 VAL300/600 runs have `K_COM=0`, `T_int=T_total`, and are
  structurally stable.
- B is consistently better than A on both seeds (`0.068–0.100` vs
  `0.122–0.228`).
- Full eight-state Quartz A/B/C (`QUARTZ_ABC_8STATE.md`): B lowers Si–O RDF
  vs A on 7/8 states both seeds; C also lowers Si–O vs A on 7/8 both seeds,
  but C>A mean RDF is mixed on the independent seed (O–O/Si–Si trade-off).
  A has the largest mean Si–O error and an independent VAL150 distortion.
- Round 7 completed the **original-seed B/C eight-state 1 ns matrix**
  (`ROUND7_QUARTZ_8STATE.md`): B Si–O `0.042–0.155`, rotation `6.9–12.2°`,
  internal MSD `0.043–0.170 Å²`; C `0.035–0.188`, rotation `6.4–26.7°`,
  MSD `0.035–0.377 Å²`. C has the lower typical RDF error, but **C VAL150 is
  distorted** (`0.188/0.087/0.267`, rotation `26.7°`, MSD `0.377 Å²`) and
  VAL750 is marginal. B is the more robust model across all eight states.
- Independent-seed B/C are now also **complete on all eight states**:
  B Si–O `0.077–0.129`, rotation `8.5–12.9°`, MSD `0.044–0.186 Å²`;
  C `0.067–0.133`, rotation `8.3–13.9°`, MSD `0.051–0.182 Å²`. Neither shows
  the original C VAL150 distortion; B/C are comparable on the independent
  seed.
- B vs C is therefore **seed/state-dependent**: C is often more accurate on
  the original seed but has distorted VAL150/VAL750; B is the more robust
  model and has fewer extreme failures. On the independent seed both are
  stable and comparable. No uniform B > C accuracy advantage; B has a
  robustness advantage on the original seed and the better endpoint.

## 5. Energy physics (unit-corrected)

Full tables: `results/formal_round7/energy_nvt.md`,
`results/formal_round7/energy_nve.md`.

### NVT potential-energy distribution (LAMMPS rerun)

Water kcal/mol is converted to eV (÷23.060548); Quartz is already eV.

- Water reference: `PE = -28.176 ± 0.343 eV`, `KE = 7.331 eV`,
  `Etot = -20.845 eV`, `T = 296.9 K`.
  B VAL0/VAL600 `-28.165/-28.063 eV`; C VAL0 `-28.175 eV`: B/C match the
  reference distribution to `<0.12 eV`. A is `-28.802 eV`, `0.63 eV` too low,
  consistent with its wrong local structure. C VAL600 is excluded because its
  post-309.5 ps collapse produces overlapping configurations.
- Quartz short PPPM-BKS reference `PE = -3140.187 ± 0.382 eV`; neural means
  `-3138.69` to `-3139.36 eV`, `0.8–1.5 eV` above, with similar width.
  A/B/C are not separated by energy.

### NVE 10 ps drift (unit-corrected)

| run | T mean | drift (eV/ps) | total (eV) | total/atom (eV) |
|---|---:|---:|---:|---:|
| orig Quartz B | 319.2 | +0.176 | +1.41 | +0.0087 |
| orig Quartz C | 300.8 | +0.110 | +0.13 | +0.0008 |
| ind Quartz B | 241.8 | −0.465 | −4.35 | −0.0269 |
| ind Quartz C | 244.0 | −0.470 | −4.84 | −0.0299 |
| Water B VAL0 | 322.1 | +0.212 | +2.07 | +0.0108 |
| Water B VAL600 | 321.7 | +0.116 | +1.68 | +0.0088 |
| Water C VAL0 | 265.1 | −0.354 | −3.82 | −0.0199 |
| Water C VAL600 | 265.6 | −0.418 | −3.54 | −0.0184 |

NVE conservation remains a genuine limitation: 20–50% of the kinetic energy
over 10 ps for Water, and independent Quartz loses `~0.03 eV/atom`. NVT
distributions can match while NVE drifts. These diagnostics use the candidate
reference potentials, not a fully matched Quartz truncation.

## 6. RQ answers (legacy numbering; paper RQ1–RQ4 ledger: `PAPER_EVIDENCE.md`)

### RQ1: Does the spectral collective relation improve long-time fidelity?

**Supported for B vs A, not for C vs A across seeds.**

- Water: B restores reference-like D/RDF/KE/VDOS; A has D `~0.07`, internal
  KE `~2.95`, RDF `~0.09`.
- Quartz: B Si–O RDF `0.068–0.100` vs A `0.122–0.228` on both seeds.
- C improves over A only on the original Quartz seed; the gain does not
  reproduce on the independent seed.

### RQ2: Does predicted-future conditioning add an independent contribution
over current-state conditioning?

**Not established as a general long-time advantage.**

- The old C VAL0 failure was a COM artifact; corrected C VAL0 ties B.
- C VAL600 still fails at 309.5 ps, while B is stable, so B has a
  state-specific advantage.
- Quartz B vs C is state- and seed-dependent. C has lower typical RDF error
  on the original seed but a distorted VAL150 state; B is robust across all
  eight original-seed states. Endpoint B is only marginally better
  (`2.0165e-3/1.3032e-4` vs `2.0268e-3/1.3111e-4` original;
  `2.0081e-3/1.3038e-4` vs `2.0101e-3/1.3094e-4` independent).
- The current evidence supports “spectral collective context helps”, not
  “predicted-future is uniquely required”.

### RQ3: Does the benefit reproduce across states, seeds and training seeds?

**Partially.**

- Quartz endpoint ordering reproduces on the independent training seed.
- B > A structural gain reproduces on both Quartz seeds.
- B/C are complete on all eight Quartz states for both training seeds.
  B is robust on all eight original-seed states; C has a distorted VAL150 and
  marginal VAL750. On the independent seed both are stable and comparable.
  The independent eight-state matrix is no longer a gap.
- Water independent training seed 20261214 is **complete** (base 400 epochs,
  A/B/C 50k, matched 0.5 ns VAL0/VAL600 + VDOS; `ROUND7_WATER_INDEPENDENT.md`):
  B endpoint best and long-time B>A/B>C gains reproduce; C collapses to low D
  and wrong partition on both states.
- Water B/C corrected 2.5 ns is running from verified 300k states; pre-resume
  part1 already shows a real C VAL0 failure at 865 ps and stable B. Extra
  0.5 ns states/seeds remain staged/partial. No converged 2.5 ns matrix claim
  is made until the resumed runs finish.

## 7. Efficiency

`EFFICIENCY_ROUND7.md`: B has `2,365,642` parameters (+0.34% vs off). Full
step overhead is +5.4% Water and +8.9% Quartz; physical throughput is
`~1.40 ns/h` Water and `~8.60 ns/h` Quartz under the matched benchmark.
The per-step linear-momentum removal is O(N) and adds no model forward.

## 8. Deliverables and status

- Formal tables: `results/formal_round7/`.
- Protocol: `COM_PROTOCOL_V2.md`, `WATER_PROTOCOL_AUDIT_V3.md`.
- Momentum: `MOMENTUM_AUDIT_V2.md`.
- Reference MD: `REFERENCE_MD_POTENTIAL.md`, `reference_md/`.
- Energy: `ENERGY_ANALYSIS_V2.md`, `NVE_ENERGY_DRIFT.md`.
- Regression tests: `PHYSICS_REGRESSION_TESTS.md` (9/9 pass).
- Efficiency: `EFFICIENCY_ROUND7.md`.
- Round-6 corrected matrices are used as the completed formal Water 0.5 ns
  and Quartz 1 ns comparisons.

Incomplete/staged, not used for claims:

- Water B/C corrected 2.5 ns: restart reached `1.39 ns` (B/C VAL0) and
  `0.86 ns` (B/C VAL600); stopped at external contention `~8 step/s`.
  Partial trajectories preserved and not converged.
- Water extra 0.5 ns states/seeds: partial (seed 43 and VAL300/900), not
  converged.
- Water independent training seed and A/B/C 0.5 ns: **complete** (Round 8).
- Quartz A remaining 12 one-ns states: **complete and analyzed**
  (`QUARTZ_ABC_8STATE.md`); B/C 8-state not rerun.
- Quartz B/C 15 ns pairs: launched for all 8 runs (orig/ind B/C ×
  VAL300/600) with bounded GPU assignment and 250k state/RNG save; running.
- Long reference MD: corrected Water 2.5 ns NVT CSVR reference running on
  CPU; Quartz long reference still not claimed (truncated Coulomb unresolved).

Per-process throughput varied from `~2` to `~70 step/s` with external GPU
load. Completed results and partial assets are reported separately; partial
trajectories are not presented as converged.
