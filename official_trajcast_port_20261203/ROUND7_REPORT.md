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
- Stored initial velocities from the official VAL frame; 6 removed DOF.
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

## 2. Reference MD: confirmed parameters and validation

`REFERENCE_MD_POTENTIAL.md` and `reference_md/` document:

- Quartz: BKS `A(Si-O)=18003.7572 eV`, `rho=0.205205 Å`,
  `C=133.5381 eV Å^6`; `A(O-O)=1388.7730`, `rho=0.362319`, `C=175.0`;
  charges `+2.4/-1.2`; LAMMPS `buck/coul/long 10 Å`, PPPM, 1 fs, 300 K.
- Water: flexible SPC/SPC-Fw family; `sigma=3.165 Å`, `epsilon=0.1553
  kcal/mol`, `q_O=-0.82`, `q_H=0.41`, `r_OH=1.012 Å`, `theta=113.24°`,
  `k_OH=529.581 kcal/mol/Å²` (LAMMPS no-1/2 form), `k_theta=37.95
  kcal/mol/rad²`; LAMMPS `lj/cut/coul/long 9 Å`, PPPM, 0.5 fs, 300 K.
- LAMMPS 22 Jul 2025 update 4 was used for short validation and energy reruns.

Short validation (20 ps NVT):

| system | T (K) | bond/nearest (Å) | angle (deg) | first RDF peak | vs official |
|---|---:|---|---|---|---|
| Water | 301.1 | O–H `1.025 ± 0.013` | H–O–H `110.6 ± 3.2` | O–O `2.768`, g `3.47` | source MD `2.728`, g `3.18`; O–O RMSE `0.23` |
| Quartz | 302.0 | Si–O `1.574 ± 0.020` | — | Si–O `1.575`, g `28.35` | official g `26.62`; Si–O RMSE `1.28` |

The potentials and qualitative structure are correct, but the short trials do
**not** reproduce the official RDF/angle within publication tolerance. The
likely causes are the exact flexible-SPC variant (SPC/Fw vs flexible SPC),
equilibration/density, and the fixed experimental Quartz cell versus the BKS
NpT equilibrium volume (our 100 ps NpT trial expanded by 2.7%). Therefore:

- The new reference runs are labelled **independent reference systems**, not
  exact copies of the official data.
- They are used for energy reruns and relative comparisons only; no absolute
  “matched Reference MD” claim is made.
- Long Water 2.5 ns and Quartz 15 ns runs were started but are **not complete**
  and are not used as converged references in this report.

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
- **The full B/C 2.5 ns corrected matrix is not complete.** Round-7 seed42/43
  extensions were launched but the shared GPU reached only `~10–11%` of each
  trace. No long-time diffusion or event-rate claim is made from them.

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

- All 12 runs have `K_COM=0`, `T_int=T_total`, and are structurally stable.
- B is consistently better than A on both seeds (`0.068–0.100` vs
  `0.122–0.228`).
- C is better than A on the original seed but not on the independent seed;
  the C > A gain does not reproduce.
- B vs C flips with seed (C better original, B better independent); no
  consistent B > C structural advantage.
- The remaining six VAL states (0/150/450/750/900/1050) were launched in
  Round 7 but are **partial** (`~20–25%` of 1 ns); they are not used for
  conclusions. The VAL300/600 pair is the pre-fixed formal comparison.

## 5. Energy physics

Full tables: `results/formal_round7/energy_nvt.md`,
`results/formal_round7/energy_nve.md`.

### NVT potential-energy distribution (LAMMPS rerun)

- Quartz neural PE means `-3138.7` to `-3139.4 eV`, vs short reference
  `-3140.2 eV`; fluctuation width `0.46–0.63` vs `0.38 eV`. A/B/C are not
  separated by energy.
- Water B/C PE means `-647` to `-650 eV`, vs short reference `-640.9 eV`.
  A is `-664 eV`, ~23 eV too low, consistent with its wrong structure.
  C VAL600 is excluded from the distribution because its post-309.5 ps
  collapse produces overlap configurations.

### NVE 10 ps drift (LAMMPS rerun)

| run | T mean | drift (eV/ps) | total drift (eV) |
|---|---:|---:|---:|
| original Quartz B | 319.2 | +0.176 | +1.41 |
| original Quartz C | 300.8 | +0.110 | +0.13 |
| independent Quartz B | 241.8 | −0.465 | −4.35 |
| independent Quartz C | 244.0 | −0.470 | −4.84 |
| Water B VAL0 | 322.1 | +4.88 | +47.8 |
| Water B VAL600 | 321.7 | +2.68 | +38.8 |
| Water C VAL0 | 265.1 | −8.16 | −88.2 |
| Water C VAL600 | 265.6 | −9.63 | −81.6 |

NVE energy conservation is a genuine limitation. NVT distributions can be
reasonable while NVE drifts by tens of eV in 10 ps. Independent Quartz B/C
also lose ~4.5 eV and run cold (`~242 K`). These are reported as unresolved
energy-accuracy failures, not hidden by the NVT thermostat.

## 6. RQ answers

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
- Quartz B vs C flips with training seed; endpoint B is only marginally
  better (`2.0165e-3/1.3032e-4` vs `2.0268e-3/1.3111e-4` original;
  `2.0081e-3/1.3038e-4` vs `2.0101e-3/1.3094e-4` independent).
- The current evidence supports “spectral collective context helps”, not
  “predicted-future is uniquely required”.

### RQ3: Does the benefit reproduce across states, seeds and training seeds?

**Partially.**

- Quartz endpoint ordering reproduces on the independent training seed.
- B > A structural gain reproduces on both Quartz seeds.
- B vs C is not consistent across seeds; Water C has a state-specific
  VAL600 failure.
- Water independent training seed was **not completed**; the full corrected
  B/C 2.5 ns matrix is also incomplete. No cross-seed Water long-time claim
  is made.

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

- Water B/C full corrected 2.5 ns matrix (only partial Round-7 traces).
- Water independent training seed.
- Quartz remaining six 1 ns states and B/C 15 ns pairs.
- Long Water 2.5 ns / Quartz 15 ns reference MD.

The shared GPU was saturated by external jobs throughout Round 7; absolute
throughput dropped to `~2–3 step/s` per process, making the long matrices
infeasible in the available window. The report distinguishes completed,
partial and unstarted experiments rather than presenting partial trajectories
as converged.
