# ROUND9_REPORT

Round 9 (2026-12-15): completion of the core formal evidence and a
training-free, mathematically explicit test of spectral scale consistency.
Frozen DSRT-C v2 Spectrum-Future architecture, loss, hyperparameters and
checkpoints are unchanged. No retraining and no architecture/loss search.

## 1. Scope and protocol

All formal rollouts use `round6-com-v1` unless stated otherwise:

- Water: 5 fs propagation, 50 fs CSVR, linear momentum removal every step,
  angular every 100 steps, stored official VAL velocities, `3N-6` DOF.
- Quartz: 30 fs propagation, 75 fs CSVR, linear every step, no angular
  removal, Gaussian 300 K initial velocities generated once per VAL frame,
  `3N-3` DOF.
- Frozen checkpoints: original and independent B/C, exactly as trained.
- Reference MD: corrected Water flexible-SPC NVT; Quartz candidate
  PPPM-BKS (the exact official truncated-Coulomb reference remains
  unresolved).

## 2. Completed core experiments

### 2.1 Water B/C 2.5 ns (original training seed)

`ROUND8_WATER_2P5NS.md/.json`; resumed from verified 300k states,
500,001 frames = 2.5 ns. Full and normal-state-conditioned statistics are
reported separately.

| run | T mean (K) | O–O/O–H/H–H RDF | block D (Å²/ps) | KE trans/rot/int (eV) | event |
|---|---:|---|---:|---|---|
| B VAL0 | 300.6 ± 17.8 | 0.0136/0.0084/0.0083 | 0.194 ± 0.026 | 2.439/2.445/2.466 | none |
| B VAL600 | 300.6 ± 17.8 | 0.0158/0.0088/0.0090 | 0.179 ± 0.025 | 2.441/2.447/2.458 | none |
| C VAL0 | 476.1 ± 228.7 | 0.2331/0.1598/0.3725 | 4.363 ± 4.192 | 6.525/2.538/2.419 | H exchange at 864.8 ps |
| C VAL600 | 298.5 ± 17.7 | 0.0128/0.0076/0.0079 | 0.189 ± 0.029 | 2.451/2.416/2.429 | none |

C VAL0 normal state 20–800 ps is reference-like (O–O RDF 0.0153, block D
0.204 ± 0.033, equal KE); the failure is a genuine long-time topology
collapse, not a COM artifact. C VAL600 is stable in this realization; a
separate 0.5 ns realization failed at 309.5 ps, so this outcome is
realization-sensitive under GPU FP32 nondeterminism.

Corrected 192-atom Water NVT reference:
`D = 0.1895 ± 0.0291 Å²/ps`; 1536-atom supercell reference:
`D = 0.2249 ± 0.0163 Å²/ps` (finite-size effect).

### 2.2 Water independent seed 20261214

`WATER_TWO_SEED_SYNTHESIS.md/.json`; 0.5 ns matched screens (VAL0/VAL600),
plus endpoints.

| seed | A pos RMSE (Å) | B pos RMSE (Å) | C pos RMSE (Å) |
|---|---:|---:|---:|
| original | 4.4472e-4 | 4.2592e-4 | 4.2303e-4 |
| independent | 4.2514e-4 | 4.1998e-4 | 4.3203e-4 |

- B>A and B>C **relative** long-time gains reproduce: independent B is the
  only model with reference-like RDF/diffusion/kinetic partition
  (O–O RDF 0.055–0.065; block D 0.115–0.116; internal KE 2.72–2.75 eV;
  VDOS H/O 0.956–0.971). Independent A/C collapse to D 0.014–0.031,
  O–O RDF 0.174–0.217, internal KE 3.19–3.27, VDOS 0.870–0.909.
- **Absolute magnitude is not matched.** Independent B block D
  `0.115–0.116 Å²/ps` is ~37% below official source MD `0.1845` and ~39%
  below the corrected NVT reference `0.1895 ± 0.0291`. It must not be called
  consistent with either.
- Endpoint rankings are seed-dependent (original C marginally best;
  independent B best, C worst); endpoint accuracy alone does not predict
  long-time transport.

### 2.2b Independent-seed Water matched 2.5 ns runs (complete)

`ROUND9_WATER_IND_2P5NS.md/.json`; 4/4 runs complete, 500,001 frames each.
Boundary QC: part1/part2 have 250,001 frames each; duplicate part1→part2
position/velocity difference 0.0; `state_250k`/`state_500k` match segment
endpoints exactly.

| run | T (K) | O–O/O–H/H–H RDF | block D (Å²/ps) | trans/rot/int KE (eV) | VDOS H/O | H event |
|---|---:|---|---:|---|---:|---|
| B VAL0 | 302.0 | 0.0711/0.0398/0.0354 | 0.102 ± 0.032 | 2.207/2.403/2.771 | 0.949/0.966 | none |
| B VAL600 | 301.9 | 0.0610/0.0339/0.0313 | 0.113 ± 0.028 | 2.228/2.408/2.750 | 0.953/0.969 | none |
| C VAL0 | 303.9 | 0.1928/0.1067/0.0891 | 0.021 ± 0.013 | 1.854/2.362/3.227 | 0.883/0.903 | none |
| C VAL600 | 304.4 | 0.2419/0.1336/0.1112 | 0.012 ± 0.009 | 1.759/2.361/3.333 | 0.858/0.873 | none |

B>A/C relative gains persist through 2.5 ns on both VAL0 and VAL600: B has
much lower RDF error, higher diffusion and more balanced kinetic partition
than C; no H-exchange event is detected in any run (max exchange count 0).
C's failure is transport/kinetic-partition collapse, not a topology exchange
event. Absolute caveat remains: independent B block D `0.102–0.113 Å²/ps` is
~39–45% below official `0.1845` and ~40–46% below corrected NVT
`0.1895 ± 0.0291`; it is NOT consistent with those reference magnitudes.
B internal KE `2.75–2.77 eV` is also moderately above the ~2.44 eV
near-equipartition reference.

### 2.3 Quartz B/C 15 ns paired matrix (both training seeds)

`ROUND8_QUARTZ_15NS.md/.json`; 8/8 runs, 500,001 frames = 15.000 ns each.
Resumed segments were checked for duplicate boundaries (seg2→seg3
position/velocity difference exactly 0.0) and actual frame counts; all runs
started from fixed VAL initial states with saved RNG and frozen checkpoints.

| model | VAL | T (K) | Si–O/O–O/Si–Si RDF RMSE | rotation | internal MSD (Å²) | persistence |
|---|---:|---:|---|---:|---:|---:|
| orig_B | 300 | 300.86 | 0.053/0.020/0.078 | 13.3° | 0.146 | 1.000 |
| orig_B | 600 | 301.06 | 0.094/0.023/0.071 | 11.6° | 0.036 | 1.000 |
| orig_C | 300 | 300.72 | 0.041/0.023/0.046 | 13.9° | 0.149 | 1.000 |
| orig_C | 600 | 300.68 | 0.033/0.011/0.029 | 10.1° | 0.032 | 1.000 |
| ind_B | 300 | 298.48 | 0.104/0.052/0.132 | 13.0° | 0.129 | 1.000 |
| ind_B | 600 | 298.60 | 0.110/0.054/0.156 | 25.5° | 0.316 | 1.000 |
| ind_C | 300 | 298.15 | 0.060/0.030/0.061 | 23.6° | 0.363 | 1.000 |
| ind_C | 600 | 298.41 | 0.073/0.025/0.052 | 28.3° | 0.297 | 1.000 |

All runs are finite and structurally persistent (min neighbor persistence
1.000), including original and independent B/C. Original-seed C is not
structurally unstable on these corrected 15 ns runs; earlier C long-time
instability statements must be tied to their original protocol/state and are
not reused. **C has lower Si–O RDF error than B in all four 15 ns pairings**
(orig VAL300/600 and ind VAL300/600). B/C trade off other structural and
dynamical metrics: independent B has lower mean internal MSD than C
(`0.222` vs `0.330 Å²`), but this cannot be read as B being closer to
Reference MD because there is no matched 15 ns/state Reference MD for that
comparison. All original and independent B/C preserve the crystal
nearest-neighbor structure. No general B>C long-time advantage is claimed.

### 2.4 Corrected Water Reference MD

`reference_md/analysis.water.nvt_2p5ns*.json`: T 299.9 K, PE -28.149 eV,
KE 7.403 eV, O–O peak 2.729 Å / g 3.16, RDF RMSE 0.030 vs source,
`D = 0.1895 ± 0.0291 Å²/ps` from 25 × 100 ps blocks. Old bad-units results
remain preserved only in `reference_md/bad_units/`.

## 3. Supercell evaluation audit and corrections

`SUPERCELL_EVALUATION_AUDIT.md`.

### 3.1 Label semantics

Verified target contract:

- `displacements = q(t+h) - q(t)` over the model horizon;
- `update_velocities = absolute v(t+h)`, not `v(t+h)-v(t)`;
- model output `velocities` is the absolute endpoint velocity.

`prepare_supercell_states.py` previously wrote a velocity increment; this was
fixed and all supercell pairs/eval subsets regenerated. Numerical regressions
compare generated labels directly with raw continuous Reference MD frames and
with `AtomicGraphDataset`; old wrong-label JSONs are preserved in
`size_generalization/legacy_wrong_velocity_labels/` and retracted.

Corrected 50-transition single-step RMSEs:

| system | position (Å) | velocity (Å/fs) |
|---|---:|---:|
| Water A/B/C/fixed B/C | 0.00773–0.00776 | 0.00263–0.00264 |
| Quartz A/B/C/fixed B/C | 0.02119–0.02135 | 0.00119–0.00121 |

Old values (Water velocity ~0.0129, Quartz ~0.0038 Å/fs) are invalid.

### 3.2 Potential mismatch versus cell-size effect

Original-size candidate-Reference MD controls were generated with the same
candidate potentials, label contract, horizons and analysis pipeline:

- Water: candidate flexible-SPC Reference MD, 5 fs pairs.
- Quartz: new candidate PPPM-BKS NVT run, 30 fs pairs.

Supercell/original-size position-error ratios are `1.055–1.057` (Water) and
`1.006–1.007` (Quartz). Size expansion alone changes single-step error by
only ~5.6% Water / ~0.6% Quartz; the larger gap versus in-distribution
official endpoints is dominated by candidate-potential mismatch, not size.

### 3.3 Quartz MSD PBC and RDF reference

Quartz supercell Si MSD now continuously unwraps periodic coordinates;
multi-boundary wrap regression passes (physics suite 17/17). Legacy
`results/quartz_reference_rdf.json` is **verified identical** to the official
Quartz TEST snapshot RDF (1000 test frames, stride 5 → 200), not a candidate
PPPM-BKS MD RDF. The candidate PPPM-BKS MD control is separately regenerated
(`results/quartz_reference_rdf_candidate_pppm.json`, 20 ps NVT, first 5 ps
skipped). All 48 Quartz 1 ns trajectories were rescored against both:
mean Si–O RMSE `0.107` (official) vs `0.776` (candidate MD); O–O `0.036` vs
`0.214`; Si–Si `0.097` vs `0.188`. Absolute RDF values are therefore tied to
the reference ensemble; model rankings use one reference consistently.

## 4. Training-free `spectral_fixed_physical` candidate

### 4.1 Definition and explicit configuration

The frozen relative operator uses `|k| <= 2 k_min(current cell)` and divides
reconstruction by the current mode count `K`. Under a 2×2×2 expansion it
halves physical `k_max` while keeping `K` fixed. The candidate keeps all
learned B/C parameters and changes only the operator configuration:

- cutoff `k_cut = 2 k_min(training cell)` (Å⁻¹, fixed once);
- reconstruction normalization `K_train`;
- Fourier mass weighting unchanged;
- no new layers, no retraining.

Explicit values (`configs/spectral_fixed_physical.json`):

| system | training cell (Å) | k_min_train (Å⁻¹) | k_cut (Å⁻¹) | K_train | 2×2×2 modes |
|---|---:|---:|---:|---:|---:|
| Water | 12.4172 cubic | 0.506007 | 1.012013 | 32 | 256 |
| Quartz | 14.7402, 8.510258, 16.2156; xy=-4.9134 | 0.387478 | 0.774956 | 18 | 142 |

Reciprocal enumeration derives safe integer bounds
`|n_i| <= k_cut ||a_i||/(2π)` from the target cell, without a fixed
max-index cap. Cache keys include operator and cutoff. E(3) equivariance,
translation invariance, periodicity and batch isolation are preserved.

### 4.2 Mathematical and implementation verification

- Training-cell module outputs agree with the frozen relative operator to
  `<1e-12`.
- Complete official TEST (1000 frames × B/C × Water/Quartz): max
  `|Δdisplacement| = 2.4e-7 Å`, max `|Δvelocity| = 7.1e-8 Å/fs`; all
  endpoint metrics unchanged.
- Exact 2×2×2 tiling: primitive modes map to even supercell reciprocal
  indices; extra odd modes cancel under exact tiling; spectral residuals
  equal `<1e-8`; full-model and neighbor-graph per-atom outputs equal
  `<1e-5`.
- Rotation, translation, periodic wrapping, unequal-cell/batch isolation and
  cache-key tests pass. `code/test_spectral_fixed_physical.py` is 7/7;
  label tests 2/2; physics regressions 17/17.

### 4.3 Supercell single-step and short/medium physics

Single-step errors are essentially unchanged (Water fixed_B `0.00775 Å /
0.00264 Å/fs` vs orig_B `0.00776/0.00264`; Quartz fixed_B `0.02133/0.00120`
vs orig_B `0.02135/0.00121`).

Short zero-shot rollouts (200 steps; 1 ps Water, 6 ps Quartz):

- Water fixed_B vs orig_B: RDF `0.026/0.016/0.103` vs `0.028/0.017/0.106`;
  internal KE `19.25` vs `19.31 eV` (reference ~19.63); MSD(1 ps) `1.76` vs
  `1.94 Å²` (reference 2.06). Both stable, bonds/angles/maxwell ratios normal.
- Quartz fixed_B vs orig_B: Si–O RDF `0.739` vs `0.820`; Si MSD `0.039` vs
  `0.043 Å²` (reference 0.032); both stable, no peak shift/collapse.

Medium rollouts (Water 50 ps, Quartz 100 ps; **not** long-diffusion
evidence):

| system | variant | RDF RMSE | key physics |
|---|---|---|---|
| Water | A | 0.049/0.036/0.110 | KE 18.71/18.78/22.38 eV; MSD(50 ps) 42.25 Å² |
| Water | orig_B | 0.056/0.032/0.112 | KE 21.63/20.61/17.10 eV; MSD 112.08 Å² |
| Water | fixed_B | 0.033/0.022/0.109 | KE 20.89/20.17/18.59 eV; MSD 79.28 Å² |
| Quartz | A | 0.747/0.210/0.327 | Si MSD 0.065 Å²; min Si–O 1.46 Å |
| Quartz | orig_B | 1.009/0.203/0.212 | Si MSD 0.059 Å²; min Si–O 1.49 Å |
| Quartz | fixed_B | 0.859/0.217/0.385 | Si MSD 0.086 Å²; min Si–O 1.48 Å |

Water reference kinetic partition is ~`19.91/19.88/19.63 eV`; fixed_B is
closer than orig_B. Water 50 ps fixed_B also has lower shared-k collective
density/velocity correlation error (`0.026` vs `0.045`). Quartz fixed_B
improves Si–O RDF but has worse shared-k correlation error (`0.158` vs
`0.027`) and larger Si MSD; Quartz is mixed.

### 4.4 Cost

- Learned parameters unchanged: B/C `2,365,642` total, spectral module
  `8,026` (0.34%); A `2,357,616`.
- Candidate mode count on 2×2×2 cells: Water 32→256, Quartz 18→142; residual
  strength increases ~2×; phase computation grows accordingly.
- GPU peak allocation in the benchmark remains dominated by the local graph
  (~1.1 GB Water / ~0.34 GB Quartz including graph/model); the candidate adds
  no parameters and does not raise total peak. Absolute wall times are noisy
  under shared-server contention; see
  `size_generalization/spectral_operator_benchmark.json`.

## 5. Decision and claim boundary

**Supported**

- Training-cell strict compatibility and complete-TEST endpoint equivalence
  of `spectral_fixed_physical`.
- Exact periodic 2×2×2 tiling consistency, fixed mathematically (the frozen
  relative operator violates it).
- Water medium-time physics improvement over original B (RDF, kinetic
  partition, MSD magnitude, shared-k correlations).
- No new parameters/layers and acceptable memory cost.

**Mixed / partial**

- Quartz medium-time and collective wavevector behavior (better Si–O RDF,
  worse shared-k correlation and larger Si MSD).
- Two-seed Water: relative B>A/C gains replicate; absolute independent B
  diffusion remains ~37% below official MD and ~39% below corrected NVT.
- Quartz B/C 15 ns: all structurally persistent; B-vs-C depends on
  seed/state; no uniform long-time ordering.

**Unverified / not claimed**

- Long-time diffusion or general size transfer from 50 ps Water, 100 ps
  Quartz, 1/6 ps rollouts or single-step supercell tests.
- A universal future-over-current (B>C) advantage.
- That fixed mode count, local-graph support, or short temperature stability
  alone proves scale generalization.

**Retracted**

- Old wrong-label supercell velocity RMSEs.
- The candidate-PPPM label of legacy `results/quartz_reference_rdf.json`.
- Any general "C is not 15 ns stable" statement applied to the corrected
  Quartz runs (original C is persistent here; old protocol/state claims must
  be labeled separately).

The candidate is retained as a mathematically clean scale-consistency
mechanism and a Water medium-time improvement. It does not automatically
replace the frozen B/C method; long-time and Quartz evidence are incomplete.

## 6. Open items

- Independent Water B/C VAL0/VAL600 matched 2.5 ns runs and boundary QC are
  complete; report the persistent relative B>A/C gain together with the
  absolute diffusion deficit and do not extrapolate beyond 2.5 ns.
- Water VAL300/VAL900 and second-thermostat-seed matrix remains staged.
- Quartz exact truncated-Coulomb Reference MD remains unresolved; all Quartz
  absolute claims currently use candidate PPPM-BKS/reference snapshots.
- Keep registry, Methods, evidence ledger and snapshot checksums consistent
  with these results.
