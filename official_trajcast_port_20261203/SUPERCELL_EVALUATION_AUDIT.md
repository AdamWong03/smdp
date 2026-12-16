# SUPERCELL_EVALUATION_AUDIT

Audit and fixes for the 2×2×2 supercell evaluation pipeline (Round 9).

## 1. Label semantics bug found and fixed

`prepare_supercell_states.py` previously wrote

- `update_velocities = v1 - v0` (wrong velocity increment).

The verified TrajCast contract (from the preserved project audit
`code/h1h2/reports/implementation_audit_20261119/AUDIT.md`, the training cache,
and the frozen model definition) is:

- `displacements = q(t+h) - q(t)` over the model horizon (`h=5 fs` Water,
  `30 fs` Quartz);
- `update_velocities = absolute endpoint velocity v(t+h)` (not a velocity
  increment);
- model output `velocities` is the absolute endpoint velocity (proposal
  `v0 = v + Δv`, correction adds to `v0`).

Evidence: training code computes `vres = update_velocities - velocities` as
the ballistic velocity residual; model loss compares `output['velocities']`
with `batch.update_velocities`; rollout assigns model output directly to
`frame.velocities`.

Fix: `prepare_supercell_states.py` now writes `update_velocities = v1`
absolute. `water_super_pairs.extxyz`, `quartz_super_pairs.extxyz` and their
`*_super_pairs_eval.extxyz` subsets were regenerated from the continuous
Reference MD short dumps (Water 5 fs frames, Quartz 30 fs frames).

Numerical regression tests: `code/test_supercell_labels.py` (2/2 pass)
- compares generated supercell pair labels directly with raw consecutive
  Reference MD dump frames (`q0,v0,q1,v1`) for both systems;
- loads a generated pair through `AtomicGraphDataset` and verifies
  `graph.update_velocities == v1` (absolute), `graph.displacements == dq`;
- loads frozen Water B and verifies its predicted `velocities` are closer to
  absolute `v1` than to increment `v1-v0`.

Old wrong-label single-step JSONs are preserved in
`size_generalization/legacy_wrong_velocity_labels/` and are retracted.
Corrected 50-frame supercell single-step results (A/orig B/C plus candidate
fixed-physical B/C) are in `size_generalization/single_step_*.json` and
`fixed_physical_supercell_*.json` (also summarized in
`SIZE_GENERALIZATION_RESULTS.md`):

- Water position RMSE `0.00773–0.00776 Å`, velocity RMSE `0.00263–0.00264 Å/fs`
  (old wrong-label velocity RMSE `~0.0129` is invalid);
- Quartz position RMSE `0.02119–0.02135 Å`, velocity RMSE `0.00119–0.00121 Å/fs`
  (old wrong-label velocity RMSE `~0.00383` is invalid).

## 2. Original-size candidate-Reference controls (potential-matched)

To separate cell-size effect from candidate-potential mismatch, 50 original-
size candidate Reference MD transitions were generated with the **same**
candidate potentials and the **same** analysis/label pipeline:

- Water: consecutive frames from corrected candidate flexible-SPC NVE
  Reference MD (`reference_md/traj.water.ref_short`, 5 fs spacing).
- Quartz: new 20 ps NVT + 6 ps candidate PPPM-BKS run with 30 fs dump spacing
  (`size_generalization/in.quartz_original_short`,
  `traj.quartz_original_candidate.short.dump`), using identical potential
  settings to the supercell reference.

Files: `size_generalization/{water,quartz}_original_pairs_eval.extxyz`,
metadata `original_reference_pairs_metadata.json`.
Single-step results: `original_reference_single_step_*.json` (original A/B/C)
and `fixed_physical_original_*.json` (candidate B/C).

Comparison using the corrected labels:

| system | variant | supercell pos RMSE (Å) | original-size candidate-ref pos RMSE (Å) | ratio |
|---|---|---:|---:|---:|
| Water | A | 0.00774 | 0.00734 | 1.055 |
| Water | orig_B | 0.00776 | 0.00734 | 1.057 |
| Water | fixed_B | 0.00775 | 0.00734 | 1.056 |
| Water | orig_C | 0.00774 | 0.00732 | 1.057 |
| Water | fixed_C | 0.00773 | 0.00732 | 1.056 |
| Quartz | A | 0.02119 | 0.02106 | 1.006 |
| Quartz | orig_B | 0.02135 | 0.02120 | 1.007 |
| Quartz | fixed_B | 0.02133 | 0.02120 | 1.006 |
| Quartz | orig_C | 0.02133 | 0.02118 | 1.007 |
| Quartz | fixed_C | 0.02132 | 0.02118 | 1.006 |

Conclusion: against the same candidate potential, the size-induced increase
in single-step error is only ~5.6% (Water) and ~0.6% (Quartz). The much larger
difference between in-distribution official endpoints and supercell
candidate-reference errors is mostly **reference-potential mismatch**, not
cell expansion; error must not be attributed solely to system size.

## 3. Quartz supercell MSD PBC continuity

`analyze_supercell_rollouts.py` previously subtracted wrapped initial
positions for Quartz Si MSD, which can jump when atoms cross periodic
boundaries. It now unwraps Si coordinates continuously with
`analysis_v2.unwrap_trajectory` before computing internal MSD. Regression test
`test_supercell_msd_pbc_continuity_wrap_crossing` in
`code/test_physics_regressions.py` verifies multi-boundary wrap continuity
(physics suite now 17/17 pass).

## 4. Quartz RDF reference provenance

Audit in `QUARTZ_RDF_REFERENCE_AUDIT.md/.json`:

- Legacy `results/quartz_reference_rdf.json` is **verified identical** to the
  official Quartz TEST snapshot ensemble RDF (`test.extxyz`, 1000 frames,
  stride 5 -> 200 frames; Si–O peak `1.575 Å`, g `26.62`). It is **not** a
  candidate PPPM-BKS MD RDF. Earlier report text calling it the candidate
  PPPM-BKS reference was mislabeled; the numbers used the official snapshot.
- Regenerated controls:
  - `results/quartz_reference_rdf_official_snapshot.json` (official snapshot);
  - `results/quartz_reference_rdf_candidate_pppm.json` (20 ps candidate
    PPPM-BKS NVT MD, first 5 ps skipped; NVT CSVR/PPPM candidate, not the
    unresolved official truncated-Coulomb MD). Its Si–O peak is broader
    (`g 22.45`).
- All 48 Quartz 1 ns trajectories were rescored against both references in
  `QUARTZ_RDF_REFERENCE_AUDIT.json` (mean official-vs-candidate Si–O RMSE
  `0.107 vs 0.776`), so all absolute RDF RMSE values are explicitly tied to
  the reference ensemble; model ranking comparisons use the same reference
  for all models.
