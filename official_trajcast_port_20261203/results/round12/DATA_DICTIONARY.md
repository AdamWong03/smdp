# ROUND12 DATA DICTIONARY

All Round-12 diagnostics are **zero-training** (0 optimizer updates; no checkpoint/weight modification). Units: Å, Å/fs, fs, ps, amu, eV, degrees unless stated. All files live under `results/round12/`.

## Top level
- `checkpoint_manifest.csv/json`: 13 primary checkpoints (Official + 12 DSRT) with SHA-256, size, epoch/step, native dtype, architecture/collective context, lineage/role, parameters.
- `intermediate_checkpoint_manifest.csv`: actual base/B intermediate epoch files (20/40/60/80) with hashes/epochs/optimizer steps.
- `code_audit.json`: machine-checked version hashes, Official checkpoint config/state facts, DSRT configs and cache consistency.
- `endpoint_reproduction.csv`: full official TEST (1000 frames) recomputed endpoint pos/vel RMSE/MAE, per-species values, stored baseline and max relative difference.
- `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`: regenerated status/log/provenance files.
- `plots/`: figure PNGs generated from saved CSV/JSON/NPZ tables.

## molecular_errors/
- `val_molecular_per_sample.csv`: one row per checkpoint × VAL frame (13,000 rows for 13 × 1000? actually 13 × 1250 = 16,250 rows). Per-frame pos/vel MSE/RMSE/MAE, H/O MSE, mass-weighted MSE, molecular geometry (bond/angle/H-H RMSE & signed bias, COM displacement error, Kabsch orientation error), displacement-error translation/rotation/internal RMS, velocity decomposition (translation/angular/tangential rotation/internal + OH stretch/bend), per-mode KE (pred/ref/bias), and refinement proposal/gain fields for DSRT. Definitions in `ROUND12_MOLECULAR_ERROR_DECOMPOSITION.md`.
- `val_molecular_summary.csv/json`: checkpoint means plus per-molecule distribution quantiles (mean/std/p05/p25/p50/p75/p95/p99/min/max) and error covariances/correlations over 80,000 molecule-frames per checkpoint.
- `val_species_attribution.csv`: H/O per-species RMSE, target-normalized RMSE, mass-weighted MSE, Official-own H/O shares, and H/O contribution fractions of extra MSE relative to Official.
- `val_molecule_metric_arrays.npz` (outside Git snapshot; local): per-molecule arrays for 13 checkpoints ×80,000 molecules (float32) for quantile plotting/reanalysis.
- `endpoint_molecular_run_meta.json`: device/batch settings and completed checkpoint list.

## parameterization/
- `target_parameterization_stats.json`: TRAIN/VAL direct vs ballistic vs residual target RMS, R_q/R_v, cosines, per-molecule modes, and per-atom norm quantiles.
- `optimal_linear_coefficients.csv/json`: TRAIN-fit alpha* (position baseline coefficient) and beta* (velocity baseline coefficient) with 200-replicate frame-bootstrap 95% CIs for global/H/O/molecular modes/O-H stretch-bend/directional projections.
- `parameterization_comparison.csv/json`: VAL residual RMS and explained variance for direct/current ballistic/optimal scalar (and optimal directional H rows); metric_group keys.
- `train_frame_sufficient_stats.npz`: per-frame sufficient statistics (inner products/denominators) for exact coefficient recomputation; `harmonic_unit_test.json` analytic check.
- `parameterization_summary.json`: compact summary.

## precision/ (Task B)
- `precision_settings.json`: device, TF32/AMP/deterministic flags, dtype-casting contract and recorded explicit-cast failure/ handling.
- `precision_metrics.csv`: per checkpoint × requested precision (Official fp64_native/fp32_converted; DSRT fp32_native/fp64_converted) VAL metrics (pos/vel RMSE/MAE, H/O, max errors, mass-weighted).
- `precision_discrepancy.csv`: converted − native output discrepancy RMS/max/relative and error-metric changes per checkpoint.
- `precision_per_sample.csv`: per-frame per-precision metrics (full VAL 0..1249 for Official + seed1/2/3 B; 0..255 for remaining DSRT).
- `precision_layerwise_discrepancy.csv`: selected module activation differences (8 fixed VAL frames) for primary checkpoints.
- `precision_summary.json`: compact summary.

## representation/ (Task C)
- `proposal_refinement_summary.csv`: C1 metrics per checkpoint × entry (proposal/final all/H/O, refinement correction cosine/ratio, fraction worsened, cancellation).
- `proposal_refinement_per_sample.csv`: per-frame proposal/final RMSE and refinement gain/cancellation for fixed 128 VAL frames.
- `layerwise_block_metrics.csv`: C2 per checkpoint × proposal/refinement block: state RMS, vector/scalar/edge residual ratios, aggregate/mixing vector update RMS, gates/quantiles/saturation, vector paths ratio; no learnable vector_scale parameter.
- `layerwise_vector_spectra.csv`: vector-feature singular-value participation-rank/effective-rank statistics per checkpoint/layer.
- `collective_diagnostics.csv`: C3 relative collective scalar/vector residual, per-k coefficient/reconstruction/phase statistics, leave-collective-out output change/error difference (B/C checkpoints).
- `message_bin_diagnostics.csv`: C4 real-edge distance-bin fractions of neighbor count/weight/message scalar+vector energy before/after degree normalization (first proposal block).
- `encoding_radial_diagnostics.json`, `encoding_velocity_diagnostics.json`, `data_distance_statistics.json/.csv`: C4 radial basis/velocity basis activation/rank/derivative and real data distance/speed distributions.
- `instrumented_forward_verification.csv`: max abs difference between instrumented replica and actual model forward on first batch.
- `representation_summary.json`.

## seed_sensitivity/ (Tasks F1/F2/F4)
- `training_history_curves.csv`: recorded per-epoch training/validation curves for base/A/B/C of three seeds (from existing history.jsonl; no new training).
- `intermediate_checkpoint_metrics.csv/.json`: F1/F4 actual intermediate checkpoints (base/B epochs 20/40/60/80 + selected best ×3 seeds) evaluated on fixed 128 VAL frames: VAL losses, proposal/refinement, per-mode velocity RMSE, signed KE biases, collective utilization.
- `short_rollout_per_step.csv`: F2 each model × ensemble (NVE; NVT for B) ×16 fixed VAL frames ×9 K steps (0..128, max 640 fs) at 0.1 ps? (5 fs step; K sampled at 0,1,2,4,8,16,32,64,128): T, mode KEs, COM speeds, OH bond/angle stats, topology checks, velocity cosine, finite flag.
- `short_rollout_config_summary.csv`: per config initial/final/drift max summaries.
- `short_rollout_model_summary.csv/json`: aggregate across 16 fixed configs per checkpoint/ensemble.
- `short_rollout_summary.json`: metadata.
- `_short_work/`: per-run raw JSON caches (not committed to Git).

## trajectory_consistency/ (Task F3)
- `trajectory_consistency_summary.csv/json`: per model (seed1_B/seed2_B/seed3_B/official/reference_MD_192): 20–500 ps 0.1 ps sampling; stored COM VACF/GK running integrals, step-derived velocity VACF/GK, MSD-based D, stored-vs-step consistency (corr, slopes, RMSE), rotational correlation.
- `trajectory_running_integrals.npz`: lag arrays, normalized VACF, running integrals, MSD, rotation correlation arrays.

## Reproduction commands
```
python code/round12_prepare_data.py
python code/round12_audit_code.py
python code/round12_endpoint_molecular.py --device cuda --resume
python code/round12_parameterization.py
python code/round12_precision.py --device cuda
python code/round12_representation.py --device cuda --val-n 128
python code/round12_intermediate_checkpoints.py --device cuda --val-n 128
python code/round12_short_rollouts.py --models all --ensembles nve,nvt
python code/round12_aggregate_short.py
python code/round12_trajectory_consistency.py
python code/round12_build_outputs.py
python -m pytest -q code/test_round12_diagnostics.py  # or direct python
```
