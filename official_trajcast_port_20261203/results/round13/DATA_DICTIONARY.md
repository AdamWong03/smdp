# ROUND13 STAGE-1 DATA DICTIONARY

All new Round-13 files live under `results/round13/`, `configs/round13*`, `code/round13*`, `runs/round13_*`; Round 11/12 files are untouched. All reported RMSE primary metrics use global `sqrt(mean atom-component MSE)` unless explicitly labeled per-frame.

## Top level
- `learning_curves.csv/.json`: 8 runs x 10 evaluation points (steps 2500..25000), VAL1250 overall/H/O RMSE, endpoint/proposal losses, interval raw grad norm mean/p95/max, NaN/Inf counts, LR, elapsed.
- `run_summary.csv/.json`: frozen training metadata per run: alpha/beta, parameter count, init-state hash, first-batch signature, best step/selection loss, checkpoint paths and compact best VAL/TEST metrics.
- `endpoint_summary.csv/.json`: full per-run x checkpoint(best; final if different) x split(VAL1250/TEST1000) evaluation rows: endpoint overall/H/O RMSE/MAE, proposal/refinement overall/H/O RMSE, refinement gain fractions, correction/target cosine and ratio, molecular geometry, displacement/velocity mode decompositions, KE biases/MAE, etc.
- `relative_changes.csv`: per-run metric relative to Official reference and to P0 same-seed (`pct_improvement_vs_p0_same_seed` positive = better; `pct_change_vs_official` negative = better than Official).
- `official_reference.json`: Round-12 verified Official VAL/TEST reference metrics and sources.
- `significance_by_seed.csv`, `significance_summary.csv`, `significance_tests.json`: paired-frame bootstrap (2000 resamples, pre-registered 2% practical threshold + 95% CI excluding 0) per variant vs P0; both seed passes required.
- `collective_summary.csv/.json`: collective scalar/vector relative residual, output change and with-vs-without collective endpoint error change at epoch20 (step12500) and best on VAL1250.
- `collective_seed_gap.csv`: seed1 vs seed2 collective diagnostics gap per variant/checkpoint.
- `short_rollout_model_summary.csv/.json`: 640 fs NVE aggregate per run/checkpoint: finite rate, topology anomaly counts, max O-H, paired internal KE drift vs Official (mean/std/median/CI), T, KE modes.
- `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`: per-config summary and paired Official differences (16 fixed VAL frames).
- `short_rollout_per_step.csv`: all per-step rows for K in 0..128 steps.
- `short_rollout_seed_gap.csv`: seed1-vs-seed2 paired internal KE drift gap.
- `p3_coefficients.json`, `p3_target_rms.csv`, `p3_fit_pass_diagnostics.json`: TRAIN-5000-only COM-relative optimal coefficients and TRAIN/VAL target-RMS comparison.
- `preflight_p0_equivalence.json`, `preflight_com_consistency.json`, `preflight_scheduler_resume.json`: preflight gate evidence.
- `seed_alignment_audit.json`: verifies identical init state and first-batch sampling order across variants within each seed.
- `q_answers.json`, `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`, `LARGE_ARTIFACTS_EXTERNAL.json`, `COMMIT_INFO.json` (when present): provenance.
- `plots/fig01..fig07*.png`: learning curves, endpoint comparison, H/O improvement, molecular modes, collective residual, short-rollout KE drift, significance forest.
- `tests/test_round13_preflight.log`: ALL PASS 5/5.
- `_work/eval/`, `_short_work/`: local per-run work caches/per-frame CSVs; not in Git snapshot, listed in LARGE_ARTIFACTS_EXTERNAL.
- `ROUND13_STAGE1_REPORT.md`: main report in experiment directory (also snapshot root).

## Training run directories (outside Git)
`runs/round13_<variant>_<seed>/`: `config.json`, `metadata.json`, `training_curve.jsonl`, `best.pt`, `best_meta.json`, `stage1_final.pt`, `last.pt`, `checkpoints/epoch_0020.pt`, `checkpoints/epoch_0020_meta.json`, `stage1_complete.json`, `status.json`. All weights are outside Git and hashed in `LARGE_ARTIFACTS_EXTERNAL.json`.

## Reproduction commands
```
python code/round13_fit_p3.py
python code/test_round13_preflight.py
# train each of 8 runs (inference/eval separate):
python code/round13_train.py --variant P0 --seed-name seed1
...
python code/round13_eval.py --run-id P0_seed1
python code/round13_short_rollouts.py --run-id P0_seed1
python code/round13_aggregate.py
python code/round13_build_outputs.py
```
