# ROUND-14 DATA DICTIONARY

All new Round-14 files live under `configs/round14.json`,
`code/round14_*`, `code/test_round14_preflight.py`, `runs/round14_*`,
`results/round14/`, and `ROUND14_SCREENING_REPORT.md`.  Round-11/12/13 files
are read-only.  Primary endpoint RMSE is global `sqrt(mean atom-component MSE)`.

## Core result tables
- `training_curves.csv/.json`: R14-FP64, R14-L2 (24 VAL1250 points each, 2.5k–60k) and read-only P0_seed1 control up to 60k; total/H/O Pos+Vel RMSE, loss, grad norm mean/p95/max, NaN/Inf, LR.
- `run_summary.csv/.json`: per-arm protocol/dtype/parameter/step/best/final metrics/timing/DDP provenance.
- `node_endpoint_summary.csv/.json`: all evaluated checkpoints × VAL1250/TEST1000: total/H/O Position+Velocity RMSE, molecular geometry, Proposal/Refinement, KE MAE.
- `official_factors.csv/.json`: every core metric value divided by Official (and % change).
- `molecular_geometry_ke_summary.csv/.json`: focused bond/angle/orientation/COM/rotation/O/COM/KE-partition fields and % improvement vs matched P0_seed1 node.
- `proposal_refinement_summary.csv/.json`: proposal endpoint, refinement gain, correction RMS/cosine and worsened frames.
- `node_collective_summary.csv/.json`: collective scalar/vector residual RMS, output changes, and leave-collective-out endpoint RMSE change.
- `paired_bootstrap_vs_p0_seed1.csv/.json`, `paired_bootstrap_summary.csv`: 2000-rep paired-frame bootstrap CIs for each new arm/node/split/metric vs P0_seed1 same-budget node (`best` vs P0 `best60k`).
- `paired_bootstrap_vs_official.csv/.json`: supplemental paired-frame bootstrap vs Official.
- `cliff_evaluation.json/.csv`: pre-registered 60k VAL cliff (`P0_seed1` 7.111e-4 Å pos / 2.512e-4 Å/fs vel; ≥40% position reduction requires <4.2668e-4 Å) and synchronous H/O/angle/orientation checks.
- `q_answers.json`: explicit answers to (a) FP64 main cause, (b) minimal l=2 main cause, (c) 640 fs NVE internal heating behavior.
- `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`, `short_rollout_model_summary.csv/.json`: 640 fs NVE 16 fixed VAL configurations (K=0..128, 5 fs), finite/topology/max OH/final T and paired internal KE drift/delta vs Official.
- `plots/fig01..fig07*.png`: training curves, 60k endpoint comparison, cliff threshold, molecular focus, bootstrap CIs, collective leave-out, 640 fs internal KE drift.

## Provenance / gates
- `preflight_audit.json`: zero-training gate (FP64 params/dtypes/order; L2 budget/equivariance/COM/momentum; 10-step dry runs).
- `post_training_audit.json`: read-only strict 120,000 steps, full resumable state, dtype and protected-control audit; contains `POST_AUDIT_PASS`.
- `MANIFEST.json`, `COMPUTE_LOG.json`, `SUMMARY.json`, `anomaly_register.csv/.json`, `DATA_DICTIONARY.md`.
- `LARGE_ARTIFACTS_EXTERNAL.json`: Round-14 weights/checkpoints/internal work caches/logs kept outside Git with size/SHA-256.
- `_work/eval/` per-frame gz CSVs and `_short_work/` rollout caches are internal work caches (outside Git).

## Reproduction commands
```
python code/test_round14_preflight.py --device cuda:0 --steps 10
python code/round14_train.py --arm R14-FP64 --devices 0,1,4
python code/round14_train.py --arm R14-L2 --devices 5
python code/round14_eval.py --arm all --device cuda:0
python code/round14_short_rollouts.py --arm R14-FP64 --device cuda:0
python code/round14_short_rollouts.py --arm R14-L2 --device cuda:0
python code/round14_aggregate.py
python code/round14_post_audit.py
python code/round14_build_outputs.py
```
