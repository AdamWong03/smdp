# ROUND13 STAGE-2 DATA DICTIONARY

All new Stage-2 outputs are under `results/round13_stage2/`, `configs/round13_stage2.json`, `code/round13_stage2_*`, `runs/round13_stage2_<line>/`; Stage-1 files under `results/round13/`, `runs/round13_*` and reports remain read-only. Primary RMSE is global `sqrt(mean atom-component MSE)`.

## Top level
- `full_training_curves_0_100k.csv/.json`: seamless concatenation of Stage-1 0–25k and Stage-2 25k–100k VAL1250 curves (4 lines × 40 points =160 rows): Pos/Vel/H/O RMSE, loss, grad norm mean/p95/max, NaN/Inf, LR.
- `stage2_training_curves.csv`: Stage-2-only rows (120 points).
- `run_summary.csv/.json`: per-line 25k→100k continuation metadata, best step/loss, final VAL metrics, elapsed.
- `node_endpoint_summary.csv/.json`: per line × fixed node (40k,60k,80k,100k,stage2_best) × split (VAL1250/TEST1000): endpoint overall/H/O, proposal/refinement, molecular geometry, displacement/velocity modes, KE MAE.
- `relative_changes_vs_p0.csv`, `relative_changes_vs_official.csv`: metric changes.
- `p3_vs_p0_significance_by_seed.csv`, `p3_vs_p0_significance_summary.csv`, `p3_vs_p0_significance.json`: paired-frame bootstrap 2000 reps for P3−P0 at every node/split/metric.
- `tail_3point_val_points.csv`, `tail_3point_mean_val.csv`, `tail_3point_improvement.csv`, `tail_3point_summary.csv/json`: 90k/95k/100k VAL1250 checkpoint means and P3-vs-P0 improvement.
- `node_collective_summary.csv/json`, `node_collective_seed_gap.csv`: collective scalar/vector residual, leave-collective-out single-step change, seed gaps at every node.
- `short_rollout_model_summary.csv/json`, `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`, `short_rollout_seed_gap.csv`: 640 fs NVE short-rollout stats at every node (16 configs, paired internal KE drift vs Official).
- `nvt100ps_summary.csv/json`, `nvt100ps_seed_gap.csv`: 100 ps NVT results for 4 lines × VAL0/VAL600 at stage2_best, Official matched 100 ps and Reference MD reference row: temperature, mode KE/effective T, D, D errors vs Reference MD/Official, RDF RMSE vs Official snapshot and Reference MD, topology/OH/nearest-O, rotational correlation.
- `q_answers.json`: structured answers for core questions; `post_training_audit.json`: exact 300,000 added steps, state/LR/snapshot and Stage-1 protection audit.
- `SUMMARY.json`, `COMPUTE_LOG.json`, `MANIFEST.json`, `DATA_DICTIONARY.md`, `anomaly_register.csv`, `LARGE_ARTIFACTS_EXTERNAL.json`, `COMMIT_INFO.json`: provenance/manifests.
- `preflight_resume_audit.json` and `tests/preflight_resume_audit.log`: zero-step resume gate.
- `plots/fig01..fig06*.png`: full learning curves, node endpoint metrics, 100k P3 improvement, collective residual, short-rollout KE drift, 100ps NVT diagnostics.
- `nvt100ps/{line}_val{0,600}_100ps/`: full 100 ps NVT trajectories (large, outside Git; listed in LARGE_ARTIFACTS_EXTERNAL).
- `nvt100ps_analysis/{line}_val{0,600}_100ps/`: `analysis_v2.json` (T, KE, RDF, MSD fits), `events.json`, `traj_metrics.json` (0.1 ps COM/O D, rotation correlation, topology), analysis logs.
- `nvt100ps_refs/`: Official first-100-ps analyses and Reference MD npz metrics.
- `_work/eval/`: per-node per-frame gz CSVs and summaries (local internal work cache); `_short_work/`: per-node short rollout caches.

## Reproduction commands
```
python code/round13_stage2_preflight.py
python code/round13_stage2_train.py --variant P0 --seed-name seed1   # (and other 3 lines)
python code/round13_stage2_eval.py --line P0_seed1
python code/round13_stage2_short_rollouts.py --line P0_seed1 --node 100k  # every node
python code/round13_stage2_nvt100ps_runner.sh <outdir> <ckpt> <frame> 20000 <gpu>
python code/round13_stage2_analyze_nvt100ps.py
python code/round13_stage2_aggregate.py
python code/round13_stage2_post_audit.py
python code/round13_stage2_build_outputs.py
```
