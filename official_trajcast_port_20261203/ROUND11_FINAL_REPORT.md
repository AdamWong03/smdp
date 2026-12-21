# ROUND11_FINAL_REPORT

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization). Branch: `research/official-trajcast-port-20261203`; snapshot repository `/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127`; previous committed snapshot **`6df0f21`** (Round-11 launch/audit snapshot follow-up to `3eb3398`, which was parented on `7d17627`). Main sync commit hash is recorded in `results/round11/COMMIT_INFO.json` and in the follow-up commit that updates this report. The experiment working directory is not itself a git repository; work is synchronized to the snapshot repo via `code/copy_round11_to_snapshot.py`.

## 1. Executive summary — true completion status

**All authorized Round-11 training and core simulation jobs are complete and analyzed; the remaining supercell new-state/S1/S2/S3/fixed_C GPU controls and the optional P2 thermostat sensitivity were not launched and are explicitly deferred (not completed).**

Completed:
- Third independent Water seed `20261218`: base 250k updates (400 epochs) + A/B/C 3×50k updates; selected endpoints complete; A 2×500 ps + B/C 4×2.5 ns (with saved 500 ps state/RNG and nested first-500 ps analyses) complete and analyzed; all event-free.
- Mechanism D/E: 4×50k trainings complete; 8×500 ps rollouts complete and analyzed; D/E factorial computed; all D/E runs event-free.
- Official TrajCast matched-protocol VAL0/VAL600 500 ps complete and analyzed with unified scripts; both matched rows event-free.
- Mechanism single-step summary recomputed/verified from saved raw float64 arrays; label-RMSE magnitude error corrected (R11-09).
- All Round-11 existing artifacts re-audited; 32/32 frozen 20 ps short rollouts analyzed; Round-10 VAL300/VAL900 controls and frame250ps fixed_B analyses complete; efficiency benchmarks complete.
- Manifests, `SUMMARY.json`, `COMPUTE_LOG.json`, plot_data package (52 files), all topic reports, and `PAPER_EVIDENCE_MATRIX` regenerated; stale postprocess watcher stopped (R11-10); no project GPU process remains.
- Training budget fully consumed exactly at cap: **600,000 trained updates** = seed3 base 250k + seed3 A/B/C 150k + D/E 200k; selected checkpoints total **596,250** updates (248,750 + 150,000 + 197,500). No additional training, no architecture/loss/data/selection-rule changes, no TEST or long-run checkpoint selection.

Not launched / deferred (explicitly remaining, no results claimed):
- Supercell new-state/S1/S2/S3/fixed_C GPU controls and second-seed B transfer on frame100ps/frame400ps states (states extracted+QC only; all shared GPUs remained occupied by other users; R11-11). Partial Round-10 fixed_B 2.5 ns supercell (~473,558/500,000 steps) remains excluded (R11-05).
- Optional P2 thermostat sensitivity (tdamp 50 vs 100 fs) not executed (budget-deferred; no claim).
- Matched 2.5 ns extensions for Official/D-E not launched (no performance-based selection; all matched evidence is 500 ps).

## 2. State at sync

- 2026-12-21 ~21:42 CST GPU check: GPUs 0–5 all occupied by other users' processes (free memory 1.6–47.6 GiB; utilization 35–100%); no project training/rollout process running. Stale `round11_postprocess_watcher.sh` PID 2695443 was stopped after verifying all expected `COMPLETED` markers and `analysis_v2/events/vdos_windows/com_coupling` outputs existed (R11-10).
- Watcher logs confirm: seed3 base completed 2026-12-19 15:34 CST, A/B/C continuations completed 19:29/21:35 CST, all seed3 rollouts finished 2026-12-20 13:25 CST; D/E 8 rollouts finished 2026-12-19 00:03 CST; Official matched VAL0/VAL600 completed 2026-12-18 22:13:56 / 23:45:00 CST.
- Disk: `/data2` 12 TB used / 2.8 TB free at 01:29 CST check; result_dir_usage recorded in `COMPUTE_LOG.json`. Raw trajectories/checkpoints/raw mechanism arrays remain outside Git and are listed in `trajectory_manifest.csv` / `LARGE_ARTIFACTS_EXTERNAL.json`.

## 3. Training endpoints and budget (all complete)

| Run | Role / source | Epochs / trained updates | Selected epoch / updates | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | Selection loss | Actual train time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `dsrt_round11_water_v1_seed20261218` | seed3 base | 400 / 250,000 | 398 / 248,750 | 4.6999e-4 | 1.6772e-4 | 1.1602e-4 | 85,228.67 |
| `round11_water_A_seed20261218_50k` | seed3 A | 80 / 50,000 | 80 / 50,000 | 4.2295e-4 | 1.5011e-4 | 9.3230e-5 | 16,627.79 |
| `round11_water_B_seed20261218_50k` | seed3 B | 80 / 50,000 | 80 / 50,000 | 4.1939e-4 | 1.4882e-4 | 9.1642e-5 | 21,667.65 |
| `round11_water_C_seed20261218_50k` | seed3 C | 80 / 50,000 | 80 / 50,000 | 4.1943e-4 | 1.4877e-4 | 9.1609e-5 | 14,107.96 |
| `round11_water_D_seed20261204_50k` | seed1 D (prop pos/cur vel) | 80 / 50,000 | 79 / 49,375 | 4.3163e-4 | 1.5383e-4 | 9.7674e-5 | 18,782.86 |
| `round11_water_E_seed20261204_50k` | seed1 E (cur pos/prop vel) | 80 / 50,000 | 79 / 49,375 | 4.2795e-4 | 1.5201e-4 | 9.5558e-5 | 18,804.02 |
| `round11_water_D_seed20261214_50k` | seed2 D (prop pos/cur vel) | 80 / 50,000 | 79 / 49,375 | 4.2603e-4 | 1.5053e-4 | 9.4001e-5 | 16,670.40 |
| `round11_water_E_seed20261214_50k` | seed2 E (cur pos/prop vel) | 80 / 50,000 | 79 / 49,375 | 4.2020e-4 | 1.4814e-4 | 9.1158e-5 | 18,924.71 |

Existing seed1/2 endpoints unchanged: seed1 base 4.5063e-4/1.6022e-4 (400/250000), A 4.4472e-4/1.5799e-4, B 4.2592e-4/1.5147e-4, C 4.2303e-4/1.5044e-4; seed2 base 4.5392e-4/1.6056e-4 (398/248750), A 4.2514e-4/1.5042e-4, B 4.1998e-4/1.4811e-4, C 4.3203e-4/1.5239e-4. Official published endpoint for scale: 1.0033e-4 Å / 5.0445e-5 Å/fs (pretrained external checkpoint, not equal-budget).

Lineage/init verified from logs and metadata for all 8 new runs: seed3 A/B/C log line 1 initialized from seed3 base `best.pt` (missing collective keys 0/18/18); D/E log line 1 initialized from corresponding seed1/2 base (missing keys 18); checkpoint SHA-256 and metadata appended to `results/round11/lineage_audit.json` (16 entries) and `checkpoint_manifest.csv`. Seed2 D/E initial shared-GPU OOM cleanly restarted (R11-04). Compute times are shared-GPU wall-clock recorded by trainer (`actual_training_seconds`), not exclusive GPU-hours.

## 4. Third-seed Water results (completed)

Binaries/analysis sources: `results/round11/water_three_seed/` (`three_seed_endpoint_metrics.csv`, `three_seed_rollout_summary.csv`, `three_seed_paired_differences_500ps.csv`, `three_seed_paired_differences_2p5ns.csv`, `third_seed_status.json`), `results/round11/plot_data/water_runs_summary.csv` (43/43 completed rows), per-trajectory `analysis_v2.json/events.json/vdos_windows.json` in run directories.

### 4.1 Seed3 500 ps / nested first-500 ps endpoints and long-time raw values

| Model | VAL | Trajectory | T (K) | RDF RMSE O–O/O–H/H–H | D ± SD (Å²/ps) | abs D err | KE int/total (eV) | Event | VDOS H/O |
|---|---:|---|---:|---|---:|---:|---|---|---|
| seed3 A | 0 | 500 ps | 301.23±17.87 | 0.1008/0.0573/0.0493 | 0.0769±0.0037 | 0.1126 | 2.917/7.372 | none | 0.9241/0.9545 |
| seed3 A | 600 | 500 ps | 301.11±17.87 | 0.0839/0.0480/0.0430 | 0.0867±0.0105 | 0.1028 | 2.902/7.368 | none | 0.9307/0.9581 |
| seed3 B | 0 | nested first 500 ps of 2.5 ns | 301.04±17.90 | 0.0827/0.0480/0.0431 | 0.0842±0.0100 | 0.1053 | 2.856/7.372 | none | 0.9361/0.9600 |
| seed3 B | 600 | nested first 500 ps of 2.5 ns | 301.07±17.81 | 0.0904/0.0520/0.0480 | 0.0708±0.0149 | 0.1186 | 2.887/7.381 | none | 0.9315/0.9589 |
| seed3 C | 0 | nested first 500 ps of 2.5 ns | 301.06±17.83 | 0.0829/0.0475/0.0428 | 0.0871±0.0097 | 0.1023 | 2.876/7.377 | none | 0.9359/0.9617 |
| seed3 C | 600 | nested first 500 ps of 2.5 ns | 301.08±17.83 | 0.0761/0.0443/0.0428 | 0.0792±0.0081 | 0.1102 | 2.869/7.361 | none | 0.9338/0.9637 |

### 4.2 Seed3 formal 2.5 ns (500k steps, 500001 frames) raw values

| Model | VAL | T (K) | RDF RMSE O–O/O–H/H–H | D ± SD (Å²/ps) | abs D err | KE trans/rot/int/total (eV) | Event | VDOS pre-event H/O (24×100 ps) |
|---|---:|---:|---|---:|---:|---|---|---|
| seed3 B | 0 | 301.13±17.85 | 0.0807/0.0467/0.0413 | 0.0824±0.0170 | 0.1071 | 2.176/2.319/2.863/7.358 | none | 0.9341/0.9599 |
| seed3 B | 600 | 301.13±17.84 | 0.0811/0.0469/0.0431 | 0.0823±0.0171 | 0.1072 | 2.176/2.319/2.871/7.366 | none | 0.9343/0.9613 |
| seed3 C | 0 | 301.14±17.87 | 0.0807/0.0471/0.0416 | 0.0837±0.0151 | 0.1058 | 2.179/2.327/2.862/7.369 | none | 0.9354/0.9612 |
| seed3 C | 600 | 301.17±17.82 | 0.0833/0.0484/0.0433 | 0.0807±0.0142 | 0.1087 | 2.168/2.317/2.879/7.364 | none | 0.9324/0.9603 |

Seed3 B vs C paired 2.5 ns differences (B−C): VAL0 ΔD −0.0013, Δabs D error +0.0013, ΔRDF O–O 0.0000, ΔKE internal +0.0011 eV; VAL600 ΔD +0.0015, Δabs D error −0.0015, ΔRDF −0.0022, ΔKE internal −0.0077 eV. B and C are essentially indistinguishable in seed3.

### 4.3 Three-seed comparative findings (full tables in `ROUND11_WATER_THREE_SEED_RESULTS.md`)

- Seeds 1/2 unchanged: B vs A improved absolute D error by ~0.10 Å²/ps and internal KE by ~0.47–0.54 eV in all 4 seed×VAL 0.5 ns pairs; seed2 B remains ~39–46% below formal reference; seed1 B/C near reference on 0.5 ns; seed1 C VAL600 0.5 ns event at 309.5 ps; seed1 C VAL0 2.5 ns event at 864.8 ps (pre-event normal-state D 0.2038±0.0325 reported separately); seed2 C low-D collapse at 0.5/2.5 ns.
- Seed3 does **not** replicate a large B advantage: all A/B/C are low-D (0.071–0.087 vs ref 0.1895), high RDF O–O error (0.076–0.101), high internal KE (2.86–2.92 eV vs source 2.398 eV), all event-free; B−A abs-D difference only −0.0073 (VAL0) / +0.0158 reversal (VAL600), internal KE B−A −0.061/−0.015 eV; B≈C on all long-time metrics at both 500 ps nested and 2.5 ns.
- Seed3 endpoint base 4.6999e-4, A 4.2295e-4, B 4.1939e-4, C 4.1943e-4 (B≈C single-step); single-step accuracy again does not predict long-time quality or stability.
- **Q1:** three-seed B>A direction repeated in 5/6 abs-D cells, 6/6 internal KE, 5/6 RDF O–O, but magnitude seed-dependent and seed3 all-model failure shows no calibrated/universal B advantage. **Q2:** no uniform B>C: seed2 strongly B, seed1 mixed/events + C better on VAL600 2.5 ns, seed3 B≈C. **Q3:** single-step not sufficient.

## 5. Mechanism D/E and corrected single-step numerics

- **Corrected magnitude (R11-09):** recomputed from saved raw float64 arrays (`runs/round11_mechanism_single_step_raw/raw_*.npz`, 273 MB local outside Git; `code/round11_recompute_mechanism_summary.py` → `results/round11/mechanism/recomputed_summary.json`, max field diff vs pre-recompute backup `5.75e-9`). Max absolute single-step label-RMSE change vs variant C is **`3.968630e-7 Å` position** (seed1 C variant B; D `3.932797e-7 Å`) and **`2.616587e-7 Å/fs` velocity** (seed1 B variant B), not `≤4e-8 Å / ≤1.4e-8 Å/fs` as earlier narrative claimed; per-row tables were correct. Ratios to typical DSRT TEST RMSE (~4.2e-4 / 1.5e-4) are ~0.09% / ~0.17%.
- Single-step raw verified group means: Δdisp RMS D `7.58e-6 Å`, E `6.60e-7`, B `7.64e-6`; Δvel D `3.64e-6`, E `2.45e-7`, B `3.66e-6 Å/fs`; Δcollective scalar D/B `5.6e-4–1.5e-3`, E exactly 0; Δcollective vector D `3.0–4.3e-5`, E `1.4e-6–1.1e-5`, B `3.05–4.30e-5`. Per-k: D/B phase mean `0.032150–0.032167 rad` (max `0.042719–0.042742`), scalar RMS `0.005533–0.008099`, vector RMS D `0.001239–0.001427`, B `0.001260–0.001444`; E phase/scalar 0, vector RMS `0.000150–0.000259`.
- 20 ps frozen short rollouts: 32/32 complete/analyzed, all event-free (max assigned O–H 1.1858 Å, max exchange count 0); variant means C T 299.270 K/KEint 2.7141/KEtot 7.4631 eV; D 299.019/2.6463/7.4307, final pos diff 2.9959 Å, vel diff 0.018389 Å/fs; E 299.444/2.6610/7.4320, 2.8915 Å/0.018801; B 299.093/2.6928/7.4515, 2.8556 Å/0.018723; per-group T mean range 295.97–302.12 K. Sensitivity only.
- D/E 8×500 ps all complete and event-free. Factorial effect means over 4 seed×VAL cells: absolute D error position `−0.02158` (4/4 neg), velocity **`−0.05950` (4/4 neg)**, interaction `−0.02335` (3/4 neg); RDF O–O position `−0.00696` (2/2), velocity **`−0.07315` (4/4 neg)**, interaction `−0.02474` (3/1); internal KE position `+0.03602` (1 neg/3 pos), velocity **`−0.24769` (3 neg/1 pos; exception seed1 VAL600 C-event baseline +0.014)**, interaction **`−0.31584` (4/4 neg)**; VDOS H (2 seed2 cells only) velocity `+0.07227` (2/2), O `+0.06442` (2/2). Position-alone D behaves C-like (seed2 D 0.016–0.017 Å²/ps, abs err 0.172–0.173, internal KE 3.29–3.30 eV; seed1 D abs err 0.0712/0.0396) and does not rescue; proposed-velocity source (E/B) drives improvement. Seed1 C VAL600 baseline event at 309.5 ps distorts signed/block-D and T factorial means (+0.113 Å²/ps, +2.08 K) and is reported with caveat; D/E all event-free. Endpoint factorial effects tiny (~1e-6–1e-5 Å, seed-dependent signs). Full tables: `results/round11/mechanism/de_500ps_runs_summary.csv`, `de_500ps_factorial_contrasts.csv`, `de_endpoint_factorial.csv`, `de_training_endpoints.csv`, `de_factorial_analysis.json`, report `ROUND11_FUTURE_CONDITIONING_MECHANISM.md`.

## 6. Official TrajCast matched 500 ps (completed)

Both matched-protocol runs completed and analyzed with unified scripts (`results/round11/official_trajcast/traj_published_matched_val{0,600}_500ps/`, `matched_unified_summary.json`, `matched_unified_comparison.csv` (30 unique rows), `matched_contrasts.csv`; plot_data copies).

| Row | VAL | T (K) | RDF RMSE O–O/O–H/H–H | D ± SD (Å²/ps) | abs D err | KE trans/rot/int/total (eV) | Event | VDOS H/O |
|---|---:|---:|---|---:|---:|---|---|---|
| Official native reanalysis (not matched) | 0 | 300.630±17.969 | 0.02220/0.01349/0.01218 | 0.207424±0.025963 | 0.017961 | 2.466/2.472/2.400/7.338 | none | n/a estimator |
| **Official matched** | 0 | 300.6285±17.8670 | 0.022339/0.012154/0.011885 | **0.192410±0.029409** | **0.002947** | 2.454/2.471/2.407/7.332 | none (max count 0; max O–H 1.1831 Å) | 0.986121/0.989143 |
| **Official matched** | 600 | 300.6355±17.8709 | 0.022329/0.013078/0.012743 | **0.216792±0.013279** | **0.027329** | 2.438/2.478/2.407/7.323 | none (max count 0; max O–H 1.1875 Å) | 0.989092/0.990456 |

- Matched VAL0 vs native reanalysis: ΔD `−0.015014`, abs error 0.00295 vs 0.01796; O–H RDF −0.001339; T −0.0017 K; KE internal +0.0070 eV — confirms momentum protocol matters (R11-02).
- Official matched VAL600 minus matched VAL0: ΔD `+0.024382`, O–H +0.000924, H–H +0.000858, T +0.0070 K, VDOS H +0.0030/O +0.0013; both stable and reference-like.
- Comparison: Official matched abs D error (0.00295/0.02733) is much smaller than seed2/seed3 DSRT models (0.073–0.175) and comparable to/better than best seed1 B/C normal-state runs (0.011–0.012), with no events; RDF O–O 0.022 slightly above seed1 B/C 0.014–0.019 but far below seed2/seed3; endpoint RMSE ~4×/3× better. Caveats: external pretrained FP64 checkpoint vs DSRT FP32 local budget; 2 initial states ×500 ps on one official seed; no matched 2.5 ns; shared-GPU model-only observed cost Official FP64 310 ms/2.26 GB vs DSRT FP32 29–88 ms/~160 MB (not equal-precision speedup). Initial matched VAL0 GPU0 launch killed rc=137 at 15:52 CST, restarted GPU1 (R11-08).

## 7. Supercell, Quartz, efficiency, thermostat status

- Spectral replication audit complete: Water modes 32/32→32/256 (32 shared/224 new), Quartz 18/18→18/142 (18/124); S2 training-cell norm preserves tiling ratio 1.0 (max diff 0.0 FP64 / 4.66e-10 / 6.24e-10 FP32), S3 current-cell norm breaks scaling ratio 0.125 Water / 0.126761 Quartz (max diff 8.55e-4 / 7.10e-4); full-model first-tile tiled consistency FP32 Water 3.986e-6 Å/3.055e-7 Å/fs, Quartz 1.188e-6/8.66e-8. S3 diagnostic-only, not replication-equivalent.
- Existing Water supercell results unchanged: state0 500 ps reference D 0.225908±0.016383, fixed_B 0.2838±0.0195 (no events, T 300.12 K, O–O RDF 0.0327, internal KE 18.428 eV), orig_B event 408.8 ps, A event 43.0 ps; common 20–400 ps fixed_B vs orig_B D 0.2819±0.0175 vs 0.3444±0.0040 (abs err 0.0560 vs 0.1185), RDF O–O 0.0322 vs 0.0545; A 20–40 ps T 302.17±6.47 K, KE 18.566/18.565/22.785/59.916 eV, RDF 0.0540/0.0387/0.1075, D not estimable. frame250ps fixed_B 500 ps: T 300.07±6.19 K, RDF 0.0341/0.0206/0.1086, D 0.2976±0.0135 (abs err +0.0717), no events, KE 20.828/20.116/18.417/59.361 eV.
- New supercell states extracted+QC only: frame100ps T 292.72 K, SHA `5a0ff323…`; frame400ps T 300.19 K, SHA `a2dde0ed…`; **no GPU rollouts launched (deferred R11-11)**. Partial fixed_B 2.5 ns supercell (~473,558/500,000 steps) excluded (R11-05).
- Quartz 15 ns reused; full-production Si–O RDF C<B 3/4 vs first-block 4/4 kept separate; 15 ns PE unavailable; no new large Quartz MD.
- Efficiency: model-only benchmark (shared L40S) and 20-step propagation benchmark completed; shared-load/FP64-vs-FP32 caveat retained; details in `ROUND11_EFFICIENCY_AND_SCALING.md`. Parameters A 2,357,616; B/C 2,365,642 (+8,026, +0.34%); Fourier O(NK) phase/O(NKC) aggregation; fixed cutoff grows K with volume.
- Thermostat P2: not executed / budget-deferred; no thermostat-insensitivity claim.

## 8. Anomalies (full register `results/round11/anomaly_register.csv`, 27 rows)

Round-11 additions:
- **R11-01** seed1 A/B metadata `initialized_from_pretrained=false` due resume overwrite; logs/hashes/first-epoch metrics prove correct base init; no retraining.
- **R11-02** Official historical 500 ps native angular-only/100 not matched; matched script added backward-compatibly; native vs matched separated.
- **R11-03** S3 current-cell normalization breaks exact supercell tiling scaling (0.125 Water / 0.126761 Quartz); S2 ratio 1.0; S3 diagnostic-only.
- **R11-04** D/E seed2 initial parallel launch on shared GPU5 hit CUDA OOM; cleanly restarted on separate GPUs same config/seed/init; logged.
- **R11-05** Round-10 fixed_B 2.5 ns supercell partial stopped ~473,558/500,000 steps; no RNG/state/COMPLETED; excluded.
- **R11-06** Round-10 VAL300/VAL900 2.5 ns completed post-report and unanalyzed; recovered, all analyses rc=0, event-free; additional initial-state controls.
- **R11-07** inherited audit corrections carried (Quartz RDF windows, Water VDOS estimators, Quartz 15 ns PE unavailable, C VAL0 full vs normal-state separated).
- **R11-08** Official matched VAL0 initial GPU0 launch killed externally rc=137 at 2026-12-18 15:52 CST; restarted on GPU1 with same config/checkpoint; completed 22:13:56 CST; killed attempt produced no completed trajectory.
- **R11-09** mechanism narrative single-step label-RMSE change magnitude error (claimed ≤4e-8 Å / ≤1.4e-8 Å/fs; raw-verified max 3.9686e-7 Å / 2.6166e-7 Å/fs); corrected from raw float64 arrays; per-row tables unchanged; old range retracted.
- **R11-10** stale `round11_postprocess_watcher.sh` PID 2695443 alive after all expected analyses completed; stopped during sync after verification; no own training/rollout process remained.
- **R11-11** supercell new-state/S1-S2-S3/fixed_C GPU controls and second-seed transfer not launched (frame100ps/frame400ps extracted+QC only; all shared GPUs occupied by other users at 2026-12-21 21:42 CST, free 1.6–47.6 GiB, util 35–100%); P2 thermostat budget-deferred; recorded as deferred, no results claimed.
- Existing excluded/retracted assets remain excluded (bad-unit Water reference, bad-unfix reference, old COM-artifact claims, wrong-label supercell velocities, old Quartz collapse/S_Si, historical native Official not matched).

## 9. Remaining tasks (explicit; not hidden in completed claims)

1. **Supercell controls (authorized, not launched due shared-GPU occupation):** on extracted frame100ps/frame400ps states, run 50–100 ps diagnostics for S1 (orig_B)/S2 (fixed_B)/S3 (fixed_B current-cell norm)/fixed_C, then 500 ps S1/S2/fixed_C across ≥3 initial states as resources permit; S3 ≥1 precommitted 500 ps; second training seed B (`runs/dsrt_independent_water_B_50k/best.pt`) transfer on ≥1 additional state. Use pre-registered protocol with common 20–400 ps pre-event windows and 1536 reference 0.225908±0.016383; no new large 2.5 ns supercell. Check GPU availability and launch under monitored queue when safe; do not modify frozen model configs/weights.
2. **P2 thermostat sensitivity (optional, budget-deferred):** existing B/C seeds, one fixed state, tdamp 50 vs 100 fs, 100–200 ps, all runs retained, appropriate short-window caveats. No claim now.
3. **Matched 2.5 ns extensions (Official/D-E):** deferred; not launched; no performance-based selection.
4. **Seed3 remaining scope:** none authorized beyond completed A/B/C rollouts/2.5 ns; no extra training allowed (600k cap fully used).
5. Commit/push any later completed results to `research/official-trajcast-port-20261203` keeping large assets outside Git.

## 10. Files, regenerated artifacts, verification commands

- Regenerated at sync: `results/round11/{SUMMARY.json,COMPUTE_LOG.json,MANIFEST.json,checkpoint_manifest.csv,trajectory_manifest.csv,anomaly_register.csv,lineage_audit.json}`; `results/round11/water_three_seed/*`; `results/round11/official_trajcast/matched_*`; `results/round11/mechanism/{recomputed_summary.json,de_*.csv,de_factorial_analysis.json,frozen_intervention_single_step.{json,csv}}`; `results/round11/plot_data/` (52 files incl. `water_runs_summary.csv` 43/43 completed, `endpoint_metrics.csv` 28/28 available, `official_comparison.csv` 30 rows, `matched_unified_comparison.csv` 30 rows, `de_*`, `three_seed_*`; `MANIFEST.json`).
- Reports updated: `ROUND11_FINAL_REPORT.md`, `ROUND11_WATER_THREE_SEED_RESULTS.md`, `ROUND11_FUTURE_CONDITIONING_MECHANISM.md`, `ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md`, `ROUND11_PAPER_EVIDENCE_MATRIX.md`, `ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md`, `ROUND11_EFFICIENCY_AND_SCALING.md`, `ROUND11_THERMOSTAT_SENSITIVITY.md`, `ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md` (completion addendum); `ROUND11_EXPERIMENT_INVENTORY.md` kept as historical pre-launch baseline.
- Scripts: `code/round11_completion_analysis.py` (third-seed/D-E/Official tables), `code/round11_recompute_mechanism_summary.py` (raw-array verification), `code/build_round11_manifests.py`, `code/round11_build_plot_data.py` / `code/rebuild_round11_plot_data.sh`, `code/copy_round11_to_snapshot.py`; analysis wrappers `code/round11_analyze_water_rollout.sh`, `code/round11_analyze_official_matched.sh`.
- Verification commands (all run successfully at sync):
  - `/data1/wyd/envs/mlip/bin/python code/round11_recompute_mechanism_summary.py` → 16 rows verified, max field diff 5.75e-9 vs pre-recompute backup.
  - `/data1/wyd/envs/mlip/bin/python code/round11_completion_analysis.py` → third-seed/DE/official tables regenerated; unified comparison deduplicated to 30 unique rows.
  - `bash code/rebuild_round11_plot_data.sh` → 52 files, 43/43 water runs completed, 28/28 endpoints available.
  - `/data1/wyd/envs/mlip/bin/python code/build_round11_manifests.py` → 21 checkpoints, 79 trajectories, 32/32 short rollouts, COMPUTE_LOG 13 jobs.
  - Raw arrays at `runs/round11_mechanism_single_step_raw/raw_*.npz` (4×69 MB, outside Git) + `pre_recompute/` backups; large checkpoints/trajectories remain outside Git under `runs/`, `results/round*`, `size_generalization/`.

## 11. Git commit / push

- Snapshot repo: `/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127`, branch `research/official-trajcast-port-20261203`, previous HEAD `6df0f21`.
- All Round-11 code/configs/reports/small structured results/plot data copied to snapshot under `official_trajcast_port_20261203/` via `code/copy_round11_to_snapshot.py` (large `.pt`/`.extxyz`/raw `.npz` excluded and listed in `results/round11/LARGE_ARTIFACTS_EXTERNAL.json`).
- **Main sync commit:** `b0bc3105c471152ef30ec04a67698ec744130677` (short `b0bc310`, parent `6df0f21`), message `Round 11 completion sync: third seed, D/E factorial, matched Official 500 ps, raw-verified mechanism correction, regenerated reports/manifests/plot data`; 263 files changed (+1,713,713/−818), including updated reports, code, configs, manifests/SUMMARY/COMPUTE_LOG, three-seed/D-E/Official tables, corrected raw-verified mechanism CSV/JSON, and 52-file plot_data package. Twenty large per-run `analysis_v2.json` files (>2 MB; ~268 MB raw) were excluded from Git and recorded in `LARGE_ARTIFACTS_EXTERNAL.json` (85 excluded artifacts total, 139.1 GiB including trajectories/checkpoints/raw npz); canonical summary tables/reports/plot data remain in Git. Pushed to `origin/research/official-trajcast-port-20261203`.
- **Follow-up commit:** updates `results/round11/COMMIT_INFO.json` and this report with the exact main-sync commit hash; its own final HEAD hash is reported in the assistant final report and `git log -1` on the branch. Both commits are on `origin/research/official-trajcast-port-20261203`.
- Large checkpoints, trajectories, raw mechanism arrays, and large per-run `analysis_v2.json` raw analysis outputs remain outside Git (`runs/`, `results/round*`, `size_generalization/`); external list in `results/round11/LARGE_ARTIFACTS_EXTERNAL.json`; canonical summaries/tables/plot data are in the snapshot.
