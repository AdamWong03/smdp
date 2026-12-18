# ROUND11_EXPERIMENT_INVENTORY

Generated: 2026-12-18 15:40 CST (before launching new Round-11 jobs). Scope: frozen DSRT-C v2 Spectrum-Future formal project in `/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203`.

## 1. Git and workspace state

- Experiment working directory is not itself a Git repository; the reproducibility snapshot repository is `/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127`.
- Branch: `research/official-trajcast-port-20261203`
- Latest committed snapshot at inventory time: `7d17627` (`Round 10: supercell 500 ps fixed_B rescue, collective dynamics, training-seed diagnostics, ablation audit`); previous commits: `f856cfc` (Round 9), `a9aa1fc` (Round 8).
- Snapshot working tree was clean at inventory time (`git status --short` empty).
- Round-11 work (this inventory, audit, new configs/scripts/results) will be committed/pushed incrementally; large checkpoints/trajectories remain outside Git in existing run/result directories.
- Existing prior-round audit files present: `PAPER_RESULTS_AUDIT.md` (78 KB, 2026-12-17), `results/paper_results_audit/` structured tables + 21 plot files, `results/paper_results_audit/MANIFEST.json`, `anomaly_register.csv`, `reference_diffusion_provenance.csv`.

## 2. Available GPU / memory / storage

`nvidia-smi` at inventory time (shared cluster; many GPUs occupied by other users; no own long-running Round-10 process alive):

| GPU | UUID | Model | Total MiB | Free MiB | Util | Visible other-process usage (MiB) |
|---:|---|---|---:|---:|---:|---|
| 0 | GPU-f48b2c84-... | RTX PRO 6000 Blackwell | 97,887 | 35,489 | 93% | 19,806 + 41,928 (other users) |
| 1 | GPU-e021d5a1-... | L40S | 46,068 | 8,966 | 100% | 33,134 + 848 (other users) |
| 2 | GPU-83ddba27-... | L40S | 46,068 | 19,213 | 20% | VLLM 24,744 + Vinice 1,389 |
| 3 | GPU-9e62da9a-... | RTX PRO 6000 Blackwell | 97,887 | 1,809 | 95% | 43,342 + 52,072 (other users) |
| 4 | GPU-18ea7690-... | L40S | 46,068 | 8,582 | 100% | 36,888 (other user) |
| 5 | GPU-ed405bf3-... | L40S | 46,068 | 4,269 | 98% | 16,409 + 2,176 + 22,552 (other users) |

- Storage `/data2`: 15 TB total, ~12 TB used, **~3.4 TB free** (77% used).
- Training peak memory (historical) ~7.1 GB; official TrajCast FP64 model-only peak ~2.3 GB.
- Scheduling decision: use GPU 2 (19.2 GB free, low current utilization) for the long third-seed base training; use GPU 0 (35.5 GB free) and/or GPU 2 for short official/mechanism jobs with `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS=1`, `nice -n 10`, and `setsid nohup`; monitor shared-GPU contention. No processes belonging to this project were running at inventory time.

## 3. Completed / running / partial / failed experiments

### Completed and reusable

- **Water 0.5 ns formal matrix**, `round6-com-v1`: original seed `20261204` A/B/C × VAL0/600 = 6 trajectories (`results/round6_water_linear/`), independent seed `20261214` A/B/C × VAL0/600 = 6 trajectories (`results/round7_water_ind05/`), each 100001 frames / 500 ps. All analyzed (`analysis_v2.json`, `com_coupling.json`, `events.json`, VDOS windows as available).
- **Water 2.5 ns B/C formal matrix**, `round6-com-v1`: original seed B/C × VAL0/600 = 4 (`results/round7_water_2p5ns/`), independent seed B/C × VAL0/600 = 4 (`results/round9_water_ind_2p5ns/`), 500001 frames each; full + C VAL0 normal-state analyses exist.
- **Quartz 15 ns B/C matrix**, `round6-com-v1`: orig_B/C and ind_B/C × VAL300/600 = 8 trajectories, 500001 frames each (`results/round7_quartz_15ns/`), `analysis.json`, `stability_v2.json`, `com_coupling.json`; audit flags full-production vs first-block RDF distinction.
- **Reference MD**: corrected 192-atom Water NVT CSVR 2.5 ns reference (`reference_md/traj.water.nvt_2p5ns`, `analysis.water.nvt_2p5ns*.json`, D `0.189463 ± 0.029100 Å²/ps`); 1536-atom equilibrated Water supercell Reference MD 500 ps (`size_generalization/traj.super.water.long.dump`, `water_super_reference.json`); candidate Quartz PPPM-BKS short controls (separate, not exact official truncation).
- **Round 10 core Water supercell 500 ps matched test**: A/orig_B/fixed_B complete 100000 steps each on `size_generalization/water_super_initial.extxyz` with `round6-com-v1`; analyses `ROUND10_WATER_SUPER_500PS_ANALYSIS.json`, collective caches.
- **Round 10 Water B/C VAL300/VAL900 2.5 ns controls**: all four trajectories completed 2026-12-17 (`results/round10_water_formal_bc/{B,C}_val{300,900}_seed42_2p5ns/`; each has `COMPLETED`, `trajectory.extxyz` ~19 GB? see storage note below; `diagnostics.csv`, state_250k; **analysis JSON not yet run** — candidate reusable asset).
- **Round 10 fixed-B second initial state 500 ps**: `results/round10_water_super_extension/fixed_B_frame250ps_500ps/` completed (`COMPLETED`, 100000 steps, 16 GB trajectory, diagnostics/protocol); analysis/report integration pending.
- **Round 10 diagnostics**: three-seed? only two seeds at present; training-seed stage report (`ROUND10_TRAINING_SEED_REPORT.md`), local relation ablation audit, Quartz corrections, efficiency table, collective dynamics report (`ROUND10_COLLECTIVE_DYNAMICS.md`).
- **Official TrajCast existing artifacts**: official Water checkpoint wrapper `reference/trajcast_published_water/published_checkpoint.pt`; published endpoint metrics `results/endpoint_metrics_published.json`; historical native-protocol 500 ps trajectory `results/long_published_val0_500ps/` (protocol file inside that directory; **native protocol uses angular-only every 100, not matched `round6-com-v1`**, so must not be treated as matched result); official rollout script `code/run_official_rollout.py` (currently hard-codes native `zero_momentum` angular-only every 100).

### Running at inventory time

- **None of this project's processes** matched `run_dsrt_rollout|train_official|run_round10|python.*code/` at inventory. Shared GPUs host other users' jobs only.
- Round-10 extension `fixed_B_2p5ns` is **not running** and is **not complete**: last log/diagnostic at step ~473,558 / 500,000 (2365 ps), trajectory file ~72 GB on disk (`results/round10_water_super_extension/fixed_B_2p5ns/`, no `COMPLETED`, no saved RNG/state file); treat as partial unless a safe continuation is explicitly recovered/versioned.

### Partial / failed / excluded

- `results/round7_water_05ns/*` partial ~17 ps assets; `results/round7_water_2p5ns_partial*`; `round10_water_super_partial`; earlier bad-unit Water reference (`reference_md/bad_units/`); bad-unfix NVT reference partial; old protocol COM-artifact trajectories; 1 ns Quartz `energy_nvt.json` reruns (not 15 ns PE); any old quartz 1 ns/partial traces with original protocol. Excluded from Round-11 formal joins.
- Round-10 `fixed_B_2p5ns` partial (above) and any Round-10 `fixed_B_frame250ps_500ps` analysis not yet present. 
- Official `results/long_published_val0_500ps` is a historical native-protocol result; useful for native sanity check only, not matched-protocol comparison.

### Storage / asset notes

- Round10 Valley `results/round10_water_formal_bc/*` occupy ~19 GB each (4 = 76 GB); extension partial 72 GB + frame250ps 16 GB; enough free space (3.4 TB) for planned runs but monitor trajectories: each 2.5 ns 192-atom extxyz ~? `round7` 2.5 ns run has ~19 GB? yes ~19 GB per 500k frames? Wait 4×2.5ns existing ~? Actually 192 atom 500k frames ~19 GB; 500 ps ~3.8 GB; third-seed B/C 2.5 ns 4 runs would need ~76 GB; supercell 1536 atom 500 ps ~16 GB each; plan storage carefully. Favor continuing B/C runs directly to 2.5 ns with 500 ps nested analysis (avoids duplicate 500 ps + 2.5 ns trajectories). Official 192-atom 500 ps ~? ~4 GB each; 2.5 ns extension ~20 GB each if later.
- Large trajectories/checkpoints stay outside Git; structured results/scripts/reports go into Git snapshot.

## 4. Reusable models / checkpoints / initial states / references

### Water training seeds and bases

- **Seed 1 (original) `20261204`**:
  - 250k base: `runs/dsrt_official_water_5fs_6A_mass/best.pt` (epoch 400/0-based 399, 250000 steps; metadata `initialized_from_pretrained=False`, config seed 20261204, mass-weighted, 6 Å, 192 atoms; training cost 14.49 GPU h; test pos/vel `4.5063e-4 Å / 1.6022e-4 Å/fs`).
  - A/B/C 50k continuations: `runs/dsrt_c_v2_water_{A,B,C}_50k/best.pt` (selected epoch 79/76/79, 49375/47500/49375 steps). Logs `logs/dsrt_c_v2_water_{A,B,C}_50k.log` show `initialized_from_checkpoint` path `runs/dsrt_official_water_5fs_6A_mass/best.pt` with missing collective keys 0/18/18; A/B `metadata.json` says `initialized_from_pretrained=False, init_checkpoint=None` because resume overwrote metadata without init_info — **apparent metadata bug, actual logs show correct initialization**; C metadata shows true/path (no resume path). Must verify/log in lineage audit without retraining.
- **Seed 2 (independent) `20261214`**:
  - 250k base: `runs/dsrt_independent_water_v1_seed20261214/best.pt` (selected epoch 398, 248750 steps; completed 400 epochs/250k; test pos/vel `4.539e-4 / 1.6056e-4`; metadata false/None as fresh base).
  - A/B/C 50k continuations: `runs/dsrt_independent_water_{A,B,C}_50k/best.pt` (all selected epoch 79, 49375 steps; logs/metadata true path base best.pt, missing collective keys 0/18/18).
- **Third seed**: none exists; Round 11 will use a new pre-fixed seed `20261218` (not present in any existing config/run seed set `{20261203, 20261204, 20261208, 20261213, 20261214, None}`), trained base 250k + A/B/C 50k continuations from same base.
- **Configs**: `configs/dsrt_independent_water_v1_seed20261214.json` is the fresh base template (400 epochs, 250000 updates, lr 3e-4, warmup 5000, batch 8, FP32, mass_weighted, endpoint VAL selection); `configs/dsrt_c_v2_water_{A,B,C}_50k.json` / `configs/dsrt_independent_water_{A,B,C}_50k.json` are 50k continuation templates (80 epochs, 50000 updates, lr 1e-4, warmup 2000, endpoint selection).
- **Training launcher**: `code/train_official_dsrt.py --run runs/<dir> [--init-checkpoint <base best.pt>] [--resume]`; after training `--evaluate-best` writes `test_metrics.json`/`status.json`. Training config copied into run dir as `config.json` before launch; fresh run dirs must not already contain `last.pt` unless using `--resume`.

### Water initial states / protocols

- Official 192-atom Water VAL `reference/trajcast_published_water/dataset/water/val.extxyz` frames `0` and `600`, stored velocities (positions and velocities arrays, `init_velocities=false`), cubic cell 12.4172 Å.
- Formal protocol `round6-com-v1`: 5 fs, 50 fs CSVR, linear momentum removed every step, angular every 100 steps; Water extra_dof=6 (3N−6=570 DOF); Quartz 30 fs, 75 fs CSVR, linear every step, angular=False, extra_dof=3; actual code path `_MixedMomentum` (metadata `zero_momentum` string is legacy/summary and must not override code logic).
- Diffusion reference `D_ref = 0.189463 ± 0.029100 Å²/ps` (corrected 192-atom NVT CSVR 2.5 ns, 25×100 ps blocks, 3D O MSD fit 10–90 ps, D=slope/6); official short-time source `0.184482` only external context.
- Existing 2.5 ns formal B/C trajectories available as reference for protocol/analysis; third-seed rollouts will follow identical protocol and analysis (`analyze_rollout_v2.py`, `analyze_vdos_windows.py`, `detect_water_events.py`, `analyze_com_coupling.py`).
- Supercell 1536-atom initial states: `size_generalization/water_super_initial.extxyz` (from equilibrated short dump frame 0; 1536 atoms, 24.8344 Å cell), `size_generalization/water_super_initial_frame250ps.extxyz` (frame corresponding to 250 ps in Reference MD long dump; used for completed fixed_B frame250ps 500 ps). Additional independent equilibrated states can be extracted from `size_generalization/traj.super.water.long.dump` at other separated times (0.1 ps spacing, 500 ps long; need document source frames and avoid copies) for P1-A; reference maps `size_generalization/water_super_reference.json`, trajectories `size_generalization/traj.super.water.long.dump`.

### Official TrajCast assets

- Official Water pretrained wrapper: `/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt` (18 MB; matches Hugging Face `ibm-research/trajcast.models-arxiv2025` state_dict_e3nn.pt).
- Rollout script: `code/run_official_rollout.py` (pinned official Forecast engine, FP64 default dtype, loads checkpoint via `EfficientTrajCastModel`, extra_dof 6, tdamp 50, timestep 5). Existing default protocol line only sets angular-only zero momentum every 100; needs optional matched-protocol linear-every-step + angular-every-100 scheduling via `_MixedMomentum`, preserving old default behavior and recording both native/matched in metadata.
- Endpoint metrics: `results/endpoint_metrics_published.json` (test 1000 samples; pos RMSE 1.0033e-4 Å, vel 5.0445e-5 Å/fs, etc.).
- Native sanity data: `results/long_published_val0_500ps/` trajectory + protocol (inside dir, not top-level results; check exact file), plus `results/published_nvt_100ps_v2/`, `published_nve_10ps_v2` etc. Can validate official wrapper/units before matched launches. Existing native protocol is not matched `round6-com-v1`.

### Quartz

- Checkpoints: `runs/dsrt_c_v2_quartz_{B,C}_50k/best.pt`, `runs/dsrt_independent_quartz_{B,C}_50k/best.pt`; 1 ns screens and 8×15 ns trajectories complete; corrected initial states `results/round7_quartz_init/val{300,600}_seed42.extxyz`; official Quartz snapshot RDF and candidate PPPM-BKS controls; 15 ns PE absent. Quartz supercell exact replication/operator tests can reuse existing configs (`configs/spectral_fixed_physical.json`) and small-scale tests; no new large Quartz MD planned.

### Mechanism assets

- Actual B/C collective branch code: `/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/spectral_collective.py` and `relational_transition.py`. In current code, `SpectralCollective.forward` selects **both** Fourier phase position `q_use` and aggregation velocity `vel_use` from `mode`: `spectral_future` → `(q_pred, v_pred)`, `spectral_current` → `(q_current, v_current)`; no independent position/velocity source switch exists yet. Need add backward-compatible explicit source flags for D/E; do not change default outputs for B/C.
- Existing checkpoints for D/E continuation: seed1 base `runs/dsrt_official_water_5fs_6A_mass/best.pt`; seed2 base `runs/dsrt_independent_water_v1_seed20261214/best.pt` (both 250k base checkpoints). Existing B/C continuation trajectories/analyses are reusable for factorial comparison (D/E only need new 8×500 ps rollouts, no 2.5 ns by default).

## 5. New training and simulation actually needed in Round 11

### Training (within 600k updates cap)

1. **Third Water training seed** (new seed `20261218`):
   - Base model: 250,000 updates / 400 epochs, mass-weighted, 6 Å, 192 atoms, same optimizer/schedule/selection as existing bases.
   - A/B/C continuations: 3 × 50,000 updates / 80 epochs from the same third-seed base `best.pt` (A off, B spectral_future, C spectral_current).
   - Total 400,000 updates.
2. **Mechanism mixed variants D/E** (only after code audit and equivalence tests; reuse seed1 and seed2 250k base checkpoints):
   - D (proposed position + current velocity) seed1 50k, E (current position + proposed velocity) seed1 50k, D seed2 50k, E seed2 50k.
   - Total 200,000 updates; exactly matched configs/optimizer/data/selection/parameters to B/C continuations. No main backbone retraining.
   - Total new training = 600,000 updates (cap 600k).

### Simulations / evaluations

1. **Third seed Water endpoint**: training/validation/test endpoint metrics for base and A/B/C; proposal/final metrics/parameter count/inference diagnostics from existing training outputs and `--evaluate-best`.
2. **Third seed Water rollouts** (protocol `round6-com-v1`, official VAL frames 0/600, stored velocities):
   - Stage 1 A/B/C × VAL0/600 500 ps (6 trajectories). However, to avoid duplicate computation, B/C should run directly as 2.5 ns trajectories with saved state/RNG (500 ps nested pre-defined window) for B VAL0, B VAL600, C VAL0, C VAL600 (4 × 2.5 ns) per prompt priority; A still 2 × 500 ps. If using direct 2.5 ns B/C, preserve first 500 ps nested-window analysis separately and label as nested, not independent replicate. (Decision to implement: launch B/C 2.5 ns with checkpoints/state save at 500 ps and 2.5 ns; A 500 ps only.)
   - B/C 2.5 ns at 500k steps each; A 500 ps at 100k steps each.
3. **Official TrajCast matched comparison**: official checkpoint × VAL0/VAL600 × 500 ps under matched `round6-com-v1` (linear momentum every step, angular every 100, stored velocities, 5 fs, 50 fs CSVR, extra_dof 6, same analysis code). Reserve native-protocol sanity run/result separately; 2.5 ns extension only if resources allow and preselect both states, no performance-based dropping. Use official script with added matched momentum option; evaluate endpoint existing metrics, diffusion/KE/RDF/VDOS/topology/collective dynamics/throughput/memory.
4. **Frozen-checkpoint mechanistic interventions (D2)**: B/C checkpoints both seeds, 4 variants (C/D/E/B) via source flags: no training; implementation equivalence tests; single-step output/feature/relative amplitude/phase/per-k contributions; short rollouts 20–100 ps on VAL0/VAL600 (two initial states). Label distribution-shift sensitivity diagnostics, not causal training evidence.
5. **D/E matched 500 ps rollouts**: 4 new models × VAL0/600 = 8 × 500 ps = 800 ps simulated (100k steps each), same protocol; compare factorial with existing B/C on common windows. No D/E 2.5 ns by default.
6. **Supercell P1-A**: reuse existing 1536-atom states/runs; extract/QC existing fixed_B frame250ps 500ps and incomplete fixed_B 2.5ns (if safe); add two additional independent equilibrated initial states from long Reference MD; run matched 50–100 ps diagnostics and 500 ps where feasible for S1 relative cutoff (orig_B), S2 fixed physical + training normalization (fixed_B), S3 fixed physical + current-cell normalization (new variant), fixed_C; include original A reference from existing 500 ps but note its 43 ps event and use common pre-event window; second training seed B scale transfer on one extra state; no new large 2.5 ns supercell trajectories (existing partial fixed_B 2.5ns not repeated).
7. **Efficiency P1-B**: matched timing (same GPU, FP32/matched precision, warmup, synchronization, repeats, median/spread) for Water 192 (Official, A/B/C), Water 1536 (A, orig_B, fixed_B, fixed_C/S3), Quartz (A/B/C reuse/expanded configs); parameters, modes, network-only/end-to-end latency, neighbor list, collective branch, peak allocated/reserved memory, steps/s, ns/day; explicit caveats if shared GPU.
8. **Thermostat sensitivity P2 (optional if time)**: existing Water B/C checkpoints, two training seeds, one fixed initial state, 100–200 ps short with tdamp 50 fs vs 100 fs; report T/KE/VACF/diffusion/topology; review existing NVE energy-drift caveats (candidate potential, not exact official truncation).

### Estimated compute and storage

- Third-seed base 250k: historical ~14.5 GPU h exclusive (RTX PRO 6000); shared GPU may be slower. Continuations 3×50k: historical 1.5–2.7 GPU h each on L40S/RTX under contention; total ~5–8 h sequential equivalent, schedulable in parallel after base.
- D/E 4×50k: ~1.5–2.7 GPU h each; ~6–10 GPU h sequential equivalent; run in parallel on free GPUs (memory ~7.1 GB each).
- Official TrajCast 2×500 ps: historical published rollout ~4.3 h per 500 ps under contention at ~6 steps/s; official FP64 model-only ~10.7 steps/s; 100k steps per run; ~2.6–4.5 h each; two runs parallel ~3–5 h wall.
- Third-seed rollouts: A 2×500 ps (~0.5–1 h each at ~30–70 steps/s); B/C 4×2.5 ns 500k steps (~2–4 h each depending speed) → ~8–16 GPU h sequential equivalent. D/E 8×500 ps ~4–8 GPU h; frozen intervention short rollouts 32×20 ps (~0.5–2 h total GPU). Supercell 500 ps 1536-atom runs expensive (~2–4 h each? prior 500 ps fixed_B took ~2.5 h at 13 it/s; A/orig_B longer under contention; prioritize diagnostics/limited 500 ps controls) and ~16 GB per trajectory; plan sequential/shared GPU carefully; do not launch all supersized if disk/time constrained.
- Storage: existing 3.4 TB free; proposed new training checkpoints small (~100 MB each), new 192-atom trajectories ~20 GB per 2.5 ns ×4 = ~80 GB, official ~4 GB ×2, D/E 8×500 ps ~30 GB, third-seed 500 ps nested analyses; supercell additional 500 ps trajectories ~16 GB each (up to ~4–6 → ~64–96 GB); total well below free space. Use `trajectory.extxyz` streaming analyses and delete nothing without archive note.

## 6. Protocol inconsistencies / risks found in inventory

1. **Metadata lineage bug on resumed continuations**: seed1 A/B `runs/.../metadata.json` says `initialized_from_pretrained=False, init_checkpoint=None`, but `logs/dsrt_c_v2_water_{A,B}_50k.log` line 1 records `initialized_from_checkpoint` from `runs/dsrt_official_water_5fs_6A_mass/best.pt` with missing collective keys 0/18. Likely `--resume` rewrote metadata without init_info; independent seed metadata/logs are consistent. Verify in lineage audit; no silent conclusion from field name alone.
2. **Water `zero_momentum` protocol JSON string** is `every 1, linear=True, angular=True` while actual implementation via `_MixedMomentum` uses linear every 1, angular every `--zero-angular-every 100`; launch scripts confirm. Must document actual code path for all Water tables; official matched script needs explicit momentum scheduler.
3. **Quartz RDF window ambiguity** already audited: full 15 ns production `rdf.rmse_vs_reference` vs first 1 ns block `blocks[0].rdf_rmse`; existing Round-8/10 “15 ns RDF” used first block. Keep separate in all Round-11 joins.
4. **Water 0.5 ns VDOS estimator mismatch**: `water_abc_05ns.json vdos_H/O` is last-window vs first-window overlap; source-MD overlap for original seed is `WATER_VDOS_SUMMARY.json` full-production; independent uses 4×100 ps window mean vs MD. Do not pool.
5. **Water 2.5 ns C VAL0** full trajectory topology event at 864.8 ps vs pre-event normal-state 20–800 ps; normal-state fits stored as 50–400/100–400/200–700. Keep full and normal/pre-event separate; paired comparisons use common pre-event windows.
6. **Quartz 15 ns PE absent**; `results/formal_round7/energy_nvt.json` is 1 ns Round-6 corpus LAMMPS rerun, not 15 ns. Do not substitute.
7. **Round-10 fixed_B 2.5 ns supercell partial** stopped at ~473,558/500,000 steps, no saved RNG/state; do not label complete or include as completed 2.5 ns without explicit safe continuation protocol/label.
8. **Round-10 VAL300/VAL900 B/C controls complete but unanalyzed**; must run analysis before quoting, using same `analysis_v2.py`/`vdos_windows.py`/events scripts and windows; don't mix with VAL0/VAL600 completed stats unless labeled as additional initial-state controls (same seed).
9. **Official TrajCast script default protocol** is angular-only every 100 (not matched `round6-com-v1`); existing historical 500 ps trajectory must be labeled native protocol, not matched. Relative DOF/thermostat/units/initial velocities must be checked before launching matched runs.
10. **Spectral S3 normalization** not implemented in current code: fixed physical operator currently enforces `normalization_mode_count` = K_train (`_normalization` returns explicit count). Need backward-compatible `current_cell` normalization option for S3 before supercell runs.
11. **Mechanism source separation** not yet exposed: `SpectralCollective.forward` currently selects both phase positions and aggregation velocities from single `mode`; need explicit position/velocity source flags with default equivalence tests, then frozen D/E training configs and intervention script.
12. **Training/selection freeze**: new seed and selection rule must be pre-registered in config before launch; no checkpoint selection by TEST or long-time physical results.

## 7. Actual execution order

1. **Now — Phase 0**: finalize lineage/protocol audit (`ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md`); verify A/B/C seed1 initialization evidence and checkpoint hashes; inspect official script/checkpoint and frozen mechanism code; implement minimal backward-compatible code changes for matched official momentum + D/E source flags + S3 normalization + tests (keep originals untouched in Git history).
2. **Launch as early as possible (background, monitored)**:
   - Third-seed base `20261218` 250k training on GPU 2.
   - Official TrajCast matched 500 ps VAL0/VAL600 (after script validation) on GPU 0/2 if memory/perf allows.
   - Implement and launch D/E 4×50k trainings on remaining free GPU memory (after equivalence tests and config freeze); monitor GPU contention/memory.
3. **While long jobs run**:
   - Analyze completed Round-10 B/C VAL300/VAL900 controls and fixed_B frame250ps 500 ps; audit/QC fixed_B 2.5ns partial (safe resume decision).
   - Run frozen mechanism D1/D2 single-step diagnostics/equivalence tests and short 20–100 ps rollouts (light GPU); write mechanism report skeleton/results.
   - Build official native-protocol sanity checks (existing checkpoint/evaluation) and matched analysis pipeline.
   - Prepare supercell additional independent states and diagnostic scripts; run exact replication/operator tests S1/S2/S3 on CPU/small GPU; schedule resource-appropriate supercell runs.
   - Run efficiency benchmarks with warmup/synchronization/repeats on GPU when available; record shared occupancy.
4. **As trainings complete**:
   - Evaluate base/A/B/C third-seed endpoints, launch third-seed B/C 2.5 ns with state/RNG saving + A 500 ps; run D/E 8×500 ps rollouts; analyze all with unified scripts; build three-seed synthesis and factorial D/E tables.
   - Official matched trajectories analyze; compare reference/collective dynamics/throughput.
   - Supercell controls analyze (common pre-event windows, full horizon, initial-state sensitivity); second-seed scale transfer if feasible.
5. **Final Phase**:
   - Unified statistics (paired within-seed differences, raw values per initial state, no pseudo-replication), figure-ready data in `results/round11/plot_data/` with `MANIFEST.json` and `DATA_DICTIONARY.md`, one-click analysis script.
   - Write all required reports (`ROUND11_*`), evidence matrix with Strongly supported/Supported with qualifications/Preliminary/Unsupported/Contradicted, anomalies/CSV/JSON manifests, final reproducibility audit, commit and push small artifacts to branch while keeping big checkpoints/trajectories out of Git.
6. **Priority fallback if compute/time constrained**: third seed > official matched comparison > frozen mechanism diagnostics > supercell cutoff/normalization controls > matched D/E training > additional supercell repetitions > thermostat sensitivity. Never start prohibited work (new architectures/losses/third material/large NVE/10 ns Water/30 ns+ Quartz etc.).

## 8. Immediate commands/config decisions

- New seed fixed: `20261218`; base config template `configs/dsrt_independent_water_v1_seed20261214.json` with `seed=20261218`, `status` updated; run dir `runs/dsrt_round11_water_v1_seed20261218`; selection rule unchanged official VAL endpoint selection, TEST evaluated once per checkpoint after selection.
- New continuation configs for seed `20261218` A/B/C copied from existing independent A/B/C 50k templates with seed changed and status updated; each launched with `--init-checkpoint runs/dsrt_round11_water_v1_seed20261218/best.pt`.
- D/E configs derived from seed1/seed2 50k templates with explicit collective source fields (`collective_position_source`, `collective_velocity_source`) and init checkpoint = corresponding 250k base best.pt; no architecture/parameter/loss/optimizer changes beyond collective input source switch.
- All new outputs saved under `runs/round11_*`, `results/round11/`, `logs/round11_*`; reports in experiment root; commit small artifacts to snapshot branch `research/official-trajcast-port-20261203`.
