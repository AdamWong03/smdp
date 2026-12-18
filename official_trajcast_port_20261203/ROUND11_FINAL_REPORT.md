# ROUND11_FINAL_REPORT

Snapshot time: **2026-12-18 ~18:02 CST** (exact final snapshot/commit metadata is in `results/round11/COMPUTE_LOG.json`, `results/round11/SUMMARY.json`, and `results/round11/MANIFEST.json`; long-running jobs were still running after this snapshot, and all numbers below are what was actually completed at snapshot time). Branch: `research/official-trajcast-port-20261203`; previous committed snapshot `7d17627` (Round 10); Round-11 commit recorded at the end of this report and in `results/round11/COMMIT_INFO.json`.

## 1. Executive summary

Round 11 completed the P0/P1 analysis/implementation work that could be executed without waiting for multi-hour/multi-day shared-GPU jobs, and launched the authorized new training/simulation jobs under the 600k-update cap. At snapshot:

**Completed and usable now**
- P0-A lineage/protocol/reference audit; resolved seed-1 A/B `initialized_from_pretrained=false` as a resume-overwrite metadata bug (logs/hashes prove correct base initialization); no retraining required.
- Third seed `20261218` pre-registered configs (`dsrt_round11_water_v1_seed20261218.json`; A/B/C 50k configs) and base training launched. **Base is still running (~epoch 32/400)**; no third-seed result exists yet.
- Official TrajCast audit: checkpoint/units/wrapper sanity endpoint metrics reproduced; matched-protocol code path implemented backward-compatibly and verified by smoke test; historical native 500 ps trajectory identified as angular-only-every-100 (not matched) and formally reanalyzed (block D `0.2074 ± 0.0260 Å²/ps`, no events) without relabeling it matched. **Matched VAL0/VAL600 500 ps are running** (~17%/23% at snapshot).
- Mechanism D1 code audit (exact data flow/tensor dims) and `code/test_round11_interventions.py` equivalence tests passed; frozen-checkpoint single-step intervention diagnostics completed (4 checkpoints × 64 VAL graphs × C/D/E/B variants; full CSV/JSON/per-k); **all 32/32 frozen 20 ps intervention short rollouts completed and analyzed** (`short_rollout_summary.csv`, 8 groups × 4 variants, no events in 20 ps, max assigned O–H 1.186 Å); D/E matched 50k trainings launched and **running (~epoch 31–35/80)**, 8×500 ps rollouts queued.
- P1-A spectral replication audit completed (exact tiling, shared/new modes, cancellation, S2 vs S3, FP32/FP64 full-model tiling); supercell state-0 500 ps and state-1 frame250ps fixed_B 500 ps analyzed; common 20–400 ps pre-event reanalysis for state-0 orig_B/fixed_B and valid 20–40 ps short window for A completed; new independent states frame100ps/frame400ps extracted with provenance; Quartz replication/normalization diagnostics completed.
- P1-B efficiency: model-only benchmark (parameters/modes/latency/memory), 20-step end-to-end propagation benchmark, and CPU neighbor-list timing all completed on shared GPU/CPU with explicit shared-load/caveats.
- Plot-ready data package `results/round11/plot_data/` rebuilt (42+ files: per-run tables, MSD/fits/block-D, KE blocks, RDF, VDOS raw+normalized/window overlaps, topology events/series, COM diagnostics, T series, collective F/CL/CT + shells/spectra, supercell summary, replication audit, efficiency, mechanism, endpoint, official comparison, inherited audited Quartz/reference data, `MANIFEST.json`, `DATA_DICTIONARY.md`, one-click rebuild script).
- Round-10 completed B/C VAL300/VAL900 2.5 ns controls: fully recovered and analyzed at 17:30 CST (`analysis_v2.json`, `com_coupling.json`, `events.json`, `vdos_windows.json` all rc=0; no events in any of 4; VDOS 24×100 ps window mean H/O vs MD 0.9867–0.9902) and included in summary/plot data.

**Running at snapshot (not reported as completed results)**
- Third-seed base training (`runs/dsrt_round11_water_v1_seed20261218`, ~epoch 32/400), A/B/C 50k continuations queued via `code/round11_watch_third_seed.sh`.
- Four D/E mechanism 50k trainings (~epoch 31–35/80), 8×500 ps rollouts queued via `code/round11_watch_de_rollouts.sh`.
- Official TrajCast matched 500 ps VAL0 (GPU1, ~17%) and VAL600 (GPU4, ~23%) under matched momentum schedule.
- Native official reanalysis/events completed; propagation benchmark completed; VAL300/900 control analyses complete (events/VDOS rc=0); all analysis timings shown are from completed files.

**Technically incomplete / excluded**
- Round-10 `fixed_B_2p5ns` supercell trajectory: partial ~473,558/500,000 steps (~2365 ps), no `COMPLETED` marker, no saved RNG/state checkpoint; excluded from completed evidence and not relaunched as a new large 2.5 ns supercell trajectory.
- No matched-protocol Official scientific result yet; no 2.5 ns matched Official extension launched.
- S3 real-trajectory multi-state controls/fixed_C/new-state supercell 500 ps/50 ps rollouts and second-seed supercell transfer not launched/complete; S3 is mathematically a tiling-scaling-breaking diagnostic; no results claimed on new states yet.
- Quartz 15 ns potential-energy distribution unavailable; 1 ns energy rerun not substituted.
- No third-seed scientific endpoint/long-time result yet (base training incomplete; no test metrics/rollouts).

**Budget-deferred**
- P2 thermostat sensitivity (tdamp 50 fs vs 100 fs matched short runs) not executed; see `ROUND11_THERMOSTAT_SENSITIVITY.md`. Lower priority than P0/P1 and no GPU/time slot available.

## 2. Round-11 actual execution and artifacts

### 2.1 Training budget accounting (cap 600,000 updates)

| Arm | Planned updates | Status at snapshot |
|---|---:|---|
| Third seed base `20261218` | 250,000 (400 epochs) | **running**, ~epoch 32/400; no `test_metrics.json` yet |
| Third seed A continuation | 50,000 (80 epochs) | configured; waiting on base (`configs/round11_water_A_seed20261218_50k.json`, run dir created) |
| Third seed B continuation | 50,000 | configured; waiting on base |
| Third seed C continuation | 50,000 | configured; waiting on base |
| D seed1 `20261204` | 50,000 | **running**, ~epoch 32/80; init logs `initialized_from_checkpoint runs/dsrt_official_water_5fs_6A_mass/best.pt`, missing collective keys 18 |
| E seed1 `20261204` | 50,000 | **running**, ~epoch 32/80; same base init keys 18 |
| D seed2 `20261214` | 50,000 | **running**, ~epoch 35/80; init `runs/dsrt_independent_water_v1_seed20261214/best.pt`, missing keys 18; shared-GPU OOM restart recorded |
| E seed2 `20261214` | 50,000 | **running**, ~epoch 31/80; init base, missing keys 18; shared-GPU OOM restart recorded |
| **Total planned** | **600,000 updates** | **Within cap**; no additional training launched; no official TrajCast retraining; no third material; no prohibited architecture/loss search |

All Round-11 training configs were pre-registered before launch; selection rule remains official VAL endpoint selection (no TEST/long-run selection); continuations use LR 1e-4, 2k warmup cosine to 1e-5, 80 epochs/50k, batch 8, FP32, mass-weighted endpoint loss, identical data/splits; D/E inherit seed and base exactly with only explicit `collective_position_source`/`collective_velocity_source` fields (plus frozen config template fields). Seed 3 base uses the seed-2 fresh-base template with only `seed=20261218`/status changed.

### 2.2 Completed existing/new analysis numbers

#### P0-A lineage / protocol audit (`ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md`)
- Seed-1 base `best.pt` SHA `c13b9056…` selected epoch 400/250000; seed-1 A/B/C `f0898147…`, `cd42305b…`, `41605af1…`; seed-2 base `3664fabd…`; seed-2 A/B/C `ed5280c3…`, `24de3194…`, `649b976f…`; official wrapper `a7f18954…`; official `val.extxyz` `7eb6a327…` (full hashes in `results/round11/lineage_audit.json` / `checkpoint_manifest.csv`).
- Seed-1 A/B metadata `initialized_from_pretrained=false` classified as **resume metadata-overwrite bug** (resume logs start with `training_started` and rewrite metadata with `init_info=None`; original first-line logs for A/B/C all show `initialized_from_checkpoint` base path with missing collective keys `0/18/18`; first-epoch validation pos RMSE `1.30e-3 / 6.57e-4 / 7.85e-4 Å` vs fresh base epoch1 `2.90e-2 Å`). Actual initialization correct; no retraining done. Anomaly R11-01.
- Formal Water `round6-com-v1` protocol verified in actual code path (`_MixedMomentum` linear every step, angular every 100) despite legacy protocol JSON summary string; Quartz 30 fs/75 fs CSVR linear every step angular off; corrected Quartz initial states shared saved velocities; official Water/Quartz units/mass/representation contract audited.
- Reference diffusion formal `0.189463 ± 0.029100 Å²/ps` (25×100 ps blocks 10–90 ps fit, corrected 192-atom NVT CSVR 2.5 ns); external source-MD Figure-4 `0.184482` (1–10 ps fit) kept separate; 1536 supercell reference `0.225908 ± 0.016383 Å²/ps`.

#### P0-B Water three-seed / existing two-seed results (`ROUND11_WATER_THREE_SEED_RESULTS.md`, `results/round11/water_three_seed/`)
Completed two-seed key results are fully tabulated in the report and plot data; highlights:
- Seed1 0.5 ns B vs A abs D error improvement `−0.1061` (VAL0) / `−0.0998` (VAL600) Å²/ps, O–O RDF `0.015–0.019` vs `0.089–0.093`, internal KE `2.44–2.49` vs `2.93–2.96 eV`. Seed2 B vs A abs D error improvement `−0.1004/−0.0963`, O–O RDF `0.055–0.065` vs `0.210–0.217`, internal KE `2.72–2.75` vs `3.25–3.26 eV`. B improves relative to A in all 4 seed × initial-state pairs, but B absolute D is seed-dependent (seed1 0.178–0.202; seed2 0.115–0.116 at 0.5 ns; 2.5 ns seed2 0.102–0.113, ~39–46% below formal reference).
- Seed1 2.5 ns B stable (`D 0.1945/0.1793 ± 0.0261/0.0253`), C VAL600 stable and near formal reference (`D 0.1894 ± 0.0286`, abs err `0.0001`), C VAL0 full trajectory has event at `864.8 ps` (max 128) with post-event runaway; pre-event normal state 20–800 ps `D 0.2038 ± 0.0325`, T `298.63 ± 17.74 K`, RDF O–O `0.0153`, KE `2.457/2.429/2.423/7.309 eV`. Seed2 2.5 ns B `0.1021/0.1130 ± 0.0324/0.0280` vs C `0.0214/0.0117`, O–O RDF `0.061–0.071` vs `0.193–0.242`, internal KE `2.75–2.77` vs `3.23–3.33 eV`.
- C vs B ordering is not universal: seed2 favors B strongly; seed1 C VAL600 2.5 ns has slightly closer D/RDF; seed1 C VAL0 has event; 0.5 ns C VAL600 has event at 309.5 ps (max 64; VDOS full-production 0.9587/0.9355 event-contaminated); seed1 VAL0 0.5 ns B/C similar.
- Round-10 VAL300/VAL900 controls (seed1, same checkpoints, additional initial states; fully analyzed): B VAL300 `D 0.1853 ± 0.0317` (abs err 0.0041), VAL900 `0.2021 ± 0.0291` (0.0127); C VAL300 `0.1840 ± 0.0258` (0.0055), VAL900 `0.1882 ± 0.0252` (0.0013); C lower O–O/O–H RDF both states but total KE `7.29` vs B `7.34 eV` and T ~298.5 vs 300.5 K. All four event-free (max exchange count 0, max assigned O–H 1.181–1.208 Å); VDOS 24×100 ps window mean H/O vs MD: B300 0.9875/0.9907, B900 0.9867/0.9901, C300 0.9884/0.9901, C900 0.9869/0.9902.
- Endpoint single-step ranking reverses across seeds (seed1 C<B<A; seed2 B<A<C) and does not predict long-time failures (seed1 C best endpoint but events; seed2 A/C similar endpoint but collapse).

#### P0-C Official TrajCast (`ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md`)
- Official TEST endpoint (1000 samples): pos RMSE `1.003316e-4 Å`, vel `5.044469e-5 Å/fs`, mass-weighted normalized pos/vel MSE `2.8745e-6/1.3760e-5`, motion KE MAE trans/rot/int/total `0.001818/0.001366/0.001337/0.002708 eV`. Official wrapper hash matches HF; matched 5-step smoke test recorded `zero_momentum="mixed: linear every 1, angular every 100"` and same initial T (`289.121 K`)/COM speed as native.
- Native historical 500 ps (not matched; angular-only every 100): T `300.63 ± 17.97 K`, RDF `0.02220/0.01349/0.01218`, historical fits 50–400 `0.18960`, 100–400 `0.18690`, 200–400 `0.18454`; historical 50 ps block (10–40) `0.21110 ± 0.03510`. Round-11 formal reanalysis (`analysis_v2.json`/`events.json` completed): block D 4×100 ps (10–90) `0.20742 ± 0.02596 Å²/ps`, abs err vs 0.189463 `0.0180`, no events (`max count 0`, max assigned O–H `1.174 Å`), KE (stride100) `2.4658/2.4722/2.3997/7.3378 eV`, bond `1.0338 Å`, angle `109.14°`.
- Matched VAL0/VAL600 500 ps both **running** at snapshot (VAL0 ~8%, VAL600 ~12%, ~1.3–3.1 it/s under shared GPU load; no COMPLETED/analysis yet). No matched Official-vs-DSRT scientific superiority claim made. Model-only shared-L40S forward: Official FP64 `310 ms`/`2.26 GB` vs DSRT FP32 A `28.8`, orig_B `50.1`, orig_C `88.0 ms`/`~160 MB`.

#### P0-D Mechanism (`ROUND11_FUTURE_CONDITIONING_MECHANISM.md`, `results/round11/mechanism/`)
- Code audit verified only-collective source switch; B/C native vs explicit max diff `0.0/0.0`; D(C kpt) vs C `8.443e-5 Å / 3.172e-5 Å/fs`; E `2.026e-6 / 7.227e-7`; parameter hashes intact; groundtruth future label scrambling no output change; proposal endpoints identical across variants; S2 vs S3 identical on training cell. Test log `results/round11/tests/test_round11_interventions.log` rc=0.
- Frozen single-step (64 VAL graphs, 4 checkpoints): group means across checkpoints Δdisp RMS D `7.58e-6 Å`, E `6.60e-7`, B `7.64e-6`; Δvel D `3.64e-6`, E `2.45e-7`, B `3.66e-6 Å/fs`; Δcollective scalar D/B `~5.6e-4–1.5e-3`, E `0`; Δcollective vector D `3.0–4.3e-5`, E `1.4e-6–1.1e-5`, B `3.05–4.30e-5`. Per-k: D/B phase diff mean `0.03215–0.03217 rad` (max `0.04272–0.04274`), scalar coeff RMS diff `0.0054–0.0079`, vector `0.00121–0.00141`; E phase/scalar exactly 0, vector `0.00015–0.00026`.
- `results/round11/mechanism/short_rollout_summary.csv` contains **all 32/32 completed and analyzed** 20 ps frozen intervention runs (8 groups × C/D/E/B variants). Variant means over 8 runs each: C T 299.27 K, KE internal/total 2.714/7.463 eV; D 299.02 K, 2.646/7.431 eV, final pos RMS diff vs C 2.996 Å (vel 0.0184 Å/fs); E 299.44 K, 2.661/7.432 eV, 2.892 Å (0.0188); B 299.09 K, 2.693/7.452 eV, 2.856 Å (0.0187). All 32 finite and event-free in 20 ps (max assigned O–H 1.186 Å, max exchange count 0); per-group T means within ~0.2–0.5 K; final-state coordinate/velocity differences from same-group C ~2.9–3.0 Å/~0.018 Å/fs due to sensitive trajectory divergence under tiny per-step collective changes. These are distribution-shift sensitivity diagnostics only (no diffusion claim from 20 ps; no causal trained-model claim).
- D/E matched 50k trainings **running**; 8×500 ps rollouts queued; factorial D4 results not yet available; no causal claim.

#### P1-A Supercell / spectral (`ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md`, `results/round11/supercell/`)
- Replication audit authoritative: Water 32/32→32/256 (shared 32, new 224), Quartz 18/18→18/142 (18 shared, 124 new); non-mapped cancellation FP64 `2.99e-14`/`3.00e-14`, mapped-vs-8×-primitive `2.13e-14`/`1.11e-14`, FP32 `1.28e-5`/`9.68e-6`; S2 training-cell tiling ratio 1.0 (max diff `0.0` FP64, `4.66e-10`/`6.24e-10` FP32); S3 current-cell breaks scaling ratio `0.125` Water (max diff `8.553e-4`) and `0.126761` Quartz (`7.099e-4`, FP64≈FP32); full-model tiled first-tile max diff FP32 Water `3.986e-6 Å/3.055e-7 Å/fs`, Quartz `1.188e-6/8.661e-8`, FP64 Water `2.089e-6/2.130e-7`, Quartz `1.077e-6/6.724e-8`.
- State0 500 ps reference/fixed_B/orig_B/A numbers as in report: reference D `0.2259±0.0164`, fixed_B `0.2838±0.0195` (no events, T 300.12 K, O–O RDF 0.0327, internal KE 18.428 eV, COM VACF 0.0340 ps), orig_B event 408.8 ps, A event 43.0 ps. Common pre-event 20–400 ps: orig_B D `0.3444±0.0040`, RDF O–O 0.0545, T 298.95, internal KE 17.040; fixed_B D `0.2819±0.0175`, RDF O–O 0.0322, T 300.26, internal KE 18.523 (abs D error 0.0560 vs 0.1185). A 20–40 ps: T 302.17±6.47, KE 18.566/18.565/22.785/59.916, RDF 0.0540/0.0387/0.1075, D not estimable (20 ps < 100 ps block); full A collapse event at 43.0 ps lies outside.
- State1 frame250ps fixed_B 500 ps: T `300.07±6.19 K`, RDF `0.0341/0.0206/0.1086`, block D `0.2976±0.0135`, no events, KE `20.828/20.116/18.417/59.361 eV`, COM VACF `0.0340 ps`.
- New states frame100ps (T 292.72 K, SHA `5a0ff3…`) and frame400ps (T 300.19 K, SHA `a2dde0…`) extracted and metadata recorded; **not simulated yet** (no GPU launch). S3/fixed_C new-state controls and second-seed transfer not completed; no claims.
- Quartz 15 ns reused; full-production Si–O RDF C<B 3/4, first-block 4/4 kept separate; Quartz 15 ns PE unavailable; existing mixed B/C results preserved.
- Partial fixed_B 2.5 ns supercell excluded (R11-05).

#### P1-B Efficiency (`ROUND11_EFFICIENCY_AND_SCALING.md`, `results/round11/efficiency/`)
- Completed model-only benchmark (shared L40S GPU2, 20 repeats, synchronized; shared-load caveat): Water192 median forward official FP64 `310.02 ms`/2.26 GB vs DSRT FP32 A `28.80`, orig_B `50.07`, orig_C `88.03 ms`/~160 MB; Water1536 A `255.70`, orig_B `280.50`, fixed_B `276.46`, fixed_B_S3 `158.88`, fixed_C `157.91 ms`/~1.12 GB; Quartz162 A `22.13`, orig_B `38.21`, orig_C `75.99 ms`; Quartz1296 A `87.98`, orig_B `110.32`, fixed_B `110.25`, S3 `107.86`, fixed_C `110.52 ms`. Params A `2,357,616`, B/C `2,365,642` (+8,026, +0.34%).
- Completed 20-step propagation benchmark (shared GPU5, 2026-12-18 17:01–17:05): neighbor-list CPU median `34.75 ms` Water192, `262.10 ms` Water1536, `27.74 ms` Quartz162, `92.43 ms` Quartz1296; end-to-end Water192 Official `450 ms/step`, A `150`, orig_B `100`, orig_C `150`; Water1536 A/orig_B `400`, fixed_B/S3 `550`, fixed_C `450 ms/step`; Quartz162 A `200`, B `150`, C `200`; Quartz1296 A `400`, orig_B `550`, fixed_B `350`, fixed_C `250 ms/step` (integer-second/20-step quantization ±50 ms; shared load; includes graph rebuild + thermostat + momentum + /dev/shm extxyz write; neighbor rebuild is a major fraction at 1536 atoms; no equal-precision speedup claim).
- Complexity: O(NK) phase and O(NKC) aggregation/reconstruction; fixed physical cutoff grows K with volume (32→256/18→142 on 2×2×2), so not linear in N; exact cost and caveats in report.

#### P1-B/P2 Thermostat
- Not executed/budget-deferred; NVE energy-drift audit reviewed (candidate potentials, not exact official Quartz truncation; 10 ps drift large); `ROUND11_THERMOSTAT_SENSITIVITY.md` status-only; no claim.

## 3. Status matrix (completed / running / technically incomplete / budget-deferred)

| Deliverable / experiment | Snapshot status | Evidence / next |
|---|---|---|
| A1 lineage audit | **Completed** | `ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md`, `results/round11/lineage_audit.json`, anomaly R11-01 |
| A2 reference/protocol audit | **Completed** | audit report, `results/round11/plot_data/reference_diffusion_provenance.csv` |
| A3 existing job recovery (VAL300/900, frame250ps, fixed_B 2.5ns partial) | **Completed/recovered**; VAL300/900 analysis_v2+com+events+vdos all rc=0 (17:30 CST); partial fixed_B 2.5ns excluded | `results/round10_water_formal_bc/*`, `results/round11/supercell/analysis/fixed_B_frame250ps_500ps.json`, R11-05/R11-06 |
| Third-seed base 250k + A/B/C 50k | **Running/queued** (base ~epoch 32/400; no test metrics yet) | `runs/dsrt_round11_water_v1_seed20261218/`, watcher `code/round11_watch_third_seed.sh`, `logs/round11_third_base_train.log` |
| Third-seed rollouts | **Not started** (waiting on training/watcher) | configs/runs created; planned rollout matrix in `results/round11/water_three_seed/third_seed_status.json` |
| Official native audit/sanity | **Completed** | `ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md`, `results/long_published_val0_500ps/`, `results/round11/official_trajcast/native_val0_500ps_reanalysis/` |
| Official matched VAL0/VAL600 500 ps | **Running** (~17%/23% at snapshot) | `results/round11/official_trajcast/traj_published_matched_val{0,600}_500ps/`, logs `logs/round11_official_matched_val*.log`, postprocess watcher |
| Official matched 2.5 ns extension | **Not started/deferred** unless both 500 ps completed cleanly; no selection by performance | — |
| Mechanism D1 code audit + equivalence tests | **Completed** | `ROUND11_FUTURE_CONDITIONING_MECHANISM.md`, `results/round11/tests/test_round11_interventions.log`, `code/test_round11_interventions.py` |
| Mechanism frozen single-step | **Completed** | `results/round11/mechanism/frozen_intervention_single_step.{json,csv}`, `frozen_intervention_per_k.json` |
| Mechanism frozen short rollouts 20 ps | **Completed 32/32 + analyzed** (8 groups × 4 variants; no events; max assigned O–H 1.186 Å) | `results/round11/mechanism/short_rollout_summary.csv`, `short_rollout_analysis.json`, `rollouts/*_20ps/COMPLETED`, `code/round11_short_rollouts.sh` |
| Matched D/E 4×50k trainings | **Running** (~epoch 31–35/80; init verified) | `runs/round11_water_{D,E}_seed{20261204,20261214}_50k/`, `logs/round11_mech_*` |
| D/E 8×500 ps rollouts + factorial D4 | **Not started/queued** | `code/round11_watch_de_rollouts.sh`; no result yet |
| Spectral replication audit (Water/Quartz) | **Completed** | `results/round11/supercell/spectral_replication_audit.json` |
| Supercell state0 500 ps / state1 frame250 fixed_B / pre-event windows | **Completed** | `ROUND10_WATER_SUPER_500PS_ANALYSIS.json`, `results/round11/supercell/analysis/*.json` |
| New supercell states frame100/400ps, S3/fixed_C multi-state, second-seed transfer | **Extracted/not launched or incomplete** (budget/GPU) | `results/round11/supercell/additional_initial_states.json`; no rollouts claimed |
| Partial fixed_B 2.5 ns supercell | **Technically incomplete; excluded** | `results/round10_water_super_extension/fixed_B_2p5ns/`; R11-05 |
| Efficiency model-only + propagation + neighbor list | **Completed** | `results/round11/efficiency/*`, `results/round11/plot_data/efficiency_*.csv` |
| Plot-ready package `results/round11/plot_data/` | **Completed and rebuilt at snapshot** | `MANIFEST.json`, `DATA_DICTIONARY.md`, `code/round11_build_plot_data.py` / `code/rebuild_round11_plot_data.sh` |
| Manifest/summary/anomaly/logs | **Completed** | `results/round11/{MANIFEST.json,SUMMARY.json,COMPUTE_LOG.json,checkpoint_manifest.csv,trajectory_manifest.csv,anomaly_register.csv}` |
| P2 thermostat sensitivity | **Budget-deferred / not executed** | `ROUND11_THERMOSTAT_SENSITIVITY.md`; no thermostat-insensitivity claim |

## 4. Failures, anomalies, exclusions (see `results/round11/anomaly_register.csv`)

Round-11 additions R11-01..R11-07 (plus 16 inherited audit entries retained with same provenance):
- **R11-01** seed-1 A/B metadata `initialized_from_pretrained=false` due resume overwrite; resolved via logs/checksums/first-epoch metrics; no retraining.
- **R11-02** official historical 500 ps native angular-only every 100 not matched; matched script added backward-compatibly; native vs matched separated.
- **R11-03** S3 current-cell normalization breaks exact supercell tiling scaling (`0.125` Water, `0.126761` Quartz); S2 ratio 1.0; S3 diagnostic-only, not equivalence claim.
- **R11-04** D/E seed-2 parallel launch on shared GPU5 hit CUDA OOM; cleanly restarted on separate GPUs with same config/seed/init; OOM logged; no completed result lost.
- **R11-05** Round-10 fixed_B 2.5 ns supercell partial stopped ~473,558/500,000 steps; no RNG/state/COMPLETED; excluded from completed claims.
- **R11-06** Round-10 VAL300/900 2.5 ns completed post-report and unanalyzed; recovered; analysis_v2/com/events/vdos completed; all four event-free; included as additional initial-state controls (not pooled into primary two-seed summary).
- **R11-07** audit corrections carried: Quartz 15 ns full-production vs first-block RDF (3/4 vs 4/4), Water VDOS estimator definitions separated, Quartz 15 ns PE unavailable/1 ns rerun not substituted, C VAL0 full vs normal-state separated.
- Existing excluded/retracted assets remain excluded (bad-unit Water reference, old bad-unfix reference, old COM-artifact claims, wrong-label supercell velocities in `legacy_wrong_velocity_labels/`, old Quartz collapse/S_Si claims, historical native official not matched).

## 5. Reproducibility / source paths / commands

- Reports: `ROUND11_EXPERIMENT_INVENTORY.md`, `ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md`, `ROUND11_WATER_THREE_SEED_RESULTS.md`, `ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md`, `ROUND11_FUTURE_CONDITIONING_MECHANISM.md`, `ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md`, `ROUND11_EFFICIENCY_AND_SCALING.md`, `ROUND11_THERMOSTAT_SENSITIVITY.md`, `ROUND11_PAPER_EVIDENCE_MATRIX.md`, `ROUND11_FINAL_REPORT.md`.
- Structured results: `results/round11/` (`water_three_seed/`, `official_trajcast/`, `mechanism/`, `supercell/`, `efficiency/`, `thermostat/`, `plot_data/`, `MANIFEST.json`, `SUMMARY.json`, `anomaly_register.csv`, `lineage_audit.json`, `checkpoint_manifest.csv`, `trajectory_manifest.csv`, `COMPUTE_LOG.json`).
- Key code/configs/tests: `configs/dsrt_round11_water_v1_seed20261218.json`, `configs/round11_water_{A,B,C}_seed20261218_50k.json`, `configs/dsrt_round11_water_{D,E}_seed{20261204,20261214}_50k.json`, `configs/spectral_fixed_physical.json`; modified core `/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/{spectral_collective.py,relational_transition.py}` and experiment `code/{spectral_collective.py,spectral_fixed_physical_utils.py,run_dsrt_rollout.py,run_official_rollout.py}`; scripts `code/round11_*`, `code/run_round11_*`, `code/test_round11_interventions.py`, `code/build_round11_manifests.py`, `code/build_round11_water_three_seed.py`, `code/copy_round11_to_snapshot.py`.
- Rebuild plot data: `bash code/rebuild_round11_plot_data.sh`; rebuild manifests: `python code/build_round11_manifests.py`; tests: `CUDA_VISIBLE_DEVICES='' python code/test_round11_interventions.py` (PASS log saved); Water analyzer: `bash code/round11_analyze_water_rollout.sh <dir> 500ps|2500ps [trajectory_override]`; official matched analyzer: `bash code/round11_analyze_official_matched.sh`.
- Data provenance is embedded per row in tables/manifests: model/seed/checkpoint path+hash, initial state path+hash, protocol, commit, trajectory length/window, metric definition, reference source, raw path, script, failure status. Large checkpoints/trajectories remain outside Git (manifested in `checkpoint_manifest.csv`/`trajectory_manifest.csv`/`LARGE_ARTIFACTS_EXTERNAL.json`); `results/round11/` snapshot copies exclude `.extxyz`/`.pt` and single files >25 MB.
- Compute log: `results/round11/COMPUTE_LOG.json` records actual planned budget accounting, job statuses, epoch counts/sums, GPU `nvidia-smi` snapshots, disk usage, and shared-load caveats. Training epochs are wall-clock `epoch_seconds` sums from logs under shared cluster contention, not exclusive GPU-hours; no fabricated GPU-hours. All analyses/propagation timings record shared-load caveat.

## 6. Git commit / push

- Snapshot repo: `/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127`, branch `research/official-trajcast-port-20261203`, previous HEAD `7d17627`.
- Round-11 files copied to snapshot under `official_trajcast_port_20261203/` (reports, `code/`, `code_snapshot/` core mirrors, `configs/`, filtered `results/round11/` with external large-artifact list).
- **Round-11 main commit:** `3eb3398689c75811628f6111919985648ab40fa7` (short `3eb3398`, parent `7d17627`), message `Round 11: third-seed launch, matched official protocol, D/E mechanism audit and frozen diagnostics, S1/S2/S3 replication audit, supercell controls, efficiency, plot data and final reports`; committed 272 files (+559,287/−21) and pushed to `origin/research/official-trajcast-port-20261203`. A small follow-up commit records `results/round11/COMMIT_INFO.json` and this commit-hash update in the final report; final HEAD after follow-up is recorded in assistant summary/`COMMIT_INFO.json` commit log.

## 7. Remaining work after snapshot / honest handoff

1. Continue monitoring running jobs with existing background watchers and logs: `logs/round11_third_seed_watcher.log` (base → A/B/C continuations → third-seed rollouts), `logs/round11_de_rollout_watcher.log` (D/E 8×500 ps), `code/round11_postprocess_watcher.sh` (auto-analysis of completed official matched, D/E and third-seed trajectories, including nested 500 ps trimming of 2.5 ns runs and short-rollout summary refresh), plus official matched logs. Do not launch duplicate jobs; use COMPLETED markers/hashes.
2. When third-seed base/A/B/C finish: inspect selected epoch test metrics (endpoint), ensure A/B/C initialized from third-seed base `best.pt` logs, analyze rollouts with formal scripts, extend `water_three_seed` tables/paired diffs to three seeds, and update Q1/Q2/Q3 evidence; do not choose checkpoints by long-run metrics.
3. When D/E 50k finish: verify selection/no TEST selection, launch queued 8×500 ps (or resume watcher), analyze with common 500 ps windows, compute factorial contrasts (position/velocity/interaction) across signed/absolute D error, KE partition, RDF, collective density/current correlations, endpoint; include events separately; update mechanism report/evidence matrix.
4. When Official matched 500 ps complete (both initial states): run `code/round11_analyze_official_matched.sh` (or rely on watcher), compare against DSRT/reference on common 500 ps windows using unified scripts/plots; decide 2.5 ns extension only after both complete cleanly and resources allow (no performance-based dropping); update official comparison/evidence matrix.
5. Round-10 VAL300/VAL900 events/VDOS are complete; rebuild plot data/manifests at final snapshot so they are included (no pending VAL300/900 analysis).
6. Frozen 20 ps short rollouts are complete 32/32 and analyzed; no short-rollout work remains. For future runs keep same distribution-shift sensitivity framing and never promote them to causal trained-model mechanism evidence.
7. Supercell additional-state controls (S1/S2/S3/fixed_C 50–100 ps diagnostics, then 500 ps across ≥3 states; S3 at least one precommitted 500 ps; second-seed B transfer on ≥1 extra state) remain budget/GPU-deferred; do not start new large 2.5 ns supercell or Quartz long MD. When run, use pre-registered protocol, common 20–400 ps windows, size-matched 1536 reference 0.225908, and update supercell report/evidence matrix.
8. P2 thermostat sensitivity remains deferred; if later authorized, use existing B/C seeds + one fixed state + 100–200 ps tdamp 50 vs 100 fs, keeping all runs and reporting topology/diffusion appropriately.
9. Commit/push any later completed results to small snapshot branch and preserve raw trajectories/checkpoints outside Git.
