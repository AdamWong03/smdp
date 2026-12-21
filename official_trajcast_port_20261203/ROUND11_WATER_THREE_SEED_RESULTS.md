# ROUND11_WATER_THREE_SEED_RESULTS

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization). Scope: frozen DSRT-C v2 Spectrum-Future, protocol `round6-com-v1` (Water 192 atoms, 5 fs, 50 fs CSVR target 300 K, linear momentum removed every step, angular momentum every 100 steps, `extra_dof=6`, official VAL frames 0/600 with stored velocities). All results below are read from completed formal artifacts; third-seed trainings/rollouts and analyses are **complete**.

## 0. Status summary (all Round-11 authorized Water jobs completed)

| Work item | Status | Evidence / note |
|---|---|---|
| Seed 1 (`20261204`) A/B/C × VAL0/VAL600 500 ps | **Completed + analyzed** | `results/round6_water_linear/*/analysis_v2.json` |
| Seed 2 (`20261214`) A/B/C × VAL0/VAL600 500 ps | **Completed + analyzed** | `results/round7_water_ind05/*/analysis_v2.json` |
| Seed 1/2 B/C × VAL0/VAL600 2.5 ns | **Completed + analyzed** | `results/round7_water_2p5ns/`, `results/round9_water_ind_2p5ns/` |
| Seed 1 C VAL0 2.5 ns pre-event normal-state (20–800 ps) | **Completed + analyzed** | `results/round7_water_2p5ns/C_val0_seed42_2p5ns/normal_state/analysis_v2.json`; kept separate from full trajectory |
| Round-10 additional initial-state controls B/C VAL300/VAL900 2.5 ns (seed 1) | **Completed + fully analyzed** | `results/round10_water_formal_bc/*`; extra initial-state controls, not independent training seeds |
| Third seed base `20261218` (250k updates) | **Completed** 2026-12-19 15:31 CST; 400/400 epochs, 250,000 trained updates; selected epoch 398 / 248,750 updates; `test_metrics.json` present | `runs/dsrt_round11_water_v1_seed20261218`; actual training `85,228.67 s` (23.67 h, shared GPU2); `logs/round11_third_base_train.log`, `logs/round11_third_base_eval.log` |
| Third-seed A/B/C 50k continuations | **Completed** 2026-12-19 19:29/21:35 CST; all 80/80 epochs, 50,000 updates; selected epoch 80/50,000; init log lines confirm base `best.pt` with missing collective keys 0/18/18 | `runs/round11_water_{A,B,C}_seed20261218_50k`; `logs/round11_third_seed_{A,B,C}_train.log` |
| Third-seed rollouts | **Completed + analyzed** 2026-12-20 13:25 CST (analyses through 14:57): A × VAL0/VAL600 500 ps; B/C × VAL0/VAL600 2.5 ns (500k steps) with saved 500 ps state/RNG and nested first-500 ps analyses | `results/round11/water_three_seed/rollouts/*`; 6/6 `COMPLETED`, all `analysis_v2/events/vdos_windows` present; all event-free |
| Mechanism D/E 50k trainings (4 runs) | **Completed** 2026-12-18 21:07–21:12 CST; all 80/80 epochs, 50,000 updates; selected epoch 79 / 49,375; seed-2 initial OOM restart R11-04 | `runs/round11_water_{D,E}_seed{20261204,20261214}_50k` |
| D/E 8×500 ps rollouts + factorial | **Completed + analyzed** | `results/round11/mechanism/rollouts/500ps/*`; 8/8 `COMPLETED`; see `ROUND11_FUTURE_CONDITIONING_MECHANISM.md` |
| Official TrajCast matched VAL0/VAL600 500 ps | **Completed + analyzed** | `results/round11/official_trajcast/traj_published_matched_val{0,600}_500ps/`; see `ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md` |

**Training budget:** 600,000 trained updates total = third-seed base 250k + seed3 A/B/C 3×50k (400k for seed 3) + D/E mechanism 4×50k (200k), exactly at the frozen cap; no extra training. Selected checkpoints sum 596,250 updates (base 248,750 + A/B/C 3×50,000 + D/E 4×49,375). No checkpoint was selected by TEST or long-run results.

## 1. Single-step endpoint metrics (all three seeds + official scale)

Source: `runs/*/test_metrics.json` (TEST 1000 samples; selection used official VAL only), reproduced in `results/round11/water_three_seed/three_seed_endpoint_metrics.csv` and `results/round11/plot_data/endpoint_metrics.csv`. Official published checkpoint included for scale only (pretrained comparison, not equal-budget ablation).

| Seed | Model | Selected epoch / updates | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | Selection loss |
|---|---|---:|---:|---:|---:|
| seed1 `20261204` | base | 400 / 250000 | 4.5063e-4 | 1.6022e-4 | 1.0611e-4 |
| seed1 | A | 79 / 49375 | 4.4472e-4 | 1.5799e-4 | 1.0322e-4 |
| seed1 | B | 76 / 47500 | 4.2592e-4 | 1.5147e-4 | 9.4822e-5 |
| seed1 | C | 79 / 49375 | 4.2303e-4 | 1.5044e-4 | 9.3536e-5 |
| seed2 `20261214` | base | 398 / 248750 | 4.5392e-4 | 1.6056e-4 | 1.0687e-4 |
| seed2 | A | 79 / 49375 | 4.2514e-4 | 1.5042e-4 | 9.3789e-5 |
| seed2 | B | 79 / 49375 | 4.1998e-4 | 1.4811e-4 | 9.1102e-5 |
| seed2 | C | 79 / 49375 | 4.3203e-4 | 1.5239e-4 | 9.6431e-5 |
| seed3 `20261218` | base | 398 / 248750 | 4.6999e-4 | 1.6772e-4 | 1.1602e-4 |
| seed3 | A | 80 / 50000 | 4.2295e-4 | 1.5011e-4 | 9.3230e-5 |
| seed3 | B | 80 / 50000 | 4.1939e-4 | 1.4882e-4 | 9.1642e-5 |
| seed3 | C | 80 / 50000 | 4.1943e-4 | 1.4877e-4 | 9.1609e-5 |
| published official | TrajCast pretrained | — | 1.0033e-4 | 5.0445e-5 | — |

Within-seed continuation ranking by single-step RMSE: seed1 `C < B < A`; seed2 `B < A < C`; seed3 `C ≈ B < A`. B vs C single-step ordering reverses across seeds and is nearly tied in seed3; single-step ranking does not predict long-time behavior (see §5).

## 2. Formal Water 0.5 ns matrix (three seeds × A/B/C × VAL0/600)

Definitions: production window 20–500 ps (480 ps); block D = 4 × 100 ps within-trajectory temporal blocks, each 3D oxygen MSD fit 10–90 ps, `D=slope/6`, reported mean ± SD over 4 temporal blocks (not independent replicates). Absolute diffusion error = `abs(D_block_mean − 0.189463)` versus formal corrected 192-atom NVT CSVR 2.5 ns block-D; signed error = `D_block_mean − 0.189463`. Source-MD snapshot KE reference (official TEST ensemble): translation/rotation/internal/total = 2.463 / 2.478 / 2.398 / 7.339 eV.

**Important labeling:** Seed 3 A runs are independent 500 ps trajectories. Seed 3 B/C formal runs are single 2.5 ns realizations; the "seed3 B/C nested" rows below are the nested first-500 ps analysis windows of those same 2.5 ns trajectories (explicitly **not independent 500 ps replicates** and not independent of the 2.5 ns rows in §3).

| Seed | Model | VAL | T_prod (K, mean ± SD) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event | VDOS vs MD H/O |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| seed1 | A | 0 | 302.15 ± 17.88 | 0.0933 / 0.0539 / 0.0491 | 0.0719 ± 0.0078 | 0.1175 | −0.1175 | 2.161 / 2.270 / 2.960 / 7.391 | none | 0.9219 / 0.9547 (full prod.) |
| seed1 | A | 600 | 302.01 ± 17.84 | 0.0890 / 0.0523 / 0.0453 | 0.0777 ± 0.0202 | 0.1118 | −0.1118 | 2.160 / 2.304 / 2.931 / 7.396 | none | 0.9261 / 0.9549 (full prod.) |
| seed1 | B | 0 | 300.60 ± 17.79 | 0.0151 / 0.0095 / 0.0101 | 0.1781 ± 0.0158 | 0.0114 | −0.0114 | 2.420 / 2.439 / 2.490 / 7.349 | none | 0.9880 / 0.9913 (full prod.) |
| seed1 | B | 600 | 300.47 ± 17.81 | 0.0187 / 0.0117 / 0.0124 | 0.2015 ± 0.0122 | 0.0120 | +0.0120 | 2.454 / 2.458 / 2.443 / 7.355 | none | 0.9904 / 0.9930 (full prod.) |
| seed1 | C | 0 | 298.49 ± 17.69 | 0.0144 / 0.0094 / 0.0086 | 0.2015 ± 0.0305 | 0.0121 | +0.0121 | 2.451 / 2.417 / 2.437 / 7.305 | none | 0.9909 / 0.9932 (full prod.) |
| seed1 | C | 600 | 307.75 ± 42.87 | 0.0690 / 0.0429 / 0.0559 | 0.3446 ± 0.2250 | 0.1552 | +0.1552 | 2.771 / 2.405 / 2.342 / 7.519 | **309.5, max 64** (max O–H 10.57 Å) | 0.9587 / 0.9355 (full prod., event-contaminated) |
| seed2 | A | 0 | 303.84 ± 18.07 | 0.2169 / 0.1200 / 0.1030 | 0.0142 ± 0.0072 | 0.1753 | −0.1753 | 1.850 / 2.349 / 3.255 / 7.454 | none | 0.8700 / 0.8925 (4×100 ps) |
| seed2 | A | 600 | 303.77 ± 18.21 | 0.2103 / 0.1176 / 0.1005 | 0.0198 ± 0.0090 | 0.1697 | −0.1697 | 1.840 / 2.352 / 3.258 / 7.450 | none | 0.8762 / 0.8974 (4×100 ps) |
| seed2 | B | 0 | 301.79 ± 17.97 | 0.0652 / 0.0368 / 0.0345 | 0.1145 ± 0.0281 | 0.0749 | −0.0749 | 2.250 / 2.392 / 2.745 / 7.386 | none | 0.9558 / 0.9714 (4×100 ps) |
| seed2 | B | 600 | 301.76 ± 17.93 | 0.0555 / 0.0308 / 0.0305 | 0.1161 ± 0.0426 | 0.0733 | −0.0733 | 2.254 / 2.425 / 2.717 / 7.397 | none | 0.9592 / 0.9702 (4×100 ps) |
| seed2 | C | 0 | 303.71 ± 18.02 | 0.1736 / 0.0974 / 0.0819 | 0.0310 ± 0.0135 | 0.1585 | −0.1585 | 1.894 / 2.353 / 3.193 / 7.440 | none | 0.8887 / 0.9090 (4×100 ps) |
| seed2 | C | 600 | 303.97 ± 18.05 | 0.2179 / 0.1187 / 0.0996 | 0.0192 ± 0.0105 | 0.1703 | −0.1703 | 1.817 / 2.360 / 3.269 / 7.446 | none | 0.8716 / 0.8888 (4×100 ps) |
| seed3 | A | 0 | 301.23 ± 17.87 | 0.1008 / 0.0573 / 0.0493 | 0.0769 ± 0.0037 | 0.1126 | −0.1126 | 2.147 / 2.308 / 2.917 / 7.372 | none | 0.9241 / 0.9545 (4×100 ps) |
| seed3 | A | 600 | 301.11 ± 17.87 | 0.0839 / 0.0480 / 0.0430 | 0.0867 ± 0.0105 | 0.1028 | −0.1028 | 2.162 / 2.303 / 2.902 / 7.368 | none | 0.9307 / 0.9581 (4×100 ps) |
| seed3 | B (nested first 500 ps of 2.5 ns) | 0 | 301.04 ± 17.90 | 0.0827 / 0.0480 / 0.0431 | 0.0842 ± 0.0100 | 0.1053 | −0.1053 | 2.173 / 2.344 / 2.856 / 7.372 | none | 0.9361 / 0.9600 (4×100 ps) |
| seed3 | B (nested first 500 ps of 2.5 ns) | 600 | 301.07 ± 17.81 | 0.0904 / 0.0520 / 0.0480 | 0.0708 ± 0.0149 | 0.1186 | −0.1186 | 2.167 / 2.327 / 2.887 / 7.381 | none | 0.9315 / 0.9589 (4×100 ps) |
| seed3 | C (nested first 500 ps of 2.5 ns) | 0 | 301.06 ± 17.83 | 0.0829 / 0.0475 / 0.0428 | 0.0871 ± 0.0097 | 0.1023 | −0.1023 | 2.174 / 2.328 / 2.876 / 7.377 | none | 0.9359 / 0.9617 (4×100 ps) |
| seed3 | C (nested first 500 ps of 2.5 ns) | 600 | 301.08 ± 17.83 | 0.0761 / 0.0443 / 0.0428 | 0.0792 ± 0.0081 | 0.1102 | −0.1102 | 2.174 / 2.318 / 2.869 / 7.361 | none | 0.9338 / 0.9637 (4×100 ps) |

### Paired differences within seed/initial state (0.5 ns; seed3 B/C rows use nested first-500 ps windows)

Values are paired differences of the same physical metric, same initial state; positive D difference means higher D, not better. Abs-error difference <0 means the first-named model has smaller absolute diffusion error than the second-named model.

| Seed | VAL | Pair | ΔD block (Å²/ps) | Δabs D error | ΔKE total (eV) | ΔKE internal (eV) | ΔRDF RMSE O–O |
|---|---:|---|---:|---:|---:|---:|---:|
| seed1 | 0 | B − A | +0.1061 | −0.1061 | −0.0421 | −0.4698 | −0.0782 |
| seed1 | 600 | B − A | +0.1238 | −0.0998 | −0.0412 | −0.4886 | −0.0703 |
| seed1 | 0 | C − A | +0.1296 | −0.1054 | −0.0855 | −0.5230 | −0.0789 |
| seed1 | 600 | C − A | +0.2670 | +0.0434 | +0.1232 | −0.5892 | −0.0200 |
| seed1 | 0 | B − C | −0.0235 | −0.0007 | +0.0434 | +0.0532 | +0.0006 |
| seed1 | 600 | B − C | −0.1432 | −0.1432 | −0.1644 | +0.1006 | −0.0503 |
| seed2 | 0 | B − A | +0.1004 | −0.1004 | −0.0676 | −0.5107 | −0.1517 |
| seed2 | 600 | B − A | +0.0963 | −0.0963 | −0.0529 | −0.5405 | −0.1548 |
| seed2 | 0 | C − A | +0.0168 | −0.0168 | −0.0143 | −0.0622 | −0.0433 |
| seed2 | 600 | C − A | −0.0006 | +0.0006 | −0.0033 | +0.0115 | +0.0076 |
| seed2 | 0 | B − C | +0.0836 | −0.0836 | −0.0533 | −0.4485 | −0.1084 |
| seed2 | 600 | B − C | +0.0969 | −0.0969 | −0.0496 | −0.5520 | −0.1624 |
| seed3 (nested) | 0 | B − A | +0.0073 | −0.0073 | −0.0004 | −0.0613 | −0.0181 |
| seed3 (nested) | 0 | C − A | +0.0103 | −0.0103 | +0.0049 | −0.0412 | −0.0179 |
| seed3 (nested) | 0 | B − C | −0.0030 | +0.0030 | −0.0053 | −0.0202 | −0.0002 |
| seed3 (nested) | 600 | B − A | −0.0158 | +0.0158 | +0.0130 | −0.0152 | +0.0065 |
| seed3 (nested) | 600 | C − A | −0.0074 | +0.0074 | −0.0073 | −0.0336 | −0.0077 |
| seed3 (nested) | 600 | B − C | −0.0084 | +0.0084 | +0.0203 | +0.0184 | +0.0143 |

Key 0.5 ns observations across three seeds:
- Seeds 1–2: B improves over A in absolute D error and KE partition in all 4 seed × initial-state pairs; B remains far below the formal reference in seed 2 (abs error 0.073–0.075).
- Seed 3 does **not** replicate the large seed1/2 B advantage: all three seed-3 models have low D (0.071–0.087 vs reference 0.1895; abs D error 0.102–0.119), high RDF O–O error (0.076–0.101), and internal KE 2.86–2.92 eV (source 2.398 eV). B−A abs-D difference is only −0.0073 (VAL0) and +0.0158 (VAL600, reversal); KE internal B−A is negative in both (−0.061/−0.015). B and C are nearly indistinguishable within nested 500 ps windows (Δabs D error +0.0030/+0.0084; ΔRDF O–O −0.0002/+0.0143). All seed-3 runs are event-free.
- B vs C is strongly seed-dependent: seed 2 B clearly better on both initial states; seed 1 mixed (similar on VAL0; C VAL600 has a 309.5 ps topology event); seed 3 B ≈ C. No uniform B > C ordering.

## 3. Formal Water 2.5 ns matrix (seeds 1, 2, 3 × B/C × VAL0/600)

Sources: `results/round7_water_2p5ns/`, `results/round9_water_ind_2p5ns/`, `results/round11/water_three_seed/rollouts/{B,C}_val{0,600}_2p5ns/`. Full trajectories 500,001 frames / 2500 ps; production window 20–2500 ps; block D = 25 × 100 ps blocks (fit 10–90 ps). Seed 1 C VAL0 full trajectory has a sustained event at 864.8 ps (max exchange count 128); its pre-event normal-state analysis (20–800 ps) is reported separately in §3.1.

| Seed | Model | VAL | T_prod K (mean ± SD) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event | VDOS pre-event H/O vs MD (windows) |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| seed1 | B | 0 | 300.59 ± 17.80 | 0.0136 / 0.0084 / 0.0083 | 0.1945 ± 0.0261 | 0.0050 | +0.0050 | 2.439 / 2.445 / 2.466 / 7.350 | none | 0.9878 / 0.9907 (24×100 ps) |
| seed1 | B | 600 | 300.55 ± 17.83 | 0.0158 / 0.0088 / 0.0090 | 0.1793 ± 0.0253 | 0.0101 | −0.0101 | 2.441 / 2.447 / 2.458 / 7.346 | none | 0.9864 / 0.9902 (24×100 ps) |
| seed1 | C | 0 (full) | **476.05 ± 228.67** (post-event runaway) | 0.2331 / 0.1598 / 0.3725 | 4.3631 ± 4.1915 | 4.1737 | +4.1737 | 6.525 / 2.538 / 2.419 / 11.483 | **864.8, max 128** | event-contaminated; do not use as normal state |
| seed1 | C | 600 | 298.52 ± 17.69 | 0.0128 / 0.0076 / 0.0079 | 0.1894 ± 0.0286 | 0.0001 | −0.0001 | 2.451 / 2.416 / 2.429 / 7.296 | none | 0.9870 / 0.9891 (24×100 ps) |
| seed2 | B | 0 | 301.96 ± 17.94 | 0.0711 / 0.0398 / 0.0354 | 0.1021 ± 0.0324 | 0.0874 | −0.0874 | 2.207 / 2.403 / 2.771 / 7.381 | none | 0.9492 / 0.9662 (24×100 ps) |
| seed2 | B | 600 | 301.94 ± 17.91 | 0.0610 / 0.0339 / 0.0313 | 0.1130 ± 0.0280 | 0.0764 | −0.0764 | 2.228 / 2.408 / 2.750 / 7.386 | none | 0.9533 / 0.9692 (24×100 ps) |
| seed2 | C | 0 | 303.89 ± 18.13 | 0.1928 / 0.1067 / 0.0891 | 0.0214 ± 0.0128 | 0.1681 | −0.1681 | 1.854 / 2.362 / 3.227 / 7.443 | none | 0.8830 / 0.9026 (24×100 ps) |
| seed2 | C | 600 | 304.43 ± 18.17 | 0.2419 / 0.1336 / 0.1112 | 0.0117 ± 0.0091 | 0.1778 | −0.1778 | 1.759 / 2.361 / 3.333 / 7.453 | none | 0.8582 / 0.8735 (24×100 ps) |
| seed3 | B | 0 | 301.13 ± 17.85 | 0.0807 / 0.0467 / 0.0413 | 0.0824 ± 0.0170 | 0.1071 | −0.1071 | 2.176 / 2.319 / 2.863 / 7.358 | none | 0.9341 / 0.9599 (24×100 ps) |
| seed3 | B | 600 | 301.13 ± 17.84 | 0.0811 / 0.0469 / 0.0431 | 0.0823 ± 0.0171 | 0.1072 | −0.1072 | 2.176 / 2.319 / 2.871 / 7.366 | none | 0.9343 / 0.9613 (24×100 ps) |
| seed3 | C | 0 | 301.14 ± 17.87 | 0.0807 / 0.0471 / 0.0416 | 0.0837 ± 0.0151 | 0.1058 | −0.1058 | 2.179 / 2.327 / 2.862 / 7.369 | none | 0.9354 / 0.9612 (24×100 ps) |
| seed3 | C | 600 | 301.17 ± 17.82 | 0.0833 / 0.0484 / 0.0433 | 0.0807 ± 0.0142 | 0.1087 | −0.1087 | 2.168 / 2.317 / 2.879 / 7.364 | none | 0.9324 / 0.9603 (24×100 ps) |

### 3.1 Seed 1 C VAL0 pre-event normal state (20–800 ps)

Full 2.5 ns trajectory has first sustained exchange at 864.8 ps (max count 128); post-event T `476.05 ± 228.67 K` and block D `4.3631 ± 4.1915 Å²/ps` are not normal-liquid values. Pre-event normal-state (`results/round7_water_2p5ns/C_val0_seed42_2p5ns/normal_state/analysis_v2.json`): T `298.63 ± 17.74 K`, RDF `0.0153 / 0.0096 / 0.0091`, block D `0.2038 ± 0.0325 Å²/ps` (abs err `0.0143`), KE `2.457 / 2.429 / 2.423 / 7.310 eV`, VDOS pre-event windows `0.9840 / 0.9887`. Both windows are retained separately.

### 3.2 Paired 2.5 ns B − C differences

| Seed | VAL | Comparison | ΔD block (Å²/ps) | Δabs D error | ΔRDF RMSE O–O | ΔKE internal (eV) |
|---|---|---:|---|---:|---:|---:|
| seed1 | 0 | B − C (full C event) | −4.1686 | −4.1686 | −0.2195 | +0.0464 |
| seed1 | 600 | B − C | −0.0100 | +0.0100 | +0.0030 | +0.0286 |
| seed2 | 0 | B − C | +0.0807 | −0.0807 | −0.1217 | −0.4556 |
| seed2 | 600 | B − C | +0.1013 | −0.1013 | −0.1809 | −0.5821 |
| seed3 | 0 | B − C | −0.0013 | +0.0013 | 0.0000 | +0.0011 |
| seed3 | 600 | B − C | +0.0015 | −0.0015 | −0.0022 | −0.0077 |

Across three seeds, 2.5 ns B vs C is not a uniform ordering: seed 1 C VAL600 is slightly closer to reference on D/RDF, seed 1 C VAL0 has a full-trajectory event (pre-event normal state D `0.2038` vs B `0.1945`), seed 2 B strongly beats C (C low-D/high-internal-KE collapse), and seed 3 B ≈ C with both showing the same low-D/high-internal-KE/RDF-error pattern. B is event-free in all six 2.5 ns runs across three seeds; C has events in seed 1 and collapse (no events) in seed 2.

## 4. Round-10 additional initial-state controls (seed 1, B/C, VAL300/VAL900, 2.5 ns)

These four trajectories completed 2026-12-17 and are analyzed with the same formal scripts (`results/round10_water_formal_bc/`). They are additional initial states under the same seed-1 checkpoints, not new training seeds and not new thermostat seeds; reported separately and not pooled into the primary VAL0/VAL600 summary.

| Model | VAL | T_prod K | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event | VDOS H/O vs MD (24×100 ps windows mean) |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| B | 300 | 300.53 | 0.0158 / 0.0087 / 0.0086 | 0.1853 ± 0.0317 | 0.0041 | −0.0041 | 2.441 / 2.456 / 2.444 / 7.341 | none (max O–H 1.181 Å) | 0.9875 / 0.9907 |
| B | 900 | 300.55 | 0.0159 / 0.0095 / 0.0087 | 0.2021 ± 0.0291 | 0.0127 | +0.0127 | 2.443 / 2.448 / 2.446 / 7.338 | none (max O–H 1.195 Å) | 0.9867 / 0.9901 |
| C | 300 | 298.52 | 0.0131 / 0.0078 / 0.0090 | 0.1840 ± 0.0258 | 0.0055 | −0.0055 | 2.447 / 2.429 / 2.418 / 7.294 | none (max O–H 1.208 Å) | 0.9884 / 0.9901 |
| C | 900 | 298.58 | 0.0127 / 0.0073 / 0.0092 | 0.1882 ± 0.0252 | 0.0013 | −0.0013 | 2.441 / 2.408 / 2.440 / 7.289 | none (max O–H 1.183 Å) | 0.9869 / 0.9902 |

B vs C is mixed on these controls: B smaller abs D error at VAL300 (0.0041 vs 0.0055), C at VAL900 (0.0013 vs 0.0127); C lower O–O/O–H RDF on both but lower total KE (~7.29 vs 7.34 eV) and T (~298.5 vs 300.5 K).

## 5. Answers to the three-seed questions

**Q1 (B vs A repeatability across three seeds):** With three seeds complete, the **direction** of B vs A is broadly repeated but the magnitude is strongly seed-dependent: B has lower absolute D error in 5/6 seed × initial-state 0.5 ns pairs (all four seed1/2 pairs by ~0.10 Å²/ps; seed3 nested first-500 ps VAL0 by −0.0073 and VAL600 reversal +0.0158), lower internal KE in 6/6 (seed3 deltas only −0.061/−0.015 eV vs −0.47 to −0.54 in seeds 1–2), and lower RDF O–O in 5/6. However seed 3's base/A/B/C all remain far from reference (D 0.071–0.087, RDF O–O 0.076–0.101, internal KE 2.86–2.92 eV), so seed 3 does **not** replicate a practically large B advantage; it shows a different seed-level failure mode affecting all variants. The claim is bounded to a modest relative improvement over A in 5/6 pairs, not calibrated accuracy or universal three-seed replication.

**Q2 (where B beats C, where not):** B vs C is heterogeneous across seeds/states. Seed 2: B clearly better than C at 0.5/2.5 ns on D/RDF/KE (C collapses without events). Seed 1: B/C similar on VAL0 0.5 ns; C VAL600 0.5 ns has a 309.5 ps topology event; C VAL0 2.5 ns has an 864.8 ps event (pre-event normal state slightly farther from reference than B); C VAL600 2.5 ns has slightly lower abs D error and RDF than B. Seed 3: B ≈ C at both 0.5 ns nested windows and 2.5 ns (all low-D/high-internal-KE/event-free). B is event-free in all 18 formal 0.5 ns + 2.5 ns runs (3 seeds × VAL0/600, plus controls), while C shows two sustained events in seed 1 and low-D collapse in seed 2, but seed 3 shows both B and C far from the reference. No universal B > C ordering is supported.

**Q3 (single-step vs long-time ordering):** Single-step endpoint RMSE does not reliably order long-time behavior. Seed 1 C has the best single-step TEST RMSE among A/B/C yet has the VAL600 0.5 ns event and VAL0 2.5 ns event; seed 2 A/C have similar single-step accuracy to B yet collapse in diffusion/RDF/internal KE; seed 3 A/B/C have nearly identical single-step RMSE (4.19–4.23e-4 Å; base 4.70e-4) and all three show the same low-D/high-internal-KE/RDF-error long-time behavior. Single-step B vs C ordering reverses between seeds and is nearly tied in seed 3. Endpoint accuracy is not sufficient to rank long-time transport or stability.

**Q4–Q10** are consolidated in `ROUND11_PAPER_EVIDENCE_MATRIX.md`; Q4 (D/E mechanism), Q5 (matched Official comparison), Q7/C8–C10 (supercell) statuses are updated there with completed results and explicit remaining gaps.

## 6. Files, scripts, reproducibility

- Plot-ready tables/curves: `results/round11/plot_data/water_runs_summary.csv` (43/43 completed rows), `water_msd_fits.csv`, `water_block_D_values.csv`, `water_ke_blocks.csv`, `water_msd_arrays.npz`, `water_temperature_series.npz`, `water_rdf_curves.csv`, `water_vdos_spectra.csv`, `water_vdos_windows.csv`, `water_events_summary.csv`, `water_topology_series.csv`, `water_com_diagnostics.csv`; manifest `results/round11/plot_data/MANIFEST.json` (52 files).
- Three-seed structured tables: `results/round11/water_three_seed/three_seed_endpoint_metrics.csv`, `three_seed_rollout_summary.csv`, `three_seed_paired_differences_500ps.csv`, `three_seed_paired_differences_2p5ns.csv`, `third_seed_status.json`; generator `code/round11_completion_analysis.py`.
- Rebuild plot data: `code/round11_build_plot_data.py` / `code/rebuild_round11_plot_data.sh`.
- Formal analysis scripts: `code/analyze_rollout_v2.py`, `code/detect_water_events.py`, `code/analyze_com_coupling.py`, `code/analyze_vdos_windows.py`; rollout analyzer wrapper `code/round11_analyze_water_rollout.sh` (full and nested windows).
- Third-seed configs/runs: `configs/dsrt_round11_water_v1_seed20261218.json`, `configs/round11_water_{A,B,C}_seed20261218_50k.json`, `runs/dsrt_round11_water_v1_seed20261218/`, `runs/round11_water_{A,B,C}_seed20261218_50k/`; watcher log `logs/round11_third_seed_watcher.log`; compute log `results/round11/COMPUTE_LOG.json`.
- Provenance: every row's source directory/checkpoint/selected epoch in `water_runs_summary.csv` and `three_seed_*`; checkpoint hashes in `results/round11/lineage_audit.json` and `checkpoint_manifest.csv`.
