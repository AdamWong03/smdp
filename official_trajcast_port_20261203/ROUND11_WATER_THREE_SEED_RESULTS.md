# ROUND11_WATER_THREE_SEED_RESULTS

Snapshot time: **2026-12-18 ~18:02 CST**. Scope: frozen DSRT-C v2 Spectrum-Future, protocol `round6-com-v1` (Water 192 atoms, 5 fs, 50 fs CSVR target 300 K, linear momentum removed every step, angular momentum every 100 steps, `extra_dof=6`, official VAL frames 0/600 with stored velocities). All existing results below are from completed formal artifacts; third-seed work is **running**, not complete.

## 0. Status summary (completed vs running vs not started)

| Work item | Status | Evidence / note |
|---|---|---|
| Seed 1 (`20261204`) A/B/C × VAL0/VAL600 500 ps | **Completed + analyzed** | `results/round6_water_linear/*/analysis_v2.json` (12 trajectories total with seed 2) |
| Seed 2 (`20261214`) A/B/C × VAL0/VAL600 500 ps | **Completed + analyzed** | `results/round7_water_ind05/*/analysis_v2.json` |
| Seed 1/2 B/C × VAL0/VAL600 2.5 ns | **Completed + analyzed** | `results/round7_water_2p5ns/`, `results/round9_water_ind_2p5ns/` |
| Seed 1 C VAL0 2.5 ns pre-event normal-state (20–800 ps) | **Completed + analyzed** | `results/round7_water_2p5ns/C_val0_seed42_2p5ns/normal_state/analysis_v2.json`; kept separate from full trajectory |
| Round-10 additional initial-state controls B/C VAL300/VAL900 2.5 ns (seed 1) | **Completed + fully analyzed** (all 4 `COMPLETED`; `com_coupling`, `analysis_v2`, `events`, `vdos_windows` rc=0, 17:30 CST) | `results/round10_water_formal_bc/*`; reuse as extra initial-state controls, not independent training seeds |
| Third seed base `20261218` (250k updates) | **Running** (pre-registered config `configs/dsrt_round11_water_v1_seed20261218.json`, run `runs/dsrt_round11_water_v1_seed20261218`); no `test_metrics.json` yet | GPU2 shared L40S; epoch ~32/400 at snapshot; ~200–260 s/epoch under shared load |
| Third-seed A/B/C 50k continuations + rollouts | **Configured, waiting on base** | `configs/round11_water_{A,B,C}_seed20261218_50k.json`; watcher `code/round11_watch_third_seed.sh` launches A 2×500 ps and B/C 4×2.5 ns with 500 ps nested window/state/RNG save |
| Mechanism D/E 50k trainings (4 runs, 200k updates) | **Running** | `runs/round11_water_{D,E}_seed{20261204,20261214}_50k`; epoch ~31–35/80 at snapshot; 8×500 ps rollouts queued by `code/round11_watch_de_rollouts.sh` |

**No third-seed scientific result (endpoint, diffusion, RDF, KE, VDOS, topology) exists yet.** Nothing below is inferred for seed 3; the base model has not finished training and `test_metrics.json` is absent. The third seed is pre-registered (`20261218`) and absent from all prior configs/runs.

## 1. Single-step endpoint metrics (completed seeds)

Source: `runs/*/test_metrics.json` (TEST 1000 samples; selection used official VAL only), reproduced in `results/round11/plot_data/endpoint_metrics.csv`. Official published checkpoint included for scale but is a pretrained comparison, not equal-budget ablation.

| Seed | Model | Selected epoch/steps | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | Selection loss |
|---|---|---:|---:|---:|---:|
| seed 1 `20261204` | A | 79 / 49375 | 4.4472e-4 | 1.5799e-4 | 1.0322e-4 |
| seed 1 | B | 76 / 47500 | 4.2592e-4 | 1.5147e-4 | 9.4822e-5 |
| seed 1 | C | 79 / 49375 | 4.2303e-4 | 1.5044e-4 | 9.3536e-5 |
| seed 2 `20261214` | A | 79 / 49375 | 4.2514e-4 | 1.5042e-4 | 9.3789e-5 |
| seed 2 | B | 79 / 49375 | 4.1998e-4 | 1.4811e-4 | 9.1102e-5 |
| seed 2 | C | 79 / 49375 | 4.3203e-4 | 1.5239e-4 | 9.6431e-5 |
| published official | TrajCast pretrained | — | 1.0033e-4 | 5.0445e-5 | — (different training budget/architecture) |

Within-cell ranking by single-step RMSE: seed 1 `C < B < A`, seed 2 `B < A < C`. Thus the single-step ordering of B vs C reverses across the two seeds, already a warning against using single-step ranking to predict long-time physics.

## 2. Formal Water 0.5 ns matrix (2 seeds × A/B/C × VAL0/600)

Definitions: production window 20–500 ps (480 ps); block D = 4 × 100 ps within-trajectory temporal blocks, each 3D oxygen MSD fit 10–90 ps, `D=slope/6`, reported mean ± SD over 4 temporal blocks (not independent replicates). Absolute diffusion error = `abs(D_block_mean − 0.189463)` versus formal corrected 192-atom NVT CSVR 2.5 ns block-D; signed error = `D_block_mean − 0.189463`. External source-MD Figure-4 short-time value `0.184482` (1–10 ps fit) is kept separate and never used for the formal block-D error. VDOS definitions differ by seed and are labeled separately.

| Seed | Model | VAL | T_prod (K, mean ± SD) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event (first sustained ps, max count) | VDOS vs MD H/O (estimator) |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| seed1 | A | 0 | 302.15 ± 17.88 | 0.0933 / 0.0539 / 0.0491 | 0.0719 ± 0.0078 | 0.1175 | −0.1175 | 2.161 / 2.270 / 2.960 / 7.391 | none | 0.9219 / 0.9547 (full prod.) |
| seed1 | A | 600 | 302.01 ± 17.84 | 0.0890 / 0.0523 / 0.0453 | 0.0777 ± 0.0202 | 0.1118 | −0.1118 | 2.160 / 2.304 / 2.931 / 7.396 | none | 0.9261 / 0.9549 (full prod.) |
| seed1 | B | 0 | 300.60 ± 17.79 | 0.0151 / 0.0095 / 0.0101 | 0.1781 ± 0.0158 | 0.0114 | −0.0114 | 2.420 / 2.439 / 2.490 / 7.349 | none | 0.9880 / 0.9913 (full prod.) |
| seed1 | B | 600 | 300.47 ± 17.81 | 0.0187 / 0.0117 / 0.0124 | 0.2015 ± 0.0122 | 0.0120 | +0.0120 | 2.454 / 2.458 / 2.443 / 7.355 | none | 0.9904 / 0.9930 (full prod.) |
| seed1 | C | 0 | 298.49 ± 17.69 | 0.0144 / 0.0094 / 0.0086 | 0.2015 ± 0.0305 | 0.0121 | +0.0121 | 2.451 / 2.417 / 2.437 / 7.305 | none | 0.9909 / 0.9932 (full prod.) |
| seed1 | C | 600 | 307.75 ± 42.87 | 0.0690 / 0.0429 / 0.0559 | 0.3446 ± 0.2250 | 0.1552 | +0.1552 | 2.771 / 2.405 / 2.342 / 7.519 | **309.5, max 64** (max assigned O–H 10.57 Å) | 0.9587 / 0.9355 (full prod., event-contaminated; not normal state) |
| seed2 | A | 0 | 303.84 ± 18.07 | 0.2169 / 0.1200 / 0.1030 | 0.0142 ± 0.0072 | 0.1753 | −0.1753 | 1.850 / 2.349 / 3.255 / 7.454 | none | 0.8700 / 0.8925 (4×100 ps win.) |
| seed2 | A | 600 | 303.77 ± 18.21 | 0.2103 / 0.1176 / 0.1005 | 0.0198 ± 0.0090 | 0.1697 | −0.1697 | 1.840 / 2.352 / 3.258 / 7.450 | none | 0.8762 / 0.8974 (4×100 ps win.) |
| seed2 | B | 0 | 301.79 ± 17.97 | 0.0652 / 0.0368 / 0.0345 | 0.1145 ± 0.0281 | 0.0749 | −0.0749 | 2.250 / 2.392 / 2.745 / 7.386 | none | 0.9558 / 0.9714 (4×100 ps win.) |
| seed2 | B | 600 | 301.76 ± 17.93 | 0.0555 / 0.0308 / 0.0305 | 0.1161 ± 0.0426 | 0.0733 | −0.0733 | 2.254 / 2.425 / 2.717 / 7.397 | none | 0.9592 / 0.9702 (4×100 ps win.) |
| seed2 | C | 0 | 303.71 ± 18.02 | 0.1736 / 0.0974 / 0.0819 | 0.0310 ± 0.0135 | 0.1585 | −0.1585 | 1.894 / 2.353 / 3.193 / 7.440 | none | 0.8887 / 0.9090 (4×100 ps win.) |
| seed2 | C | 600 | 303.97 ± 18.05 | 0.2179 / 0.1187 / 0.0996 | 0.0192 ± 0.0105 | 0.1703 | −0.1703 | 1.817 / 2.360 / 3.269 / 7.446 | none | 0.8716 / 0.8888 (4×100 ps win.) |

Source-MD snapshot KE reference (official TEST ensemble, `results/paper_results_audit`): translation/rotation/internal/total = 2.463 / 2.478 / 2.398 / 7.339 eV.

### Paired differences within seed/initial state (0.5 ns)

Values are paired differences of the same physical metric, same initial state; positive D difference means higher D, not better. Abs-error difference <0 means model A has smaller absolute diffusion error than model B.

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

Key observations (0.5 ns): B improves over A in absolute diffusion error and KE partition in all 4 seed × initial-state pairs; the improvement is large in seed 1 and seed 2, but B's absolute D is still below the formal reference by 39–60% depending seed/state. B vs C is seed-dependent: in seed 2 B is uniformly much closer to reference than C (C collapses to low D/high internal KE/RDF error, like A); in seed 1 B and C are similar on VAL0, while C VAL600 has a sustained topology event at 309.5 ps and C's post-event diffusion/RDF/KE are not normal-liquid values. In seed 1 the B/C difference in mean D is not a clean normal-state advantage because one of four paired states for C is post-event pathological.

## 3. Formal Water 2.5 ns matrix (seed 1/2 × B/C × VAL0/600)

Sources: `results/round7_water_2p5ns/`, `results/round9_water_ind_2p5ns/`; full trajectories 500001 frames / 2500 ps; production window 20–2500 ps; block D = 25 × 100 ps blocks? (the audit summary uses the stored per-run 100 ps block arrays; see `results/round11/plot_data/water_block_D_values.csv` and each `analysis_v2.json`). The seed1 C VAL0 full trajectory has a sustained event at 864.8 ps (max exchange count 128); its **pre-event normal-state** analysis (20–800 ps, 156? frames stored in `normal_state/analysis_v2.json`) is reported separately and must not be mixed with the full trajectory.

| Seed | Model | VAL | T_prod K (mean ± SD) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event | VDOS pre-event H/O vs MD (windows) |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| seed1 | B | 0 | 300.59 ± 17.80 | 0.0136 / 0.0084 / 0.0083 | 0.1945 ± 0.0261 | 0.0050 | +0.0050 | 2.439 / 2.445 / 2.466 / 7.350 | none | 0.9878 / 0.9907 |
| seed1 | B | 600 | 300.55 ± 17.83 | 0.0158 / 0.0088 / 0.0090 | 0.1793 ± 0.0253 | 0.0101 | −0.0101 | 2.441 / 2.447 / 2.458 / 7.345 | none | 0.9864 / 0.9902 |
| seed1 | C | 0 (full) | **476.05 ± 228.67** (post-event runaway) | 0.2331 / 0.1598 / 0.3725 | 4.363 ± 4.192 | 4.1737 | +4.1737 | 6.525 / 2.538 / 2.419 / 11.482 | **864.8, max 128** | full all-window raw values are event-contaminated; do not use as normal state |
| seed1 | C | 0 (normal state 20–800 ps) | 298.63 ± 17.74 | 0.0153 / 0.0096 / 0.0091 | 0.2038 ± 0.0325 | 0.0143 | +0.0143 | 2.457 / 2.429 / 2.423 / 7.309 | pre-event window; event 864.8 occurs in source full run outside window | 0.9840 / 0.9887 (pre-event windows) |
| seed1 | C | 600 | 298.52 ± 17.69 | 0.0128 / 0.0076 / 0.0079 | 0.1894 ± 0.0286 | 0.0001 | −0.0001 | 2.451 / 2.416 / 2.429 / 7.296 | none | 0.9870 / 0.9891 |
| seed2 | B | 0 | 301.96 ± 17.94 | 0.0711 / 0.0398 / 0.0354 | 0.1021 ± 0.0324 | 0.0874 | −0.0874 | 2.207 / 2.403 / 2.771 / 7.381 | none | 0.9492 / 0.9662 |
| seed2 | B | 600 | 301.94 ± 17.91 | 0.0610 / 0.0339 / 0.0313 | 0.1130 ± 0.0280 | 0.0764 | −0.0764 | 2.228 / 2.408 / 2.750 / 7.386 | none | 0.9533 / 0.9692 |
| seed2 | C | 0 | 303.89 ± 18.13 | 0.1928 / 0.1067 / 0.0891 | 0.0214 ± 0.0128 | 0.1681 | −0.1681 | 1.854 / 2.362 / 3.227 / 7.443 | none | 0.8830 / 0.9026 |
| seed2 | C | 600 | 304.43 ± 18.17 | 0.2419 / 0.1336 / 0.1112 | 0.0117 ± 0.0091 | 0.1778 | −0.1778 | 1.759 / 2.361 / 3.333 / 7.454 | none | 0.8582 / 0.8735 |

Note: all values are copied directly from each stored `analysis_v2.json`/`events.json`/`vdos_windows.json` and are reproduced in `results/round11/plot_data/water_runs_summary.csv`. The full seed1 C VAL0 T=`476.05 ± 228.67 K` reflects post-event heating and is reported only as a failure-state observation, not as a normal-liquid temperature. Pre-event normal-state block-D (`0.2038 ± 0.0325`, abs error `0.0143`) is close to seed1 B VAL0 (`0.1945`, abs error `0.0050`) but slightly farther from reference; the full trajectory's event makes its post-event D/RDF/KE meaningless as normal dynamics. The normal-state row's VDOS pre-event windows are taken from the source full-run window file filtered to stop ≤ 864.8 ps; the exact normal_state `analysis_v2.json` has separate RDF/D/KE/T values shown in the same row and is the authoritative normal-state analysis path (`.../normal_state/analysis_v2.json`).

### Paired 2.5 ns comparisons (common windows where available)

| Seed | VAL | Comparison | D block (Å²/ps) | Δabs D error | RDF O–O | KE total (eV) | Caveat |
|---|---|---:|---|---:|---|---:|---|
| seed1 | 600 | B vs C | 0.1793 vs 0.1894 | B worse by +0.0100 | 0.0158 vs 0.0128 | 7.345 vs 7.296 | both event-free; C closer to reference on D and RDF here |
| seed1 | 0 | B vs C normal state | 0.1945 vs 0.2038 | B better by −0.0093 | 0.0136 vs 0.0153 | 7.350 vs 7.309 | C full trajectory has event at 864.8 ps; only pre-event 20–800 ps normal-state window is compared |
| seed2 | 0 | B vs C | 0.1021 vs 0.0214 | B better by −0.0807 | 0.0711 vs 0.1928 | 7.381 vs 7.443 | both event-free; C collapsed transport |
| seed2 | 600 | B vs C | 0.1130 vs 0.0117 | B better by −0.1013 | 0.0610 vs 0.2419 | 7.386 vs 7.454 | both event-free; C collapsed transport |

Thus across the two completed seeds, 2.5 ns B vs C is **not** a uniform ordering: seed 1 C VAL600 matches the formal reference almost exactly on block-D (0.1894 vs 0.1895) and has lower RDF RMSE than B, while seed 1 C VAL0 suffers a full-trajectory topology event and seed 2 C collapses on both initial states. B is the more consistent model across seeds/initial states on stability and transport, but this is a two-seed statement; seed 3 is still running.

## 4. Round-10 additional initial-state controls (seed 1, B/C, VAL300/VAL900, 2.5 ns)

These four trajectories completed 2026-12-17 and are analyzed with the same formal scripts (analysis_v2/events/vdos; see `results/round10_water_formal_bc/`). They are additional initial states under the **same seed 1 checkpoints**, not new training seeds and not new thermostat seeds. They are reported separately and not pooled into the primary VAL0/VAL600 two-seed summary.

| Model | VAL | T_prod K | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE trans/rot/int/total (eV) | Event | VDOS H/O vs MD (24×100 ps windows mean) |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| B | 300 | 300.53 | 0.0158 / 0.0087 / 0.0086 | 0.1853 ± 0.0317 | 0.0041 | −0.0041 | 2.441 / 2.456 / 2.444 / 7.341 | none (max assigned O–H 1.181 Å) | 0.9875 / 0.9907 |
| B | 900 | 300.55 | 0.0159 / 0.0095 / 0.0087 | 0.2021 ± 0.0291 | 0.0127 | +0.0127 | 2.443 / 2.448 / 2.446 / 7.338 | none (max assigned O–H 1.195 Å) | 0.9867 / 0.9901 |
| C | 300 | 298.52 | 0.0131 / 0.0078 / 0.0090 | 0.1840 ± 0.0258 | 0.0055 | −0.0055 | 2.447 / 2.429 / 2.418 / 7.294 | none (max assigned O–H 1.208 Å) | 0.9884 / 0.9901 |
| C | 900 | 298.58 | 0.0127 / 0.0073 / 0.0092 | 0.1882 ± 0.0252 | 0.0013 | −0.0013 | 2.441 / 2.408 / 2.440 / 7.289 | none (max assigned O–H 1.183 Å) | 0.9869 / 0.9902 |

All four Round-10 control trajectories' events and 24-window VDOS analyses completed at 17:30 CST (`logs/round11_val300_900_analysis.log`: `analysis`, `events`, `vdos` rc=0; `com_coupling` and `analysis_v2` completed earlier). Events: none in any control, max assigned O–H 1.181–1.208 Å, max exchange count 0. VDOS window mean H/O vs source MD 0.9867–0.9902 (descriptive temporal-window mean; VDOS overlap is definition-specific and not mixed with the seed-1 full-production estimator in the 0.5 ns table).

B vs C on these additional initial states is mixed: B has smaller abs D error at VAL300 (0.0041 vs 0.0055), C at VAL900 (0.0013 vs 0.0127); C has lower RDF RMSE O–O/O–H on both, but lower total KE (~7.29 vs 7.34 eV; source snapshot total KE 7.339 eV) and its T is lower (~298.5 K vs target 300 K). This reinforces that the B/C ordering depends on initial state and metric; no universal C-superiority or B-superiority claim is supportable from seed 1 alone.

## 5. Answers to the Round-11 questions that can be answered with completed data

**Q1 (B vs A repeatability across three seeds):** In the two completed training seeds, B vs A has consistent direction: B lowers absolute diffusion error and total/internal KE partition error relative to A in all 4 seed × initial-state pairs at 0.5 ns (e.g., abs D error B 0.0749–0.0120 vs A 0.1753–0.1118 depending seed/state; Δ abs error B−A −0.10 to −0.11). However, only two seeds are completed and seed 3 is running; the third independent replication is required before claiming three-seed repeatability. Also B remains far from the formal reference in seed 2 (abs error 0.073–0.075), so the claim is relative improvement over A, not calibrated accuracy.

**Q2 (where B beats C, where not):** B vs C is heterogeneous across seed and initial state. At 0.5 ns, seed 2 B clearly beats C on D/RDF/KE on both initial states; seed 1 C VAL600 has a topology event, while on VAL0 B/C are similar (Δabs D error ~0.0007). At 2.5 ns, seed 2 B strongly beats C on both states; seed 1 C VAL600 has slightly smaller abs D error (0.0001 vs 0.0101) and lower RDF RMSE than B, while seed 1 C VAL0 has a full-trajectory event and its pre-event normal-state D is slightly worse than B. B consistently avoids the seed-2 catastrophic collapse and the seed-1 C VAL600 0.5 ns event, but is not uniformly closer to the reference on every metric/state.

**Q3 (single-step vs long-time ordering):** Single-step endpoint RMSE does not reliably order long-time behavior. Seed 1's C has the best single-step TEST RMSE among A/B/C yet has the VAL600 0.5 ns event and seed-1 VAL0 full 2.5 ns event; seed 2's A is nearly as good as B/C in single-step RMSE but collapses in diffusion (0.014–0.020 vs B 0.114–0.116 Å²/ps at 0.5 ns, and C likewise collapses despite similar one-step error). The single-step B vs C ordering itself reverses between seeds. Endpoint accuracy is therefore necessary-ish for local model quality but not sufficient to rank long-time transport or stability.

**Q6/Q7/Q9/Q10:** Full cross-experiment claims are consolidated in `ROUND11_PAPER_EVIDENCE_MATRIX.md`; Q1/Q2/Q3 here remain **pending third-seed completion** for three-seed scope.

## 6. Files, scripts, reproducibility

- Plot-ready tables/curves: `results/round11/plot_data/water_runs_summary.csv`, `water_msd_fits.csv`, `water_block_D_values.csv`, `water_ke_blocks.csv`, `water_msd_arrays.npz`, `water_temperature_series.npz`, `water_rdf_curves.csv`, `water_vdos_spectra.csv`, `water_vdos_windows.csv`, `water_events_summary.csv`, `water_topology_series.csv`, `water_com_diagnostics.csv`; manifest `results/round11/plot_data/MANIFEST.json`.
- Rebuild: `code/round11_build_plot_data.py` / `code/rebuild_round11_plot_data.sh`.
- Formal analysis scripts: `code/analyze_rollout_v2.py`, `code/detect_water_events.py`, `code/analyze_com_coupling.py`, `code/analyze_vdos_windows.py`; Round-11 rollout analyzer `code/round11_analyze_water_rollout.sh` (full and nested windows), `code/round11_analyze_short_rollouts.py`.
- Third-seed configs/runs: `configs/dsrt_round11_water_v1_seed20261218.json`, `configs/round11_water_{A,B,C}_seed20261218_50k.json`, `runs/dsrt_round11_water_v1_seed20261218/`, `runs/round11_water_{A,B,C}_seed20261218_50k/`; watcher log `logs/round11_third_seed_watcher.log`.
- Existing raw analysis provenance: every row's source directory/checkpoint/selected epoch in `water_runs_summary.csv`; checkpoint hashes in `results/round11/lineage_audit.json`.
