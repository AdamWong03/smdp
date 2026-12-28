# Round-16 Physical Fidelity Report (live report)

Generated: 2026-12-29 02:37:05 +0800

## 1. Protocol and reference

- Matched 500 ps NVT CSVR (`round6-com-v1`): 5 fs propagation, CSVR Tdamp=50 fs, T=300 K, extra_dof=6, linear momentum removal every step, angular every 100 steps, seed=42; VAL0 and VAL600 initial states; 100 ps safety screen (20,000 steps) then lossless continuation to 500 ps (100,000 steps); no retry with changed RNG/initial state on instability.
- Main diffusion reference: `D_ref = 0.189463 Å²/ps` (std 0.0291), same reference convention as Round 15; main D = oxygen MSD complete 100 ps blocks (20 ps thermalization, fit 10-90 ps, slope/6); COM MSD and corrected Green–Kubo are reported separately as secondary/diagnostic metrics, not mixed with main D.
- Reference potential limitations: Reference MD (CSVR) and the learned propagator use the same protocol only as an empirical target; classical force-field/potential differences and CSVR thermostat effects remain a known limitation; no claim of exact thermodynamic fidelity is made from matching one observable alone.

Reference same-window (20-500 ps) summary: RDF pairs O-O/O-H/H-H computed from `results/round10_collective_cache/water_prim_reference_2p5ns.npz` (4801 frames, 0.1 ps), VDOS 0-5 THz from 0.1 ps sampled velocities (Nyquist limit; high-frequency O-H stretch not covered at 0.1 ps), bond/angle distributions from the same window; reference orientation integral 0-20 ps = 4.28236167747857 ps.

## 2. Rollout status

Discovered rollout states: 2, completed: 0, failed: 0. Required full matrix: 9 R16 checkpoints × 2 initial states = 18 trajectories.

| seed_name | arm | initial_state | status | steps | duration_ps | first_sustained_exchange_ps | safety_passed_100ps |
|---|---|---|---|---|---|---|---|
| seed1 | R16_Aug | val0 | incomplete |  |  |  | False |
| seed1 | R16_Aug | val600 | incomplete |  |  |  | False |

## 3. Available analyzed trajectory summary (Round-16 unified analysis: baseline B and T0 extracted so far)

| seed_arm | n | D_raw | D_abs_err | COM_D_MSD | D_GK_corr | KE_int | RDF_OO_rmse | RDF_OH_rmse | RDF_HH_rmse | orient_dev_ps | vdos_H_cos | vdos_O_cos | COM_drift_A/ps | bond_L1 | angle_L1 | exchange |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed1/B | 2 | 0.189768 | 0.0117021 | 0.189777 | 0.38475 | 2.47216 | 0.0161976 | 0.0161155 | 0.107665 | 0.296963 | 0.978406 | 0.993863 | 5.25657e-06 | 0.073982 | 0.264239 | False |
| seed1/T0 | 2 | 0.152353 | 0.0371097 | 0.149576 | 0.333254 | 2.59077 | 0.0181388 | 0.0160777 | 0.104453 | 0.846667 | 0.978613 | 0.993568 | 5.26818e-06 | 0.0829173 | 0.25756 | False |
| seed2/B | 2 | 0.115333 | 0.0741298 | 0.112192 | 0.303808 | 2.72388 | 0.0587541 | 0.0378237 | 0.110156 | 2.88188 | 0.978781 | 0.991605 | 5.22085e-06 | 0.120916 | 0.249922 | False |
| seed2/T0 | 2 | 0.392779 | 0.203316 | 0.39945 | 0.589994 | 1.70343 | 0.0932277 | 0.0587649 | 0.11665 | 2.26927 | 0.978725 | 0.99366 | 5.28202e-06 | 0.237835 | 0.273198 | False |
| seed3/B | 2 | 0.0774907 | 0.111972 | 0.0787041 | 0.262435 | 2.87604 | 0.0853 | 0.05421 | 0.115562 | 4.54642 | 0.97867 | 0.990357 | 5.25265e-06 | 0.152685 | 0.246716 | False |
| seed3/T0 | 2 | 0.222574 | 0.0341578 | 0.216806 | 0.405574 | 2.53072 | 0.02234 | 0.022232 | 0.117494 | 0.163512 | 0.978983 | 0.993544 | 5.21156e-06 | 0.105907 | 0.302333 | False |


All metrics are per-trajectory then averaged over val0/val600 within seed/arm. Full per-trajectory JSON and arrays are under `results/round16/rollout_metrics/per_trajectory/`. R16 arm trajectories are pending 500 ps rollout; no R16 fidelity conclusion can yet be stated.

## 4. Decision gates and attribution

Gates: seed2/seed3 mean |D-D_ref| reduction ≥50%; seed1 increase ≤0.015; no sustained O–H exchange; VAL RMSE worsening ≤5%; must compare with R16_Aug and Round-15 T0, report all physical observables per seed/initial, no per-seed arm cherry-picking. **All long-time gates PENDING.**

