# Round 15 Decision Report

Generated: 2026-12-28 13:37:27 +0800  
Branch: `research/official-trajcast-port-20261203`  Base snapshot commit: `9b34c1d04d9b401f2b1251444e2380fa55820c48`  
Scope: Water-only falsifiable test of whether training-time constraints on DSRT autonomous propagated state molecular-motion statistics can repair Water B seed2/seed3 long-time transport while protecting seed1. No backbone change, no inference correction, no thermostat change, no TEST used, no automatic extension to 2.5 ns/new seeds/larger timestep.

## 0. Bottom line / decision

- **All pre-registered numeric thresholds pass:** `False`
- **Autonomous-state attribution clear (T1/T0 not equivalent):** `False`
- **All 9 arms completed and passed 100 ps safety screen:** `True`
- **Recommend next-round new seeds + unseen initial-state validation:** `False`
- **Stopped/limited by kinetic-only or equivalence constraints:** kinetic_only=False, T1_equals_T2=False, T0_equals_T2=True
- **Primary scientific interpretation:** the autonomous-statistics T2 arm failed the pre-registered P2 tests (worse diffusion in seed1/seed2, worse RDF/orientation in seed2, seed3 VAL position RMSE +28% vs B, and T0 matched/beat T2 on seed3; only seed3 RDF/orientation improved versus B, insufficient to satisfy the joint gate); additionally the T2 TRAIN-stat objective itself never matched the TRAIN distribution (final standardized bias² 6.1–11.9; worsened in seeds 1/3), so this is primarily an optimization/instability failure of the autonomous-statistics constraint rather than a clean falsification of the hypothesis. T1, whose one-step standardized bias²≈0.13 is at the batch-8 finite-sample noise floor (~1/8=0.125) and therefore does not establish a significant distribution improvement, still failed to repair long-time transport and became physically unstable in seed2 after 100 ps.
- This round remains development evidence on the existing three training seeds only; no claim of statistical significance beyond the pre-registered resource/decision thresholds. No next-round training is authorized by these results.

## 1. P0 offline correction (completed before P1/P2)

Corrected `code/round12_trajectory_consistency.py`: kept the single 3D `/3` in `autocorr_vec`; removed the two extra `/3` factors in stored/step Green-Kubo running integrals; updated units/comments/docstring; old Round-12 results preserved read-only; corrected outputs written to `results/round15/p0_offline/trajectory_consistency_corrected/`. Independent COM-MSD path unchanged.

| system | old D_GK step | corrected D_GK step | ratio | D_MSD old | D_MSD corrected |
|---|---:|---:|---:|---:|---:|
| seed1_B | 0.059334 | 0.178001 | 3.000000 | 0.177484 | 0.177484 |
| seed2_B | 0.036284 | 0.108851 | 3.000000 | 0.105313 | 0.105313 |
| seed3_B | 0.026738 | 0.080214 | 3.000000 | 0.083485 | 0.083485 |
| official | 0.064119 | 0.192356 | 3.000000 | 0.186571 | 0.186571 |
| reference_MD_192 | 0.065734 | 0.197203 | 3.000000 | 0.203342 | 0.203342 |

- P0 unit/table/transport tests all pass: `True` (constant 3D vector, analytic exponential integral, independent Gaussian random-walk, corrected base values, 5 fs sampling control, read-only verify script).
- 5 fs raw-frame sampling control on the same 20-500 ps window (stored-velocity GK 5 fs vs 0.1 ps): seed1_B ratio=0.466, seed2_B ratio=0.374, seed3_B ratio=0.297, official ratio=0.510. 0.1 ps stored velocities are aliased; stored- and position-derived velocities come from the same trajectory and are not independent evidence.
- Figures: `results/round15/p0_offline/p0_corrected_diffusivity_bars.png`, `p0_running_integrals_old_vs_corrected.png`, `p0_sampling_interval_control.png`. Audit: `p0_audit.json`; summary: `P0_CORRECTED_SUMMARY.md`.
- Read-only base verification command `python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203` checks the three base inputs, preserves the 26 CSV lines, stratifies by the 3 training seeds, lists `seed1 C VAL600 309.5 ps` separately, and verifies corrected D_GK targets.

## 2. P1 fixed-budget training (P0/P1 tests completed before training)

- Preflight single-batch tests all pass: `True` (forward/backward, decomposition identity/invariance, finite difference, split-half negative allowed/unbiased, graph rebuild/periodic boundary, T1 separate gradient scaling, T2 8-replica ages/reset/stop-gradient/graph rebuild).
- TRAIN-only six-stat reference frames: 5000; reference SHA256: `f8a909aa6c5229da2172e8066a40245b95872c794f1fd3530a1ddbb19507aedd`; tested code hashes recorded in `results/round15/p1_training/p1_stats_tests.json`.
- TRAIN reference six-stat mean (eV/mol): 0.03862, 0.03883, 0.03876, 0.00142, 0.01265, 0.12754; sample std (ddof=1): 0.003789, 0.003717, 0.003947, 2.6712e-04, 0.001297, 0.013602.
- Preparation-state diagnostics: initial total KE mean=0.116226 eV/mol, final=0.116208, final-initial drift=-1.8250e-05, final-initial component t=0.624, -1.012, 0.294; frame-index slopes initial/final=7.6507e-07/8.2301e-07 eV/mol/frame. Recorded as non-strictly-stationary preparation diagnostics.

| seed | arm | P1 status | updates | final step | VAL pos RMSE (A) | VAL vel RMSE (A/fs) | stats events | T2 resets/events | elapsed s | failure |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| seed1 | T0 | completed | 5000 | 5000 | 4.3806e-04 | 1.5237e-04 | 0 | 0/0 | 7009.0 | none |
| seed1 | T1 | completed | 5000 | 5000 | 4.3615e-04 | 1.5245e-04 | 1000 | 0/0 | 4981.0 | none |
| seed1 | T2 | completed | 5000 | 5000 | 4.5009e-04 | 1.5291e-04 | 961 | 7/961 | 7670.6 | none |
| seed2 | T0 | completed | 5000 | 5000 | 6.3928e-04 | 1.5310e-04 | 0 | 0/0 | 8451.8 | none |
| seed2 | T1 | completed | 5000 | 5000 | 4.5176e-04 | 1.5979e-04 | 1000 | 0/0 | 5190.8 | none |
| seed2 | T2 | completed | 5000 | 5000 | 4.4238e-04 | 1.5155e-04 | 961 | 7/961 | 15227.3 | none |
| seed3 | T0 | completed | 5000 | 5000 | 4.3282e-04 | 1.5209e-04 | 0 | 0/0 | 3722.5 | none |
| seed3 | T1 | completed | 5000 | 5000 | 4.2446e-04 | 1.5367e-04 | 1000 | 0/0 | 4357.3 | none |
| seed3 | T2 | completed | 5000 | 5000 | 5.3820e-04 | 1.6046e-04 | 961 | 7/961 | 7454.5 | none |

Protocol: exact frozen B checkpoint per seed, fresh AdamW(lr=1e-5, wd=0, amsgrad), fixed 5000 updates, batch 8, deterministic same TRAIN order across T0/T1/T2, FP32/no TF32/no AMP, mass_weighted loss + proposal_weight=0.02, fixed final step evaluation only (no VAL selection, no TEST). Every 5th update stats term; independent base/stats gradients; stats norm rescaled to 25% of base norm (<1e-10 treated as zero), then original clip 10.0. T2: 8 distinct TRAIN-start replicas, active from update 200, 8 no-grad 5 fs steps before each sampling with no thermostat/rescaling/momentum postprocessing, age 8 per active event, reset after age 1000; only last one-step prediction differentiable.

Infrastructure note: archived OOM/device-placement attempt failures occurred during initialization or at update 199/200 of early T2 attempts; the device-placement bug was fixed and preflight tests re-run, and all archived failures are listed in section 6. Completed formal arms above are the audited 5,000-update runs; no bad training samples were skipped or retried.

### 2.1 T2 vs T1 TRAIN-stat objective movement diagnostics

Windows are the first and last 10% of statistics updates (50 updates for T1, ~96 for T2). Full standardized bias² is the batch-mean six-stat squared standardized deviation from the frozen TRAIN reference (zero is perfect matching); variance ratio is batch statistic variance over reference variance (one is matched dispersion).

- seed1 T2: objective_matched_final=False; trend=worsened; first/last mean stats loss=0.488/11.684; first/last full standardized bias²=0.639/11.891; last variance ratio mean=1.332; zero-grad rows=0; last mean full bias²=11.891.
- seed1 T1 (one-step real TRAIN): first/last full standardized bias²=0.132/0.122; last variance ratio mean=0.870; last mean stats loss=-0.0059.
- seed2 T2: objective_matched_final=False; trend=improved_but_far_from_target; first/last mean stats loss=8.089/6.024; first/last full standardized bias²=8.259/6.104; last variance ratio mean=0.560; zero-grad rows=0; last mean full bias²=6.104.
- seed2 T1 (one-step real TRAIN): first/last full standardized bias²=0.130/0.141; last variance ratio mean=0.854; last mean stats loss=0.0234.
- seed3 T2: objective_matched_final=False; trend=worsened; first/last mean stats loss=1.955/6.713; first/last full standardized bias²=2.098/6.871; last variance ratio mean=1.150; zero-grad rows=0; last mean full bias²=6.871.
- seed3 T1 (one-step real TRAIN): first/last full standardized bias²=0.138/0.127; last variance ratio mean=0.897; last mean stats loss=8.8323e-04.

Interpretation: T1's standardized bias² ~0.12–0.14 is at the batch-8 finite-sample noise floor (~1/8=0.125 expected even for an exactly matched distribution), so it does not establish a statistically meaningful improvement beyond batch noise (mean deviations are small and dispersion is slightly compressed ~0.83–0.89). T1 nevertheless does not repair P2 transport and seed2 T1 becomes unphysical after the 100 ps screen. T2's autonomous-state objective never approaches the TRAIN target: final standardized bias² is 6.1–11.9, with seed1/seed3 bias worsening over training and seed2 improving only from a large initial mismatch to 6.1. Variance ratios of T2 drift as well (seed2 ~0.43–0.76; seed1/seed3 >1). This points to optimization failure / instability of the no-thermostat autonomous-state statistical constraint (and/or mismatch of the one-step statistic to long autonomous states), not a clean test of a well-optimized autonomous-state objective. Under the pre-registered decision rule, the hypothesis is not supported and no extension is authorized.

## 3. P2 trajectories: safety, main diffusion, and paired diagnostics

Safety: each arm's VAL0/VAL600 trajectories first ran 100 ps (20,000 steps) under pinned round6-com-v1 (5 fs, CSVR Tdamp 50 fs, 300 K, extra_dof=6, seed 42, linear momentum every step, angular every 100 steps, stored official VAL velocities); 100 ps is not used for formal block diffusion. Safe arms continued the same trajectories losslessly in-memory from saved state/RNG at step 20,000 to 500 ps (100,000 steps). Failure stops the arm and preserves artifacts; no retries/no bad-sample dropping.

Reference D = 0.189463 A^2/ps (separate CSVR reference run; potential/protocol angle differences retained; std=0.0291); same-window 20-500 ps Reference MD orientation integral = 4.282362 ps; O-O RDF reference computed from the same 20-500 ps npz window.

### 3.1 Per-trajectory metrics (2 initial states per seed/arm)

| seed | arm | init | D raw | D std | abs D err | T mean±std (K) | KE trans/rot/int/total mean (eV) | O-O RDF RMSE | orient int (ps) | orient abs dev (ps) | first sustained exchange (ps) | max OH (A) | COM MSD ratio aux | VAL pos/vel RMSE |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| seed1 | B | val0 | 0.178065 | 0.015819 | 0.011398 | 300.60±17.79 | 2.4474/2.4392/2.4961/7.3827 | 0.014662 | 4.8020 | 0.5197 | NA | 1.1817 | 0.7338 | 4.2918e-04/1.5200e-04 |
| seed1 | B | val600 | 0.201470 | 0.012175 | 0.012007 | 300.47±17.81 | 2.4738/2.4573/2.4482/7.3794 | 0.017733 | 4.2081 | 0.0743 | NA | 1.1761 | 0.7764 | 4.2918e-04/1.5200e-04 |
| seed1 | T0 | val0 | 0.152308 | 0.011082 | 0.037155 | 304.11±18.02 | 2.3706/2.5248/2.5735/7.4688 | 0.015566 | 5.1899 | 0.9075 | NA | 1.1859 | 0.7132 | 4.3806e-04/1.5237e-04 |
| seed1 | T0 | val600 | 0.152399 | 0.028183 | 0.037064 | 304.25±18.07 | 2.3451/2.5192/2.6081/7.4723 | 0.020712 | 5.0682 | 0.7858 | NA | 1.1776 | 0.7146 | 4.3806e-04/1.5237e-04 |
| seed1 | T1 | val0 | 0.079287 | 0.013465 | 0.110176 | 299.34±17.77 | 2.1605/2.3443/2.8468/7.3516 | 0.084350 | 8.5320 | 4.2496 | NA | 1.1826 | 0.5389 | 4.3615e-04/1.5245e-04 |
| seed1 | T1 | val600 | 0.106073 | 0.020769 | 0.083390 | 299.19±17.81 | 2.1939/2.3470/2.8070/7.3480 | 0.073952 | 8.0887 | 3.8063 | NA | 1.1778 | 0.5666 | 4.3615e-04/1.5245e-04 |
| seed1 | T2 | val0 | 0.368862 | 0.050798 | 0.179399 | 299.53±17.75 | 2.7613/2.6960/1.8990/7.3562 | 0.088361 | 2.2179 | 2.0644 | NA | 1.1653 | 1.0516 | 4.5009e-04/1.5291e-04 |
| seed1 | T2 | val600 | 0.347908 | 0.036619 | 0.158445 | 299.50±17.74 | 2.7585/2.6946/1.9024/7.3555 | 0.088475 | 2.1663 | 2.1161 | NA | 1.1669 | 1.0393 | 4.5009e-04/1.5291e-04 |
| seed2 | B | val0 | 0.114537 | 0.028053 | 0.074926 | 301.79±17.97 | 2.2721/2.4010/2.7388/7.4118 | 0.063883 | 7.3477 | 3.0653 | NA | 1.1845 | 0.5946 | 4.2400e-04/1.4861e-04 |
| seed2 | B | val600 | 0.116130 | 0.042634 | 0.073333 | 301.76±17.93 | 2.2808/2.4213/2.7089/7.4110 | 0.053625 | 6.9808 | 2.6984 | NA | 1.1895 | 0.6111 | 4.2400e-04/1.4861e-04 |
| seed2 | T0 | val0 | 0.401485 | 0.067799 | 0.212022 | 297.56±17.75 | 2.7561/2.8536/1.6981/7.3078 | 0.093334 | 2.0845 | 2.1979 | NA | 1.1754 | 1.0509 | 6.3928e-04/1.5310e-04 |
| seed2 | T0 | val600 | 0.384074 | 0.058732 | 0.194611 | 297.52±17.78 | 2.7507/2.8474/1.7088/7.3069 | 0.093122 | 1.9417 | 2.3407 | NA | 1.1553 | 1.0660 | 6.3928e-04/1.5310e-04 |
| seed2 | T1 | val0 | 0.641050 | 0.091709 | 0.451587 | 292.30±18.02 | 3.0108/3.1762/0.9917/7.1787 | 0.158467 | 1.2461 | 3.0363 | NA | 1.1407 | 1.3249 | 4.5176e-04/1.5979e-04 |
| seed2 | T1 | val600 | 59.501023 | 101.784663 | 59.311560 | 3061.74±4436.61 | 57.5199/10.2862/7.3884/75.1945 | 0.929417 | 0.9266 | 3.3557 | 363.200 | 10.6556 | 5.3724 | 4.5176e-04/1.5979e-04 |
| seed2 | T2 | val0 | 0.730133 | 0.062952 | 0.540670 | 310.69±18.59 | 3.2826/3.0805/1.2672/7.6303 | 0.179584 | 1.0204 | 3.2619 | NA | 1.1728 | 1.3814 | 4.4238e-04/1.5155e-04 |
| seed2 | T2 | val600 | 0.710006 | 0.062939 | 0.520543 | 310.74±18.58 | 3.2973/3.0719/1.2624/7.6315 | 0.181364 | 0.9989 | 3.2835 | NA | 1.1648 | 1.3990 | 4.4238e-04/1.5155e-04 |
| seed3 | B | val0 | 0.084154 | 0.010001 | 0.105309 | 301.04±17.90 | 2.1947/2.3372/2.8614/7.3933 | 0.081424 | 8.7786 | 4.4962 | NA | 1.1786 | 0.5180 | 4.2033e-04/1.4890e-04 |
| seed3 | B | val600 | 0.070827 | 0.014873 | 0.118636 | 301.07±17.81 | 2.1868/2.3166/2.8907/7.3941 | 0.089176 | 8.8790 | 4.5966 | NA | 1.1849 | 0.5276 | 4.2033e-04/1.4890e-04 |
| seed3 | T0 | val0 | 0.256732 | 0.042938 | 0.067269 | 294.48±17.51 | 2.5814/2.1310/2.5198/7.2323 | 0.022372 | 4.0689 | 0.2134 | NA | 1.1798 | 0.7985 | 4.3282e-04/1.5209e-04 |
| seed3 | T0 | val600 | 0.188417 | 0.014155 | 0.001046 | 294.54±17.56 | 2.5766/2.1154/2.5417/7.2336 | 0.022308 | 4.3960 | 0.1136 | NA | 1.1841 | 0.7714 | 4.3282e-04/1.5209e-04 |
| seed3 | T1 | val0 | 0.001145 | 0.001007 | 0.188318 | 296.98±17.88 | 1.4905/2.1523/3.6508/7.2936 | 0.329448 | 18.5660 | 14.2837 | NA | 1.1935 | 0.1995 | 4.2446e-04/1.5367e-04 |
| seed3 | T1 | val600 | 9.0467e-04 | 4.8829e-04 | 0.188558 | 297.18±17.79 | 1.4849/2.0933/3.7204/7.2986 | 0.304740 | 18.4445 | 14.1621 | NA | 1.1924 | 0.2010 | 4.2446e-04/1.5367e-04 |
| seed3 | T2 | val0 | 0.216027 | 0.011902 | 0.026564 | 287.03±16.64 | 2.5243/2.3331/2.1917/7.0492 | 0.019730 | 3.9730 | 0.3094 | NA | 1.1715 | 0.7943 | 5.3820e-04/1.6046e-04 |
| seed3 | T2 | val600 | 0.233679 | 0.030192 | 0.044216 | 287.01±16.67 | 2.5157/2.3388/2.1942/7.0487 | 0.016092 | 4.1825 | 0.0999 | NA | 1.1667 | 0.7932 | 5.3820e-04/1.6046e-04 |

Per-trajectory CSV: `results/round15/p2_rollouts/analysis/trajectory_metrics.csv` and aggregated `trajectory_metrics_all.csv`; details/arrays in `results/round15/p2_rollouts/analysis/<seed>_<arm>_<val>/`.

### 3.2 Seed-level summary (mean over two initial states) and original-B comparison

| seed | arm | mean D abs err | mean D raw | mean RDF RMSE | mean orient abs dev (ps) | mean KE total (eV) | mean T (K) | VAL pos RMSE | VAL vel RMSE | pos worsen vs B | vel worsen vs B | safety/completed | sustained exchange |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| seed1 | B | 0.011702 | 0.189768 | 0.016198 | 0.2970 | 7.3810 | 300.54 | 4.2918e-04 | 1.5200e-04 | 0 | 0 | None/True | False |
| seed1 | T0 | 0.037110 | 0.152353 | 0.018139 | 0.8467 | 7.4706 | 304.18 | 4.3806e-04 | 1.5237e-04 | 0.0207 | 0.0024 | True/True | False |
| seed1 | T1 | 0.096783 | 0.092680 | 0.079151 | 4.0280 | 7.3498 | 299.27 | 4.3615e-04 | 1.5245e-04 | 0.0162 | 0.0029 | True/True | False |
| seed1 | T2 | 0.168922 | 0.358385 | 0.088418 | 2.0903 | 7.3558 | 299.51 | 4.5009e-04 | 1.5291e-04 | 0.0487 | 0.0060 | True/True | False |
| seed2 | B | 0.074130 | 0.115333 | 0.058754 | 2.8819 | 7.4114 | 301.78 | 4.2400e-04 | 1.4861e-04 | 0 | 0 | None/True | False |
| seed2 | T0 | 0.203316 | 0.392779 | 0.093228 | 2.2693 | 7.3074 | 297.54 | 6.3928e-04 | 1.5310e-04 | 0.5077 | 0.0302 | True/True | False |
| seed2 | T1 | 29.881574 | 30.071037 | 0.543942 | 3.1960 | 41.1866 | 1677.02 | 4.5176e-04 | 1.5979e-04 | 0.0655 | 0.0752 | True/True | True |
| seed2 | T2 | 0.530606 | 0.720069 | 0.180474 | 3.2727 | 7.6309 | 310.71 | 4.4238e-04 | 1.5155e-04 | 0.0433 | 0.0198 | True/True | False |
| seed3 | B | 0.111972 | 0.077491 | 0.085300 | 4.5464 | 7.3937 | 301.05 | 4.2033e-04 | 1.4890e-04 | 0 | 0 | None/True | False |
| seed3 | T0 | 0.034158 | 0.222574 | 0.022340 | 0.1635 | 7.2330 | 294.51 | 4.3282e-04 | 1.5209e-04 | 0.0297 | 0.0215 | True/True | False |
| seed3 | T1 | 0.188438 | 0.001025 | 0.317094 | 14.2229 | 7.2961 | 297.08 | 4.2446e-04 | 1.5367e-04 | 0.0098 | 0.0320 | True/True | False |
| seed3 | T2 | 0.035390 | 0.224853 | 0.017911 | 0.2046 | 7.0489 | 287.02 | 5.3820e-04 | 1.6046e-04 | 0.2804 | 0.0776 | True/True | False |

## 4. Pre-registered threshold checks

- T2 seed2 & seed3 mean abs D error reduction >=50% vs original B: **False**
  - seed2: B=0.074130 T2=0.530606 T0=0.203316 T1=29.881574; T2 reduction=-6.1578; T2-T0=0.327290, T2-T1=-29.350967
  - seed3: B=0.111972 T2=0.035390 T0=0.034158 T1=0.188438; T2 reduction=0.6839; T2-T0=0.001232, T2-T1=-0.153048
- T2 beats T0 and T1 on both seed2 and seed3: **False**
- Seed1 protection: T2 mean abs D error increase vs B <=0.01 A²/ps: **False**
- T2 all seeds finite, completed/safe, no sustained exchange: **True**
- T2 VAL position & velocity RMSE worsening <=10% vs same-seed B: **False**
- T2 seed2/3 O-O RDF RMSE absolute deviation decreases vs B: **False**
- T2 seed2/3 orientation integral absolute deviation decreases vs B: **False**

## 5. Decision constraints and interpretation

- Stop if T2 only repairs kinetic energy while diffusion/rotation do not improve: **False**
  - seed2: total KE abs deviation from Reference MD B=0.0102 -> T2=0.2297 eV; ke_improves=False, diffusion_improves=False, rotation_improves=False, rdf_improves=False. T2 did not repair kinetic energy toward the reference.
  - seed3: total KE abs deviation from Reference MD B=0.0076 -> T2=0.3523 eV; ke_improves=False, diffusion_improves=True, rotation_improves=True, rdf_improves=True. T2 did not repair kinetic energy toward the reference.
- Stop/do not attribute to autonomous state if T1≈T2: **False** (by seed: {"seed2": false, "seed3": false}; pre-registered tolerance 0.005 A²/ps or both pass D-repair)
- Stop/do not attribute to statistics target if T0≈T2: **True** (by seed: {"seed2": false, "seed3": true})
- Optimization failure vs hypothesis failure if T2 target did not move: see section 2.1. T2's objective never matched the TRAIN reference (final standardized bias² 6.1–11.9) and worsened in seeds 1 and 3; optimization failure/instability is the leading explanation, so the negative P2 outcome cannot be interpreted as a clean falsification of a successfully optimized autonomous-state constraint.
- Additional physical-integrity anomaly: T1 seed2 VAL600 passed the 100 ps safety screen but developed sustained exchange at 363.2 ps (max assigned O–H 10.66 Å) with a runaway temperature (~3062 K) and D≈59.5 Å²/ps; T1 seed2 is therefore not a physically meaningful control at 500 ps and is flagged as a late-trajectory breakdown. All T2 trajectories remained finite with no sustained exchange over 500 ps.
- No automatic extension: regardless of partial success, this round does not authorize 2.5 ns, new training seeds, larger timestep, new architecture, or other systems. Only if every pre-registered threshold and attribution constraint passes may the next step be a separate decision to validate new seeds and unseen initial states, followed later by longer horizons/ablations.

## 6. Failure records

Archived infrastructure/attempt failures were preserved; none were silently discarded. Final formal arms all completed (9/9 P1, 9/9 P2); OOM/device failures below occurred before any valid optimizer update or at process initialization and were retried only as infrastructure recovery with new artifacts, not as dropping bad samples.

| archived failure record | error type | failed step/update | concise reason |
|---|---|---:|---|
| `runs/round15_seed1_T1_failed_oom_attempt1/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `runs/round15_seed1_T2_failed_device_attempt1/failure.json` | RuntimeError | 200 | Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu! |
| `runs/round15_seed2_T2_failed_device_attempt1/failure.json` | RuntimeError | 200 | Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu! |
| `runs/round15_seed2_T2_failed_oom_attempt2/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `runs/round15_seed3_T1_failed_oom_attempt2/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `runs/round15_seed3_T2_failed_oom_attempt2/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `results/round15/p2_rollouts/rollouts/seed1_T0_failed_oom_attempt1/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `results/round15/p2_rollouts/rollouts/seed2_T1_failed_oom_attempt1/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |
| `results/round15/p2_rollouts/rollouts/seed3_T0_failed_oom_attempt1/failure.json` | OutOfMemoryError | 1 | CUDA out of memory |

All raw failure dictionaries and tracebacks remain in the linked JSON files. Retried final artifacts are in the formal run directories and carry clean audit records.

## 7. Resource consumption

| task | elapsed seconds | notes |
|---|---:|---|
| P1 seed1_T0 | 7009.0 | updates=5000 stats=0 T2_no_grad_steps=0 |
| P2 seed1_T0 | 10244.3 | steps=100000 duration_ps=500.0 |
| P1 seed1_T1 | 4981.0 | updates=5000 stats=1000 T2_no_grad_steps=0 |
| P2 seed1_T1 | 11558.0 | steps=100000 duration_ps=500.0 |
| P1 seed1_T2 | 7670.6 | updates=5000 stats=961 T2_no_grad_steps=61504 |
| P2 seed1_T2 | 9552.3 | steps=100000 duration_ps=500.0 |
| P1 seed2_T0 | 8451.8 | updates=5000 stats=0 T2_no_grad_steps=0 |
| P2 seed2_T0 | 21166.4 | steps=100000 duration_ps=500.0 |
| P1 seed2_T1 | 5190.8 | updates=5000 stats=1000 T2_no_grad_steps=0 |
| P2 seed2_T1 | 12651.4 | steps=100000 duration_ps=500.0 |
| P1 seed2_T2 | 15227.3 | updates=5000 stats=961 T2_no_grad_steps=61504 |
| P2 seed2_T2 | 17952.7 | steps=100000 duration_ps=500.0 |
| P1 seed3_T0 | 3722.5 | updates=5000 stats=0 T2_no_grad_steps=0 |
| P2 seed3_T0 | 10848.5 | steps=100000 duration_ps=500.0 |
| P1 seed3_T1 | 4357.3 | updates=5000 stats=1000 T2_no_grad_steps=0 |
| P2 seed3_T1 | 9400.6 | steps=100000 duration_ps=500.0 |
| P1 seed3_T2 | 7454.5 | updates=5000 stats=961 T2_no_grad_steps=61504 |
| P2 seed3_T2 | 12537.0 | steps=100000 duration_ps=500.0 |

## 8. Reproduce / audit commands

```bash
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
# P0 tests/report/read-only verification
/data1/wyd/envs/mlip/bin/python code/round15_p0_tests.py
/data1/wyd/envs/mlip/bin/python code/round15_p0_report.py
python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203
# P1 TRAIN reference and single-batch preflight tests
/data1/wyd/envs/mlip/bin/python code/round15_build_train_reference.py --chunk 250 --threads 8
/data1/wyd/envs/mlip/bin/python code/round15_test_stats.py
# P1 training one arm (formal 5000 updates; fixed final step evaluation)
/data1/wyd/envs/mlip/bin/python code/round15_train.py --seed seed1 --arm T0 --device cuda
# P2 rollout one arm: 100 ps safety screen then lossless continuation to 500 ps
bash code/round15_run_p2_arm.sh seed1 T0 0
# P2 extract frozen original-B arrays, analyze all trajectories, aggregate thresholds
/data1/wyd/envs/mlip/bin/python code/round15_extract_baseline_arrays.py
/data1/wyd/envs/mlip/bin/python code/round15_p2_analyze.py
/data1/wyd/envs/mlip/bin/python code/round15_p2_aggregate.py
/data1/wyd/envs/mlip/bin/python code/round15_make_report.py
```

## 9. Provenance / hashes / tests

- Config: `configs/round15.json` SHA256 `4e0fb03dc1f1143b011c1d92c9d788401c1ba6206751e15bd46332cb058a2e22`
- Preflight P1 tests SHA256 `cc3b6af21865a1a88c4b01dfa929d7549a6bed5c0334b1c37ae40e7203962e7d`; all_pass=True
- P0 tests: `results/round15/p0_offline/p0_tests.json` (all_pass=True); P0 audit `p0_audit.json`.
- P2 reference: `results/round15/p2_reference_same_window.json`; trajectory metrics CSV: `results/round15/p2_rollouts/analysis/trajectory_metrics.csv`; aggregate JSON: `results/round15/p2_rollouts/analysis/aggregate.json`; manifest: `results/round15/MANIFEST.json`.
- Full code/config/checkpoint/trajectory hashes and sizes are in the manifest. Historical Round-11/12/13/14 artifacts were read-only and preserved.

