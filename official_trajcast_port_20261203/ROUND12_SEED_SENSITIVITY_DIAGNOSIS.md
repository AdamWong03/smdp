# ROUND12_SEED_SENSITIVITY_DIAGNOSIS

Tasks F1/F2/F3/F4 — training-seed sensitivity, short autoregressive drift, and trajectory consistency diagnostics. Zero training. Outputs: `results/round12/seed_sensitivity/` (`training_history_curves.csv`, `intermediate_checkpoint_metrics.csv/json`, `short_rollout_per_step.csv`, `short_rollout_config_summary.csv`, `short_rollout_model_summary.csv`, `short_rollout_summary.json`, `_short_work/` local caches) and `results/round12/trajectory_consistency/` (`trajectory_consistency_summary.csv/json`, `trajectory_running_integrals.npz`); code `round12_intermediate_checkpoints.py`, `round12_short_rollouts.py`, `round12_aggregate_short.py`, `round12_trajectory_consistency.py`; config `configs/round12_diagnostics.json`.

## 0. Important inferential restrictions

- Training-seed differences are compared across **three independent training seeds** (seed1 `20261204`, seed2 `20261214`, seed3 `20261218`), but only 3 seeds; checkpoint epochs/stages and temporal blocks are not independent replicates; 16 fixed molecular configurations are not 16 independent seeds. All statements are descriptive, not population significance tests.
- F2 short rollouts are **≤640 fs (K≤128)** and have no matching continuous ground-truth future trajectory; they are therefore reported as ensemble drift/relative statistics, not per-frame prediction error and not diffusion. No formal diffusion coefficient is estimated from <1 ps windows.
- Base checkpoints have no completed long MD trajectories in existing assets; claims about whether seed3's long-time anomaly existed at 250k base are explicitly limited to endpoint/representation/short-rollout observables, and the long-time base question is **unresolved**.

## 1. F1 — Actual intermediate checkpoints and recorded training histories

Existing actual checkpoints only (`checkpoints/epoch_0020.pt`, 0040, 0060, 0080 and `best.pt` for base and B of each seed; 30 checkpoints evaluated on fixed VAL128; recorded full-VAL1250 selection loss extracted from checkpoint records/history). No new training or checkpoint selection.

### Recorded full-VAL validation selection loss across stages (not independent replicates)

| Seed | Stage | epoch_20 | epoch_40 | epoch_60 | epoch_80 | best (epoch) | Selected TEST pos/vel RMSE |
|---|---|---:|---:|---:|---:|---:|---|
| seed1 | base | 2.647e-3 | 7.631e-4 | 3.923e-4 | 3.021e-4 | 1.073e-4 (400) | 4.5063e-4 / 1.6022e-4 |
| seed1 | B | 1.165e-4 | 1.014e-4 | 9.848e-5 | 9.587e-5 | 9.572e-5 (76) | 4.2592e-4 / 1.5147e-4 |
| seed2 | base | 1.848e-3 | 8.397e-4 | 4.711e-4 | 2.840e-4 | 1.083e-4 (398) | 4.5392e-4 / 1.6056e-4 |
| seed2 | B | 1.314e-4 | 9.924e-5 | 9.388e-5 | 9.238e-5 | 9.205e-5 (79) | 4.1998e-4 / 1.4811e-4 |
| seed3 | base | 1.835e-3 | 9.059e-4 | 4.530e-4 | 3.232e-4 | 1.165e-4 (398) | 4.6999e-4 / 1.6772e-4 |
| seed3 | B | 1.282e-4 | 1.055e-4 | 9.529e-5 | 9.184e-5 | 9.184e-5 (80) | 4.1939e-4 / 1.4882e-4 |

- Base 250k trajectories are broadly similar across seeds (seed1/seed2/seed3 best selection losses 1.073/1.083/1.165e-4; fixed VAL128 pos RMSE 4.54/4.59/4.69e-4; velocity 1.616/1.615/1.672e-4). Seed3 base is marginally worse in endpoint metrics but not qualitatively distinguishable; no dramatic seed3-specific endpoint anomaly appears during base training.
- 50k B continuations converge to nearly identical validation selection losses across seeds (`9.18–9.57e-5`; fixed VAL128 final pos 4.20–4.30e-4, vel 1.487–1.527e-4). Seed3 B is marginally the lowest endpoint error among B checkpoints, opposite to its long-time diffusion (lowest of the three). Endpoint selection loss cannot distinguish long-time quality.
- Proposal/refinement behavior at intermediate checkpoints: e.g., fixed VAL128 seed1 B base? `cosCorrP` stays `+0.95–+0.99` at all stages; proposal pos RMSE falls from base best ~1.98e-3 (seed1)/1.82e-3 (seed2)/1.80e-3 (seed3) to B ~1.83/1.60/1.57e-3; final error falls in parallel. No stage shows an obvious breakdown of correction alignment.
- Collective branch utilization appears early in continuation and is seed-ordered like later checkpoints: B epoch20 relative scalar residual seed1 `0.0103`, seed2 `0.00141`, seed3 `0.00207`; epoch40 `0.0141/0.00378/0.00426`; epoch60 `0.0172/0.00614/0.00641`; epoch80/best `0.0185/0.00724/0.00745` (vector residual 1e-4–1e-3). Seed2 and seed3 have nearly identical collective residual strengths from epoch40 onward, yet differ strongly in long-time diffusion (0.105 vs 0.083 Å²/ps in F3). Seed1's ~2.5× stronger residual correlates with higher diffusion than seed2/3, but seed2/3 equality shows residual magnitude alone cannot predict the seed2–seed3 gap.
- One-step per-mode KE biases at intermediate checkpoints remain tiny (`|bias| ≤ ~0.04 eV`, most <0.01 eV for late continuations; e.g., B best internal KE bias seed1/2/3 `−0.0009/+0.0000/+0.0010 eV`) and show no early persistent seed ordering that matches long-time internal KE (seed1 ~2.46, seed2 ~2.75, seed3 ~2.87 eV).
- **Answers to F1/F4 questions:** (i) Seed3's long-time anomaly at 250k base: **unresolved** for long-time observables (no base long rollout); at 1-step/endpoint level seed3 base is only marginally worse, not an obvious separate failure mode. (ii) A/B/C continuations do not repair seed3's long-time low diffusion/high internal KE (all A/B/C long rollouts remain low-D/high-internal-KE; see Round-11 tables); endpoint selection loss improves by ~10–15% over base but long-time behavior remains seed-limited. (iii) Collective usage separates seed1 from seed2/3 already by continuation epoch20–40, but does not separate seed2 from seed3. (iv) Yes: seed3 B/A/C have better endpoint validation loss and better TEST endpoint RMSE than seed1/2 B/A/C, yet much lower long-time diffusion and higher internal KE; this is a concrete “endpoint better, long-time worse” reversal.

## 2. F2 — Short autoregressive drift (fixed 16 VAL configurations, K≤128 = 640 fs)

Protocol: 16 pre-fixed VAL frames `[0,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750]`, 5 fs steps, K∈{0,1,2,4,8,16,32,64,128}; NVE (no thermostat) primary for all 13 checkpoints, same mixed momentum removal (linear every 1, angular every 100) as formal `round6-com-v1`; NVT CSVR control (`Tdamp=50 fs`, target 300 K, `extra_dof=6`) for `seed1_B/seed2_B/seed3_B`. Single fixed code seed 42 for thermostat controls. All runs finite; **no topology anomalies**: maximum original O–H distance over all K/steps/configs 1.15–1.17 Å (all <1.3 Å), zero original O–H >1.3 Å, zero nearest-O assignments changed; final velocities correlation with initial velocities at 640 fs ~0 (range −0.031 to +0.013), as expected for velocities decorrelating over picoseconds.

### Aggregate across 16 fixed configurations (mean ± SD across configs)

| Model | Ensemble | Final T (K) | ΔT final−initial (K) | Final KE_int (eV) | ΔKE_int final−initial (eV) | Max |KE_int drift| (eV) | Max original O-H (Å) | Finite / failures |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Official | NVE | 302.78 | −2.73 ± 20.2 | 2.8034 | −0.0833 ± 0.3002 | 0.453 | 1.155 | 16/16 finite, 0 fail |
| seed1_base | NVE | 297.80 | −7.70 ± 21.2 | 2.8038 | −0.0829 ± 0.3407 | 0.457 | 1.151 | 16/16, 0 |
| seed1_A | NVE | 302.39 | −3.12 ± 20.4 | 2.9696 | +0.0829 ± 0.2997 | 0.428 | 1.152 | 16/16, 0 |
| seed1_B | NVE | 297.79 | −7.72 ± 17.4 | 2.8397 | −0.0470 ± 0.4170 | 0.462 | 1.152 | 16/16, 0 |
| seed1_C | NVE | 282.09 | −23.41 ± 21.6 | 2.6489 | −0.2378 ± 0.2896 | 0.474 | 1.151 | 16/16, 0 |
| seed2_base | NVE | 295.19 | −10.31 ± 27.2 | 2.7981 | −0.0886 ± 0.4511 | 0.477 | 1.163 | 16/16, 0 |
| seed2_A | NVE | 318.30 | +12.79 ± 18.0 | 3.0764 | +0.1897 ± 0.2876 | 0.458 | 1.160 | 16/16, 0 |
| seed2_B | NVE | 307.60 | +2.09 ± 18.7 | 2.9260 | +0.0394 ± 0.3046 | 0.430 | 1.167 | 16/16, 0 |
| seed2_C | NVE | 310.53 | +5.02 ± 16.3 | 3.0414 | +0.1548 ± 0.2847 | 0.468 | 1.163 | 16/16, 0 |
| seed3_base | NVE | 306.49 | +0.98 ± 20.0 | 2.9009 | +0.0142 ± 0.2585 | 0.432 | 1.166 | 16/16, 0 |
| seed3_A | NVE | 307.56 | +2.05 ± 23.5 | 2.9722 | +0.0855 ± 0.3061 | 0.436 | 1.171 | 16/16, 0 |
| seed3_B | NVE | 306.41 | +0.90 ± 28.0 | 2.9149 | +0.0282 ± 0.3244 | 0.421 | 1.172 | 16/16, 0 |
| seed3_C | NVE | 306.64 | +1.13 ± 26.0 | 2.9303 | +0.0437 ± 0.3058 | 0.426 | 1.172 | 16/16, 0 |
| seed1_B | NVT | 301.98 | — | 2.8944 | — | 0.459 | 1.153 | 16/16, 0 |
| seed2_B | NVT | 300.70 | — | 2.7815 | — | 0.477 | 1.156 | 16/16, 0 |
| seed3_B | NVT | 302.51 | — | 2.9500 | — | 0.491 | 1.168 | 16/16, 0 |

Paired same-configuration differences at 640 fs (model minus Official, NVE; n=16 configs, descriptive):
- Internal KE: seed1_base `+0.0004`, seed1_A `+0.1662`, seed1_B `+0.0363`, seed1_C `−0.1545`; seed2_base `−0.0053`, seed2_A `+0.2730`, seed2_B `+0.1227`, seed2_C `+0.2380`; seed3_base `+0.0975`, seed3_A `+0.1688`, seed3_B `+0.1115`, seed3_C `+0.1269` eV.
- Total KE paired differences: seed1_B `−0.1225`, seed1_C `−0.5079`; seed2_A `+0.3812`, seed2_B `+0.1185`, seed2_C `+0.1905`; seed3_A `+0.1174`, seed3_B `+0.0893`, seed3_C `+0.0949 eV`; translation KE is systematically lower than Official for many DSRT models while rotation/internal carry positive shifts (e.g., seed3_B dT −0.064, dRot +0.042, dInt +0.112 eV). Temperature/normalization: NVT controls stay near target (`300.7–302.5 K`), whereas NVE final-T config-to-config spread is large (`±16–28 K`, reflecting finite 16-molecule? 64-molecule system sampling over only 16 configs), so single-run energy drift is not a reliable per-config discriminator.
- **F2 conclusion:** within 640 fs all models are numerically stable and event-free; short NVE paired statistics reveal an **early systematic tendency of seed2/seed3 continuations (and seed3 base) to gain internal KE relative to Official (~+0.1–0.27 eV at 640 fs), while seed1 B is near zero (+0.036)**. However seed2_B and seed3_B have very similar short-rollout internal-KE shifts (+0.123 vs +0.112 eV) despite very different long-time diffusion, and seed1_A also shows +0.166 eV while seed1 long-time diffusion is high; no short-rollout scalar here cleanly predicts all long-time rankings. NVE KE drift noise/thermostat absence means these are early indicators, not sufficient diagnostics.

## 3. F3 — Existing long-trajectory stored-velocity vs displacement consistency

Common analysis window **20–500 ps** (production; 0.1 ps sampling, 4801 frames; 64 molecules), same reference geometry/cell and mass weighting for Seed1/2/3 B (VAL0), Official matched VAL0, and the existing 0.1 ps-sampled 192-atom formal NVT reference cache (`results/round10_collective_cache/water_prim_reference_2p5ns.npz`). For each model: molecular COM positions unwrapped by minimum image, stored COM velocity `v_stored`, step-derived `v_step(t)=[R_COM(t+0.1ps)-R_COM(t)]/0.1ps`; VACF/GK integrals and COM MSD computed identically.

| Model | D_MSD (10–90 ps fit, Å²/ps) | D_GK stored (Å²/ps) | D_GK step (Å²/ps) | COM v variance stored / step (Å²/ps²) | ratio step/stored | corr(v_stored, v_step) | corr(v_mid, v_step) | slope step vs stored / mid | RMSE step−stored / step−mid (Å/ps) | rot corr 0.5/1/2 ps | rot integral 0–20 ps (ps) |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---:|
| seed1_B | **0.1775** | 0.1273 | 0.0593 | 13.667 / 7.317 | 0.535 | 0.469 | 0.653 | 0.343 / 0.665 | 3.405 / 2.235 | 0.802 / 0.721 / 0.593 | 4.802 |
| seed2_B | **0.1053** | 0.0970 | 0.0363 | 12.673 / 6.609 | 0.521 | 0.449 | 0.630 | 0.324 / 0.638 | 3.327 / 2.198 | 0.841 / 0.784 / 0.692 | 7.348 |
| seed3_B | **0.0835** | 0.0900 | 0.0267 | 12.225 / 6.299 | 0.515 | 0.441 | 0.619 | 0.317 / 0.625 | 3.283 / 2.182 | 0.859 / 0.815 / 0.740 | 8.779 |
| Official | **0.1866** | 0.1258 | 0.0641 | 13.904 / 7.576 | 0.545 | 0.479 | 0.664 | 0.353 / 0.680 | 3.413 / 2.230 | 0.785 / 0.694 / 0.551 | 4.125 |
| Reference MD 192 | **0.2033** | 0.1303 | 0.0657 | 13.622 / 7.370 | 0.541 | 0.478 | 0.662 | 0.351 / 0.675 | 3.379 / 2.212 | 0.792 / 0.704 / 0.568 | 4.282 |

Observations:
- **Diffusion ordering from MSD:** seed1_B (0.1775) > seed2_B (0.1053) > seed3_B (0.0835); Official (0.1866) and reference MD (0.2033) higher. These match the Round-11 formal oxygen-block-D ordering (seed1 B ~0.1869, seed2 B ~0.108, seed3 B ~0.082, Official ~0.19); the common-window COM MSD independently confirms the seed ordering and Official/reference level.
- **Green–Kubo from stored velocities under 0.1 ps sampling underestimates absolute D for every trajectory including reference** (stored GK 0.090–0.130 vs MSD 0.084–0.203; reference 0.130 vs 0.203). Thus raw 0.1 ps-sampled stored-velocity GK cannot be interpreted as calibrated absolute diffusion; high-frequency velocity correlations are aliased (the fast decay occurs below 0.1 ps and the integral uses truncated/unresolved short-lag structure plus thermostat effects). However **relative ordering of D_GK_stored (seed1 .127 > seed2 .097 > seed3 .090; Official .126, ref .130) is consistent with MSD ordering**, and D_GK_step magnifies the same ordering (seed1 .059 > seed2 .036 > seed3 .027; Official .064, ref .066).
- **Stored vs step-derived velocity consistency:** stored COM velocity variance is ~2× larger than the finite-interval displacement-derived velocity variance (ratio step/stored ~0.52–0.55 for all models including Official/reference); stored instantaneous velocities correlate only ~0.44–0.48 with the subsequent 0.1 ps displacement velocity, improving to ~0.62–0.66 when using the interval midpoint average `(v(t)+v(t+h))/2`; slope ~0.32–0.35 (stored) vs ~0.62–0.68 (midpoint). The **reference MD shows the same pattern (corr 0.478/0.662, ratio 0.541)**, so this discrepancy is primarily a sampling/integration/thermostat convention (instantaneous velocity vs finite-interval displacement velocity at 0.1 ps sampling), not an error unique to DSRT. Using midpoint velocities reduces RMSE step−v from ~3.3–3.4 to ~2.2 Å/ps but does not eliminate it.
- **Rotational dynamics differ by seed:** rotational correlation decays faster for seed1_B (0.721 at 1 ps), Official (0.694) and reference (0.704) and slower for seed2_B (0.784) and seed3_B (0.815); 0–20 ps rotational correlation integral 4.80 (seed1), 7.35 (seed2), 8.78 (seed3) vs 4.12 Official/4.28 reference. Seed2/3 have slower orientational decorrelation and lower translational diffusion, while stored COM velocity variance is only ~8–12% lower than Official/seed1; the transport drop is driven by changed temporal velocity correlations/dynamics (and correlated internal/rotational energy redistribution) rather than a large reduction in instantaneous COM speed variance alone. This is descriptive correlation, not proof of causality.
- **Caveats:** 0.1 ps sampling, finite 500 ps window, NVT thermostat active (production protocol), sampling alias, finite-statistics; no claim that stored velocities are “wrong” or that one estimator supersedes formal block-D diffusion (formal results remain primary). The reference cache (NVT CSVR) provides a same-sampling control and exhibits the same stored/step discrepancy.

## 4. F4 — Synthesis: earliest reproducible differences and diagnostic limits

- **Base vs continuation:** at 5 fs endpoint/representation level, seed1/2/3 base checkpoints are very similar (VAL128 pos 4.54/4.59/4.69e-4; same order as final B improvements to 4.30/4.24/4.20e-4); no unique seed3 base failure is detectable from single-step metrics, and no base long-trajectory exists to settle whether seed3's long-time anomaly was already present at 250k. **Unresolved for long-time base behavior; do not assume.**
- **Continuation repair:** A/B/C continuations improve endpoint accuracy and do not repair seed3 long-time transport/internal-KE anomaly (A/B/C all remain low-D/high-internal-KE in long rollouts); they also do not make seed3 B long-time match seed2 B despite similar endpoints.
- **Earliest seed separation found here:** (a) collective scalar residual in B continuation separates seed1 (~0.010 at epoch20 rising to 0.018) from seed2/3 (~0.001–0.002 at epoch20 rising to 0.007) already early, yet seed2 vs seed3 remain alike in collective strength despite different long-time diffusion; (b) paired 640 fs NVE internal-KE drift separates seed2/3 continuations (+0.1–0.27 eV vs Official) from seed1_B (+0.036) but not seed2 from seed3 cleanly; (c) long 500 ps COM MSD/rotational correlation clearly orders seed1 > seed2 > seed3 and matches long-time formal results; (d) one-step KE biases and endpoint losses do not order seed2 vs seed3.
- **Can short diagnostics identify all existing failure models?** Not with the tested single-step/640 fs scalar diagnostics alone: they flag an elevated internal-KE/heating tendency for seed2/3 continuations and detect collective-strength differences, but none separates seed2_B (D~0.105) from seed3_B (D~0.083) or predicts seed1/2/3 long-time diffusion quantitatively. Longer rollout statistics (≥50 ps; Round-10 showed 50 ps NVT already separates early original vs independent stages but has large block errors) are required; no new >100 ps production simulations were run in Round 12.
