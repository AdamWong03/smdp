# ROUND12_MOLECULAR_ERROR_DECOMPOSITION

Task D — molecular geometry / motion / energy error decomposition for Official and all 12 frozen DSRT checkpoints. Inference-only on the full VAL split (1250 molecular configurations × 192 atoms = 64 water molecules each; 80,000 molecule-frames per checkpoint), zero training. Inputs are the frozen official Water VAL snapshots; target semantics are Δq = q(t+h)−q(t) at 5 fs and absolute endpoint velocity v(t+h). Per-frame rows: `results/round12/molecular_errors/val_molecular_per_sample.csv` (16,250 rows); per-checkpoint summaries: `val_molecular_summary.csv` / `molecular_summary.json`; per-molecule metric arrays (80,000 entries per checkpoint): `val_molecule_metric_arrays.npz` (54 MB, local outside Git snapshot policy; see manifest); script `code/round12_endpoint_molecular.py`; config `configs/round12_diagnostics.json`.

## 0. Definitions and controls

- Reference next positions `q_ref_next = q_cur + Δq_ref`; predicted `q_pred_next = q_cur + Δq_pred`. Bond lengths/angles use the known O,H,H triplet ordering and minimum-image displacements in the 12.4172 Å cubic cell; molecular COM uses mass weighting (O 15.999, H 1.008 amu).
- **D1 geometry:** O–H bond length errors, H–O–H angle error, intramolecular H–H distance error, molecular COM displacement error, molecular orientation error via mass-weighted proper Kabsch rotations between current and predicted/reference next conformations, and displacement-error decomposition about current reference geometry into translation (`e_trans = mass-weighted COM error`), rotation (`e_rot = ω_err × r_cur`, inertia pseudo-inverse), and internal deformation (`e_int = residual`).
- **D2 velocity:** fixed-reference-geometry decomposition for *both* predicted and reference absolute velocities (`v_i = V_COM + ω × r_i + v_internal,i` using current reference geometry, avoiding geometry-change confounding). Translation error uses molecular COM velocity; rotational error reported both as angular velocity (rad/fs) and atom-level tangential velocity RMS; internal error uses fixed-geometry residual includes O–H stretch/bend projections. Stretch/bend velocity errors are computed from relative H–O velocity projected on current O–H axes.
- **D3 energy:** per-molecule kinetic energies in eV from fixed-geometry decomposition (0.5·103.6427·m·v²); per-mode signed biases and MAE, error covariance/correlation across 80,000 molecule-frames (molecules within a configuration are dependent; no significance claims).
- **D4 species attribution:** H/O atom-wise MSE (not per-component mass weighted) and mass-weighted MSE; extra MSE relative to Official; contribution fraction = (n_species/192)(MSE_species,DSRT − MSE_species,Official)/(MSE_total,DSRT − MSE_total,Official).
- Official VAL endpoint values on full 1250 frames: position RMSE `1.00497e-4 Å`, velocity RMSE `5.05768e-5 Å/fs` (TEST stored values `1.00332e-4/5.04447e-5` reproduced to 8e-16; VAL differs from TEST slightly but same scale).

## 1. D1 — Molecular geometry and displacement decomposition (full VAL means)

| Checkpoint | Pos RMSE (Å) | Vel RMSE (Å/fs) | O–H bond RMSE (Å) | O–H bias (Å) | Angle RMSE (°) | H–H RMSE (Å) | COM disp RMSE (Å) | Orientation error mean (°) | Disp err T / R / I RMS (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Official | **1.0050e-4** | **5.0577e-5** | **1.066e-4** | **−1.93e-5** | **0.0114** | **1.489e-4** | **4.610e-5** | **0.0292** | 0.000046 / 0.000121 / 0.000120 |
| seed1_base | 4.5205e-4 | 1.6022e-4 | 4.481e-4 | — | 0.0517 | 6.739e-4 | 1.228e-4 | 0.1469 | 0.000123 / 0.000552 / 0.000532 |
| seed1_A | 4.4652e-4 | 1.5790e-4 | 4.502e-4 | — | 0.0507 | 6.701e-4 | 1.213e-4 | 0.1515 | 0.000121 / 0.000543 / 0.000527 |
| seed1_B | 4.2689e-4 | 1.5132e-4 | 4.152e-4 | — | 0.0487 | 6.253e-4 | 1.145e-4 | 0.1437 | 0.000115 / 0.000525 / 0.000498 |
| seed1_C | 4.2386e-4 | 1.5035e-4 | 4.104e-4 | — | 0.0485 | 6.229e-4 | 1.139e-4 | 0.1456 | 0.000114 / 0.000522 / 0.000495 |
| seed2_base | 4.5606e-4 | 1.6059e-4 | 4.535e-4 | — | 0.0522 | 6.730e-4 | 1.161e-4 | 0.1316 | 0.000116 / 0.000556 / 0.000537 |
| seed2_A | 4.2684e-4 | 1.5020e-4 | 4.166e-4 | — | 0.0488 | 6.212e-4 | 1.057e-4 | 0.1290 | 0.000106 / 0.000526 / 0.000499 |
| seed2_B | 4.2165e-4 | 1.4788e-4 | 4.113e-4 | — | 0.0482 | 6.143e-4 | 1.044e-4 | 0.1239 | 0.000104 / 0.000520 / 0.000492 |
| seed2_C | 4.3376e-4 | 1.5219e-4 | 4.266e-4 | — | 0.0494 | 6.324e-4 | 1.080e-4 | 0.1257 | 0.000108 / 0.000533 / 0.000508 |
| seed3_base | 4.6839e-4 | 1.6732e-4 | 4.488e-4 | — | 0.0551 | 6.685e-4 | 1.251e-4 | 0.1457 | 0.000125 / 0.000575 / 0.000550 |
| seed3_A | 4.2152e-4 | 1.4951e-4 | 4.030e-4 | — | 0.0493 | 6.027e-4 | 1.107e-4 | 0.1298 | 0.000111 / 0.000519 / 0.000493 |
| seed3_B | 4.1802e-4 | 1.4821e-4 | 3.994e-4 | — | 0.0489 | 6.017e-4 | 1.105e-4 | 0.1294 | 0.000111 / 0.000515 / 0.000489 |
| seed3_C | 4.1802e-4 | 1.4816e-4 | 3.994e-4 | — | 0.0489 | 6.017e-4 | 1.106e-4 | 0.1294 | 0.000111 / 0.000515 / 0.000489 |

(Exact signed bond biases and per-molecule quantiles are in `molecular_summary.json`; DSRT bond-length signed biases range from −2.32e-5 to +3.91e-5 Å (Official −1.93e-5 Å), and H–O–H angle biases range −0.00403° to +0.00190° (Official −0.00057°). The table rounds dispersion modes to 6 decimals; exact values in CSV.)

Observations:
- The ~4-4.6× position RMSE gap is **not** confined to a single geometric degree of freedom: relative to Official, DSRT bond-length error is ~3.9–4.3×, angle error ~4.2–4.8×, H–H distance error ~4.0–4.5×, COM displacement error ~2.3–2.7×, orientation error ~4.2–5.2×. **Internal geometry (bond/angle) errors are the largest component in absolute Å**, and the rotational/internal displacement-error components dominate the Cartesian displacement error (rotation ~0.00052–0.00058 Å, internal ~0.00049–0.00055 Å vs translation ~0.00010–0.00013 Å). Internal geometry (covalent O–H/H–H) is ~4× worse in DSRT; COM translation ~2.3–2.7× worse. This points to a broad short-time local/geometry+internal-motion accuracy issue, not a single COM or global translation failure.
- DSRT differs from Official much more on internal displacement/velocity modes than on total translational displacement. Yet the absolute diffusion/transport error is primarily a long-time dynamical property not visible at one 5 fs step (below).

## 2. D2 — Velocity decomposition (fixed reference geometry, full VAL)

| Checkpoint | Vel RMSE (Å/fs) | Translation RMS (Å/fs) | Rotation angular RMS (rad/fs) | Rotation tangential RMS (Å/fs) | Internal RMS (Å/fs) | O–H stretch vel RMS (Å/fs) | Bending vel RMS (Å/fs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official | 5.058e-5 | 1.996e-5 | 1.079e-4 | 5.966e-5 | 6.068e-5 | 5.798e-5 | 9.613e-5 |
| seed1_base | 1.602e-4 | 4.646e-5 | 3.884e-4 | 2.034e-4 | 1.804e-4 | 1.550e-4 | 3.265e-4 |
| seed1_A | 1.579e-4 | 4.557e-5 | 3.829e-4 | 2.007e-4 | 1.774e-4 | 1.522e-4 | 3.220e-4 |
| seed1_B | 1.513e-4 | 4.316e-5 | 3.703e-4 | 1.933e-4 | 1.695e-4 | 1.448e-4 | 3.098e-4 |
| seed1_C | 1.503e-4 | 4.289e-5 | 3.674e-4 | 1.919e-4 | 1.686e-4 | 1.441e-4 | 3.077e-4 |
| seed2_base | 1.606e-4 | 4.415e-5 | 3.942e-4 | 2.051e-4 | 1.797e-4 | 1.514e-4 | 3.299e-4 |
| seed2_A | 1.502e-4 | 4.044e-5 | 3.736e-4 | 1.935e-4 | 1.669e-4 | 1.389e-4 | 3.109e-4 |
| seed2_B | 1.479e-4 | 3.992e-5 | 3.681e-4 | 1.907e-4 | 1.642e-4 | 1.366e-4 | 3.061e-4 |
| seed2_C | 1.522e-4 | 4.128e-5 | 3.772e-4 | 1.958e-4 | 1.693e-4 | 1.417e-4 | 3.143e-4 |
| seed3_base | 1.673e-4 | 4.646e-5 | 4.114e-4 | 2.139e-4 | 1.873e-4 | 1.597e-4 | 3.428e-4 |
| seed3_A | 1.495e-4 | 4.110e-5 | 3.703e-4 | 1.923e-4 | 1.668e-4 | 1.414e-4 | 3.078e-4 |
| seed3_B | 1.482e-4 | 4.104e-5 | 3.657e-4 | 1.901e-4 | 1.659e-4 | 1.420e-4 | 3.040e-4 |
| seed3_C | 1.482e-4 | 4.109e-5 | 3.655e-4 | 1.900e-4 | 1.658e-4 | 1.421e-4 | 3.038e-4 |

- Official vs DSRT (best B seed): translation velocity error is ~2.0× larger; tangential rotational velocity error ~3.2× larger; internal velocity error ~2.7× larger; O–H stretch ~2.4–2.5×; bending ~3.2×. The **rotational tangential and internal/bending velocity components dominate the DSRT velocity RMSE**, whereas Official's errors are smaller in all modes. DSRT velocity gap thus also involves angular/internal motion, not only H speed or bond length.
- Across DSRT seeds at the 5 fs endpoint single-step error, differences are small (pos RMSE 4.18–4.27e-4 across B/A/C; velocity 1.479–1.521e-4), while long-time internal KE/diffusion differ strongly by seed. This single-step mode decomposition therefore does **not** reveal the seed-dependent long-time internal-KE bias; the long-time difference emerges through rollout statistics (F2/F3).

## 3. D3 — Energy partition errors and covariance (full VAL)

| Checkpoint | KE trans pred / ref (eV) | KE rot pred / ref | KE int pred / ref | KE total pred / ref | Bias T / R / I (eV) | Cov corr(velT,velI) | corr(disp mean,disp int) | KE bias total (eV) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| Official | 2.4373 / 2.4355 | 2.1321 / 2.1325 | 2.8319 / 2.8311 | 7.4013 / 7.3991 | +0.00183 / −0.00042 / +0.00079 | 0.249 | 0.261 | +0.00220 |
| seed1_base | 2.4356 / 2.4355 | 2.1316 / 2.1325 | 2.8300 / 2.8311 | 7.3972 / 7.3991 | +0.00017 / −0.00086 / −0.00111 | 0.136 | 0.192 | −0.00180 |
| seed1_B | 2.4370 / 2.4355 | 2.1321 / 2.1325 | 2.8303 / 2.8311 | 7.3994 / 7.3991 | +0.00152 / −0.00037 / −0.00077 | 0.131 | 0.179 | +0.00037 |
| seed2_B | 2.4362 / 2.4355 | 2.1338 / 2.1325 | 2.8314 / 2.8311 | 7.4014 / 7.3991 | +0.00073 / +0.00127 / +0.00024 | 0.124 | 0.174 | +0.00225 |
| seed3_B | 2.4354 / 2.4355 | 2.1320 / 2.1325 | 2.8320 / 2.8311 | 7.3994 / 7.3991 | −0.00007 / −0.00052 / +0.00086 | 0.133 | 0.177 | +0.00027 |
| seed3_C | 2.4354 / 2.4355 | 2.1320 / 2.1325 | 2.8320 / 2.8311 | 7.3994 / 7.3991 | −0.00005 / −0.00049 / +0.00085 | 0.133 | 0.177 | +0.00031 |

(All checkpoint rows and per-molecule quantiles are in `molecular_summary.json`; the table shows representative B seeds and Official; `seed*_A/C` values differ by <0.0015 eV.)

- **One-step KE partition biases are tiny** (`|bias| ≤ ~0.004 eV`, generally 1e-4–2e-3 eV), with no monotonic seed ordering matching the long-time MD internal-KE differences: seed1 B long-time internal KE ≈2.46 eV, seed2 B ≈2.75–2.77 eV, seed3 B ≈2.86–2.87 eV (vs source snapshot 2.398 eV). Single-step endpoint internal-KE bias cannot explain the ~0.2–0.5 eV long-time spread. (This confirms and extends the Round-10 stage finding.)
- Per-molecule error correlations are weak–moderate: velocity translation vs internal error correlation ~0.12–0.15 in DSRT (0.25 Official); displacement translation vs internal ~0.17–0.19 (0.26 Official); KE translation vs internal close to 0; KE rotation vs internal ~0.015–0.022 (0.057 Official). Errors are not dominated by a simple global translation/rotation compensation; they are distributed across local motions.
- DSRT's molecular kinetic partition (fixed-geometry projection) on VAL is close to reference within ~0.001–0.003 eV per mode; the differences are not a static one-step energy partition bias.

## 4. D4 — Species attribution (VAL, full 1250 frames)

| Checkpoint | H pos RMSE (Å) | O pos RMSE (Å) | H/O pos ratio | H vel RMSE (Å/fs) | O vel RMSE (Å/fs) | H/O vel ratio | Extra pos MSE vs Official | H share extra pos | H share extra vel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official | 1.2111e-4 | 3.0863e-5 | 3.924 | 6.1240e-5 | 1.3112e-5 | 4.671 | 0 | — | — |
| seed1_base | 5.5000e-4 | 8.9416e-5 | 6.151 | 1.9479e-4 | 3.3523e-5 | 5.811 | 1.9595e-7 | 98.793% | 98.631% |
| seed1_A | 5.4327e-4 | 8.8335e-5 | 6.150 | 1.9198e-4 | 3.2876e-5 | 5.839 | 1.9107e-7 | 98.795% | 98.649% |
| seed1_B | 5.1942e-4 | 8.4111e-5 | 6.175 | 1.8398e-4 | 3.1465e-5 | 5.847 | 1.7364e-7 | 98.816% | 98.663% |
| seed1_C | 5.1570e-4 | 8.3867e-5 | 6.149 | 1.8280e-4 | 3.1272e-5 | 5.845 | 1.7099e-7 | 98.805% | 98.663% |
| seed2_base | 5.5521e-4 | 8.6156e-5 | 6.444 | 1.9533e-4 | 3.2482e-5 | 6.013 | 1.9959e-7 | 98.911% | 98.737% |
| seed2_A | 5.1968e-4 | 8.0186e-5 | 6.481 | 1.8270e-4 | 3.0291e-5 | 6.031 | 1.7365e-7 | 98.940% | 98.761% |
| seed2_B | 5.1334e-4 | 7.9266e-5 | 6.476 | 1.7988e-4 | 2.9901e-5 | 6.016 | 1.6922e-7 | 98.941% | 98.757% |
| seed2_C | 5.2810e-4 | 8.1523e-5 | 6.478 | 1.8511e-4 | 3.0781e-5 | 6.014 | 1.7968e-7 | 98.935% | 98.748% |
| seed3_base | 5.6986e-4 | 9.3015e-5 | 6.127 | 2.0348e-4 | 3.4157e-5 | 5.957 | 2.1127e-7 | 98.775% | 98.698% |
| seed3_A | 5.1290e-4 | 8.2873e-5 | 6.189 | 1.8183e-4 | 3.0611e-5 | 5.940 | 1.6911e-7 | 98.825% | 98.713% |
| seed3_B | 5.0862e-4 | 8.2494e-5 | 6.166 | 1.8023e-4 | 3.0437e-5 | 5.921 | 1.6612e-7 | 98.817% | 98.705% |
| seed3_C | 5.0861e-4 | 8.2539e-5 | 6.162 | 1.8017e-4 | 3.0451e-5 | 5.917 | 1.6612e-7 | 98.815% | 98.702% |

- Recomputes the earlier finding on full VAL: **H atoms contribute ~98.78–98.94% of the extra position MSE and ~98.63–98.76% of the extra velocity MSE relative to Official**, consistent with the prior TEST result (~98.77%/98.62%). This is a **contribution decomposition by species**, not evidence that only H atoms are wrong: O atoms also have ~2.7–3.0× worse position RMSE and ~2.3–2.6× worse velocity RMSE than Official (O pos RMSE 7.9–9.3e-5 vs 3.1e-5; O vel 3.0–3.4e-5 vs 1.31e-5), but because H atoms are 2/3 of the atoms and their absolute errors are ~6.2× larger than O's, they dominate total squared error.
- H/O relative error ratios are higher for DSRT (6.15–6.48) than Official (3.92) for position, while velocity ratios are DSRT 5.82–6.03 vs Official 4.67. Official's own error composition is already H-dominated (H share of its own position MSE 96.94%; exact values in `val_species_attribution.csv`), so the H dominance is a shared consequence of light H atoms moving faster per bond; DSRT amplifies it. Per-species target-normalized RMSE: Official H/O position 0.00421/0.00107 of raw target RMS, velocity 0.00939/0.00201; DSRT B seed3 ~0.0212/0.00359 position and ~0.0331/0.00558 velocity (using the same target-scale normalization convention; see CSV fields). These normalized ratios retain the H>O ordering across all checkpoints.
- Mass-weighted MSEs (reported in CSV) preserve the same ordering (mass weighting reduces O's share but H remains dominant); both unweighted and mass-weighted attributions are saved to avoid a metric artifact.

## 5. What is established vs not established

- **Verified:** endpoint accuracy gap is broad across molecular geometry and motion modes: DSRT errors are larger in H and O, in bond/angle/internal, COM translation, orientation, angular velocity, internal velocity and O–H stretch/bend; H atoms dominate the extra total squared error; one-step KE partition errors are tiny and do not explain long-time seed-dependent internal-KE differences.
- **Not established:** which representation/normalization/precision/training factor causes these one-step errors or seed differences; one-step errors alone cannot predict long-time diffusion (three seeds have nearly equal endpoint errors but very different long-time diffusion). Combine with code audit (Task A), precision (Task B), representation (Task C), parameterization (Task E), short/long dynamics (Task F) and the evidence matrix.
- **Caveats:** molecules within a frame are dependent; per-molecule distributions are descriptive, not independent tests; fixed-geometry projection is a diagnostic decomposition, not a physical force statement; the Official model uses FP64 and external pretraining budget versus DSRT FP32 local budget.
