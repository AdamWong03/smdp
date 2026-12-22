# ROUND12_MOLECULAR_ERROR_DECOMPOSITION

Task D — molecular geometry / motion / energy error decomposition for Official and all 12 frozen DSRT checkpoints. Inference-only on the full VAL split (1250 molecular configurations × 192 atoms = 64 water molecules each; 80,000 molecule-frames per checkpoint), zero training. Inputs are the frozen official Water VAL snapshots; target semantics are Δq = q(t+h)−q(t) at 5 fs and absolute endpoint velocity v(t+h). Per-frame rows: `results/round12/molecular_errors/val_molecular_per_sample.csv` (16,250 rows); per-checkpoint summaries: `val_molecular_summary.csv` / `molecular_summary.json`; per-molecule metric arrays (80,000 entries per checkpoint): `val_molecule_metric_arrays.npz` (54 MB, local outside Git snapshot policy; see manifest); script `code/round12_endpoint_molecular.py`; config `configs/round12_diagnostics.json`.

## 0. Definitions and controls

- Reference next positions `q_ref_next = q_cur + Δq_ref`; predicted `q_pred_next = q_cur + Δq_pred`. Bond lengths/angles use the known O,H,H triplet ordering and minimum-image displacements in the 12.4172 Å cubic cell; molecular COM uses mass weighting (O 15.999, H 1.008 amu).
- **D1 geometry:** O–H bond length errors, H–O–H angle error, intramolecular H–H distance error, molecular COM displacement error, molecular orientation error via mass-weighted proper Kabsch rotations between current and predicted/reference next conformations, and displacement-error decomposition about current reference geometry into translation (`e_trans = mass-weighted COM error`), rotation (`e_rot = ω_err × r_cur`, inertia pseudo-inverse), and internal deformation (`e_int = residual`).
- **D2 velocity:** fixed-reference-geometry decomposition for *both* predicted and reference absolute velocities (`v_i = V_COM + ω × r_i + v_internal,i` using current reference geometry, avoiding geometry-change confounding). Translation error uses molecular COM velocity; rotational error reported both as angular velocity (rad/fs) and atom-level tangential velocity RMS; internal error uses fixed-geometry residual includes O–H stretch/bend projections. Stretch/bend velocity errors are computed from relative H–O velocity projected on current O–H axes.
- **D3 energy:** per-molecule kinetic energies in eV from fixed-geometry decomposition (0.5·103.6427·m·v²); per-mode signed biases and MAE, error covariance/correlation across 80,000 molecule-frames (molecules within a configuration are dependent; no significance claims).
- **D4 species attribution:** H/O atom-wise MSE (not per-component mass weighted) and mass-weighted MSE; extra MSE relative to Official; contribution fraction = (n_species/192)(MSE_species,DSRT − MSE_species,Official)/(MSE_total,DSRT − MSE_total,Official).
- Canonical RMSE definition throughout this report: sqrt(mean atom-component MSE over all frames/atoms), matching stored training `test_metrics` and `precision/` tables. Official VAL endpoint values on full 1250 frames: position RMSE `1.02765e-4 Å`, velocity RMSE `5.10388e-5 Å/fs` (mean per-frame RMSE 1.00497e-4/5.05768e-5; TEST stored values `1.00332e-4/5.04447e-5` reproduced to 8e-16). A first P0 report/cache used mean-of-per-frame RMSE; corrected in `results/round12/molecular_errors/` final tables and this report; per-sample rows unchanged.

## 1. D1 — Molecular geometry and displacement decomposition (full VAL means)

| Checkpoint | Pos RMSE (Å) | Vel RMSE (Å/fs) | O–H bond RMSE (Å) | O–H bias (Å) | Angle RMSE (°) | H–H RMSE (Å) | COM disp RMSE (Å) | Orientation error mean (°) | Disp err T / R / I RMS (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Official | 1.0276e-04 | 5.1039e-05 | 1.066e-04 | -1.93e-05 | 0.0114 | 1.489e-04 | 4.610e-05 | 0.0292 | 4.610e-05 / 1.208e-04 / 1.204e-04 |
| seed1_base | 4.5444e-04 | 1.6094e-04 | 4.481e-04 | +8.69e-06 | 0.0517 | 6.739e-04 | 1.228e-04 | 0.1469 | 1.228e-04 / 5.517e-04 / 5.315e-04 |
| seed1_A | 4.4903e-04 | 1.5858e-04 | 4.502e-04 | -2.25e-05 | 0.0507 | 6.701e-04 | 1.213e-04 | 0.1515 | 1.213e-04 / 5.430e-04 / 5.272e-04 |
| seed1_B | 4.2918e-04 | 1.5200e-04 | 4.152e-04 | +3.91e-05 | 0.0487 | 6.253e-04 | 1.145e-04 | 0.1437 | 1.145e-04 / 5.251e-04 / 4.982e-04 |
| seed1_C | 4.2608e-04 | 1.5101e-04 | 4.104e-04 | -1.63e-05 | 0.0485 | 6.229e-04 | 1.139e-04 | 0.1456 | 1.139e-04 / 5.221e-04 / 4.945e-04 |
| seed2_base | 4.5842e-04 | 1.6138e-04 | 4.535e-04 | +5.74e-07 | 0.0522 | 6.730e-04 | 1.161e-04 | 0.1316 | 1.161e-04 / 5.563e-04 / 5.367e-04 |
| seed2_A | 4.2920e-04 | 1.5093e-04 | 4.166e-04 | +1.50e-05 | 0.0488 | 6.212e-04 | 1.057e-04 | 0.1290 | 1.057e-04 / 5.259e-04 / 4.987e-04 |
| seed2_B | 4.2400e-04 | 1.4861e-04 | 4.113e-04 | +1.20e-05 | 0.0482 | 6.143e-04 | 1.044e-04 | 0.1239 | 1.044e-04 / 5.199e-04 / 4.923e-04 |
| seed2_C | 4.3616e-04 | 1.5291e-04 | 4.266e-04 | +3.83e-05 | 0.0494 | 6.324e-04 | 1.080e-04 | 0.1257 | 1.080e-04 / 5.332e-04 / 5.075e-04 |
| seed3_base | 4.7098e-04 | 1.6809e-04 | 4.488e-04 | -1.26e-06 | 0.0551 | 6.685e-04 | 1.251e-04 | 0.1457 | 1.251e-04 / 5.751e-04 / 5.496e-04 |
| seed3_A | 4.2388e-04 | 1.5022e-04 | 4.030e-04 | -1.95e-05 | 0.0493 | 6.027e-04 | 1.107e-04 | 0.1298 | 1.107e-04 / 5.192e-04 / 4.933e-04 |
| seed3_B | 4.2033e-04 | 1.4890e-04 | 3.994e-04 | -2.32e-05 | 0.0489 | 6.017e-04 | 1.105e-04 | 0.1294 | 1.105e-04 / 5.150e-04 / 4.892e-04 |
| seed3_C | 4.2034e-04 | 1.4885e-04 | 3.994e-04 | -2.16e-05 | 0.0489 | 6.017e-04 | 1.106e-04 | 0.1294 | 1.106e-04 / 5.149e-04 / 4.892e-04 |

(Exact signed bond biases and per-molecule quantiles are in `molecular_summary.json`; DSRT bond-length signed biases range from −2.32e-5 to +3.91e-5 Å (Official −1.93e-5 Å), and H–O–H angle biases range −0.00403° to +0.00190° (Official −0.00057°). Global RMS values in this table; per-frame rows are in `val_molecular_per_sample.csv` (P0 snapshot gz).)

Observations:
- The ~4-4.6× position RMSE gap is **not** confined to a single geometric degree of freedom: relative to Official, DSRT bond-length error is ~3.9–4.3×, angle error ~4.2–4.8×, H–H distance error ~4.0–4.5×, COM displacement error ~2.3–2.7×, orientation error ~4.2–5.2×. **Internal geometry (bond/angle) errors are the largest component in absolute Å**, and the rotational/internal displacement-error components dominate the Cartesian displacement error (rotation ~0.00052–0.00058 Å, internal ~0.00049–0.00055 Å vs translation ~0.00010–0.00013 Å). Internal geometry (covalent O–H/H–H) is ~4× worse in DSRT; COM translation ~2.3–2.7× worse. This points to a broad short-time local/geometry+internal-motion accuracy issue, not a single COM or global translation failure.
- DSRT differs from Official much more on internal displacement/velocity modes than on total translational displacement. Yet the absolute diffusion/transport error is primarily a long-time dynamical property not visible at one 5 fs step (below).

## 2. D2 — Velocity decomposition (fixed reference geometry, full VAL)

| Checkpoint | Vel RMSE (Å/fs) | Translation RMS (Å/fs) | Rotation angular RMS (rad/fs) | Rotation tangential RMS (Å/fs) | Internal RMS (Å/fs) | O–H stretch vel RMS (Å/fs) | Bending vel RMS (Å/fs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official | 5.104e-05 | 1.996e-05 | 1.079e-04 | 5.966e-05 | 6.068e-05 | 5.798e-05 | 9.613e-05 |
| seed1_base | 1.609e-04 | 4.646e-05 | 3.884e-04 | 2.034e-04 | 1.804e-04 | 1.550e-04 | 3.265e-04 |
| seed1_A | 1.586e-04 | 4.557e-05 | 3.829e-04 | 2.007e-04 | 1.774e-04 | 1.522e-04 | 3.220e-04 |
| seed1_B | 1.520e-04 | 4.316e-05 | 3.703e-04 | 1.933e-04 | 1.695e-04 | 1.448e-04 | 3.098e-04 |
| seed1_C | 1.510e-04 | 4.289e-05 | 3.674e-04 | 1.919e-04 | 1.686e-04 | 1.441e-04 | 3.077e-04 |
| seed2_base | 1.614e-04 | 4.415e-05 | 3.942e-04 | 2.051e-04 | 1.797e-04 | 1.514e-04 | 3.299e-04 |
| seed2_A | 1.509e-04 | 4.044e-05 | 3.736e-04 | 1.935e-04 | 1.669e-04 | 1.389e-04 | 3.109e-04 |
| seed2_B | 1.486e-04 | 3.992e-05 | 3.681e-04 | 1.907e-04 | 1.642e-04 | 1.366e-04 | 3.061e-04 |
| seed2_C | 1.529e-04 | 4.128e-05 | 3.772e-04 | 1.958e-04 | 1.693e-04 | 1.417e-04 | 3.143e-04 |
| seed3_base | 1.681e-04 | 4.646e-05 | 4.114e-04 | 2.139e-04 | 1.873e-04 | 1.597e-04 | 3.428e-04 |
| seed3_A | 1.502e-04 | 4.110e-05 | 3.703e-04 | 1.923e-04 | 1.668e-04 | 1.414e-04 | 3.078e-04 |
| seed3_B | 1.489e-04 | 4.104e-05 | 3.657e-04 | 1.901e-04 | 1.659e-04 | 1.420e-04 | 3.040e-04 |
| seed3_C | 1.489e-04 | 4.109e-05 | 3.655e-04 | 1.900e-04 | 1.658e-04 | 1.421e-04 | 3.038e-04 |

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
| Official | 1.2392e-04 | 3.1130e-05 | 3.981 | 6.1809e-05 | 1.3194e-05 | 4.685 | 0.000e+00 | — | — |
| seed1_base | 5.5293e-04 | 8.9813e-05 | 6.157 | 1.9567e-04 | 3.3629e-05 | 5.819 | 1.960e-07 | 98.793% | 98.631% |
| seed1_A | 5.4636e-04 | 8.8752e-05 | 6.156 | 1.9281e-04 | 3.2985e-05 | 5.845 | 1.911e-07 | 98.795% | 98.649% |
| seed1_B | 5.2224e-04 | 8.4485e-05 | 6.181 | 1.8482e-04 | 3.1568e-05 | 5.855 | 1.736e-07 | 98.816% | 98.663% |
| seed1_C | 5.1843e-04 | 8.4252e-05 | 6.153 | 1.8362e-04 | 3.1376e-05 | 5.852 | 1.710e-07 | 98.805% | 98.663% |
| seed2_base | 5.5810e-04 | 8.6560e-05 | 6.448 | 1.9630e-04 | 3.2591e-05 | 6.023 | 1.996e-07 | 98.911% | 98.737% |
| seed2_A | 5.2257e-04 | 8.0569e-05 | 6.486 | 1.8360e-04 | 3.0400e-05 | 6.039 | 1.737e-07 | 98.940% | 98.761% |
| seed2_B | 5.1623e-04 | 7.9644e-05 | 6.482 | 1.8077e-04 | 3.0010e-05 | 6.023 | 1.692e-07 | 98.941% | 98.757% |
| seed2_C | 5.3104e-04 | 8.1909e-05 | 6.483 | 1.8600e-04 | 3.0890e-05 | 6.021 | 1.797e-07 | 98.935% | 98.748% |
| seed3_base | 5.7304e-04 | 9.3445e-05 | 6.132 | 2.0443e-04 | 3.4289e-05 | 5.962 | 2.113e-07 | 98.775% | 98.698% |
| seed3_A | 5.1580e-04 | 8.3247e-05 | 6.196 | 1.8269e-04 | 3.0742e-05 | 5.943 | 1.691e-07 | 98.825% | 98.713% |
| seed3_B | 5.1146e-04 | 8.2866e-05 | 6.172 | 1.8108e-04 | 3.0568e-05 | 5.924 | 1.661e-07 | 98.817% | 98.705% |
| seed3_C | 5.1146e-04 | 8.2911e-05 | 6.169 | 1.8102e-04 | 3.0582e-05 | 5.919 | 1.661e-07 | 98.815% | 98.702% |

- Recomputes the earlier finding on full VAL: **H atoms contribute ~98.78–98.94% of the extra position MSE and ~98.63–98.76% of the extra velocity MSE relative to Official**, consistent with the prior TEST result (~98.77%/98.62%). This is a **contribution decomposition by species**, not evidence that only H atoms are wrong: O atoms also have ~2.7–3.0× worse position RMSE and ~2.3–2.6× worse velocity RMSE than Official (O pos RMSE 7.9–9.3e-5 vs 3.1e-5; O vel 3.0–3.4e-5 vs 1.31e-5), but because H atoms are 2/3 of the atoms and their absolute errors are ~6.2× larger than O's, they dominate total squared error.
- H/O relative error ratios are higher for DSRT (6.15–6.48) than Official (3.92) for position, while velocity ratios are DSRT 5.82–6.03 vs Official 4.67. Official's own error composition is already H-dominated (H share of its own position MSE 96.94%; exact values in `val_species_attribution.csv`), so the H dominance is a shared consequence of light H atoms moving faster per bond; DSRT amplifies it. Per-species target-normalized RMSE: Official H/O position 0.00421/0.00107 of raw target RMS, velocity 0.00939/0.00201; DSRT B seed3 ~0.0212/0.00359 position and ~0.0331/0.00558 velocity (using the same target-scale normalization convention; see CSV fields). These normalized ratios retain the H>O ordering across all checkpoints.
- Mass-weighted MSEs (reported in CSV) preserve the same ordering (mass weighting reduces O's share but H remains dominant); both unweighted and mass-weighted attributions are saved to avoid a metric artifact.

## 5. What is established vs not established

- **Verified:** endpoint accuracy gap is broad across molecular geometry and motion modes: DSRT errors are larger in H and O, in bond/angle/internal, COM translation, orientation, angular velocity, internal velocity and O–H stretch/bend; H atoms dominate the extra total squared error; one-step KE partition errors are tiny and do not explain long-time seed-dependent internal-KE differences.
- **Not established:** which representation/normalization/precision/training factor causes these one-step errors or seed differences; one-step errors alone cannot predict long-time diffusion (three seeds have nearly equal endpoint errors but very different long-time diffusion). Combine with code audit (Task A), precision (Task B), representation (Task C), parameterization (Task E), short/long dynamics (Task F) and the evidence matrix.
- **Caveats:** molecules within a frame are dependent; per-molecule distributions are descriptive, not independent tests; fixed-geometry projection is a diagnostic decomposition, not a physical force statement; the Official model uses FP64 and external pretraining budget versus DSRT FP32 local budget.
