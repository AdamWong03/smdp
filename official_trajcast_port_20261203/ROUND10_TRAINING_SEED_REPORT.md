# ROUND10_TRAINING_SEED_REPORT

Round-10 task 3: original vs independent Water B checkpoints, preselected training stages. Single-step diagnostics use the official 1250-frame VAL split only (no TEST selection); NVT stage runs are matched 50 ps trajectories from official VAL frame 0 with stored velocities under `round6-com-v1` (20 ps equilibration, 30 ps production).

## Validation selection and curves

| seed | selected best epoch (VAL) | steps | VAL selection loss | epoch 20 | epoch 40 | epoch 60 | epoch 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 76 | 47500 | 9.571663e-05 | 1.164954e-04 | 1.014083e-04 | 9.847871e-05 | 9.586528e-05 |
| independent | 79 | 49375 | 9.204949e-05 | 1.314062e-04 | 9.924385e-05 | 9.388306e-05 | 9.238392e-05 |

The `best.pt` selection is the minimum official-VAL endpoint selection loss; TEST was read once per checkpoint and was not used to choose stages or checkpoints.

## Single-step VAL diagnostics by stage

| seed | stage | val loss | pos RMSE (Å) | vel RMSE (Å/fs) | H pos/vel | O pos/vel | trans/rot/int vel RMSE (Å/fs) | KE bias trans/rot/int (eV) | spectral rel scalar/vector | refinement corr RMS (Å, Å/fs) | refinement gain pos/vel |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|
| original | epoch_0020 | 1.164954e-04 | 5.085462e-04 | 1.623326e-04 | 6.195e-04/1.971e-04 | 9.153e-05/3.687e-05 | 2.955e-05/1.186e-04/1.080e-04 | -5.362e-03/-2.127e-03/+1.503e-03 | 0.0103/0.00010 | 1.898e-03, 6.813e-04 | 0.742/0.768 |
| original | epoch_0040 | 1.014083e-04 | 4.428973e-04 | 1.562932e-04 | 5.386e-04/1.900e-04 | 9.126e-05/3.248e-05 | 2.580e-05/1.159e-04/1.012e-04 | +1.127e-03/+1.954e-03/+2.546e-03 | 0.0141/0.00028 | 1.837e-03, 6.618e-04 | 0.766/0.770 |
| original | epoch_0060 | 9.847871e-05 | 4.355051e-04 | 1.541569e-04 | 5.300e-04/1.875e-04 | 8.513e-05/3.189e-05 | 2.523e-05/1.134e-04/1.009e-04 | -2.522e-05/-6.133e-04/-3.262e-03 | 0.0172/0.00058 | 1.802e-03, 6.552e-04 | 0.766/0.771 |
| original | best | 9.571663e-05 | 4.291840e-04 | 1.520044e-04 | 5.222e-04/1.848e-04 | 8.448e-05/3.157e-05 | 2.500e-05/1.128e-04/9.838e-05 | +1.516e-03/-3.209e-04/-8.256e-04 | 0.0183/0.00071 | 1.792e-03, 6.523e-04 | 0.767/0.773 |
| original | last | 9.586528e-05 | 4.290558e-04 | 1.521893e-04 | 5.221e-04/1.851e-04 | 8.425e-05/3.148e-05 | 2.495e-05/1.129e-04/9.844e-05 | -6.866e-04/+2.067e-03/-4.982e-04 | 0.0185/0.00073 | 1.790e-03, 6.517e-04 | 0.767/0.773 |
| independent | epoch_0020 | 1.314062e-04 | 5.693108e-04 | 1.675120e-04 | 6.944e-04/2.037e-04 | 8.974e-05/3.457e-05 | 2.725e-05/1.196e-04/1.139e-04 | +2.758e-03/-5.900e-03/-1.448e-02 | 0.0014/0.00015 | 1.748e-03, 6.325e-04 | 0.693/0.744 |
| independent | epoch_0040 | 9.924385e-05 | 4.430894e-04 | 1.538907e-04 | 5.394e-04/1.871e-04 | 8.473e-05/3.174e-05 | 2.497e-05/1.146e-04/9.920e-05 | -5.006e-03/+1.424e-03/-3.195e-03 | 0.0038/0.00032 | 1.624e-03, 6.009e-04 | 0.737/0.753 |
| independent | epoch_0060 | 9.388306e-05 | 4.295458e-04 | 1.498848e-04 | 5.230e-04/1.823e-04 | 8.071e-05/3.023e-05 | 2.334e-05/1.123e-04/9.613e-05 | +8.290e-04/-4.216e-03/+6.407e-05 | 0.0062/0.00053 | 1.568e-03, 5.913e-04 | 0.736/0.755 |
| independent | best | 9.204949e-05 | 4.240031e-04 | 1.486090e-04 | 5.162e-04/1.808e-04 | 7.964e-05/3.001e-05 | 2.314e-05/1.113e-04/9.540e-05 | +7.336e-04/+1.028e-03/+4.898e-04 | 0.0072/0.00064 | 1.556e-03, 5.887e-04 | 0.737/0.755 |
| independent | last | 9.238392e-05 | 4.239367e-04 | 1.490011e-04 | 5.162e-04/1.813e-04 | 7.952e-05/2.997e-05 | 2.312e-05/1.115e-04/9.566e-05 | +4.288e-04/-1.899e-03/+2.955e-03 | 0.0073/0.00065 | 1.557e-03, 5.881e-04 | 0.737/0.755 |

Proposal/refinement summary:

| seed | stage | proposal pos/vel RMSE | final pos/vel RMSE | refinement position/velocity gain | mass-weighted sel loss |
|---|---|---|---|---:|---:|
| original | epoch_0020 | 1.972e-03/7.010e-04 | 5.085e-04/1.623e-04 | 0.742/0.768 | 9.594409e-05 |
| original | epoch_0040 | 1.892e-03/6.801e-04 | 4.429e-04/1.563e-04 | 0.766/0.770 | 8.293666e-05 |
| original | epoch_0060 | 1.858e-03/6.721e-04 | 4.355e-04/1.542e-04 | 0.766/0.771 | 8.006763e-05 |
| original | best | 1.844e-03/6.702e-04 | 4.292e-04/1.520e-04 | 0.767/0.773 | 7.795060e-05 |
| original | last | 1.843e-03/6.696e-04 | 4.291e-04/1.522e-04 | 0.767/0.773 | 7.798254e-05 |
| independent | epoch_0020 | 1.855e-03/6.546e-04 | 5.693e-04/1.675e-04 | 0.693/0.744 | 1.039261e-04 |
| independent | epoch_0040 | 1.686e-03/6.228e-04 | 4.431e-04/1.539e-04 | 0.737/0.753 | 8.041669e-05 |
| independent | epoch_0060 | 1.627e-03/6.109e-04 | 4.295e-04/1.499e-04 | 0.736/0.755 | 7.555657e-05 |
| independent | best | 1.612e-03/6.071e-04 | 4.240e-04/1.486e-04 | 0.737/0.755 | 7.411648e-05 |
| independent | last | 1.614e-03/6.070e-04 | 4.239e-04/1.490e-04 | 0.737/0.755 | 7.431309e-05 |

## Matched 50 ps NVT stage evaluation

| seed | stage | T (K) | O–O/O–H/H–H RDF | block D (Å²/ps) | D fits | trans/rot/int KE (eV) | COM VACF int 0–1 ps (ps) | COM VACF zero (ps) | event |
|---|---|---:|---|---:|---|---:|---:|---:|---|
| original | epoch20 | 299.60 ± 17.60 | 0.2405/0.1411/0.1050 | 0.0220 ± 0.0095 | 0.020/0.022 | 1.697/2.098/3.565 | 0.0234 | 0.10 | none |
| original | epoch40 | 301.83 ± 17.81 | 0.0273/0.0148/0.0153 | 0.2056 ± 0.0487 | 0.258/0.266 | 2.491/2.587/2.330 | 0.0277 | 0.20 | none |
| original | epoch60 | 298.27 ± 17.54 | 0.0264/0.0174/0.0169 | 0.2151 ± 0.0790 | 0.203/0.193 | 2.489/2.558/2.287 | 0.0299 | 0.20 | none |
| original | best | 300.77 ± 17.46 | 0.0230/0.0115/0.0156 | 0.1939 ± 0.0446 | 0.206/0.198 | 2.417/2.408/2.552 | 0.0287 | 0.20 | none |
| independent | epoch20 | 295.05 ± 17.77 | 0.1480/0.0891/0.0925 | 0.5579 ± 0.0795 | 0.589/0.574 | 3.203/2.768/1.281 | 0.0467 | 0.20 | none |
| independent | epoch40 | 296.88 ± 17.19 | 0.0617/0.0321/0.0273 | 0.1110 ± 0.0542 | 0.109/0.094 | 2.219/2.569/2.509 | 0.0231 | 0.20 | none |
| independent | epoch60 | 298.16 ± 17.64 | 0.0313/0.0197/0.0183 | 0.1547 ± 0.0371 | 0.162/0.171 | 2.405/2.287/2.633 | 0.0273 | 0.20 | none |
| independent | best | 302.30 ± 17.97 | 0.0721/0.0402/0.0365 | 0.1349 ± 0.0875 | 0.125/0.122 | 2.217/2.437/2.762 | 0.0235 | 0.20 | none |

## Stage-level correlations (descriptive; stages within two training seeds, not independent seeds)

| pair | all 4 stages r (n) | late stages epoch40/60/best r (n) |
|---|---:|---:|
| mass_weighted_loss_vs_nvt_block_D | +0.544 (8) | +0.437 (6)
| single_step_vel_RMSE_vs_nvt_block_D | +0.556 (8) | +0.485 (6)
| single_step_pos_RMSE_vs_nvt_internal_KE | -0.389 (8) | -0.738 (6)
| single_step_internal_KE_bias_vs_nvt_internal_KE | +0.816 (8) | +0.186 (6)
| validation_loss_vs_nvt_block_D | +0.616 (8) | +0.380 (6)

## Interpretation

- **Validation/selection:** both seeds converge to nearly the same official-VAL minimum (best loss original 9.57e-5 at epoch 76, independent 9.20e-5 at epoch 79); early transient curves differ but late-stage checkpoints are not distinguishable by VAL loss.
- **Single-step VAL (late stages):** independent best has slightly lower unweighted position/velocity RMSE and mass-weighted loss than original best, while original has slightly higher refinement gain (position/velocity gain 0.767/0.773 vs 0.737/0.755) and larger spectral residual strength (relative scalar 0.0183 vs 0.0072). Differences of a few percent in one-step accuracy do not track the long-time transport gap.
- **Molecular decomposition:** one-step translation error is ~4–5× smaller than rotation/internal errors; predicted kinetic energy biases are tiny (<0.003 eV per mode at late stages), with translation/rotation/internal biases varying in sign and not showing a monotone improvement from epoch 40 to best.
- **Matched 50 ps NVT:** early epoch 20 is not physically converged (original collapses to low D/high internal KE; independent has anomalous high D/translation KE). From epoch 40 onward original reaches reference-like O–O RDF (~0.023–0.027) and block D ~0.194–0.215 Å²/ps, while independent best has higher RDF error (~0.072) and lower block D (~0.135 ± 0.088) under the same initial state/protocol, consistent in direction with the 2.5 ns seed difference. 50 ps block errors are large; this is diagnostic, not a replacement for the 2.5 ns result.
- **One-step bias vs long-time partition:** single-step internal KE bias correlates with NVT internal KE across all stages (r≈+0.82, n=8) but not within late stages (r≈+0.19, n=6); endpoint error correlations with NVT D/KE are weak and noisy. The ~0.2–0.3 eV NVT internal-KE gap between seeds is therefore not explained by a static one-step kinetic-energy bias; it emerges through rollout dynamics. Molecular COM VACF integrals are 0.023–0.030 ps at late stages, with no clear original/independent separation at 50 ps.
- **Spectral residual and refinement:** original retains roughly 2.5× larger relative spectral scalar residual than independent at matched late stages, yet independent has lower diffusion; spectral residual strength is not a monotonic proxy for transport accuracy. The local refinement correction is a large fraction of final error reduction in both seeds.
- No checkpoint was selected using TEST or formal long-run outcomes; no production checkpoint was replaced or added, and no new loss/architecture was introduced.

