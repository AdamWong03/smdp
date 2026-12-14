# SIZE_GENERALIZATION_RESULTS

Frozen DSRT-C v2 checkpoints A/B/C on independently equilibrated 2x2x2 supercells. No retraining or architecture change. Water: 1536 atoms, 1 ps zero-shot rollout (200 x 5 fs). Quartz: 1296 atoms, 6 ps zero-shot rollout (200 x 30 fs). Reference potentials: corrected-units flexible SPC candidate (Water) and candidate PPPM-BKS (Quartz; not exact truncated Coulomb).

## Water 2x2x2 reference

- T = 300.01 K, KE = 59.526 eV, duration 500 ps.
- Velocity std / Maxwell ratio: O 1.000, H 0.998.
- Size-matched oxygen diffusion: D = 0.2249 ± 0.0163 Å²/ps (5 x 100 ps blocks); finite-size diffusion must use this reference, not the 192-atom value.
- Reference kinetic partition (mean eV): translation 19.91, rotation 19.88, internal 19.63.

### Single-step zero-shot (50 reference transitions)

| model | position RMSE (Å) | velocity RMSE (Å/fs) | pred/ref disp RMS | pred/ref vel RMS | s/frame |
|---|---:|---:|---:|---:|---:|
| A | 0.00774 | 0.01290 | 0.0580/0.0572 | 0.0134/0.0165 | 0.066 |
| B | 0.00776 | 0.01290 | 0.0580/0.0572 | 0.0134/0.0165 | 0.075 |
| C | 0.00774 | 0.01290 | 0.0580/0.0572 | 0.0134/0.0165 | 0.072 |

### Short zero-shot rollout

| model | T (K) | vel std/expected (species) | max COM speed (Å/fs) | KE partition (eV) | RDF RMSE | extra physics | s/step |
|---|---:|---|---:|---|---|---|---:|
| A | 301.1 ± 5.4 | O 0.995, H 1.001 | 4.69e-09 | trans/rot/int 19.68/19.84/20.30 | 0.022/0.019/0.103 | bond 1.034 Å, angle 109.1°, int KE 20.30 eV, MSD(1 ps) 1.929 Å², min O–O 2.41 Å | 0.195 |
| B | 298.7 ± 5.1 | O 1.004, H 0.997 | 4.43e-09 | trans/rot/int 20.05/19.79/19.31 | 0.028/0.017/0.106 | bond 1.033 Å, angle 109.1°, int KE 19.31 eV, MSD(1 ps) 1.942 Å², min O–O 2.39 Å | 0.199 |
| C | 297.0 ± 4.9 | O 1.012, H 0.993 | 4.68e-09 | trans/rot/int 20.30/19.81/18.77 | 0.026/0.016/0.105 | bond 1.033 Å, angle 109.1°, int KE 18.77 eV, MSD(1 ps) 1.948 Å², min O–O 2.41 Å | 0.199 |

## Quartz 2x2x2 reference

- T = 300.27 K, KE = 50.263 eV, duration 200 ps.
- Velocity std / Maxwell ratio: Si 1.001, O 0.999.
- Si internal MSD over 200 ps: 0.032 Å².

### Single-step zero-shot (50 reference transitions)

| model | position RMSE (Å) | velocity RMSE (Å/fs) | pred/ref disp RMS | pred/ref vel RMS | s/frame |
|---|---:|---:|---:|---:|---:|
| A | 0.02119 | 0.00383 | 0.0751/0.0719 | 0.0038/0.0051 | 0.033 |
| B | 0.02135 | 0.00384 | 0.0753/0.0719 | 0.0038/0.0051 | 0.038 |
| C | 0.02133 | 0.00383 | 0.0753/0.0719 | 0.0038/0.0051 | 0.039 |

### Short zero-shot rollout

| model | T (K) | vel std/expected (species) | max COM speed (Å/fs) | KE partition (eV) | RDF RMSE | extra physics | s/step |
|---|---:|---|---:|---|---|---|---:|
| A | 300.6 ± 7.5 | Si 0.993, O 1.003 | 1.23e-09 | atomic total 50.33 | 0.726/0.211/0.164 | Si–O 1.564 Å, Si MSD 0.033 Å², min Si–O 1.46 Å | 0.203 |
| B | 303.7 ± 7.6 | Si 0.987, O 1.006 | 1.20e-09 | atomic total 50.83 | 0.820/0.191/0.198 | Si–O 1.566 Å, Si MSD 0.043 Å², min Si–O 1.50 Å | 0.207 |
| C | 302.9 ± 7.6 | Si 0.990, O 1.004 | 1.28e-09 | atomic total 50.70 | 0.840/0.193/0.191 | Si–O 1.566 Å, Si MSD 0.043 Å², min Si–O 1.50 Å | 0.206 |

## Scope and interpretation

- This is a **distribution-shift** zero-shot test: the audit shows the spectral collective module's physical reciprocal cutoff halves and the mode count stays fixed under 2x2x2 expansion, so the frozen module is not mathematically size-invariant.
- Short rollouts test numerical stability, local structure, kinetic partition and velocity statistics only; 1 ps Water / 6 ps Quartz rollouts are not diffusion or ergodic long-time claims.
- Quartz rollout Si–O RDF RMSE is dominated by reference peak-height thermal broadening (200 ps reference peak g 22.3 vs 6 ps rollout peak 25.6–26.7 at the same 1.575 Å); Si–O nearest distances (1.564–1.566 Å) and minimum distances (>1.46 Å) show no collapse or peak shift.
- The independently equilibrated 1536-atom Water reference gives D = 0.225 Å²/ps (finite-size effect relative to the 192-atom reference), demonstrating why a size-matched reference is required for any future supercell diffusion claim.
