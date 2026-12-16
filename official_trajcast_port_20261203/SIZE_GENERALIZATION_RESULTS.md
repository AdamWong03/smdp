# SIZE_GENERALIZATION_RESULTS

Frozen DSRT-C v2 checkpoints and the training-free `spectral_fixed_physical` candidate on independently equilibrated 2x2x2 supercells. Water: 1536 atoms, 1 ps zero-shot rollout (200 x 5 fs). Quartz: 1296 atoms, 6 ps zero-shot rollout (200 x 30 fs). Labels use the verified TrajCast contract (`displacements=q(t+h)-q(t)`, `update_velocities=absolute v(t+h)`). Reference potentials: corrected flexible SPC candidate (Water) and candidate PPPM-BKS (Quartz; not exact truncated Coulomb).

## Water 2x2x2 reference

- T = 300.01 K, KE = 59.526 eV, duration 500 ps.
- Velocity std / Maxwell ratio: O 1.000, H 0.998.
- Size-matched oxygen diffusion: D = 0.2249 ± 0.0163 Å²/ps (5 x 100 ps blocks over full 0.5 ns); corrected 192-atom NVT reference D = 0.1895 ± 0.0291 Å²/ps.
- Reference kinetic partition (mean eV): translation 19.91, rotation 19.88, internal 19.63.

### Single-step zero-shot (50 transitions each)

| variant | supercell pos RMSE (Å) | supercell vel RMSE (Å/fs) | original-size candidate-ref pos (Å) | orig vel (Å/fs) | supercell/orig pos ratio |
|---|---:|---:|---:|---:|---:|
| A | 0.00774 | 0.00264 | 0.00734 | 0.00250 | 1.055 |
| orig_B | 0.00776 | 0.00264 | 0.00734 | 0.00250 | 1.057 |
| fixed_B | 0.00775 | 0.00264 | 0.00734 | 0.00250 | 1.056 |
| orig_C | 0.00774 | 0.00263 | 0.00732 | 0.00250 | 1.056 |
| fixed_C | 0.00773 | 0.00263 | 0.00732 | 0.00250 | 1.056 |

### Spectral operator coverage and residual strength (supercell initial frame)

| variant | operator | modes K | k cutoff (Å⁻¹) | λ range (Å) | residual scalar RMS | residual vector RMS |
|---|---|---:|---:|---|---:|---:|
| A | off | 0 | 0.0000 | — | 0.00000 | 0.000000 |
| orig_B | relative | 32 | 0.5060 | 12.42–24.83 | 0.00976 | 0.000190 |
| fixed_B | spectral_fixed_physical | 256 | 1.0120 | 6.21–24.83 | 0.01895 | 0.000764 |
| orig_C | relative | 32 | 0.5060 | 12.42–24.83 | 0.00655 | 0.000226 |
| fixed_C | spectral_fixed_physical | 256 | 1.0120 | 6.21–24.83 | 0.01939 | 0.000918 |

### Short zero-shot rollout

| variant | T (K) | vel std/expected | max COM speed (Å/fs) | KE partition (eV) | RDF RMSE | extra physics | s/step |
|---|---:|---|---:|---|---|---|---:|
| A | 301.1 ± 5.4 | O 0.995, H 1.001 | 4.69e-09 | trans/rot/int 19.68/19.84/20.30 | 0.022/0.019/0.103 | bond 1.034 Å, angle 109.1°, MSD(1 ps) 1.929 Å², min O–O 2.41 Å | 0.165 |
| orig_B | 298.7 ± 5.1 | O 1.004, H 0.997 | 4.43e-09 | trans/rot/int 20.05/19.79/19.31 | 0.028/0.017/0.106 | bond 1.033 Å, angle 109.1°, MSD(1 ps) 1.942 Å², min O–O 2.39 Å | 0.175 |
| fixed_B | 299.9 ± 4.8 | O 1.007, H 0.996 | 5.54e-09 | trans/rot/int 20.17/20.00/19.25 | 0.026/0.016/0.103 | bond 1.033 Å, angle 109.1°, MSD(1 ps) 1.762 Å², min O–O 2.41 Å | 0.175 |
| orig_C | 297.0 ± 4.9 | O 1.012, H 0.993 | 4.68e-09 | trans/rot/int 20.30/19.81/18.77 | 0.026/0.016/0.105 | bond 1.033 Å, angle 109.1°, MSD(1 ps) 1.948 Å², min O–O 2.41 Å | 0.175 |
| fixed_C | 298.8 ± 5.2 | O 1.009, H 0.994 | 4.67e-09 | trans/rot/int 20.25/19.42/19.58 | 0.028/0.019/0.104 | bond 1.033 Å, angle 109.1°, MSD(1 ps) 1.886 Å², min O–O 2.44 Å | 0.145 |

## Quartz 2x2x2 reference

- T = 300.27 K, KE = 50.263 eV, duration 200 ps.
- Velocity std / Maxwell ratio: Si 1.001, O 0.999.
- Si internal MSD over 200 ps: 0.032 Å².

### Single-step zero-shot (50 transitions each)

| variant | supercell pos RMSE (Å) | supercell vel RMSE (Å/fs) | original-size candidate-ref pos (Å) | orig vel (Å/fs) | supercell/orig pos ratio |
|---|---:|---:|---:|---:|---:|
| A | 0.02119 | 0.00119 | 0.02106 | 0.00117 | 1.006 |
| orig_B | 0.02135 | 0.00121 | 0.02120 | 0.00118 | 1.007 |
| fixed_B | 0.02133 | 0.00120 | 0.02120 | 0.00118 | 1.006 |
| orig_C | 0.02133 | 0.00120 | 0.02118 | 0.00118 | 1.007 |
| fixed_C | 0.02132 | 0.00120 | 0.02118 | 0.00118 | 1.006 |

### Spectral operator coverage and residual strength (supercell initial frame)

| variant | operator | modes K | k cutoff (Å⁻¹) | λ range (Å) | residual scalar RMS | residual vector RMS |
|---|---|---:|---:|---|---:|---:|
| A | off | 0 | 0.0000 | — | 0.00000 | 0.000000 |
| orig_B | relative | 18 | 0.3875 | 16.22–32.43 | 0.01473 | 0.000646 |
| fixed_B | spectral_fixed_physical | 142 | 0.7750 | 8.11–32.43 | 0.03362 | 0.002632 |
| orig_C | relative | 18 | 0.3875 | 16.22–32.43 | 0.01427 | 0.000739 |
| fixed_C | spectral_fixed_physical | 142 | 0.7750 | 8.11–32.43 | 0.03199 | 0.002977 |

### Short zero-shot rollout

| variant | T (K) | vel std/expected | max COM speed (Å/fs) | KE partition (eV) | RDF RMSE | extra physics | s/step |
|---|---:|---|---:|---|---|---|---:|
| A | 300.6 ± 7.5 | Si 0.993, O 1.003 | 1.23e-09 | atomic total 50.33 | 0.726/0.211/0.164 | Si–O 1.564 Å, Si MSD 0.033 Å², min Si–O 1.46 Å | 0.180 |
| orig_B | 303.7 ± 7.6 | Si 0.987, O 1.006 | 1.20e-09 | atomic total 50.83 | 0.820/0.191/0.198 | Si–O 1.566 Å, Si MSD 0.043 Å², min Si–O 1.50 Å | 0.180 |
| fixed_B | 302.4 ± 7.3 | Si 0.997, O 1.001 | 1.15e-09 | atomic total 50.63 | 0.739/0.193/0.166 | Si–O 1.565 Å, Si MSD 0.039 Å², min Si–O 1.49 Å | 0.095 |
| orig_C | 302.9 ± 7.6 | Si 0.990, O 1.004 | 1.28e-09 | atomic total 50.70 | 0.840/0.193/0.191 | Si–O 1.566 Å, Si MSD 0.043 Å², min Si–O 1.50 Å | 0.180 |
| fixed_C | 302.0 ± 7.5 | Si 1.000, O 0.999 | 1.20e-09 | atomic total 50.55 | 0.747/0.194/0.173 | Si–O 1.565 Å, Si MSD 0.038 Å², min Si–O 1.49 Å | 0.080 |

## Scope and interpretation

- Verified label semantics: `update_velocities` is the absolute endpoint velocity v(t+h), not a velocity increment; old supercell velocity-RMSE files are preserved in `size_generalization/legacy_wrong_velocity_labels/` and retracted.
- Original-size candidate-reference single-step errors are very close to the supercell candidate-reference errors (Water +5%, Quartz +0–1%), showing the earlier large gap versus in-distribution errors is dominated by candidate-potential mismatch, not by cell size alone.
- `spectral_fixed_physical` uses the explicit training-cell cutoff and K_train normalization from `configs/spectral_fixed_physical.json` with all learned B/C parameters unchanged. On the training cell it matches the original operator and full-model endpoints; under exact 2x2x2 tiling its spectral residuals and full-model per-atom outputs match the primitive cell (tests in `code/test_spectral_fixed_physical.py`).
- The candidate increases the selected mode count on 2x2x2 cells (Water 32→256, Quartz 18→142) and therefore spectral residual strength and compute cost; short 1 ps Water / 6 ps Quartz rollouts are stability/physics sanity checks, not long-time diffusion claims.
- Quartz rollout Si–O RDF RMSE is dominated by the reference ensemble peak-height difference, not a peak shift or collapse.
- The independently equilibrated 1536-atom Water reference gives D = 0.2249 ± 0.0163 Å²/ps versus the corrected 192-atom reference 0.1895 ± 0.0291 Å²/ps, demonstrating the finite-size effect; any future diffusion claim must use a size-matched reference.
