# SPECTRAL_SCALE_VALIDATION

Round-9 training-free candidate `spectral_fixed_physical` versus frozen relative-cutoff B/C, on original and independently equilibrated 2×2×2 supercells. No architecture changes, no new layers, no retraining; all learned parameters are reused from the original B/C checkpoints.

## 1. Explicit candidate operator definition

Config: `configs/spectral_fixed_physical.json`; model configs `configs/dsrt_c_v2_{water,quartz}_{B,C}_spectral_fixed_physical.json`.

| system | training cell | k_min_train (Å⁻¹) | fixed k cutoff (Å⁻¹) | K_train / reconstruction norm | 2×2×2 mode count |
|---|---|---:|---:|---:|---:|
| water | `12.417,0,0; 0,12.417,0; 0,0,12.417` | 0.506007 | 1.012013 | 32 | 256 |
| quartz | `14.74,0,0; -4.9134,8.5103,0; 0,0,16.216` | 0.387478 | 0.774956 | 18 | 142 |

The reciprocal enumeration for the fixed operator derives safe integer bounds from the target cell lattice vectors: `|n_i| <= cutoff * ||a_i||/(2π)` (no fixed `max_index` cap). Mode cache keys include operator and physical cutoff. Fourier aggregation keeps per-graph mass normalization; reconstruction divides by explicit `K_train` rather than target-cell K.

## 2. Mathematical and implementation verification

- `code/test_spectral_fixed_physical.py`: **7/7 pass**: explicit config validation; training-cell old/new module output agreement (`<1e-12`); primitive→supercell even-index mode mapping and odd-mode coefficient cancellation; exact 2×2×2 tiling spectral residual equality for Water and Quartz (`<1e-8`); full-model + neighbor-graph tiling consistency (`<1e-5`); rotation/translation/periodic/batch-isolation; different cell shapes and cache-key separation.
- `code/test_spectral_collective.py`: legacy suite passes; `code/test_physics_regressions.py`: 17/17 pass; `code/test_supercell_labels.py`: 2/2 pass.
- `code/eval_fixed_physical_equivalence.py`: complete official TEST split (1000 frames per system, original vs candidate with identical weights).

| system | model | samples | max |Δpos| (Å) | max |Δvel| (Å/fs) | original pos RMSE (Å) | candidate pos RMSE (Å) |
|---|---|---:|---:|---:|---:|---:|
| water | B | 1000 | 2.38e-07 | 5.80e-08 | 4.259240e-04 | 4.259239e-04 |
| water | C | 1000 | 2.38e-07 | 7.08e-08 | 4.230283e-04 | 4.230283e-04 |
| quartz | B | 1000 | 2.38e-07 | 2.13e-08 | 2.016544e-03 | 2.016544e-03 |
| quartz | C | 1000 | 2.35e-07 | 2.00e-08 | 2.026820e-03 | 2.026820e-03 |

Result: training-cell outputs and complete endpoint metrics are unchanged to floating-point precision; exact periodic tiling consistency (now satisfied by candidate, violated by relative cutoff) is fixed mathematically.

## 3. Supercell single-step and short-rollout physics

### Water single-step (50 transitions)

| variant | supercell pos RMSE (Å) | supercell vel RMSE (Å/fs) | original-size candidate-ref pos (Å) |
|---|---:|---:|---:|
| A | 0.00774 | 0.00264 | 0.00734 |
| orig_B | 0.00776 | 0.00264 | 0.00734 |
| fixed_B | 0.00775 | 0.00264 | 0.00734 |
| orig_C | 0.00774 | 0.00263 | 0.00732 |
| fixed_C | 0.00773 | 0.00263 | 0.00732 |

### Water spectral coverage / residual strength and 200-step short rollout

| variant | operator | K | k cutoff (Å⁻¹) | residual scalar RMS | RDF RMSE | key physics |
|---|---|---:|---:|---:|---|---|
| A | off | 0 | 0.0000 | 0.00000 | 0.022/0.019/0.103 | trans/rot/int 19.68/19.84/20.30 eV; MSD1ps 1.93 Å² |
| orig_B | relative | 32 | 0.5060 | 0.00976 | 0.028/0.017/0.106 | trans/rot/int 20.05/19.79/19.31 eV; MSD1ps 1.94 Å² |
| fixed_B | spectral_fixed_physical | 256 | 1.0120 | 0.01895 | 0.026/0.016/0.103 | trans/rot/int 20.17/20.00/19.25 eV; MSD1ps 1.76 Å² |
| orig_C | relative | 32 | 0.5060 | 0.00655 | 0.026/0.016/0.105 | trans/rot/int 20.30/19.81/18.77 eV; MSD1ps 1.95 Å² |
| fixed_C | spectral_fixed_physical | 256 | 1.0120 | 0.01939 | 0.028/0.019/0.104 | trans/rot/int 20.25/19.42/19.58 eV; MSD1ps 1.89 Å² |

### Quartz single-step (50 transitions)

| variant | supercell pos RMSE (Å) | supercell vel RMSE (Å/fs) | original-size candidate-ref pos (Å) |
|---|---:|---:|---:|
| A | 0.02119 | 0.00119 | 0.02106 |
| orig_B | 0.02135 | 0.00121 | 0.02120 |
| fixed_B | 0.02133 | 0.00120 | 0.02120 |
| orig_C | 0.02133 | 0.00120 | 0.02118 |
| fixed_C | 0.02132 | 0.00120 | 0.02118 |

### Quartz spectral coverage / residual strength and 200-step short rollout

| variant | operator | K | k cutoff (Å⁻¹) | residual scalar RMS | RDF RMSE | key physics |
|---|---|---:|---:|---:|---|---|
| A | off | 0 | 0.0000 | 0.00000 | 0.726/0.211/0.164 | Si MSD 0.033 Å²; Si–O 1.564 Å |
| orig_B | relative | 18 | 0.3875 | 0.01473 | 0.820/0.191/0.198 | Si MSD 0.043 Å²; Si–O 1.566 Å |
| fixed_B | spectral_fixed_physical | 142 | 0.7750 | 0.03362 | 0.739/0.193/0.166 | Si MSD 0.039 Å²; Si–O 1.565 Å |
| orig_C | relative | 18 | 0.3875 | 0.01427 | 0.840/0.193/0.191 | Si MSD 0.043 Å²; Si–O 1.566 Å |
| fixed_C | spectral_fixed_physical | 142 | 0.7750 | 0.03199 | 0.747/0.194/0.173 | Si MSD 0.038 Å²; Si–O 1.565 Å |

## 4. Medium-duration rollouts (Water 50 ps, Quartz 100 ps)

### Water

| variant | duration (ps) | T (K) | RDF RMSE | key physics |
|---|---:|---:|---|---|
| A | 50.0 | 301.42 ± 6.25 | 0.049/0.036/0.110 | trans/rot/int 18.71/18.78/22.38; MSD1/10/end 1.54/9.09/42.25 Å² |
| orig_B | 50.0 | 298.83 ± 6.35 | 0.056/0.032/0.112 | trans/rot/int 21.63/20.61/17.10; MSD1/10/end 2.73/22.39/112.08 Å² |
| fixed_B | 50.0 | 300.11 ± 6.26 | 0.033/0.022/0.109 | trans/rot/int 20.89/20.17/18.59; MSD1/10/end 2.33/17.54/79.28 Å² |

### Quartz

| variant | duration (ps) | T (K) | RDF RMSE | key physics |
|---|---:|---:|---|---|
| A | 100.0 | 306.25 ± 9.42 | 0.747/0.210/0.327 | Si MSD 0.065 Å²; min Si–O 1.46 Å |
| orig_B | 100.0 | 307.41 ± 8.25 | 1.009/0.203/0.212 | Si MSD 0.059 Å²; min Si–O 1.49 Å |
| fixed_B | 100.0 | 302.59 ± 6.95 | 0.859/0.217/0.385 | Si MSD 0.086 Å²; min Si–O 1.48 Å |

## 5. Collective density/velocity correlations at shared physical k

Species density: Water O, Quartz Si. Reference supercell mean over the three shared wavevectors; model medium trajectories evaluated with the same definition. Error = RMS difference of k-mean F(k, t) from supercell Reference MD over shared lags {0.2,0.5,1.0} ps.

| system | variant/kind | frames | dt (ps) | F RMSE vs ref supercell | F(0.5 ps) model/ref |
|---|---|---:|---:|---:|---|
| water | A short | 11 | 0.100 | 0.295 | -0.034/0.382 |
| water | A medium | 501 | 0.100 | 0.152 | 0.566/0.382 |
| water | orig_B short | 11 | 0.100 | 0.150 | 0.170/0.382 |
| water | orig_B medium | 501 | 0.100 | 0.045 | 0.380/0.382 |
| water | fixed_B short | 11 | 0.100 | 0.050 | 0.343/0.382 |
| water | fixed_B medium | 501 | 0.100 | 0.026 | 0.418/0.382 |
| water | orig_C short | 11 | 0.100 | 0.168 | 0.159/0.382 |
| water | fixed_C short | 11 | 0.100 | 0.205 | 0.113/0.382 |
| quartz | A short | 67 | 0.090 | 0.124 | 0.008/0.043 |
| quartz | A medium | 1112 | 0.090 | 0.038 | 0.015/0.043 |
| quartz | orig_B short | 67 | 0.090 | 0.131 | -0.006/0.043 |
| quartz | orig_B medium | 1112 | 0.090 | 0.027 | 0.019/0.043 |
| quartz | fixed_B short | 67 | 0.090 | 0.092 | 0.008/0.043 |
| quartz | fixed_B medium | 1112 | 0.090 | 0.158 | 0.158/0.043 |
| quartz | orig_C short | 67 | 0.090 | 0.120 | 0.008/0.043 |
| quartz | fixed_C short | 67 | 0.090 | 0.099 | 0.007/0.043 |

## 6. Parameters, memory and cost

Learned parameters are unchanged by the candidate: `2,365,642` total (spectral module `8,026`) for B/C; A has `2,357,616`. The candidate adds no parameters. On 2×2×2 cells the selected mode count increases (Water 32→256, Quartz 18→142), raising spectral residual strength and phase computation cost, while total peak allocated GPU memory in the benchmark remains dominated by the local graph (~1.1 GB Water / ~0.34 GB Quartz including graph/model; spectral transient allocation does not raise total peak). Measured CPU/GPU forward timings are in `size_generalization/spectral_operator_benchmark.json` and `spectral_residual_strength.json` (shared-server contention makes absolute wall times noisy; relative overhead is small compared with local message passing).

## 7. Contribution judgment

- **Training-cell strict compatibility:** supported (module and full model endpoint outputs unchanged to `~2e-7`, full 1000-frame TEST metrics identical).
- **Exact periodic tiling consistency:** supported (candidate satisfies it; frozen relative-cutoff operator violates it; tests pass).
- **Independent supercell physical fidelity:** system-dependent. For Water medium 50 ps, fixed_B improves over original B in RDF (O–O RMSE 0.033 vs 0.056), kinetic partition (20.89/20.17/18.59 vs 21.63/20.61/17.10 eV; reference 19.91/19.88/19.63), MSD magnitude (79.3 vs 112.1 Å² at 50 ps; reference-matched scale) and shared-k density/velocity correlation error (F RMSE 0.026 vs 0.045). For Quartz, fixed_B improves 6 ps RDF/MSD and 100 ps Si–O RDF (0.859 vs 1.009) over original B, but 100 ps collective wavevector correlation error is worse (0.158 vs 0.027) and Si MSD is larger (0.086 vs 0.059 Å²); overall Quartz is mixed. 50 ps Water is not sufficient for a converged long-time diffusion claim.
- **Decision:** the candidate is mathematically preferable for non-training cells (exact training-cell compatibility and exact tiling consistency fixed) and shows a meaningful Water medium-time physics improvement, but Quartz results are mixed and long-time evidence is incomplete. Keep it as a scale-consistency candidate/mechanism result; do not automatically replace the frozen B/C method or claim general long-time size generalization.

