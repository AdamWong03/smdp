# ROUND12_PRECISION_AUDIT

Task B — FP32/FP64 cross-inference audit. Zero training; inference only. Settings/records: `results/round12/precision/precision_settings.json`, `precision_metrics.csv`, `precision_discrepancy.csv`, `precision_per_sample.csv`, `precision_layerwise_discrepancy.csv`, `precision_summary.json`; script `code/round12_precision.py`; config `configs/round12_diagnostics.json`. Host/device: shared L40S (`GPU-f48b2c84…`) for the completed run, torch 2.13.0; TF32 disabled, AMP disabled, cuDNN benchmark disabled/deterministic. All floating parameters/buffers and inputs cast to the requested dtype; integer index tensors remain int64. No weights were modified or saved.

## 1. Implementation checks and explicit casts

- Official checkpoint weights are stored FP64 (`config.precision=64`, 2,258,856 trainable params; payload has no optimizer state). `OneHotAtomTypeEncoding` explicitly casts one-hot to `torch.float` (FP32), while `ElementBasedNormEncoding.forward` casts its velocity basis to `torch.get_default_dtype()`. Therefore FP64 Official inference requires `torch.set_default_dtype(torch.float64)` around construction/forward (as in the official eval/rollout scripts). Leaving default dtype FP32 with FP64 weights/inputs produces `RuntimeError: expected scalar type Float but found Double` / `both inputs should have same dtype` inside e3nn tensor product; this operator failure is recorded in `precision_settings.json` and anomaly R12-02, handled by setting default dtype per requested precision rather than rewriting the model.
- Official FP32 converted run: all weights/buffers cast to FP32, default dtype FP32; `OneHot` `.to(torch.float)` matches FP32; forward completes.
- DSRT checkpoints are stored FP32 (no explicit `.float()` casts in `RelationalTransition.forward`; `rms()`/diagnostic `.float()` calls are not in forward). Converted FP64 run casts parameters/buffers/inputs to FP64 with default dtype FP64; RBF/spectral mode caches return requested dtype; forward completes.
- Inputs are built from the original float64 cache graphs (`water_val;P:64.pt`), cast separately to FP32/FP64 per run; graph coordinates, shifts, cell, masses, radial bases, spherical harmonics, normalization constants, scatter operations and irreps operations all use the requested floating dtype; molecular/species index tensors stay int64. Official FP64 full-VAL TEST reproduction was checked in Task A/endpoint; this task isolates forward numeric precision on the same checkpoint/input.

## 2. Direct forward precision effect (primary: Official + 3 B checkpoints; full VAL 1250 frames)

Metrics are canonical global RMS over all atoms/frames of VAL; units Å and Å/fs. “Converted” changes only inference dtype of the same checkpoint; no retraining.

| Checkpoint | Precision | Pos RMSE (Å) | Vel RMSE (Å/fs) | H pos / O pos RMSE (Å) | H vel / O vel RMSE (Å/fs) | Max abs pos err (Å) | Max abs vel err (Å/fs) |
|---|---|---:|---:|---|---|---|---:|
| Official | FP64 native | 1.02764858e-4 | 5.10388368e-5 | 1.239209e-4 / 3.112994e-5 | 6.180938e-5 / 1.319430e-5 | 1.549e-2 | 2.942e-3 |
| Official | FP32 converted | 1.02770478e-4 | 5.10389084e-5 | 1.239280e-4 / 3.112926e-5 | 6.180948e-5 / 1.319417e-5 | 1.549e-2 | 2.942e-3 |
| seed1_B | FP32 native | 4.29184027e-4 | 1.52004428e-4 | 5.222352e-4 / 8.448455e-5 | 1.848236e-4 / 3.156772e-5 | 9.983e-3 | 3.854e-3 |
| seed1_B | FP64 converted | 4.29184364e-4 | 1.52004439e-4 | 5.222356e-4 / 8.448465e-5 | 1.848236e-4 / 3.156776e-5 | 9.983e-3 | 3.854e-3 |
| seed2_B | FP32 native | 4.24003082e-4 | 1.48608987e-4 | 5.162328e-4 / 7.964411e-5 | 1.807668e-4 / 3.001035e-5 | 1.057e-2 | 3.338e-3 |
| seed2_B | FP64 converted | 4.24003512e-4 | 1.48609013e-4 | 5.162334e-4 / 7.964414e-5 | 1.807668e-4 / 3.001032e-5 | 1.057e-2 | 3.338e-3 |
| seed3_B | FP32 native | 4.20333610e-4 | 1.48899030e-4 | 5.114559e-4 / 8.286634e-5 | 1.810778e-4 / 3.056800e-5 | 1.072e-2 | 2.038e-3 |
| seed3_B | FP64 converted | 4.20333277e-4 | 1.48899037e-4 | 5.114555e-4 / 8.286625e-5 | 1.810778e-4 / 3.056798e-5 | 1.072e-2 | 2.038e-3 |

(All rows also include MAE and mass-weighted metrics in `precision_metrics.csv`; per-species MAE/relative changes in `precision_per_sample.csv`.)

## 3. Output discrepancy between precision variants

| Checkpoint | Native→Converted | Output discrepancy pos RMS (Å) | Output discrepancy vel RMS (Å/fs) | Max abs output change pos (Å) | Max abs output change vel (Å/fs) | Relative output change pos | Relative output change vel | Error-metric change pos RMSE (Å) | Error-metric change vel RMSE (Å/fs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official | FP64→FP32 | 2.673e-7 | 3.484e-8 | 2.283e-6 | 2.858e-7 | 4.657e-6 | 2.674e-6 | +5.620e-9 | +7.161e-11 |
| seed1_B | FP32→FP64 | 2.606e-7 | 3.430e-8 | 2.166e-6 | 2.978e-7 | 4.539e-6 | 2.633e-6 | +3.377e-10 | +1.108e-11 |
| seed2_B | FP32→FP64 | 2.607e-7 | 3.442e-8 | 2.158e-6 | 3.205e-7 | 4.540e-6 | 2.642e-6 | +4.302e-10 | +2.584e-11 |
| seed3_B | FP32→FP64 | 2.608e-7 | 3.416e-8 | 2.137e-6 | 2.918e-7 | 4.543e-6 | 2.622e-6 | −3.328e-10 | +7.197e-12 |
| seed1_base/A/C | FP32→FP64 | 2.61–2.61e-7 | 3.44–3.47e-8 | 2.03–2.14e-6 | 2.87–2.98e-7 | 4.55–4.55e-6 | 2.64–2.66e-6 | −1.50e-9 to +0.00 | −7.7e-11 to +2.4e-11 |
| seed2_base/A/C | FP32→FP64 | 2.61–2.62e-7 | 3.47–3.49e-8 | 1.92–2.16e-6 | 2.91–3.21e-7 | 4.55–4.56e-6 | 2.66–2.68e-6 | +0.00 to +6.18e-10 | −9.0e-11 to +0.00 |
| seed3_base/A/C | FP32→FP64 | 2.61–2.62e-7 | 3.44–3.47e-8 | 1.998–2.06e-6 | 2.84–3.05e-7 | 4.55–4.56e-6 | 2.64–2.66e-6 | −5.0e-10 to −2.2e-10 | −7.0e-11 to +0.00 |

(The remaining nine DSRT checkpoints were evaluated on the fixed first 256 VAL frames per config; rows complete in `precision_discrepancy.csv`.)

### Layer-wise activation discrepancies (8 fixed VAL frames, primary 4 checkpoints)

Activation differences are reported in `precision_layerwise_discrepancy.csv` (concatenated module activations across 8 frames). Representative relative RMS differences (converted − native)/native:
- Official: `LinearInit` `8.1e-8`, `mp_layer_0` `1.57e-6`, `mp_layer_1` `2.09e-6`, `mp_layer_2` `4.22e-6`, `mp_layer_3` `4.17e-6`, `LinearCompression` `4.17e-6`, `LinearReadOut` `4.13e-6`, `Conservation` `4.13e-6` (max abs activation difference `2.9e-5` at final output scale ~0.25). `_encoding` hook produced no selected node feature field at that stage (not included); all reachable modules captured.
- DSRT seed1_B / seed3_B: input `element` exactly 0 difference; `relations` `1.36e-6`/`1.31e-6`, `proposal_block_0` `4.10e-7`/`4.49e-7`, `proposal_block_1` `4.76e-7`/`5.70e-7`, `proposal_head` `3.53e-6`/`3.48e-6`, `refinement_block_0` `4.08e-7`/`5.10e-7`, `refinement_block_1` `4.36e-7`/`5.30e-7`, `collective` `1.56e-6`/`2.73e-6`, `correction_head` `2.79e-5`/`2.57e-5` (relative differences inflated for the small correction-head activation scale ~0.04, absolute max ~1e-5). Seed2_B values are in the CSV and similar.

## 4. What precision explains and what it does not

- **Forward precision does not explain the Official–DSRT endpoint gap.** Changing Official FP64→FP32 changes VAL position RMSE by only `+5.62e-9 Å` (relative `5.5e-5` of the Official RMSE? calculate: 5.62e-9/1.0276e-4 = 5.47e-5 = 0.0055%) and velocity RMSE by `+7.16e-11 Å/fs`; changing DSRT FP32→FP64 changes RMSE by ≤`6.2e-10 Å` and ≤`9e-11 Å/fs` (relative error-metric change <0.001%). Output-level discrepancies are ~`2.6e-7 Å` / `3.4e-8 Å/fs`, i.e. ~4.5e-3 of the position target RMS and ~2.6e-3 of the velocity target RMS. By comparison, the Official-vs-DSRT gap is ~`3.2–3.7e-4 Å` position and ~`9.8–1.07e-4 Å/fs` velocity — two orders of magnitude larger. FP32 vs FP64 forward computation therefore **does not** explain the ~4×/3× endpoint gap.
- **Checkpoint storage precision / training precision are distinct.** Official weights were trained/stored in FP64; all DSRT checkpoints were trained/stored FP32 (`precision=fp32`; no AMP/TF32 in DSRT training). Casting a checkpoint at inference cannot undo effects learned during FP32 training. This diagnostic therefore **cannot exclude a training-precision contribution** to the gap; testing that requires a controlled training experiment (out of scope for Round 12).
- **FP64 Official numerical behavior caveat:** the Official code's explicit `.to(torch.float)` one-hot plus default-dtype-dependent velocity basis means mixed-dtype misuse fails loudly; production eval and our diagnostics use consistent default dtype contexts. This is a runtime contract issue, not an accuracy explanation.
- No claim is made that changing training precision would improve DSRT; the evidence only removes *pure inference-cast* precision as the cause of the endpoint gap.
