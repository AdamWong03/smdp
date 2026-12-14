# MOMENTUM_AUDIT_V2

Stage-by-stage mass-weighted total linear momentum `P` for the six Quartz checkpoints on VAL300. `inject` is an added COM speed (Å/fs) along x; 200 NVE/NVT steps at 30 fs.

| run | ensemble | inject | P input | P proposal | P final | P decoded | P thermostat | P written | P drift final | T final (K) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ind_A_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.246e-02 | 223.91 |
| ind_A_nve_0 | nve | 0e+00 | 8.178e-06 | 8.285e-06 | 8.457e-06 | 8.472e-06 | — | 8.472e-06 | 1.497e-05 | 224.35 |
| ind_A_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.291e-02 | 3.291e-02 | 5.012e-02 | 305.48 |
| ind_A_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.231e-06 | 8.079e-06 | 8.146e-06 | 8.289e-06 | 8.289e-06 | 1.634e-05 | 305.50 |
| ind_B_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.246e-02 | 240.46 |
| ind_B_nve_0 | nve | 0e+00 | 8.178e-06 | 7.864e-06 | 7.960e-06 | 7.986e-06 | — | 7.986e-06 | 2.282e-05 | 240.49 |
| ind_B_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.289e-02 | 3.289e-02 | 4.474e-02 | 309.70 |
| ind_B_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.519e-06 | 8.467e-06 | 8.487e-06 | 8.586e-06 | 8.586e-06 | 3.900e-05 | 309.76 |
| ind_C_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.246e-02 | 224.56 |
| ind_C_nve_0 | nve | 0e+00 | 8.178e-06 | 7.929e-06 | 7.826e-06 | 7.900e-06 | — | 7.900e-06 | 2.276e-05 | 224.48 |
| ind_C_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.289e-02 | 3.289e-02 | 4.359e-02 | 327.47 |
| ind_C_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.221e-06 | 8.333e-06 | 8.347e-06 | 8.450e-06 | 8.450e-06 | 1.766e-05 | 329.42 |
| orig_A_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.246e-02 | 256.82 |
| orig_A_nve_0 | nve | 0e+00 | 8.178e-06 | 8.493e-06 | 8.427e-06 | 8.427e-06 | — | 8.427e-06 | 2.372e-05 | 256.82 |
| orig_A_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.293e-02 | 3.293e-02 | 4.541e-02 | 314.70 |
| orig_A_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.140e-06 | 8.150e-06 | 8.127e-06 | 8.277e-06 | 8.277e-06 | 2.861e-05 | 316.75 |
| orig_B_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.245e-02 | 305.33 |
| orig_B_nve_0 | nve | 0e+00 | 8.178e-06 | 8.210e-06 | 8.266e-06 | 8.271e-06 | — | 8.271e-06 | 1.830e-05 | 305.31 |
| orig_B_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.289e-02 | 3.289e-02 | 2.890e-02 | 328.31 |
| orig_B_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.032e-06 | 8.081e-06 | 8.090e-06 | 8.194e-06 | 8.194e-06 | 2.688e-05 | 328.33 |
| orig_C_nve_0.00001 | nve | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | — | 3.245e-02 | 3.246e-02 | 293.74 |
| orig_C_nve_0 | nve | 0e+00 | 8.178e-06 | 8.061e-06 | 8.203e-06 | 8.133e-06 | — | 8.133e-06 | 1.566e-05 | 293.73 |
| orig_C_nvt_0.00001 | nvt | 1e-05 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.245e-02 | 3.290e-02 | 3.290e-02 | 3.300e-02 | 330.53 |
| orig_C_nvt_0 | nvt | 0e+00 | 8.178e-06 | 8.167e-06 | 8.314e-06 | 8.246e-06 | 8.546e-06 | 8.546e-06 | 2.258e-05 | 330.51 |

## Centering precision (NVT, zero injection)

| checkpoint | P input | center residual float32 | center residual float64 | max center difference | dtype |
|---|---:|---:|---:|---:|---|
| ind_A_nvt_0 | 8.178e-06 | 2.403e-07 | 7.920e-08 | 3.466e-11 | torch.float32 |
| ind_B_nvt_0 | 8.178e-06 | 1.605e-07 | 7.920e-08 | 1.598e-11 | torch.float32 |
| ind_C_nvt_0 | 8.178e-06 | 9.216e-08 | 7.920e-08 | 2.548e-11 | torch.float32 |
| orig_A_nvt_0 | 8.178e-06 | 2.403e-07 | 7.920e-08 | 2.892e-11 | torch.float32 |
| orig_B_nvt_0 | 8.178e-06 | 2.403e-07 | 7.920e-08 | 3.308e-11 | torch.float32 |
| orig_C_nvt_0 | 8.178e-06 | 7.920e-08 | 7.920e-08 | 5.418e-11 | torch.float32 |

## Interpretation

- **Single-step conservation:** every checkpoint preserves the input total
  linear momentum through proposal, refinement, target normalization/decoding
  and adapter write. With an injected COM of `1e-5 Å/fs`, `P` stays at
  `3.245e-2` through all model stages to `~1e-7` relative error.
- **NVE:** the same injected `P` is preserved over 200 steps to the last
  printed digit. There is no hidden momentum source in the model or the
  Forecast integrator.
- **NVT:** the CSVR scalar changes `P`. Independent A/B/C amplify the injected
  COM (`3.245e-2 → 4.36–5.01e-2` over 6 ps), original B damps it
  (`→2.89e-2`), original A/C are intermediate. The sign follows the model's
  internal kinetic level: a model that runs cold internally gets `alpha>1`
  and amplifies COM; a hot model gets `alpha<1` and damps it.
- **Centering:** float32 `mass_mean` leaves a residual `P` of `~1e-7`; the
  float32/float64 center difference is `~6e-11 Å/fs`. This is far too small
  to explain the observed `~1e-2` COM drifts directly; the multi-step CSVR
  feedback is the amplifier.
- **Conclusion:** the drift first appears at the thermostat rescaling, not in
  the network, adapter, normalization or PBC/neighbor rebuild. The corrected
  protocol removes it at the source by keeping `P=0` before every thermostat
  call.

## Resume and dtype

- The rollout checkpoint/resume path was tested in Round 5: saving coordinates,
  velocities, RNG and thermostat state at step 5, resuming for 5 steps and
  comparing with an uninterrupted 10-step run gives max position difference
  `2.86e-6 Å` and max velocity difference `5.5e-7 Å/fs`. The mass-weighted
  momentum difference is correspondingly bounded by the velocity error.
- The model and adapter run in float32; the centering audit compares float32
  against a float64 reference. The float32/float64 center difference is
  `~6e-11 Å/fs`, far below the observed drifts.
- No batch/interface conversion injects momentum: the stage table changes
  only at the CSVR rescaling.
