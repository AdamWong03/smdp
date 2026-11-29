# R3-Opt recovery and training-parameterization audit

Date: 2026-11-28  

> Final measured results are in `RESULTS.md`. This audit recovers the original R3 evidence and describes the targeted training change.
Scope: recover the exact original R3-Opt implementation/evidence and isolate a
training-only optimization round. The architecture is unchanged.

## 1. Original R3-Opt runs

| item | Water 5 fs | Quartz 30 fs |
|---|---|---|
| run | `experiments/relational_transition/water5_20261103_r3_opt` | `experiments/relational_transition/quartz30_20261103_r3_opt` |
| seed | 20261103 | 20261102 |
| cache | `data/.../water/derived_graphs/dsrt_5fs` | `experiments/trajcast_smdp/quartz30_20261028/cache` |
| model | 192 scalar / 48 vector / 96 edge / 16 radial | same |
| cutoff / horizon | 4.5 Å / 5 fs | 4.5 Å / 30 fs |
| blocks | 2 proposal + 2 refinement, `geometry_gated` | same |
| parameters | 2,357,616 | 2,357,616 |
| optimizer | AdamW AMSGrad, lr 3e-4 | same |
| schedule | 5k warmup + cosine to 1e-5 | same |
| batch / precision / clip | 8 / FP32 / 10 | same |
| proposal weight | 0.02 | 0.02 |
| selected epoch | 400 (250,000 updates) | 364 (227,500 updates) |
| best validation endpoint | 0.00024024 | 0.00086448 |
| test position RMSE | 0.00065413 Å | 0.00180043 Å |
| test velocity RMSE | 0.00023764 Å/fs | 0.00012208 Å/fs |
| test position MAE | 0.00045378 Å | 0.00142982 Å |
| test velocity MAE | 0.00016531 Å/fs | 0.000096976 Å/fs |

Checkpoints are preserved byte-for-byte:
- Water `best.pt` SHA-256 `4a885a5f...e4488521b`; `last.pt` same selected epoch.
- Quartz `best.pt` SHA-256 `d59c8110...02e395508`.
- Curves: `history.jsonl` in each run; 400/370 epochs, validation every epoch.
- Configs: `config.json`, `metadata.json`, `status.json`, `test_metrics.json`.

### Original training parameterization

- The model predicts physical displacement \(\Delta q\) and absolute endpoint
  velocity \(v_h\), not mass-weighted state.
- Model buffers `rms_targets` are the TRAIN RMS of \(\Delta q\) and \(v_h\):
  - water `[0.0560819 Å, 0.0128718 Å/fs]`
  - quartz `[0.0710899 Å, 0.00361427 Å/fs]`
- Loss per endpoint:
  \[
  0.5\left[
  \mathrm{MSE}((\Delta q_{\rm pred}-\Delta q_{\rm ref})/\sigma_q)
  +
  \mathrm{MSE}((v_{\rm pred}-v_{\rm ref})/\sigma_v)
  \right]
  \]
  with proposal loss weighted by 0.02.
- Both heads are physical-unit residual heads. The proposal and correction
  outputs are added to the ballistic velocity/displacement and centered by
  mass. There is no mass weighting in the loss.
- Gradient diagnostics at the final selected epoch show the input encoder and
  proposal block dominate; the correction head and refinement blocks receive
  smaller gradients. Water final `input_encoder=0.0477`, `proposal_block_0=
  0.0402`, `proposal_head=0.0050`, `correction_head=0.0052`; quartz
  `input_encoder=0.0445`, `proposal_block_0=0.0365`, `proposal_head=0.0046`,
  `correction_head=0.0129`. Full per-block gradients are in `history.jsonl`.

## 2. Historical physical evidence

### Water R3-Opt

100 ps NVE (`physics/nve_test_05`) vs Reference MD:

- Position/velocity endpoint test RMSE remain the best of the project family,
  but the autonomous physics is not credible:
  - translation KE 0.973 vs 2.260 eV
  - rotation KE 0.727 vs 2.297 eV
  - internal KE 8.327 vs 2.253 eV
  - O–O RDF RMSE 0.408; O–H 1.538; H–H 0.153
  - H/O VDOS overlap 0.391/0.614
  - total-energy change over 100 ps: +3.64 eV; PE +2.65 eV
- 2.75 ns NVT (`physics/nvt_replica_01`, first 2.5 ns production):
  - translation 0.152 vs 2.459 eV
  - rotation 0.212 vs 2.502 eV
  - internal 7.330 vs 2.450 eV
  - O–O RDF RMSE 0.919; O–H 1.495; H–H 0.320
  - H/O VDOS overlap 0.215/0.233
  - diffusion \(2.89\times10^{-13}\) m²/s vs reference \(1.88\times10^{-9}\)
    m²/s (not statistically converged model diffusion; reported as failure)

### Quartz R3-Opt

100 ps NVE (`physics/nve_test_09`) vs Reference MD:

- temperature 298.6 vs 288.4 K; total KE 6.215 vs 6.002 eV
- Si–O RDF RMSE 0.274; O–O 0.0158
- O/Si VDOS overlap 0.954/0.955
- total-energy drift 0.058 meV/atom/ps; total energy change +1.30 eV over
  100 ps (reference +0.008 eV)

15 ns NVT (`physics/nvt`, production 15 ns):

- temperature 300.23 vs 299.45 K; total KE 6.248 vs 6.232 eV
- O/Si species KE means 4.212/2.036 eV vs 4.158/2.036 eV
- Si–O RDF RMSE 0.180; O–O 0.024
- O/Si VDOS overlap 0.946/0.950
- stable for the full 15 ns

### Validation-only 20 ps NVE (new consistent diagnostics)

Water R3 `best.pt`, `val_04` frame 0:

- translation KE 1.301 vs 2.216 eV; rotation 1.025 vs 2.234 eV;
  internal 6.001 vs 2.339 eV; total 8.326 vs 6.790 eV
- O–O RDF RMSE 0.273; O–H 1.141; H–H 0.104
- H/O VDOS overlap 0.557/0.827
- total-energy change over 20 ps: +2.87 eV

Quartz R3 `best.pt`, `val_07` frame 0:

- temperature 289.75 vs 290.71 K; total KE 6.030 vs 6.050 eV
- O–O RDF RMSE 0.020; Si–O 0.112
- O/Si VDOS overlap 0.951/0.947
- total-energy drift 0.417 meV/atom/ps; 20 ps energy change −0.039 eV

The same endpoint-optimal checkpoint is physically poor for water and strong
for quartz. Endpoint optimality alone is therefore not a sufficient physical
selection criterion.

### Validation-only 100 ps NVT (50 ps thermalization + 100 ps production)

Water R3 `best.pt`, `val_04` frame 0, CSVR tau 50 fs:

- translation KE 0.120 vs 2.373 eV; rotation 0.177 vs 2.429 eV;
  internal 7.444 vs 2.604 eV; total 7.741 vs 7.406 eV
- O–O RDF RMSE 0.907; O–H 1.440; H–H 0.295
- H/O VDOS overlap 0.220/0.199
- diffusion not reported: 100 ps block is below the frozen 100 ps MSD fit limit

Quartz R3 `best.pt`, `val_07` frame 0, CSVR tau 100 fs:

- temperature 300.43 vs 301.81 K; total KE 6.252 vs 6.281 eV
- Si–O RDF RMSE 0.163; O–O 0.028
- O/Si VDOS overlap 0.955/0.957

The water NVT failure is the same kinetic-partition failure seen in NVE; the
thermostat does not repair it. Quartz remains consistent with reference.

## 3. Endpoint-optimal versus physically optimal

Observed, not a controlled seed comparison:

- Water R3 is endpoint-optimal in its family yet physically poor in NVE/NVT.
- Quartz R3 is endpoint-optimal and physically strong.
- Historical E1 (different cutoff/seed/budget) found a 20k water baseline with
  worse endpoint but better short-NVE kinetic partition than the 250k model.
  That is a signal that endpoint-only selection can be misaligned, not a
  controlled result.

The new mass-weighted run saves endpoint-selected `best.pt` and
energy-selected `best_energy.pt` from the same training trajectory. Their
matched comparison will directly test whether energy-aware selection changes
physical behavior. No test trajectory is used for selection.

## 4. Targeted training optimization

Architecture, relational mechanism, capacity, cutoff, horizon, optimizer, and
data splits are unchanged. Two training-time changes are tested together only
as a single optimized configuration, not a sweep:

1. **Mass-weighted state supervision** (FlashMD-style physical motivation):
   \[
   \mathcal L = 0.5\left[
   \mathrm{MSE}\left(\frac{\sqrt{m}(\Delta q_{\rm pred}-\Delta q_{\rm ref})}
   {\sigma_{q,m}}\right)
   +
   \mathrm{MSE}\left(\frac{\sqrt{m}(v_{\rm pred}-v_{\rm ref})}
   {\sigma_{v,m}}\right)
   \right]
   +0.02\,\mathcal L_{\rm proposal}.
   \]
   TRAIN-only scales:
   - water \(\sigma_{q,m}=0.0703318\), \(\sigma_{v,m}=0.0155162\)
   - quartz \(\sigma_{q,m}=0.304792\), \(\sigma_{v,m}=0.0156146\)
   The model still decodes physical displacement/velocity; only the loss
   metric changes.
2. **Offline validation energy logging/selection**: every 10 epochs, 32 fixed
   validation endpoints are evaluated with the reference potential
   (WaterReference for water, BKS for quartz). Total energy error
   \(|E_{\rm pred}-E_{\rm ref}|\) is used to save `best_energy.pt`. Potential
   evaluation is offline only; the neural propagator and rollouts never call
   it.

Formal runs use the original seeds and data order, 250k updates, 400 epochs,
batch 8, FP32, AdamW AMSGrad lr 3e-4, 5k warmup, cosine, clip 10. Checkpoints
are saved every 10 epochs.

## 5. What is not claimed

- No architecture change or new method name.
- No claim that mass weighting or energy selection will fix long-time physics.
- No test-set selection.
- No GLR/GLE/post-hoc correction.
- The endpoint-optimal versus physical-optimal relation is measured, not
  assumed.