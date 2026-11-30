# DSRT upgrade design: dynamic relation-conditioned equivariant message passing

Date: 2026-11-29  
Status: implementation complete; random-initialization development runs in progress.

## 1. Source basis

- Primary operator: IBM TrajCast, commit
  `c52f107a02176671b21a420b2d4c67e0327b04f7`, Apache-2.0.
- Inspected actual files: `trajcast/nn/_message_passing.py`,
  `_encoding.py`, `_radial_basis.py`, `_wrapper_ops.py`,
  `_tensor_cross_interactions.py`, `_tensor_self_interactions.py`,
  `_non_linearity.py`, `_normalization.py`, `trajcast/model/models.py`,
  `trajcast/model/training.py`, `trajcast/model/forecast.py`.
- Published checkpoint: `reference/trajcast_published_water/published_checkpoint.pt`,
  SHA-256 `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea`.
- FlashMD paper: arXiv:2505.19350v3; Appendix I labels its TrajCast benchmark SPC/E (secondary label, conflicting with the primary paper)
  in Appendix I (TrajCast displacement 0.17% MAE, momentum 0.37%; improved
  FlashMD 0.17%/0.22%). No FlashMD/PET code was imported.
- Metadata/PET reference: `https://github.com/metatensor/metatrain` inspected
  only for architecture context; no code adapted.

The mature spatial-motion equivariant operator is used, not reimplemented.
The new contribution is the dynamic relation-conditioned residual kernel and
midpoint relation conditioning.

## 2. Exact base operator

The checkpoint’s resolved configuration is:

- precision 64; 2 chemical elements; cutoff 6.0 Å; 8 edge RBFs; 6 polynomial
  cutoff power; 8 velocity RBFs; `vel_max=0.135`; `lmax=2`; 64 channels;
  4 message-passing layers; Adam-family training; no angular-momentum
  conservation.
- Supported irreps are exactly the official generated set. Node features:
  `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`.
- Edge SH: `0e+1o+2e` (1+3+5 components).
- No parity-odd SH stream and no momentum-reversal stream are introduced.

Base parameter count: 2,330,872.  
Upgraded parameter count: **2,807,054**; new parameters: **548,198**  
(midpoint readout, relation encoder, two dynamic kernels).

## 3. Four-block layout

Blocks 1–2 (indices 0–1) are the original pretrained computation unchanged.

After block 2, an equivariant intermediate readout compresses node features to
`16x1o`, then to `2x1o`, and predicts:

- displacement at H/2 = 2.5 fs;
- absolute velocity at H/2.

The same `ConservationLayer` semantics as the official final readout are used:
mass-weighted COM projection, TRAIN-only H/2 displacement/velocity scales, and
normalized velocity before physical decoding.

Blocks 3–4 (indices 2–3) retain the original receiver-velocity tensor product,
linear contraction, equivariant mixing, gated nonlinearity, species-conditioned
residual, and normalized residual update. Only the spatial edge kernel and
directional features are modified.

The final output remains direct displacement and absolute endpoint velocity.
No two-half-step endpoint composition is used.

## 4. Dynamic relation state

For every initial periodic edge, the relation encoder uses:

- initial displacement `d0` and midpoint displacement `dm`;
- initial relative velocity `u0` and midpoint relative velocity `um`;
- initial/midpoint distance, distance change, radial relative velocity, relative
  speed, and directional correlation;
- sender/receiver species one-hot;
- sender/receiver invariant `0e` node-feature components after block 2.

The nine physical scalars are normalized by TRAIN-only mean/std
(`data/scales.json`). They are encoded by a two-layer SiLU MLP into a
64-dimensional invariant relation state. Initial edge identity and periodic
shifts are preserved; no graph rebuild occurs in the forward pass.

## 5. Dynamic kernel

For blocks 3 and 4:

\[
W = W_0 + \mathrm{cutoff}(r_0)\,\Delta W(\text{relation})
\]

where `W0` is the original edge-MLP output and `Delta W` has the exact
`dtp_edge.weight_numel` (1,920 for both blocks). The polynomial cutoff is the
original `PolynomialCutoff(rmax=6, p=6)`, applied to the full correction.

The midpoint SH is computed with the same conventions as the official encoder.
For each angular order:

\[
Y_{\rm eff,l}=Y_{0,l}+\alpha_l\,(Y_{m,l}-Y_{0,l}),\qquad
\alpha_l=\tanh(g_l(\text{relation}))
\]

The gate is invariant, scalar per `l`, and applied identically to all magnetic
components. The modified `W` and `Y_eff` enter the existing `dtp_edge`; all
subsequent operations are the original layer operations.

## 6. Identity-preserving initialization

The final linear layer of every `Delta W` head and every angular gate head is
zero-initialized. With `delta_W=0` and `alpha=0`:

- static mode equals the official model to ≤2.2×10⁻¹⁵ (FP64, batched graph);
- dynamic mode equals static mode to ≤2.7×10⁻¹⁵;
- gradients reach the relation encoder, midpoint readout, and dynamic kernels;
- dynamic mode is O(3)-equivariant to ~6×10⁻⁸ under a random rotation of
  positions, velocities, and cell.

The exact static mode is an explicit switch (`mode='reference'`), separate from
the matched static control (`mode='control'`, intermediate supervision enabled,
dynamic kernels disabled).

## 7. Data and scaling

Project water uses SPC/Fw. Data are the original trajectory-separated
5,000/1,250/1,000 splits from `water/transitions/5fs/{train,val,test}.h5`,
which already contain genuine midpoint positions/velocities from the raw
trajectories.

| scale | project TRAIN | official checkpoint |
|---|---:|---:|
| 5 fs displacement RMS (Å) | 0.05608187 | 0.05754249 |
| 5 fs velocity RMS (Å/fs) | 0.01287176 | 0.01304372 |
| 2.5 fs displacement RMS (Å) | 0.02804093 | — |
| 2.5 fs velocity RMS (Å/fs) | 0.00987876 | — |

Graphs use the official 6.0 Å cutoff, `[receiver, sender]` edge orientation,
periodic shifts from the production Vesin builder, wrapped initial positions,
and float64 fields. The official 4.5 Å project caches are not used for this
model.

## 8. Checkpoint compatibility limitation

The primary TrajCast paper describes the flexible SPC potential; FlashMD
Appendix I labels its TrajCast benchmark SPC/E, so the secondary sources
conflict. The project LAMMPS input matches Wu–Tepper–Voth SPC/Fw exactly. The
official LAMMPS input is unavailable, so exact checkpoint-potential identity
cannot be verified locally. On its own test set the checkpoint is essentially
exact (~10⁻⁴ Å), but on project validation it has one-step error ≈7.5×10⁻³ Å.
This is a dataset/protocol/domain shift, not a proven potential mismatch.
Therefore the checkpoint is used only as an engineering reference; the
primary development model is randomly initialized with the verified
architecture because exact compatibility cannot be established.

A fine-tune from the published checkpoint is not reported as the primary
route. The matched static/dynamic development runs use identical random
initialization, data, loss, and budget.

## 9. Objective and training

\[
L=0.5\left[
\mathrm{MSE}\left(\frac{\Delta q}{\sigma_q}\right)+
\mathrm{MSE}\left(\frac{v}{\sigma_v}\right)\right]_{5\rm fs}
+0.1\,L_{2.5\rm fs}
\]

with TRAIN-only scales. No force, energy, Jacobian, rollout, kinetic-partition,
or invariant-distribution losses.

Random-initialization development uses Adam AMSGrad, FP64, batch 2, no weight
decay, gradient clip 0.5, ReduceLROnPlateau factor 0.8/patience 20, and a
25,000-update practical budget after a 5,000-update head stage where applicable.
The official architecture uses 4 layers and 64 channels. Test data are not used
for selection.

## 10. Deliverables in this directory

- `code/dsrt_upgrade.py`: architecture and exact static/control/dynamic paths.
- `code/water_mid_data.py`, `prepare_data.py`: 6 Å graphs with midpoint labels.
- `code/benchmark_initial.py`: mandatory same-state benchmark.
- `code/train_dsrt.py`: matched dynamic/control trainer with resume.
- `data/scales.json`, `data/*.pt`: TRAIN/val/test graphs and scales.
- `training/`: learning curves and checkpoints.
- `tests/`: equivalence, gradient, equivariance, cutoff, momentum checks.
- `SOURCE_MANIFEST.json`, `DATA_PROVENANCE.md`, `RESULTS.md`, `GO_NO_GO.md`.
