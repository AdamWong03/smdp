# DSRT method specification (current implementation)

## Inputs and outputs

For a graph with atoms \(i\), positions \(\mathbf q_i\), velocities
\(\mathbf v_i\), masses \(m_i\), species \(z_i\), and periodic edge shifts
\(\mathbf s_{ij}\):

\[
\mathbf d_{ij}=\mathbf q_i-\mathbf q_j+\mathbf s_{ij},\qquad
\mathbf u_{ij}=\mathbf v_i-\mathbf v_j .
\]

The network predicts one fixed-horizon endpoint:

\[
(\Delta \mathbf q_i,\mathbf v_i')=F_\theta(\mathbf q,\mathbf v,z,m),
\]

with horizon \(\Delta t=5\) fs for Water and 30 fs for Quartz. It is not an
integration of forces and does not use an energy model.

## Representation

- Scalar node state: element embedding plus a kinematics MLP of
  \((\log m_i,|\tilde{\mathbf v}_i|^2)\).
- Vector node state: a species-dependent embedding times the mass-centered
  relative velocity \(\tilde{\mathbf v}_i\).
- Edge state: a radial Bessel encoding of \(|\mathbf d_{ij}|\) and a Gaussian
  encoding of \(|\mathbf u_{ij}|\), combined by a pair MLP.
- All states are updated by gated geometry blocks with directional scalar
  projections and transverse vector correlations. No \(l>2\) tensor products
  are used in the lightweight model.

## Proposal and refinement

1. Two proposal blocks update persistent scalar, vector and edge states.
2. The proposal head produces a candidate endpoint
   \((\Delta \mathbf q^0,\mathbf v^0)\).
3. Candidate future relations are formed from
   \((\mathbf d^0,\mathbf u^0)\) and the proposed endpoint relations
   \((\mathbf d^1,\mathbf u^1)\):
   \[
   \mathbf e^{\rm fut}_{ij}=R(\mathbf d^0_{ij},\mathbf u^0_{ij},
                               \mathbf d^1_{ij},\mathbf u^1_{ij}).
   \]
   The Current-Only control replaces this with
   \(R(\mathbf d^0,\mathbf u^0,\mathbf d^0,\mathbf u^0)\); all heads, blocks,
   edge states, proposal residuals and supervision remain.
4. Two refinement blocks update the states conditioned on
   \(\mathbf e^{\rm fut}\).
5. A correction head adds a residual:
   \[
   \Delta \mathbf q=\Delta \mathbf q^0+\delta \mathbf q,\qquad
   \mathbf v'=\mathbf v^0+\delta \mathbf v.
   \]

## Training objective

The mass-weighted endpoint loss is

\[
\mathcal L=\mathcal L_{\rm final}+0.02\,\mathcal L_{\rm proposal},
\]

with

\[
\mathcal L=\frac12\left[
\frac{\|\sqrt{m}\,(\Delta \mathbf q-\Delta \mathbf q^{\rm ref})\|^2}
     {\sigma_q^2}
+\frac{\|\sqrt{m}\,(\mathbf v'-\mathbf v^{\rm ref})\|^2}
     {\sigma_v^2}
\right].
\]

Normalization \(\sigma_q,\sigma_v\) is computed from the complete TRAIN split
only. The Water model uses 6 Å, the Quartz model 4.5 Å; both use 192 scalar,
48 vector, 96 edge and 16 radial channels, two proposal and two refinement
blocks, and 2,357,616 trainable parameters.

## Implementation

- Model/trainer: `code_snapshot/relational_transition.py`, `code_snapshot/phase_space_transition.py`.
- Training launcher: `code/train_official_dsrt.py`; configs in `configs/`.
- Rollout adapter: `code/run_dsrt_rollout.py` on the pinned official
  TrajCast Forecast engine.
- Analysis: `code/analysis_v2.py`, `code/analyze_rollout_v2.py`,
  `code/analyze_combined_2p5ns.py`.

## Next version

`METHOD_V2.md` defines DSRT-C: the same local backbone and predicted-future
refinement, plus a periodic spectral collective-context module between the
proposal and refinement stages. `code/spectral_collective.py` implements the
module; `code/collective_context.py` was an earlier hard-binned prototype and
is not part of DSRT-C v2.
