# METHOD_V2 — DSRT-C multiscale dynamic relation propagation

## Core

DSRT-C preserves the frozen v1 local propagator:

- scalar/vector/edge encoder;
- two proposal blocks;
- proposal endpoint head;
- predicted-future local relation \(R(d^0,u^0,d^1,u^1)\);
- two refinement blocks;
- residual correction head;
- mass-centered displacement/velocity corrections;
- mass-weighted endpoint loss \(\mathcal L=\mathcal L_{\rm final}+0.02\mathcal L_{\rm proposal}\).

The only new computation is a periodic spectral collective-context residual
between the proposal head and the refinement blocks.

## Spectral collective context

Inputs from the proposal stage:

- scalar state \(s_i\in\mathbb R^{192}\);
- vector state \(v_i\in\mathbb R^{48\times3}\) (channels first);
- predicted endpoint positions \(q_i^1=q_i+\Delta q_i^0\);
- predicted endpoint velocities \(v_i^1\);
- current positions/velocities for `spectral_current`;
- masses, graph batch and periodic cell.

Projections:

\[
\tilde s_i=W_s s_i\in\mathbb R^{16},\qquad
\tilde v_i=W_v v_i\in\mathbb R^{8\times3}.
\]

The mass-centered predicted endpoint velocity is added through a
scalar-conditioned channel gate:

\[
\tilde v_i \leftarrow \tilde v_i+
\left(v_i^1-\bar v^1\right)\otimes g(\tilde s_i),
\]

with \(g\in\mathbb R^8\) and no xyz mixing.

### Reciprocal modes

For each cell \(A\) (rows = lattice vectors),

\[
B=2\pi A^{-T},\qquad k_n=nB,\quad n\in\mathbb Z^3\setminus\{0\}.
\]

Select all \(k_n\) with \(0<|k_n|\le 2\min_{m\ne0}|k_m|\), including complete
\(\pm\) pairs. The set depends only on cell geometry and is cached. Water
(12.4172 Å cubic) has 32 modes; official Quartz has 18.

### Aggregation

Mass weights \(w_i=m_i/\sum_j m_j\). For each mode \(k\),

\[
A^s_k=\sum_i w_i\tilde s_i\cos(k\cdot r_i),\qquad
B^s_k=\sum_i w_i\tilde s_i\sin(k\cdot r_i),
\]

and analogously \(A^v_k,B^v_k\in\mathbb R^{8\times3}\). Learned radial
filters \(f_s(|k|),f_v(|k|)\) are scalar MLPs. Reconstruction:

\[
\hat s_i=\frac1K\sum_k f_s(k)
\left(A^s_k\cos(k\cdot r_i)+B^s_k\sin(k\cdot r_i)\right),
\]

\[
\hat v_i=\frac1K\sum_k f_v(k)
\left(A^v_k\cos(k\cdot r_i)+B^v_k\sin(k\cdot r_i)\right).
\]

The phase uses periodic positions directly; a global translation multiplies
coefficients and reconstruction by cancelling phases. Sine/cosine make the
output smooth through periodic boundaries.

### Fusion

\[
s_i\leftarrow s_i+W_s^{\rm out}\hat s_i,\qquad
v_i\leftarrow v_i+W_v^{\rm out}\hat v_i,
\]

with zero-initialized \(W_s^{\rm out},W_v^{\rm out}\). Thus a v1 checkpoint
loaded into a collective model reproduces v1 exactly at initialization. The
original future local relations and refinement blocks then produce the final
correction.

## Modes

- `collective_context="off"`: frozen v1, no module, no extra parameters.
- `spectral_future`: phases and velocity input from predicted endpoint.
- `spectral_current`: same architecture, phases/velocity from current state.
- Future local relation conditioning remains `predicted_future` in both.

## Training

The v2 training experiments initialize from the frozen v1 checkpoints and use
50,000 updates, batch 8, FP32, AdamW AMSGrad, weight decay 0, peak LR 1e-4,
2,000 warmup, cosine to 1e-5, clip 10, TRAIN-only normalization and endpoint
VAL selection. A = ordinary continuation; B = spectral_future. C =
spectral_current was trained after B showed endpoint and physical gains; it
serves as the future-phase control. All three use matched seeds/data order and
the same frozen v1 initialization per system.
