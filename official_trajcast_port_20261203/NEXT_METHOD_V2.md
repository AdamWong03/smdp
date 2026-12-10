# DSRT v2 proposal — hierarchical collective context

## Evidence driving the change

- Water: the Full model is stable on two independent 2.5 ns states but remains
  under-diffusive (~0.13 Å²/ps block mean vs 0.185–0.218 reference) with a
  persistent ~0.25 eV internal-mode excess. Current-Only is stable but worse:
  long-time RDF +55–66%, diffusion −30–41%.
- Quartz: endpoint accuracy is close to published (1.19× position, 0.97×
  velocity). At 100 fs CSVR the 15 ns trajectory amorphizes at ~8.7 ns while
  T stays 300 K: Si–O bonds and 4-fold coordination survive, SiO₄ tetrahedra
  rotate by ~90–100°, and the structure factor drops. At the paper's 75 fs
  damping the same model is stable for the full 15 ns on VAL frame 0
  (MSD plateau ~0.045 Å², tetrahedral rotation 7–13°), but VAL600 and VAL300
  fail within ~0.2 ns at the same setting; VAL900 is stable through 1 ns.
  Two of four tested states fail early. Quartz stability is therefore both
  damping- and initial-state-sensitive; the 100 fs failure is not the whole
  story.
- The historical Quartz Full checkpoint is stable for 15 ns, but on a 7.8%
  larger cell (7.2% lower density); it is not a same-data control.

The common limitation is that the learned map is excellent locally but has no
explicit state for slow, spatially extended collective modes. This is clearest
in Water (under-diffusion/internal excess) and in the near-critical 100 fs
Quartz behaviour; the 75 fs stability shows that the architecture is not
obviously broken, but a collective channel is still the most direct way to
improve slow-mode fidelity without adding post-hoc physics. The next version
must keep the local equivariant backbone and future-relation refinement, and
add a lightweight collective channel.

## Version name

**DSRT-C** — Dynamic Relation-conditioned propagation with **C**ollective
context.

## Architecture

### Unchanged core

- Local graph encoder, persistent scalar/vector/edge states.
- Two proposal blocks, two refinement blocks.
- Predicted-future relation conditioning:
  \(e^{\rm fut}=R(d^0,u^0,d^1,u^1)\).
- Proposal head and correction head; mass-weighted endpoint supervision;
  proposal weight 0.02.
- 2,357,616 parameter local backbone (plus small new modules).

### New: hierarchical virtual nodes

Partition the periodic cell into \(K\) spatial bins (default \(K=8\) for
192-atom water, \(K=16\) for 162-atom quartz; a bin is a coarse cell, not a
molecule). Each virtual node \(a\) has:
- an invariant scalar state \(s^c_a\in\mathbb R^{d_s}\);
- an equivariant vector state \(v^c_a\in\mathbb R^{3\times d_v}\).

Initialization: mass-weighted pooling of local scalar/vector states in bin
\(a\):
\[
s^c_a=\frac{\sum_{i\in a} m_i s_i}{\sum_{i\in a}m_i},\qquad
v^c_a=\frac{\sum_{i\in a} m_i v_i}{\sum_{i\in a}m_i}.
\]

At each proposal and refinement block:
1. Local blocks update \(s_i,v_i,e_{ij}\) as before.
2. Virtual nodes receive pooled local states and exchange messages among all
   \(K\) nodes:
   \[
   s^c_a \leftarrow \mathrm{MLP}(s^c_a,\textstyle\sum_b \phi(s^c_a,s^c_b,
   v^c_a\cdot v^c_b)),
   \]
   \[
   v^c_a \leftarrow \sum_b \alpha_{ab} v^c_b + \beta_{ab}(v^c_a\times v^c_b)
   + \gamma_{ab} v^c_a .
   \]
   The vector update is built only from scalar-weighted vectors and cross
   products, so it remains equivariant without high-order tensors.
3. Broadcast back to local nodes:
   \[
   s_i \leftarrow s_i + \mathrm{FiLM}_s(s^c_{a(i)}),\qquad
   v_i \leftarrow v_i + \mathrm{FiLM}_v(v^c_{a(i)}).
   \]

This gives every atom a path to long-wavelength information in one block,
without an \(N^2\) graph. The local 4.5/6 Å graph still handles chemistry and
short-range geometry.

### Optional collective residual head

A single global vector \(\mathbf c_q\) and axial vector \(\boldsymbol\omega_q\)
are read from the virtual tokens. They produce a gated rigid collective
displacement/velocity:
\[
\Delta q_i^{c}=\alpha_i\mathbf c_q+\boldsymbol\omega_q\times \mathbf r_i,
\qquad
v_i^{c}=\beta_i\mathbf c_v+\boldsymbol\omega_v\times \mathbf r_i .
\]
The gate \(\alpha_i,\beta_i\) is a scalar function of the local state, so the
head can switch off in already-correct regions. This is a residual, not a
post-processing correction.

## Training objective

Keep the mass-weighted endpoint objective and proposal term. Add one
collective-moment term:

\[
\mathcal L_c=
\frac{\|\sum_i m_i(\Delta q_i-\Delta q_i^{\rm ref})\|^2}{\sigma_q^2}
+
\frac{\|\sum_i m_i(v_i'-v_i^{\rm ref})\|^2}{\sigma_v^2}
+
\lambda_s\sum_{s\in\{O,H,Si\}}
\left[
\frac{\|\sum_{i\in s} m_i(\Delta q_i-\Delta q_i^{\rm ref})\|^2}{\sigma_q^2}
+\frac{\|\sum_{i\in s} m_i(v_i'-v_i^{\rm ref})\|^2}{\sigma_v^2}
\right].
\]

Total:
\[
\mathcal L=\mathcal L_{\rm final}+0.02\mathcal L_{\rm proposal}
+0.05\mathcal L_c.
\]

The term is computed from the same one-step labels, so it works with the
official independent-snapshot datasets. It directly penalizes the collective
transport error that survives local endpoint fitting. No energy correction or
post-hoc trajectory processing is introduced.

For systems with contiguous reference trajectories, an optional two-step
self-rollout consistency term can be added; this is not required for the first
version.

## Implementation changes

- `code/collective_context.py` is implemented as an opt-in prototype:
  fractional-cell binning, scalar/vector pooling, bin exchange and broadcast;
  an equivariance/shape regression test passes. It is not yet wired into the
  frozen v1 forward pass.
- `RelationalTransition` gains `collective_context: true`, `collective_bins`,
  `collective_scalar_channels`, `collective_vector_channels`; all default off
  so the frozen checkpoints load unchanged.
- `run_dsrt_rollout` stores virtual-node state only inside the model; no
  trajectory-format change.
- Training config adds the collective block and `loss.collective_weight`.
- Checkpoint keys are namespaced; old checkpoints remain loadable.

## Computational implications

- Pooling and broadcast: \(O(N)\).
- Virtual-node exchange: \(O(K^2)\), with \(K=8\) or 16.
- Additional parameters: roughly 50k–150k (2–6% of 2.36M), depending on
  channel width.
- Expected model-forward overhead: <10% in the current implementation.
- No change to graph construction or trajectory I/O.

## Experimental rationale and plan

1. **Ablation A — collective context only** (no moment loss) on Water and
   Quartz. Tests whether long-range state alone fixes collective modes.
2. **Ablation B — moment loss only** (no virtual nodes). Tests whether the
   objective alone corrects transport.
3. **Full DSRT-C** with both.
4. Water: endpoint, 10 ps NVT/NVE, 100 ps, 0.5 ns, 2.5 ns on val0/val600.
5. Quartz: endpoint, 1 ns screen, 9 ns, then 15 ns if stable; tetrahedral
   rotation, structure factor, neighbor persistence, RDF/VDOS.
6. Efficiency: forward latency, memory, throughput; target <10% overhead.
7. Keep the frozen Full and Current-Only checkpoints as references; do not
   overwrite them.

## Success criteria

- Water: diffusion moves toward 0.18–0.22 Å²/ps without increasing internal
  KE excess; long-time RDF remains ≤0.05.
- Quartz: 15 ns without amorphization; tetrahedral rotation remains bounded;
  structure factor stable; endpoint not worse than 1.3× published position.
- Efficiency: model-forward overhead <10%; no loss of 2.5 ns Water stability.

## Risks

- Virtual nodes may leak unphysical global translation; the collective head is
  gated and the COM is centered.
- The moment loss may trade local accuracy for collective metrics; weight 0.05
  is deliberately small and will be ablated.
- Quartz failure at 100 fs is damping-sensitive; the 75 fs control and a
  second-seed endpoint run must be evaluated before attributing it to
  architecture. DSRT-C should be tested at the paper-aligned 75 fs protocol.
