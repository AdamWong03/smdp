# METHODS_NMI — technical basis for the DSRT-C v2 Spectrum-Future paper draft

Status: frozen implementation at `research/official-trajcast-port-20261203`
(architecture, loss, hyperparameters and checkpoints unchanged since Round 7;
only evaluation/reference-MD tooling was repaired in Round 7/8).
All symbols use physical units: positions Å, velocities Å/fs, masses amu,
time fs, energies eV unless stated.

## 1. Input graph and notation

One physical system is a periodic atomistic graph with atoms
`i = 1..N`, positions `q_i ∈ R^3`, velocities `v_i ∈ R^3`, atomic numbers
`z_i`, masses `m_i`, and periodic cell `A ∈ R^{3×3}` (lattice vectors as rows).
Edges `(i,j)` are built from a periodic neighbor list at cutoff `r_c`
(`6.0 Å` Water, `4.5 Å` Quartz) and rebuilt from the current positions after
every autoregressive step. Each edge carries the periodic shift `S_ij`
(LAMMPS/ASE lattice-image vector), so its displacement is
`d^0_{ij} = q_i - q_j + S_ij` (the code normalizes `edge_index` to
`[sender, receiver]`). The model predicts one **fixed-horizon endpoint**
(`h = 5 fs` Water, `30 fs` Quartz), not an intermediate trajectory.

Mass centering is per graph:

\[
\bar v = \frac{\sum_i m_i v_i}{\sum_i m_i}, \qquad \mathrm{center}(x)=\text{per-graph mass-weighted mean removed}.
\]

## 2. Encoder and local relation representation

- Element scalar embedding `e_s(z_i) ∈ R^{192}`, vector embedding
  `e_v(z_i) ∈ R^{48}`.
- Kinematic scalar:
  \[
  s_i = e_s(z_i) + \mathrm{MLP}\big([\log m_i,\; \|\tilde v_i\|^2]\big),\qquad
  \tilde v_i = \mathrm{center}(v)_i / v_{\rm scale},\quad v_{\rm scale}=0.01\ \text{Å/fs},
  \]
  where the MLP is a two-layer `SiLU` network (`2→192→192`).
- Initial vector state:
  \[
  v_i = e_v(z_i)\otimes \tilde v_i \in R^{48\times 3}
  \]
  (channel-first layout `[N, Dv, 3]`; each vector channel is a scalar
  embedding times the mass-centered velocity vector).
- Initial edge state is a factorized affine pair MLP
  \[
  e_{ij} = \mathrm{MLP}_{\rm edge}\big([s_i, s_j, R^0(d^0_{ij}, u^0_{ij})]\big),
  \qquad u^0_{ij}=\tilde v_i-\tilde v_j,
  \]
  with `W[s_i,s_j,e] = W_i s_i + W_j s_j + W_e e + b` computed as node
  projections once per node (exact affine factorization, not an approximation).
- Relation encoding `R(d,u)` uses a 16-center Gaussian RBF with a cosine cutoff
  envelope on `r=||d||`:
  \[
  \mathrm{RBF}(r)=\exp(-\gamma(r-c_k)^2)\,\tfrac12(1+\cos(\pi r/r_c))\ \text{for } r<r_c,\ \gamma=(16/r_c)^2,
  \]
  scalar invariants `[RBF(r_0), RBF(r_1), u_0·n_0, u_1·n_1, ||u_0||², ||u_1||², n_0·n_1]`
  (`37` scalars), and four vector directions `[n_0, n_1, u_0, u_1]`.
  Weight `w(r_0)=0.5(1+cos(pi r_0/r_c))` for `r_0 < r_c`, else `0`. The
  candidate geometry `(d^1,u^1)` is a feature and does not create a second
  edge cutoff.

## 3. Geometry-gated relational blocks (`geometry_gated`)

Each of the four blocks (`2` proposal + `2` refinement) has
`Ds=192, Dv=48, De=96`. A block receives node states `(s_i,v_i)`, edge states
`e_ij`, edges, and a relation tuple `(invariants, directions [4×3], weight)`.

1. **Vector geometry edge features** (invariant): channel mixes
   `left = W_l v_i`, `right = W_r v_j` (`48→96` split), dot `dot = left·right`,
   and for each of the two bond directions `n_0,n_1` the projections
   `l_p = left·n_p`, `r_p = right·n_p`, and transverse product
   `dot - l_p r_p`. Concatenate `[l_p,r_p,dot-l_p r_p]` for both directions
   plus `dot` (`7×48=336` scalars).
2. **Edge update**:
   \[
   \tilde e_{ij}=\mathrm{LN}\Big(e_{ij}+\mathrm{pairMLP}([s_i,s_j,e_{ij},R,\mathrm{geom}_{ij}])\Big).
   \]
3. **Message and geometric vector update**: from `\tilde e_{ij}` a two-layer
   MLP emits scalar message `m^s_{ij} ∈ R^{192}` and five vector coefficients
   `a_{ij}^{0..4} ∈ R^{48}`:
   \[
   m^v_{ij}=\sum_{p=0}^{3} a_{ij}^{p}\otimes direction_p
   + a_{ij}^{4}\otimes (W_{\rm sender}v_i),
   \]
   weighted by `w_{ij}`, scattered to receiver `j`, and divided by
   `degree_j = max(1, Σ_i w_ij)`.
4. **Node update**:
   \[
   s_i \leftarrow \mathrm{LN}\big(s_i+\mathrm{MLP}([s_i,\bar m^s_i])\big),
   \quad
   v_i \leftarrow v_i+\sigma(W_{\rm gate}s_i)\odot \bar m^v_i,
   \]
   followed by node-local vector mixing:
   `[u,w] = split(W_mix v_i)`, `||u||`, `u·w` feed an MLP giving
   `scalar_delta, vector_gate`; `s_i ← LN(s_i + scalar_delta)` and
   `v_i ← v_i + 0.1 tanh(vector_gate) ⊙ w`. All dot products are invariant;
   vector outputs are linear combinations of vector states and bond
   directions, preserving E(3) equivariance.

## 4. Proposal head and ballistic baseline

`EndpointHead(s,v)` produces two vector channels by:
`c = MLP(s) ∈ R^{2×48}`, `o = Σ_k c_k ⊙ (W_v v)` divided by
`sqrt(48)`. The proposal stage is
\[
\Delta q^0_i = h\,v_i + s_q\,\mathrm{center}(p^0_{q,i}),\qquad
v^0_i = v_i + s_v\,\mathrm{center}(p^0_{v,i}),
\]
where `s_q,s_v` are TRAIN-only RMS targets stored in the checkpoint
(`rms_targets`, also the output renormalization scales). The ballistic term
`h v` is explicit; both proposed corrections are mass-centered.

## 5. Spectral collective-context module (DSRT-C v2)

Implemented in `code/h1h2/spectral_collective.py`. It acts once between the
proposal head and the four refinement blocks.

### 5.1 Inputs and projections

- Scalar/vector states after the proposal blocks: `s_i ∈ R^{192}`,
  `v_i ∈ R^{48×3}`.
- `spectral_future` (B): phases use predicted endpoint `q^1=q+Δq^0` and
  velocity input uses `v^1=v^0`.
- `spectral_current` (C): phases and velocity input use current `q` and `v`.
- `off` (A): module absent.
- Frozen endpoints `q` in phase are periodic positions; the velocity is
  already mass-centered.

Projections:
\[
\tilde s_i = W_s s_i \in R^{16},\qquad
\tilde v_i = W_v v_i \in R^{8\times3},
\]
followed by scalar-conditioned velocity injection:
\[
\tilde v_i \leftarrow \tilde v_i +
\big(v_i^{\rm use}-\bar v^{\rm use}\big)\otimes g(\tilde s_i),
\]
where `g = Tanh(Linear_{16→16}(SiLU(Linear_{16→32}(\tilde s)))) ∈ R^8`.

### 5.2 Reciprocal modes and cutoff

For cell `A` (rows lattice vectors),
\[
B = 2\pi A^{-T},\qquad k_n = n B,\quad n\in\mathbb Z^3\setminus\{0\}.
\]
Grid search `n_p ∈ {-4,...,4}`, discard zero vectors, and select
\[
0 < \|k_n\| \le 2\,k_{\min},\qquad
k_{\min}=\min_{m\ne0}\|k_m\|,
\]
including complete `±` pairs, sorted deterministically by `(‖k‖, n)`.
`k_min` is the shortest nonzero reciprocal vector of the **current cell**;
the physical cutoff therefore scales inversely with cell size. Mode sets:
Water primitive (12.4172 Å cubic) **32 modes**; Quartz primitive (triclinic)
**18 modes**; at 2×2×2 the mode count stays 32/18 while physical `k_max`
halves (`SIZE_GENERALIZATION_AUDIT.md`). All modes are cached per cell
geometry; for eval batches with equal atom counts a batched path is used,
otherwise a mathematically identical per-graph loop runs.

### 5.3 Fourier aggregation and reconstruction

Mass weights per graph `w_i = m_i / Σ_j m_j`. For each selected mode `k`:
\[
A^s_k=\sum_i w_i \tilde s_i\cos(k\cdot q_i^{\rm use}),\qquad
B^s_k=\sum_i w_i \tilde s_i\sin(k\cdot q_i^{\rm use}),
\]
and similarly `A^v_k, B^v_k ∈ R^{8×3}`. Learned scalar radial filters
`f_s(|k|), f_v(|k|)` (two-layer MLP `1→16→1`, SiLU) multiply each mode.
Reconstruction at atom `i`:
\[
\hat s_i=\frac1K\sum_k f_s(k)\big(A^s_k\cos(k\cdot q_i^{\rm use})+B^s_k\sin(k\cdot q_i^{\rm use})\big),
\]
\[
\hat v_i=\frac1K\sum_k f_v(k)\big(A^v_k\cos(k\cdot q_i^{\rm use})+B^v_k\sin(k\cdot q_i^{\rm use})\big),
\]
where `K` is the number of selected modes. Fusion is residual:
\[
s_i\leftarrow s_i + W_s^{\rm out}\hat s_i,\qquad
v_i\leftarrow v_i + W_v^{\rm out}\hat v_i,
\]
with zero-initialized `W_s^{\rm out} ∈ R^{192×16}`, bias `0`, and
`W_v^{\rm out} ∈ R^{48×8}` (no bias). Thus a v1 checkpoint loaded into B/C
reproduces v1 exactly at initialization; B/C were then trained 50,000 updates.
Implementation uses the real cosine/sine basis (both signs included; hence
`cos`/`sin` over complete ± set), not a complex FFT; batch normalization is
per graph via mass weights and per-graph cells.

## 6. Future local relations and refinement

For B/C the local refinement relation is predicted-future geometry:
\[
d^1_{ij}=d^0_{ij}+\Delta q^0_i-\Delta q^0_j,\qquad
u^1_{ij}=(v^1_i-v^1_j)/v_{\rm scale},
\]
`R_{\rm future}=R(d^0,u^0,d^1,u^1)` with the same graph support as the
initial edges; current bond support is never discarded. The two refinement
blocks update `(s,v,e)` with `R_future` (and with the updated `s,v` after
collective context), then `EndpointHead` predicts correction
`(c_q,c_v)`:
\[
\Delta q = \Delta q^0 + s_q\,\mathrm{center}(c_q),\qquad
v^n = v^0 + s_v\,\mathrm{center}(c_v),\qquad q^n=q+\Delta q.
\]
For A (v1 core), the local predicted-future relation pipeline is identical
except there is no collective module. `spectral_current` C keeps the local
relation encoder in `predicted_future` mode; it changes only the phases and
velocities entering the spectral collective module. Hence B vs C isolates
the future-vs-current **spectral** collective conditioning, not the whole
future local-relation mechanism.

## 7. Symmetry and invariance properties

- **Translation invariance**: pair displacements use differences plus image
  shifts; `center` removes global translation of velocities; spectral
  phases change by a global phase that cancels between coefficients and
  reconstruction; tested to `1e-8`–`1e-12` in
  `code/h1h2/test_spectral_collective.py` and
  `code/test_physics_regressions.py`.
- **Rotation/reflection E(3) equivariance**: scalars use dot products and
  norms; vectors are linear combinations of coordinate vectors, bond
  directions and velocities; features are invariant under proper rotations
  and reflections of both positions, velocities and cell. Tested for rotation
  and reflection in `test_spectral_collective.py`.
- **Periodic-image invariance / smoothness**: phases use `cos/sin` of
  periodic positions, so moving an atom by a lattice vector leaves outputs
  unchanged; a continuous phase is smooth through boundary wrapping
  (`test_smooth_boundary_and_galilean`). Cell must be a valid periodic 3×3
  matrix; orthogonal and triclinic cells are supported.
- **Permutation equivariance**: graph operations are index-add scatter and
  symmetric pair MLPs; spectral aggregation sums over atoms and reconstructs
  per atom; tested under atom permutation.
- **Galilean invariance**: velocities are mass-centered before entering the
  model and in the spectral velocity gate; a uniform velocity shift leaves
  model residuals invariant in the module test.
- **Batch isolation**: graph-major batching mass-normalizes weights per graph
  and uses per-graph cells; unequal atom counts fall back to per-graph
  evaluation; isolation tested in `test_permutation_and_batch_isolation` and
  `audit_size_generalization.py` (`~1e-15` agreement with individual graphs).
- **Not claimed**: no force/energy conservation, no symplectic structure, no
  time-reversal equivariance, no size-invariance of the spectral cutoff.

## 8. Training objective, optimizer, and frozen schedule

- **Targets**: endpoint displacement `Δq*` and endpoint velocity change
  `Δv* = v(t+h) - v(t)` from official TrajCast transition datasets
  (Water 5 fs; Quartz 30 fs; 5,000 train / 1,250 VAL / 1,000 TEST endpoints
  from the official data cache).
- **Loss (`mass_weighted`)**:
  \[
  \ell(\Delta q,v)=\frac12\left[
  \left\|\frac{\sqrt m\odot(\Delta q-\Delta q^*)}{s_q^{m}}\right\|_{\rm RMS}^2+
  \left\|\frac{\sqrt m\odot(v-v^*)}{s_v^{m}}\right\|_{\rm RMS}^2\right],
  \]
  \[
  \mathcal L=\ell(\Delta q_{\rm final},v_{\rm final})
  +0.02\,\ell(\Delta q_{\rm proposal},v_{\rm proposal}),
  \]
  with `s_q^m, s_v^m` computed once from the complete TRAIN split only by the
  same `sqrt(m)` weighting (`normalization.mass_weighted.rms_targets`); no
  VAL/TEST information enters normalization. The model decoder and physical
  units are unchanged by the loss weighting.
- **Selection**: endpoint selection loss on the official VAL split (unweighted
  normalized endpoint error; no TEST selection). TEST is read once per
  checkpoint (`test_metrics.json`).
- **Optimizer/schedule**: AdamW with AMSGrad, weight decay 0, peak LR `1e-4`,
  warmup 2,000 steps, cosine decay to `1e-5`, gradient clip `10.0`, FP32,
  batch size 8, proposal weight `0.02`.
- **Checkpoints**: each system has frozen v1 base plus A (`off`), B
  (`spectral_future`), C (`spectral_current`) 50k-update continuations from
  the same v1 base (`runs/dsrt_c_v2_<system>_{A,B,C}_50k/best.pt`).
  Independent seeds: independent Water base seed **20261214** (250k optimizer steps from
  scratch, then A/B/C 50k continuations); independent Quartz base seed
  **20261213** (same recipe). Original Water seed `20261204`; original
  Quartz seed `20261208`. Selected epochs/test endpoints are in each run's
  `test_metrics.json`; independent Water endpoints: A `4.2514e-4/1.5042e-4`,
  B `4.1998e-4/1.4811e-4`, C `4.3203e-4/1.5239e-4` Å / Å/fs. Original
  Water: A `4.447e-4/1.580e-4`, B `4.259e-4/1.515e-4`,
  C `4.230e-4/1.504e-4`. Quartz original: A `2.0755e-3/1.367e-4`,
  B `2.0165e-3/1.303e-4`, C `2.0268e-3/1.311e-4`; independent Quartz:
  A `2.0716e-3/1.372e-4`, B `2.0081e-3/1.304e-4`, C `2.0101e-3/1.309e-4`.
- **Parameters** (per checkpoint, same for Water/Quartz):
  total `2,357,616` (A), `2,365,642` (B/C). Breakdown: element `22,848`,
  kinematics `37,632`, velocity embedding `5,712`, edge embedding `99,552`,
  proposal blocks `1,038,048`, refinement blocks `1,038,048`, proposal head
  `57,888`, correction head `57,888`, spectral collective `8,026`
  (`+0.34%` for B/C). The spectral module adds 16 scalar/8 vector collective
  channels and 32/18 modes (Water/Quartz primitive cells).

## 9. Rollout protocol (frozen `round6-com-v1`)

- Water: `5 fs` timestep, CSVR `50 fs` damping at `300 K`, remove linear
  momentum every step and angular momentum every 100 steps (mixed official
  `ZeroMomentum` module), `3N−6` thermostat DOF (neural protocol variant;
  Reference MD uses `3N−3`). Stored official VAL initial velocities.
- Quartz: `30 fs`, CSVR `75 fs`, linear momentum every step, **no** angular
  removal, `3N−3` DOF, Gaussian 300 K initial velocities generated once per
  VAL frame (seed 42) and shared across checkpoints.
- Order per step: model forward → decode physical positions/velocities →
  CSVR thermostat → momentum removal → periodic wrapping → neighbor rebuild.
- Analysis discards initial 20 ps (Water 4,000 frames at 5 fs; Quartz
  thermalization frames as configured) where applicable; full trajectories
  and failure events are preserved.

## 10. Reference MD and energy-analysis status (claim boundaries)

- **Water**: official flexible SPC parameters implemented with LAMMPS
  `units real`; corrected `timestep 0.5 fs` (old `0.0005` inputs are in
  `reference_md/bad_units/`, invalid). Corrected 10 ps NVT + 50 ps NVE
  reference matches the official O–O RDF (peak `2.729 Å/g 3.17` vs
  `2.728/3.18`, RMSE `0.028`), PE `-28.176 eV`, KE `7.331 eV`; H–O–H angle
  `107.7 ± 5.3°` vs official `109.9°` remains unresolved. Water reference is
  a matched candidate with the angle caveat.
- **Quartz**: `buck/coul/long 10 Å + PPPM` candidate BKS matches short Si–O
  structure reasonably (`1.575 Å`, RMSE `1.28`), but is **not** the exact
  official truncated-Coulomb scheme; `buck/coul/cut` is worse
  (`1.625 Å`, RMSE `2.48`). No exact official Quartz absolute energy claim.
- **Energy units**: Water LAMMPS kcal/mol divided by `23.060548` to eV;
  Quartz metal eV unchanged. NVT PE distributions and NVE drift are separate;
  NVE energy drift remains a limitation (Water B `+0.21/+0.12 eV/ps`,
  C `−0.35/−0.42`; original Quartz `+0.18/+0.11`, independent Quartz
  `−0.46/−0.47`).
- **Size generalization**: frozen zero-shot 2×2×2 tests (Water 1536, Quartz
  1296) are short (`1 ps`/`6 ps`) diagnostic tests, not long-time
  diffusion claims. The audit shows the relative reciprocal cutoff halves
  under cell doubling and mode count stays fixed; a size-matched 1536-atom
  Water reference gives `D = 0.225 ± 0.016 Å²/ps`, different from the
  corrected 192-atom reference (`0.1895 ± 0.0291 Å²/ps`), so 192-atom diffusion must not be
  compared directly to supercell dynamics.
- **Label contract (verified Round 9):** `displacements = q(t+h)-q(t)`;
  `update_velocities = absolute v(t+h)` (not a velocity increment); the
  model output `velocities` is the absolute endpoint velocity. See
  `SUPERCELL_EVALUATION_AUDIT.md` and `code/test_supercell_labels.py`.
- **Quartz RDF reference:** legacy `results/quartz_reference_rdf.json` is the
  official Quartz TEST snapshot ensemble RDF (verified exact); candidate
  PPPM-BKS MD control is separate (`results/quartz_reference_rdf_candidate_pppm.json`).
- **Determinism caveat**: repeated Water C VAL600 runs from the same
  initial state/seed/protocol show early floating-point differences
  (`~1e-4 Å` by 0.5 ps) and can diverge in long-time outcome (one 0.5 ns run
  has an H-transfer cascade starting at `309.5 ps`; a separate 2.5 ns
  restart remains exchange-free through 1.5 ns). Long-time rare-event
  outcomes should be reported per realization, not as a single deterministic
  event. This is a property of long chaotic rollouts under GPU FP32
  non-associativity and does not alter short-time protocol definitions.

## 11. Round 9: training-cell-fixed spectral operator (`spectral_fixed_physical`)

Frozen DSRT-C v2 uses a cutoff relative to the **current** cell,
`|k| <= 2 k_min(cell)`, and divides reconstruction by the current mode count
`K`. Under cell expansion this halves physical `k_max` and keeps `K` fixed
(Water 32, Quartz 18), violating periodic tiling consistency.

The independent candidate **`spectral_fixed_physical`** keeps all learned
parameters/layers from B/C and changes only the operator configuration:

\[
k_{m cut} = 2\,k_{\min}(	ext{training cell}),\quad
\hat s_i = rac{1}{K_{m train}}\sum_{k:|k|\le k_{m cut}} f_s(|k|) ig(A_k^s \cos(k\cdot r_i) + B_k^s \sin(k\cdot r_i)ig),
\]
and analogously for vectors. Mass-weighted Fourier aggregation is unchanged.
Explicit values written in `configs/spectral_fixed_physical.json`:

| | training cell (Å) | `k_min_train` (Å⁻¹) | `k_cut` (Å⁻¹) | `K_train` | 2×2×2 modes |
|---|---:|---:|---:|---:|---:|
| Water | 12.4172 cubic | 0.506007 | 1.012013 | 32 | 256 |
| Quartz | 14.7402 / 8.510258 / 16.2156, xy=-4.9134 | 0.387478 | 0.774956 | 18 | 142 |

Enumeration uses the safe target-cell integer bound
`|n_i| <= k_cut ||a_i|| / (2π)` (no fixed `max_index`; includes all reciprocal
vectors within the cutoff). Mode cache keys include operator and cutoff.

Properties:
- On the training cell, old/new operator outputs agree to `<1e-12` and the
  complete model endpoints on all 1000 official TEST frames are unchanged to
  `max |Δ| ~2e-7` (metrics identical to 6 significant digits).
- Under exact 2×2×2 periodic tiling, every training-cell reciprocal vector maps
  to an even supercell index (present in candidate), extra non-even modes have
  coefficients cancelling under tiling, and per-atom spectral residuals and
  full-model outputs match the primitive cell (`<1e-8` / `<1e-5` tests).
- The candidate preserves E(3) equivariance, translation invariance,
  periodicity, permutation equivariance and batch isolation.
- On independent equilibrated 2×2×2 cells: single-step RMSE is essentially
  unchanged; short rollouts remain stable; Water 50 ps shows improved RDF,
  kinetic partition, MSD magnitude and shared-k density/velocity correlations
  relative to original B; Quartz 100 ps is mixed (better Si–O RDF than B, but
  worse collective wavevector correlation and larger Si MSD). Candidate adds
  no parameters; memory peak is dominated by local graph; mode count rises
  32→256 / 18→142. It is retained as a scale-consistency candidate/mechanism
  result, not an automatic replacement of frozen B/C (`SPECTRAL_SCALE_VALIDATION.md`).

## 12. Round 10 collective-dynamics and scale-validation diagnostics

**Supercell 500 ps matched test.** The 1536-atom Water supercell was
equilibrated independently (500 ps Reference MD, Candidate flexible-SPC) and
used with one fixed initial state, Water `round6-com-v1` protocol (5 fs,
50 fs CSVR, linear momentum removal every step, angular every 100 steps,
seed 42) and frozen `best.pt` checkpoints for A (collective off), orig_B
(relative cutoff) and fixed_B (`spectral_fixed_physical`). No retraining or
new layer was used. Diffusion uses the length-matched 1536-atom Reference MD
(`D = 0.226 ± 0.016 Å²/ps`, five 100 ps blocks fitted over 10–90 ps), not the
192-atom diffusion value. RDF, molecular translation/rotation/internal
kinetic partition, oxygen MSD/block diffusion, molecular-COM VACF, topology
exchange events, shared-k collective correlations, mode counts, residual
strength, memory and timing are reported.

**Collective correlation definitions.** For species density
\(\rho_k(t)=\sum_j e^{ik\cdot r_j(t)}\) (Water O, Quartz Si), the connected
intermediate scattering function is

\[
F_{\rm conn}(k,\tau)=\frac{\operatorname{Re}\langle \delta\rho_k(t+\tau)
\delta\rho_k^*(t)\rangle}{\langle|\delta\rho_k|^2\rangle},
\qquad \delta\rho_k=\rho_k-\langle\rho_k\rangle .
\]

The static connected structure factor, full structure factor and coherent
static background fraction are saved per shell; Quartz uses the connected
definition because the crystal static density background is explicitly
reported. Velocity currents \(J_k(t)=\sum_j v_j e^{ik\cdot r_j}\) are split
into longitudinal \(J_\parallel\) and transverse \(J_\perp\) components;
`CL` and `CT` are their normalized correlations. Shell averages include all
symmetry-related reciprocal directions, not one representative vector. The
dynamic density spectrum is the normalized Hann-windowed FFT of
\(\delta\rho_k(t)\) and is not interpreted as a phonon mode decomposition.
Equal-length non-overlapping Reference MD windows provide natural finite-
window fluctuation; within-trajectory time blocks provide block uncertainty
and are not independent training or simulation replicates.

**Training-seed sensitivity.** Original and independent Water B checkpoints
at preselected stages (epochs 20/40/60, selected best from VAL, and last)
were evaluated on the official VAL split for single-step errors, per-species
errors, molecular translation/rotation/internal velocity decomposition,
predicted kinetic-energy biases, proposal/refinement gains and spectral
residual strength. Matched 50 ps NVT trajectories from VAL frame 0 were
analysed for kinetic partition, RDF, MSD/block diffusion and molecular-COM
VACF. No checkpoint was selected using TEST or formal long-run outcomes.

**Local relation ablation.** The historical `predicted_future` vs
`current_only` pair is parameter-matched (2,357,616) at 250k updates with
identical data, loss, optimizer, seed and VAL-only selection, differing only
in `relation_conditioning`; this is reused as the local relation-design
ablation. Round-10 A/B/C test only the spectral collective module on top of
that local design.

**Cost accounting.** Fixed physical cutoff has explicit training-cell values
(Water 1.012013 Å⁻¹, K_train 32; Quartz 0.774956 Å⁻¹, K_train 18). The
reciprocal set for a target cell uses safe bounds
`|n_i| <= cutoff ||a_i||/(2π)`; modes grow 32→256 (Water 2×2×2) and 18→142
(Quartz). Phase and aggregation work scales as O(NK) / O(NKC), not linearly
in N when the physical cutoff is fixed; constant parameter count or two-size
timings are not presented as a linear-scaling proof.
