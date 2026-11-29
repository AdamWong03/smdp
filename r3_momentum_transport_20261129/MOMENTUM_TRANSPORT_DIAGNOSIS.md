# R3-Opt momentum-transport diagnosis

Date: 2026-11-29  
Status: **NO-GO for antisymmetric edge momentum exchange**  
Scope: frozen-model mechanism gate A/B/C, followed by the authorized GO/NO-GO
decision. No architecture change, fine-tuning, or physical production run was
launched.

## 1. Question

Does the R3-Opt water failure arise from a material local/collective momentum
transport defect in the node-wise velocity readout and global COM projection,
such that replacing those updates with antisymmetric edge momentum exchanges
would be justified?

The evidence below says no. The R3 propagator's 5 fs momentum response is close
to the reference response, while position/geometry replacement is what restores
the kinetic partition in short mixed rollouts.

## 2. Frozen models and reference engine

| model | checkpoint | SHA-256 |
|---|---|---|
| R3-Opt original water | `.../water5_20261103_r3_opt/best.pt` | `4a885a5f1b8a5acf316fe4bfae2c5db9b3b63402f8ae00738fa7e1de4488521b` |
| mass-weighted water `best.pt` | `.../r3_opt_mass_20261127/water5/best.pt` | `c79e711648f2552b60bd34b6d7c1fa641312b67578085774b71bbb39b8e1a7c5` |
| mass-weighted water `best_energy.pt` | `.../r3_opt_mass_20261127/water5/best_energy.pt` | `48093cec58f484086b8f1a248b1937cca32fee001e06bb68921fcb7cb0951774` |
| published TrajCast water | `reference/trajcast_published_water/published_checkpoint.pt` | `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea` |

The published TrajCast checkpoint is the official IBM water 5 fs model already
used for the measured 2.5 ns reference run. It was not retrained.

The reference MD engine was verified against the stored raw NVE trajectory:

- Water SPC/Fw, `val_04`: 5 fs continuation from frames 0, 1000, 20000 gave
  maximum coordinate error ≤1.27×10⁻⁴ Å and velocity error ≤1.76×10⁻⁵ Å/fs;
  potential/force checks passed.
- Quartz BKS, `val_07`: 30 fs continuation from the same frames gave maximum
  coordinate error ≤6.92×10⁻⁵ Å and velocity error ≤4.68×10⁻⁶ Å/fs;
  potential/force checks passed.

All perturbation successors in gate B are genuine LAMMPS NVE continuations from
the perturbed state, not reused unperturbed labels.

TRAIN-derived thermal velocity scale (mass-weighted):

\[
v_{\rm rms}=\sqrt{\frac{\sum_i m_i |v_i|^2}{\sum_i m_i}}
= 0.0109667\ \text{Å/fs}.
\]

The 2% and 5% perturbation amplitudes are therefore 2.19×10⁻⁴ and
5.48×10⁻⁴ Å/fs.

## 3. Exact R3-Opt implementation audit

The audited model is the preserved `geometry_gated` R3-Opt architecture:
192 scalar / 48 vector / 96 edge / 16 radial channels, cutoff 4.5 Å, two
proposal and two refinement blocks, 2,357,616 parameters.

Relevant path:

- `RelationalTransition.forward` normalizes edges to `[sender, receiver]`,
  builds `d0 = q[src]-q[dst]+shift`, `u0 = (vrel[src]-vrel[dst])/vscale`, and
  encodes current relations.
- Proposal blocks update the persistent edge state `e` and node state `(s,v)`.
  Each `GatedGeometryRelationalBlock` produces a scalar message and five vector
  coefficient sets; the vector message is
  `mv = Σ_k c_k direction_k + c_4 sender_mix(v_src)`. It is aggregated with
  smooth cutoff weights and divided by the receiver weighted degree
  `degree = Σ weight`. A scalar gate bounds the vector update; a second local
  vector mixing term is scaled by 0.1 and `tanh`.
- `proposal_head` (`EndpointHead`) predicts two vectors from `(s,v)`:
  `dq0 = h·v + rms_q·center(proposal_q)` and
  `v0 = v + rms_v·center(proposal_v)`. `center` is the per-graph mass-weighted
  COM projection.
- The predicted candidate geometry `d1 = d0 + dq0[src]-dq0[dst]` and
  `u1 = (v0[src]-v0[dst])/vscale` condition the refinement relation encoding.
- Refinement blocks update `(s,v,e)` again; `correction_head` predicts an
  additional position and velocity residual:
  `dq = dq0 + rms_q·center(correction_q)`,
  `vn = v0 + rms_v·center(correction_v)`.
- There is no separate edge impulse head and no explicit antisymmetric pair
  exchange. Momentum conservation is imposed only through the final COM
  projection of the two endpoint heads.

Reverse-edge correspondence was checked on a real water graph (7,270 directed
edges): every edge has an exact reverse periodic image, with zero residual in
`d0 + d0_reverse` and the correct translation sign. The model output preserves
total linear momentum to 4×10⁻⁷ (input COM momentum 3.4×10⁻⁷; output
3.9×10⁻⁷), and is finite.

### CMIS distinction

The archived CMIS implementation is **Coupled Modal Impulse Segments**, a
standalone architecture with 4 latent modes, mode embeddings, `ModeCoupling`,
a `PairModeStep`, analytic oscillatory impulse integrals, an initial and a
midpoint geometry query, and a separate phase-space encoder/decoder. Its
`PairModeStep` does contain an antisymmetric pair-impulse construction.

The authorized candidate would not reproduce CMIS: it would retain the R3
scalar/vector/edge states, relation encoding, proposal/refinement structure,
position parameterization, and endpoint supervision, replacing only the
node-wise momentum corrections with local edge exchanges. It would have no
latent modes, no analytic temporal primitives, no midpoint graph rebuild, and
no separate encoder. The only shared concept would be antisymmetric pair
impulse, which the supervisor explicitly authorized. Because the gate is
NO-GO, this candidate was not implemented.

## 4. Gate A: same-state motion-resolved kinetic error

64 central validation states from `val_04`, distributed over eight temporal
blocks (eight states per block), with the genuine 5 fs successor. The
mass-weighted translation/rotation/internal projectors were evaluated at the
reference successor geometry. Cross and quadratic terms use

\[
\Delta K_g = \underbrace{\langle P_g w_{\rm ref},P_g \Delta w\rangle}_{\rm cross}
+ \underbrace{\tfrac12\|P_g \Delta w\|^2}_{\rm quadratic}.
\]

Block means over the eight blocks (eV); direct is the net mode-KE error. The
cross+quadratic identity closed to ≤1.1×10⁻¹⁵ eV.

| model | mode | cross | quadratic | direct (block std) |
|---|---|---:|---:|---:|
| R3 original | translation | +0.000248 | +0.000487 | +0.000735 (0.00208) |
| R3 original | rotation | −0.002954 | +0.001340 | −0.001614 (0.00249) |
| R3 original | internal | −0.001184 | +0.000563 | −0.000621 (0.00160) |
| MW `best` | translation | −0.000660 | +0.000142 | −0.000519 (0.00089) |
| MW `best` | rotation | −0.001513 | +0.001364 | −0.000150 (0.00268) |
| MW `best` | internal | −0.000533 | +0.000561 | +0.000029 (0.00184) |
| MW `best_energy` | translation | +0.001515 | +0.000149 | +0.001665 (0.00097) |
| MW `best_energy` | rotation | +0.000699 | +0.001436 | +0.002135 (0.00255) |
| MW `best_energy` | internal | +0.001238 | +0.000594 | +0.001831 (0.00179) |
| TrajCast | translation | +0.001711 | +0.000092 | +0.001803 (0.00042) |
| TrajCast | rotation | −0.013537 | +0.000922 | −0.012615 (0.00301) |
| TrajCast | internal | +0.056117 | +0.207591 | +0.263709 (0.03529) |

Endpoint position RMSE was 0.000656 Å (R3 original), 0.000666 Å (MW `best`),
0.000683 Å (MW `best_energy`), and 0.007526 Å (TrajCast). Geometry-dependent
projector shifts were negligible for the R3 models (≤2×10⁻⁵ eV) and small for
TrajCast rotation/internal (≤7.3×10⁻⁴ eV).

Gate A does not show a systematic suppression of collective motion. The R3
signs are mixed and the block uncertainties are comparable to the means. The
published TrajCast checkpoint has a much larger one-step internal error yet is
the model with good long-time NVT behavior, so one-step kinetic error alone is
not a sufficient failure diagnostic.

## 5. Gate B: controlled momentum-response intervention

64 central states across the same eight blocks. For each state and mode, a
random mass-weighted direction was generated, projected to the requested
motion subspace, made zero-total-momentum, and normalized to unit
mass-weighted RMS. The plus/minus perturbation pair used the same direction;
2% and 5% amplitudes were tested. Genuine SPC/Fw 5 fs successors were generated
for every perturbed state. Model successors were generated from the same
perturbed initial state.

The table below is the 5% amplitude; the 2% results are the same within
numerical precision. `gain` is the model/reference ratio of the response along
the original perturbation direction. `full error` is
`||w_model-w_ref||/||w_ref||`. `deviation error` removes the ballistic
persistence term and compares only the force-induced velocity change.
`transfer L1` is the sum of absolute model-minus-reference response fractions
in the three motion subspaces.

| model | perturbation | gain (block std) | full error | deviation error | transfer L1 |
|---|---|---:|---:|---:|---:|
| R3 original | translation | 1.0001 (0.0001) | 0.0074 | 0.171 | 0.0002 |
| R3 original | rotation | 0.9998 (0.0001) | 0.0143 | 0.050 | 0.0008 |
| R3 original | internal | 0.9996 (0.0003) | 0.0153 | 0.0073 | 0.0012 |
| MW `best` | translation | 0.9999 (0.0001) | 0.0053 | 0.124 | 0.0002 |
| MW `best` | rotation | 0.9999 (0.0002) | 0.0126 | 0.044 | 0.0002 |
| MW `best` | internal | 1.0001 (0.0004) | 0.0130 | 0.0062 | 0.0003 |
| MW `best_energy` | translation | 1.0004 (0.0001) | 0.0055 | 0.126 | 0.0002 |
| MW `best_energy` | rotation | 1.0000 (0.0002) | 0.0129 | 0.046 | 0.0002 |
| MW `best_energy` | internal | 1.0001 (0.0004) | 0.0134 | 0.0064 | 0.0004 |
| TrajCast | translation | 1.0002 (0.0001) | 0.0062 | 0.142 | 0.0027 |
| TrajCast | rotation | 0.9933 (0.0006) | 0.0387 | 0.136 | 0.0086 |
| TrajCast | internal | 1.1229 (0.0102) | 0.1730 | 0.082 | 0.0056 |

Amplitude dependence is linear for all models: gain ratio 5%/2% is 1.0000 and
response ratio is 2.50. There is no measurable saturation or threshold.

The R3 models have no systematic attenuation or amplification, and their
transfer into the other motion subspaces differs from reference by at most
0.1% (R3 original internal 0.12%, rotation 0.08%). The published TrajCast model
has larger response errors (rotation 0.039, internal 0.173) but good long-time
NVT behavior. The local 5 fs momentum-response test therefore does not support
a material R3 momentum-transport defect.

## 6. Gate C: short counterfactual rollouts

Two validation starts, `val_04` frames 0 and 20000. Arms:

- full neural propagation;
- neural positions + reference successor velocities;
- reference successor positions + neural velocities.

For mixed arms, the reference successor is queried from the arm's own current
state. These are interventions, not equilibrium trajectories. Reference
partitions below are from the stored genuine NVE trajectory at the matching
time.

Start 0, 1 ps (200 × 5 fs):

| arm | T (K) | translation | rotation | internal | position RMSE (Å) |
|---|---:|---:|---:|---:|---:|
| reference | 290.3 | 2.975 | 1.800 | 2.393 | 0 |
| full neural | 254.5 | 1.809 | 2.138 | 2.336 | 0.798 |
| neural q + reference v | 267.2 | 2.315 | 2.198 | 2.085 | 0.489 |
| reference q + neural v | 275.5 | 2.228 | 2.539 | 2.036 | 0.760 |

At 1 ps no arm shows the later internal-heating collapse; translation is
lower than the single 1 ps reference point, but rotation and internal motion
remain of the same order. Position error is already ~0.8 Å.

Start 0, 5 ps (1000 × 5 fs):

| arm | T (K) | translation | rotation | internal | position RMSE (Å) |
|---|---:|---:|---:|---:|---:|
| reference | 276.1 | 2.267 | 2.144 | 2.404 | 0 |
| full neural | 325.9 | 2.067 | 1.688 | 4.292 | 1.208 |
| neural q + reference v | 300.0 | 2.051 | 2.322 | 3.032 | 1.373 |
| reference q + neural v | 255.9 | 2.244 | 1.966 | 2.107 | 1.072 |

The failure appears between 1 and 5 ps. Replacing the velocity with the
reference velocity while keeping neural positions reduces the internal heating
(4.292 → 3.032) but does not restore the reference partition. Replacing the
position with the reference successor while keeping neural velocities restores
the partition (internal 2.107, translation 2.244, rotation 1.966). Position
replacement is the dominant repair; velocity replacement alone is insufficient.

Start 20000, 5 ps: the full neural partition is still close to reference
(translation 2.244, rotation 2.104, internal 2.201 vs reference 1.891/2.597/
2.185), although position error is 1.789 Å. The onset is start-dependent. This
does not weaken the start-0 intervention result; it reinforces that the failure
is a trajectory/geometry accumulation phenomenon rather than a fixed local
momentum-transport bias.

## 7. Interpretation

1. The R3 velocity readout is locally accurate. At 5 fs, the response to
   physically valid translation/rotation/internal perturbations has the same
   gain as the reference, no systematic attenuation/amplification, and
   transfer errors below 0.12%. The non-ballistic deviation error is small in
   absolute terms (translation 17% of a 2.3×10⁻⁵ Å/fs response; rotation 5%;
   internal 0.7%).
2. One-step kinetic error is not a sufficient failure diagnostic. The published
   TrajCast checkpoint has larger local response errors and a much larger
   one-step internal KE error, yet its long-time NVT behavior is good.
3. The early failure is dominated by position/geometry accumulation. At 5 ps,
   reference-position/neural-velocity rollouts retain the reference partition;
   neural-position/reference-velocity rollouts do not. Position error reaches
   1.2–1.8 Å while the local momentum response is still accurate.
4. The proposed antisymmetric edge momentum exchange targets a mechanism that
   the frozen-model evidence does not identify as the limiting defect. It is
   not implemented.

## 8. Decision

**NO-GO.** Do not implement the antisymmetric edge momentum exchange, do not
run the head-fitting stage, do not run the 25k-update pilot, and do not launch
formal training. The original R3-Opt remains the water development reference.
The mass-weighted Quartz `best.pt` remains the strongest current Quartz
candidate.

The next methodological decision should target the position/geometry
accumulation observed in the mixed rollouts (or a longer-time stability
mechanism), not the local velocity readout. No alternative architecture is
invented in this round.

## 9. Caveats

- Water has one validation trajectory (`val_04`). The eight "blocks" are
  temporal blocks of that trajectory, not independent trajectories. Block
  uncertainty is reported as temporal block variability, not experimental
  replication.
- The perturbation amplitudes are small (2%/5% of TRAIN thermal RMS) by design;
  larger perturbations were not tested after the gate failed.
- Gate C is a short intervention, not equilibrium or transport measurement.
  The 5 ps extension was used only to locate the failure onset after the 1 ps
  screen showed none.
- The published TrajCast checkpoint is used as a diagnostic reference, not as a
  retrained baseline. Its native protocol was not claimed.
- The original R3 checkpoint is the water development reference; the negative
  result is not converted into a new method claim.

## 10. Provenance

- `diagnosis/gate_a_results.json`: per-state A data.
- `diagnosis/gate_b_reference.npz` and `.json`: perturbed reference states and
  generator metadata.
- `diagnosis/gate_b_*.json`: per-model B responses.
- `diagnosis/gate_c_results.json`: 1 ps C rollouts.
- `diagnosis/gate_c_5ps_r3.json`: 5 ps C extension for R3 original.
- `diagnosis/reference_integrator_water.json` and
  `reference_integrator_quartz.json`: reference-engine verification.
- `diagnosis/implementation_audit.json`: reverse-edge and momentum checks.
- `diagnosis/thermal_velocity.json`: TRAIN thermal velocity scale.
- `intervention_results.json`: compact combined evidence.
