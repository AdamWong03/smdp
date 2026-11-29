# GO / NO-GO decision: R3 momentum-transport candidate

## Decision

**NO-GO.**

Do not implement relation-conditioned antisymmetric edge momentum exchange,
do not run the head-fitting stage, do not run the 25k-update pilot, and do not
launch formal training. No model code was changed.

## Why

The mechanism gate contradicts the momentum-transport hypothesis:

1. **No local attenuation or amplification.** For the original R3-Opt water
   checkpoint, the controlled 5 fs response to translation/rotation/internal
   velocity perturbations has gain 0.9996–1.0001 with block standard deviation
   ≤0.0003. The response is linear from 2% to 5% (gain ratio 1.000; response
   ratio 2.50). Transfer errors into the other motion subspaces are
   ≤0.12%.
2. **No material response-vector error.** Full response-vector error is
   0.0074 (translation), 0.0143 (rotation), and 0.0153 (internal) for R3
   original. Removing the ballistic persistence term leaves a small absolute
   non-ballistic response (translation 2.3×10⁻⁵ Å/fs, rotation 1.4×10⁻⁴,
   internal 9.1×10⁻⁴); the corresponding relative deviations are 17%, 5%, and
   0.7%, with no systematic sign.
3. **Position errors dominate the early failure.** At 5 ps from `val_04`
   frame 0, full neural internal KE reaches 4.29 eV (reference 2.40). Keeping
   neural positions but replacing velocities with reference successors still
   heats (internal 3.03); replacing positions with reference successors while
   keeping neural velocities restores the partition (internal 2.11,
   translation 2.24, rotation 1.97). At 1 ps no arm shows the later internal-heating collapse, while position
   RMSE is already ~0.8 Å.
4. **One-step kinetic error is not a sufficient diagnostic.** The published
   TrajCast checkpoint has larger local response errors (rotation 0.039,
   internal 0.173) and a much larger one-step internal KE error (0.264 eV),
   yet its long-time NVT behavior is good. The R3 local response is closer to
   reference than TrajCast's, so a missing local exchange is not the
   distinguishing defect.

The supervisor's stop condition is met: the diagnosis contradicts the
hypothesis and indicates that position/geometry accumulation dominates. No
alternative architecture is proposed in this round.

## What was executed

- Exact R3-Opt implementation audit, including proposal/refinement heads,
  persistent edges, node-wise velocity corrections, COM projection,
  weighted-degree normalization, reverse periodic edges, and CMIS comparison.
- Reference-engine verification for water SPC/Fw and quartz BKS.
- Gate A: 64 validation states, motion-resolved cross/quadratic/direct kinetic
  error decomposition.
- Gate B: 64 states × 3 motion subspaces × 2 amplitudes × plus/minus, with
  genuine LAMMPS 5 fs successors and four frozen models.
- Gate C: 1 ps mixed-state counterfactual rollouts on two starts, plus a 5 ps
  extension for the original R3 checkpoint to locate the failure onset.

## What was not executed

- No antisymmetric edge-momentum implementation.
- No head-fitting or joint fine-tuning.
- No 25k-update pilot, no equal-budget control.
- No 20 ps NVE / 100 ps NVT candidate screens.
- No 100 ps NVE / 2.5 ns NVT production.
- No formal 250k training.
- No Quartz generalization run.

These are intentionally skipped because the mechanism gate failed before the
authorized architecture modification. Running a pilot would test a mechanism
the frozen-model evidence does not support.

## Operational criteria status

The pilot criteria (≥50% reduction in aggregate relative kinetic-partition
error, recovery of translation/rotation without internal overheating, no worse
NVE drift, no RDF/VDOS deterioration, no numerical failure) were not evaluated
because no candidate was trained. They are not claimed as met.

## Preserved references

- Original R3-Opt water checkpoint remains the development reference.
- Mass-weighted Quartz `best.pt` remains the strongest current Quartz physical
  candidate.
- All historical checkpoints, configurations, trajectories, and negative
  results are preserved.

## Next decision

The evidence points to position/geometry accumulation and long-time stability,
not the local velocity readout. A future round should test that limitation
directly before introducing a new architecture. This document does not authorize
or design that future round.

## Provenance

- `MOMENTUM_TRANSPORT_DIAGNOSIS.md`: full tables and interpretation.
- `intervention_results.json`: compact machine-readable evidence.
- `diagnosis/`: per-state and per-model gate outputs, reference verification,
  implementation audit, thermal scale, and timing.
- `IMPLEMENTATION_DIFF.md`: proof that model code is unchanged and diagnostic
  additions are isolated.
