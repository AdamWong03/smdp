# Research decision — official TrajCast Water port

Status: complete. The decision rule was fixed before the TEST read; the result
and decision are recorded below.

## Pre-registered comparison

Primary baseline: published TrajCast Water 5 fs checkpoint on the official TEST
split (`disp RMSE 1.0033e-4 Å`, `vel RMSE 5.0445e-5 Å/fs`).

Primary candidate: Lightweight DSRT, 2,357,616 parameters, 4.5 Å graph,
official TRAIN/VAL, selected only on VAL endpoint loss, one frozen TEST read.

Decision criteria:

1. **Prediction:** DSRT TEST displacement/velocity RMSE relative to the
   published checkpoint. A result within ~2× would justify calling the
   lightweight architecture competitive at this scale; substantially worse
   means it is not.
2. **Physical NVT:** same official Forecast protocol (300 K, Tdamp 50 fs,
   6 DOF, same start). Compare temperature, kinetic partition, RDF, VDOS.
   Numerical completion alone is not success.
3. **NVE:** reported as a bounded screen, not a gate. The published checkpoint
   itself heats in 10 ps NVE, so NVE failure cannot by itself distinguish the
   architectures.
4. **Cost:** matched model-only forward and graph-rebuild timing, with the
   cutoff difference (6 Å published vs 4.5 Å DSRT) stated.
5. **Data:** only official-data numbers enter the primary comparison.
   Historical self-generated-data numbers remain evidence with the documented
   temperature/geometry confounds.

## Decision

**NO-GO for claiming the Lightweight DSRT as a competitive propagator on the
official TrajCast Water 5 fs environment.**

Evidence:

1. **Prediction:** frozen TEST position RMSE `7.035e-4 Å` and velocity RMSE
   `2.507e-4 Å/fs`, versus `1.003e-4 Å` and `5.045e-5 Å/fs` for the published
   checkpoint — 7.0× and 5.0× worse. H dominates the error (H position RMSE
   `8.57e-4 Å`, O `1.22e-4 Å`). The mass-weighted training objective is a
   plausible contributor to the H/O imbalance, but the run does not isolate it.
2. **NVT:** stable at 300 K in two matched seeds; RDF is closer to the official
   snapshot ensemble than the published checkpoint's NVT RDF in both seeds
   (two-seed O–O RMSE `0.030` vs `0.046`). Kinetic partition is slightly worse
   for rotation/internal; VDOS is indistinguishable.
3. **NVE:** DSRT cools to ~231 K by 10 ps and over-structures the RDF; the
   published checkpoint heats to ~353 K. Both are invalid, but DSRT's
   dissipation is a genuine physical failure, not just a missing thermostat.
4. **Cost:** model-only forward is 7.7× faster and uses 19× less peak memory,
   but full-step rollout is only ~1.1× faster because neighbor-list rebuilding
   dominates at 192 atoms.

The port itself is successful: the official environment reproduces the
published checkpoint exactly, the DSRT trainer runs unchanged on the official
AtomicGraph/cache, and the same official Forecast engine can drive both models.
The negative result is about the architecture's accuracy and energy behavior,
not about the environment or the port.

## Claim boundary

- Report the NVT structural result as a two-seed, 10 ps, 192-atom screen, not
  as converged physical superiority.
- Do not report DSRT as competitive on endpoint accuracy.
- Do not claim NVE success for either model.
- Historical self-generated-data numbers remain evidence only; they are not
  mixed into the official comparison.
- The published checkpoint is the external baseline; architecture, training
  cost, inference cost and physical accuracy are reported separately.

## Deferred work

- **Current-Only ablation:** not run. The prerequisite in the directive was a
  well-performing primary model; it is not met.
- **Genuine-midpoint dynamic DSRT:** deferred because the official release has
  no genuine 2.5 fs intermediate states. No midpoint labels were synthesized.
- **Bounded V2 / new stability modules / GLR/GLE / external energy
  corrections:** not introduced.
- A future attempt would need a materially different optimization or
  architecture justification and a new authorization; this run does not
  provide one.
