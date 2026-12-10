# Mechanism analysis — dynamic relation conditioning

## Question

DSRT first proposes a candidate endpoint and then refines it using a relation
computed from the proposed future state. Does that future relation improve the
learned propagation operator, or is the gain simply the extra refinement
capacity?

The parameter-matched Current-Only control isolates this: both models keep the
proposal head, correction head, all four blocks, persistent edge states,
proposal residuals and proposal supervision. Only the refinement condition
changes:

```python
# Full
future = self.relations(d0, u0, d1, u1)
# Current-Only
future = self.relations(d0, u0, d0, u0)
```

## Proposal-to-final behaviour (Full 6 Å mass, official TEST)

| metric | proposal | final | relative improvement |
|---|---:|---:|---:|
| position RMSE (Å) | 1.9577e-3 | 4.5063e-4 | 77.0% |
| velocity RMSE (Å/fs) | 6.9683e-4 | 1.6022e-4 | 77.0% |
| mass-weighted position RMSE | 2.1001e-3 | 4.9521e-4 | 76.4% |
| mass-weighted velocity RMSE | 7.6176e-4 | 1.7753e-4 | 76.7% |

The refinement stage is not a marginal correction: it removes ~77% of the
proposal error. The key question is how much of that removal depends on the
future relation versus the refinement blocks' access to the current graph and
the proposal residual.

## What to measure in the matched control

- Proposal and final position/velocity RMSE, ordinary and mass-weighted.
- Species-resolved final errors.
- Molecular COM displacement/velocity errors.
- Motion-resolved kinetic-energy errors on predicted geometry.
- The proposal→final improvement ratio. A control that improves similarly
  without future relations would show that the gain is refinement capacity,
  not dynamic conditioning.
- 0.5 ns NVT at VAL frame 0/seed 42 and VAL frame 600/seed 43, with identical
  initial states and thermostat seeds for Full and Current-Only.
- Long-time stability and diffusion, if both remain physical.

## Matched control result

The Current-Only control finished with the same budget, seed, data and
selection rule. Endpoint results:

| metric | Full | Current-Only | control / full |
|---|---:|---:|---:|
| final position RMSE (Å) | 4.5063e-4 | 4.7236e-4 | 1.048 |
| final velocity RMSE (Å/fs) | 1.6022e-4 | 1.7678e-4 | 1.103 |
| proposal position RMSE (Å) | 1.9577e-3 | 1.8413e-3 | 0.940 |
| proposal velocity RMSE (Å/fs) | 6.9683e-4 | 6.2678e-4 | 0.900 |
| proposal→final position gain | 77.0% | 74.4% | — |
| proposal→final velocity gain | 77.0% | 71.8% | — |
| COM d RMSE (Å) | 7.092e-5 | 7.562e-5 | 1.066 |
| COM v RMSE (Å/fs) | 2.679e-5 | 2.804e-5 | 1.047 |
| motion total-KE RMSE (eV) | 0.007886 | 0.008513 | 1.080 |

Long-time physical behavior (100 ps NVT and two 0.5 ns states):

| quantity | Full | Current-Only |
|---|---:|---:|
| 100 ps O–O RDF RMSE | 0.0444 | 0.0720 |
| 100 ps O D 2–8 ps | 0.1371 | 0.0919 |
| 0.5 ns val0 O–O RDF RMSE | 0.0328 | 0.0508 |
| 0.5 ns val0 O D 50–400 ps | 0.1567 | 0.0924 |
| 0.5 ns val600 O–O RDF RMSE | 0.0326 | 0.0541 |
| 0.5 ns val600 O D 50–400 ps | 0.1481 | 0.0944 |

The control's proposal is slightly better, but its final endpoint is worse and
its refinement gain is smaller. The long-time consequences are larger:
removing the future relation worsens O–O RDF by ~55–66%, reduces D by ~41%
at val0 and ~36% at val600, and increases the internal-mode/translation
imbalance. The effect is
reproduced at 100 ps and at 0.5 ns on two independent initial states.

## Interpretation

- Dynamic future-relation conditioning is **not** needed for the one-step
  proposal; the control proposal is better. It is needed for the refinement to
  learn a physically faithful long-time propagator.
- The mechanism claim should therefore be stated at the level of the
  refinement stage and long-time physical behavior, not as a universal
  endpoint-accuracy improvement.
- The Full model remains under-diffusive relative to reference MD, but removing
  dynamic conditioning moves it substantially farther away.
