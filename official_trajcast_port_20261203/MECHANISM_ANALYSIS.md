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

## Current evidence and status

- Full proposal→final improvement is large (77%).
- Current-Only training is in progress with the matched recipe; no result is
  claimed yet.
- The previous self-generated Water pilot (different data/seed) found nearly
  identical endpoint accuracy for Full and Current-Only; that is a useful
  caution against assuming the future relation is necessary for endpoint
  accuracy, but it is not the official-data control.
- The official control's endpoint, proposal/final, COM, motion and paired NVT
  results will be appended here and in `CURRENT_ONLY_CONTROL.md`.

## Interpretation rule

If Current-Only matches Full endpoint accuracy and physical behavior, the
future relation is not the source of the gain; the contribution is the
proposal/refinement computation itself. If Full is better, the improvement
must be shown in proposal→final, species/motion components, and long-time
behavior, not only aggregate RMSE.
