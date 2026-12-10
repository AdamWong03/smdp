# Lightweight DSRT — research objective and current understanding

## Central question

Can dynamically conditioned atomic relations enable efficient, geometrically
equivariant, and physically faithful direct molecular dynamics propagation?

DSRT predicts a finite-time endpoint (displacement and updated velocity) from
the current atomic graph. The refinement stage is conditioned on a candidate
future relation computed from a proposal endpoint. The lightweight equivariant
representation uses scalars, vectors, directional projections, persistent edge
states and gated messages, avoiding expensive high-order tensor products.

## What the current evidence establishes

- A 2.36M-parameter DSRT with a 6 Å graph propagates liquid water for 2.5 ns
  under a 50 fs CSVR thermostat without the late translation explosion of the
  4.5 Å model or the 100 ps structural collapse of the 6 Å unweighted model.
- The long-time trajectory reproduces the reference O–O RDF (RMSE 0.040),
  H/O VDOS overlaps 0.967/0.981, and a stable kinetic-energy partition.
- The model is under-diffusive by ~30–40% relative to reference MD
  (0.1285 ± 0.0189 Å²/ps vs source 0.1845–0.2175).
- A persistent internal-mode kinetic-energy excess of ~0.25 eV remains, with
  translation/rotation low by ~0.12–0.14 eV; total KE matches the reference.
- Endpoint accuracy is 4.5×/3.2× behind the published TrajCast checkpoint, but
  model-forward cost is ~16× lower natively and ~2.7× lower at matched FP64,
  with ~10× lower peak memory.
- The published diffusion discrepancy was an MSD-normalization error, not a
  thermostat difference. Corrected 3D diffusion for the published checkpoint
  is 0.203–0.251 Å²/ps, bracketing the source MD/TC range.

## Current methodological interpretation

The remaining Water errors are not independent module failures. They are
consistent with a learned propagation map that slightly over-populates
internal modes and underestimates collective molecular translation. The
proposal–refinement structure and the predicted-future relation are the
natural places to look for the cause, rather than adding post-hoc corrections.

The parameter-matched Current-Only control tests whether the future relation
is responsible for the proposal-to-final improvement and for the physical
error structure. The official Quartz experiment tests whether the same
mechanism transfers from a liquid to a crystalline solid at a 30 fs horizon.

## Current status

- Frozen Water primary: 6 Å mass-weighted DSRT, checkpoint preserved.
- 2.5 ns Water validation complete on two independent states.
- Current-Only control complete: final endpoint 5–10% worse, long-time RDF
  55–66% worse, diffusion 30–41% lower. Dynamic relation conditioning is a
  refinement/long-time mechanism.
- Official Quartz 30 fs Full complete: TEST pos 2.122e-3 Å, vel 1.402e-4 Å/fs
  vs published 1.791e-3 / 1.447e-4. At 75 fs CSVR, VAL frame 0 is stable for
  15 ns (MSD plateau ~0.045 Å², tetrahedral rotation 7–13°); at 100 fs it
  amorphizes at 8.7 ns. However, VAL frame 600 fails within ~0.3 ns at 75 fs.
  Quartz stability is both damping- and initial-state-sensitive.
- Analysis: single-frame multi-molecule COM fixed; endpoint metrics recomputed;
  3D MSD callers audited.

See `STATUS.md`, `WATER_RESULTS.md`, `QUARTZ_RESULTS.md`,
`MECHANISM_ANALYSIS.md`, `COMPUTATIONAL_EFFICIENCY.md`.
