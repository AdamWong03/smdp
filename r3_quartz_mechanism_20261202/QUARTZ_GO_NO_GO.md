# Quartz mechanism GO / NO-GO

Date: 2026-12-03

## Decision

**NO-GO for claiming predicted future relations as a validated methodological
contribution from this experiment.**

Full shows a small, consistent short-horizon prediction advantage:
- endpoint position RMSE 1,000-sample test: `0.001776 Å` vs `0.001833 Å`
  (3.1%);
- endpoint velocity RMSE: `0.0001209` vs `0.0001235 Å/fs` (2.1%);
- 240 fs position RMSE: `0.018205` vs `0.019894 Å` (9.3%);
- per-species errors favor Full by about 3%.

The physical comparison is mixed:
- 100 ps NVT: Full has better Si–O/O–O RDF and VDOS on val07; val08 is close.
- 15 ns NVT: Full has better Si–O/O–O RDF, O VDOS and O VACF; Current-Only is
  marginally better on Si VDOS/VACF. Both are stable at 300 K.
- 100 ps NVE energy drift: Full better on val07 (`0.019` vs `0.036`
  meV/atom/ps); Current-Only better on val08 (`0.078` vs `0.149`).
- No efficiency advantage was measured: paired same-GPU 20 ps NVE was `24.05` vs `24.37 ns/day` (Full vs Current-Only), within noise.

This is a modest prediction advantage, not a demonstrated physical or
prediction-efficiency contribution large enough to validate the mechanism.
The experiment does not justify expanding to other solids as a method claim.

## What is preserved

- Frozen Full checkpoint and its 20 ps, 100 ps and 15 ns evidence.
- Matched Current-Only checkpoint, training history, endpoint/multistep
  benchmarks, 20/100 ps NVE/NVT and 15 ns NVT evaluation.
- Data verification, architecture diff, timing, analyses.

## Consequence

Keep the lightweight R3-Opt/DSRT Quartz propagator as a successful engineering
system. Do not claim dynamic-relation conditioning as validated. No new
architecture, horizon sweep, or additional production run is authorized by
this result alone.
