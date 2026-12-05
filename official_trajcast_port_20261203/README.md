# Official TrajCast Water 5 fs port (2026-12-03)

Primary environment: official IBM TrajCast Water 5 fs dataset, published
checkpoint, and pinned implementation `c52f107`.

Contents:

- `OFFICIAL_ENVIRONMENT.md` — implementation, environment, checkpoint and
  positive-control reproduction.
- `OFFICIAL_DATA_PROVENANCE.md` — official vs historical self-generated data
  audit; no genuine midpoint states in the official release.
- `MODEL_PORT.md` — preserved Lightweight DSRT interface mapping and rollout
  adapter.
- `TRAINING_BUDGET.md` — recovered recipe and explicit compute budget.
- `RESULTS.md` — 4.5 Å mass-weighted endpoint, NVT/NVE, data and timing results.
- `DEVELOPMENT_6A.md` — 6.0 Å unweighted development run, 100 ps NVT
  equipartition result and matched timing.
- `RESEARCH_DECISION.md` — final decision and claim boundary.
- `code/` — runnable scripts used for this experiment.
- `code_snapshot/` — copies of the preserved DSRT trainer/model and physics
  helpers actually imported.
- `configs/` — DSRT training configuration.
- `runs/` — training history/status for the official-data run.
- `results/` — endpoint, rollout analysis and provenance JSON.
- `LARGE_ARTIFACTS.json` — paths/SHA-256 of checkpoints, caches and trajectories
  that are intentionally not copied into Git.

Large assets (official extxyz, caches, checkpoints, trajectories) remain at
their recorded project paths; see `LARGE_ARTIFACTS.json`.
