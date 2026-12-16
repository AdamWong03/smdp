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
- `METHOD_V2.md`, `IMPLEMENTATION_V2.md` — **current development result**:
  DSRT-C periodic spectral collective context, integration and caching.
- `WATER_RESULTS_V2.md`, `QUARTZ_RESULTS_V2.md` — matched A/B/C endpoint and
  long-time validation.
- `INVARIANCE_TESTS_V2.md`, `PHYSICAL_DIAGNOSTICS_V2.md`,
  `EFFICIENCY_V2.md`, `RESEARCH_STATUS_V2.md` — tests, diagnostics,
  lightweight profile and status.
- `ROUND3_REPORT.md` — Water VAL600 root cause, B0–B3 controls,
  correctness audit and Quartz A/B/C ablation.
- `ROUND4_REPORT.md` — relative-motion loss, D0/D1 training and screening,
  Quartz B new 15 ns extension and protocol corrections.
- `ROUND5_REPORT.md` — frozen-B Water 8-trace matrix, independent Quartz
  seed reproduction, corrected Quartz stability audit and Round-5 decision.
- `FORMAL_EXPERIMENTS.md` — formal vs development registry, independent
  seeds/states, Reference MD, ablations, failures and limitations.
- `WATER_FORMAL_MATRIX.md`, `WATER_VDOS_SUMMARY.md`,
  `QUARTZ_STABILITY_V2.md` — generated Round-5 tables.
- `QUARTZ_ANALYSIS_CORRECTION_V2.md` — reciprocal-vector / MIC-rotation
  correction and retraction of the old Quartz stability separation.
- `ROUND6_REPORT.md` — COM–thermostat causality, full-chain momentum audit,
  unified COM protocol, corrected Quartz/Water comparisons and retractions.
- `MOMENTUM_AUDIT_V2.md`, `COM_PROTOCOL_V2.md`,
  `ROUND6_QUARTZ_TABLE.md`, `ROUND6_WATER_TABLE.md`,
  `ROUND6_WATER_COMPARISON.md` — Round-6 supporting results.
- `WATER_PROTOCOL_AUDIT_V3.md` — stored-vs-Gaussian velocity audit and
  VAL0/seed42 frame-269 correction.
- `REFERENCE_MD_POTENTIAL.md` — BKS / flexible-SPC reference-MD provenance.
- `PHYSICS_REGRESSION_TESTS.md` — 17 known-answer evaluation regressions
  (including reference-MD dump/time/thermo/VDOS fixes).
- `ROUND7_REPORT.md` — formal protocol, Reference-MD validation, completed
  Water/Quartz comparisons, energy/NVE results, RQ answers and staged status.
- `ROUND7_QUARTZ_8STATE.md` — original and independent B/C eight-state 1 ns
  Quartz matrix.
- `ROUND7_WATER_INDEPENDENT.md` — completed independent Water seed 20261214
  A/B/C 50k continuations and matched 0.5 ns VAL0/VAL600 physics table.
- `QUARTZ_FORMAL_STATS.md`, `QUARTZ_ABC_8STATE.md` — Quartz B/C uniform
  statistics/paired differences and full A/B/C eight-state results.
- `ROUND8_WATER_2P5NS.md` — completed Water B/C VAL0/VAL600 2.5 ns full and
  normal-state statistics; `ROUND8_QUARTZ_15NS.md` — 15 ns paired summary.
- `PAPER_EVIDENCE.md` — RQ1–RQ4 evidence map and claim ledger.
- `METHODS_NMI.md` — Methods-ready mathematical/implementation description.
- `SUPERCELL_EVALUATION_AUDIT.md` — supercell label-semantics bug,
  corrected single-step evaluation, original-size candidate-reference
  controls, Quartz MSD PBC fix and Quartz RDF reference audit.
- `QUARTZ_RDF_REFERENCE_AUDIT.md` — verification that legacy Quartz RDF
  reference is the official snapshot RDF and regeneration of the candidate
  PPPM-BKS MD control.
- `ROUND9_REPORT.md` — Round-9 completion/scale-consistency synthesis,
  Quartz 15 ns final matrix, independent Water 2.5 ns extension, supercell
  audit and fixed-operator decision.
- `ROUND9_WATER_IND_2P5NS.md` — independent-seed Water B/C VAL0/VAL600
  matched 2.5 ns full/normal-state table and segment boundary QC.
- `ROUND10_REPORT.md` — Round-10 synthesis: 500 ps Water supercell fixed_B
  collapse/rescue result, collective dynamics, training-seed diagnostics,
  local ablation audit, Quartz corrections, efficiency and final
  operator recommendation.
- `ROUND10_WATER_SUPER_500PS.md`, `ROUND10_COLLECTIVE_DYNAMICS.md`,
  `ROUND10_TRAINING_SEED_REPORT.md`, `ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md`,
  `ROUND10_QUARTZ_FINAL.md`, `ROUND10_EFFICIENCY.md` — Round-10 supporting
  reports.
- `SPECTRAL_SCALE_VALIDATION.md` — training-free `spectral_fixed_physical`
  operator definition, mathematical/tiling verification, supercell single-step
  and short/medium rollouts, collective wavevector correlations and cost.
- `WATER_TWO_SEED_SYNTHESIS.md`, `MEDIUM_ROLLOUT_RESULTS.md`,
  `COLLECTIVE_WAVEVECTOR_RESULTS.md` — supporting Round-9 tables.
- `SIZE_GENERALIZATION_AUDIT.md`, `SIZE_GENERALIZATION_RESULTS.md` —
  spectral-module size audit, independent 2×2×2 reference cells, zero-shot
  single-step and short-rollout results.
- `ENERGY_ANALYSIS_V2.md`, `NVE_ENERGY_DRIFT.md`,
  `EFFICIENCY_ROUND7.md` — Round-7 energy and efficiency results.
- `reference_md/` — LAMMPS BKS/flexible-SPC inputs, short validation and
  independent reference system.
- `results/formal_round7/` — paper-level formal tables.
- `RELATIVE_MOTION_LOSS_V2.md`, `WATER_D0_D1_RESULTS_V2.md`,
  `WATER_LOCAL_TRANSITION_V2.md`, `PROTOCOL_AUDIT_V2.md` — Round-4
  supporting reports.
- `WATER_STABILITY_DIAGNOSTICS_V2.md`, `STABILITY_CONTROLS_V2.md`,
  `IMPLEMENTATION_AUDIT_V2.md`, `QUARTZ_ABC_ABLATION_V2.md` — supporting
  Round-3 reports.
- `ROUND2_RESULTS.md` — frozen 6 Å mass-weighted DSRT endpoint, 2.5 ns NVT,
  diffusion, RDF/VDOS and timing.
- `LONG_TIME_6A_MASS.md` — frozen-candidate 2.5 ns provenance, stability,
  structure/spectrum and corrected 3D diffusion.
- `PROTOCOL_AB.md` — published-checkpoint paper-protocol A/B diffusion test.
- `CURRENT_ONLY_CONTROL.md` — parameter-matched Current-Only control design,
  training provenance and matched evaluation protocol.
- `ANALYSIS_CORRECTIONS.md` — corrected PBC COM, RDF and 3D-MSD implementation.
- `LONG_TIME_4P5.md` — 4.5 Å long-time failure evidence.
- `RESULTS.md` — earlier 4.5 Å mass-weighted endpoint, NVT/NVE and timing.
- `DEVELOPMENT_6A.md` — 6.0 Å unweighted development run and 100 ps NVT
  equipartition failure.
- `RESEARCH_DECISION.md` — decision and claim boundary.
- `STATUS.md` — complete/in-progress checklist and claim boundary.
- `RESEARCH.md`, `METHOD.md`, `EXPERIMENTS.md` — objective, formulation and
  experiment registry.
- `WATER_RESULTS.md`, `QUARTZ_RESULTS.md` — system-specific validation.
- `MECHANISM_ANALYSIS.md` — proposal/refinement and Current-Only analysis.
- `COMPUTATIONAL_EFFICIENCY.md` — timing, memory and throughput.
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
