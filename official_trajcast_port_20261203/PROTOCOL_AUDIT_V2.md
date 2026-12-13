# PROTOCOL_AUDIT_V2

## Quartz time-unit correction

Quartz production uses:

- propagation timestep: **30 fs**;
- CSVR thermostat damping time: **75 fs**;
- 500,000 propagation steps: **15.000 ns**.

Historical prose that says “75 fs NVT” or “75 fs run” refers to the CSVR
damping time, not the propagation timestep. No Quartz trajectory in this
project uses a 75 fs propagation timestep. Every 15 ns protocol JSON in the
snapshot records `timestep_fs=30.0`, `tdamp_fs=75.0`, `duration_ps=15000.0`.
This correction applies to `QUARTZ_RESULTS.md`, `QUARTZ_RESULTS_V2.md`,
`PHYSICAL_DIAGNOSTICS_V2.md`, `EXPERIMENTS.md`, `STATUS.md` and the
corresponding Round-3 text.

## Audited runs

`results/protocol_audit_v2.json` checks frame counts against protocol
duration. All of the following are exact:

| run | frames | steps | dt | protocol duration |
|---|---:|---:|---:|---:|
| Water B 100 ps | 20,001 | 20,000 | 5 fs | 100.0 ps |
| Water B 500 ps VAL600 | 100,001 | 100,000 | 5 fs | 500.0 ps |
| Water B 2.5 ns VAL600 | 500,001 | 500,000 | 5 fs | 2500.0 ps |
| Water B0/B1a/B1b/B2/B3 | 160,001 | 160,000 | 5 fs | 800.0 ps |
| Quartz B 15 ns VAL300/600 | 500,001 | 500,000 | 30 fs | 15000.0 ps |
| Quartz B 15 ns VAL0/900 | 500,001 | 500,000 | 30 fs | 15000.0 ps |
| Quartz C 15 ns VAL300/600 | 500,001 | 500,000 | 30 fs | 15000.0 ps |
| Quartz B/C 1 ns screens | 33,334 | 33,333 | 30 fs | 999.99 ps |

## Exceptions and labels

1. **Water B 500 ps VAL0** used `seed=0`, not seed 42 (protocol JSON). The
   matched VAL0/seed42 B control is the first portion of the 2.5 ns VAL0 run.
   The seed-0 run is retained as an extra independent realization; it is not
   used as the matched seed-42 control.
2. **Water B 2.5 ns VAL0** was assembled from a 1.345 ps partial plus a
   resumed run. Its protocol duration is `2498.65 ps`, not 2500 ps. The
   partial file is preserved; reported analyses use the resumed segment with
   a 20 ps thermalization.
3. **Quartz A VAL150 1 ns** combined file has 35,390 frames (`1.0617 ns`)
   because partial/resume segments were concatenated. The protocol’s nominal
   length is 1 ns; the selected instability metrics use the same 0–1 ns
   window, and the extra 61.7 ps is noted rather than silently treated as
   1 ns.
4. The `water_B_500ps_val600` seed is 43; `water_B_2p5ns_val0` seed is 42.
5. Endpoint TEST reads are post-VAL-selection only. All Round-4 optimization
   and screening uses TRAIN and VAL; no TEST read is used for method choice.

## Source of truth

For every future run, `trajectory.protocol.json` is the source of truth for
checkpoint, initial file/frame, timestep, thermostat damping, seed, removed
DOF, momentum handling and output duration. Reports must cite those fields,
not prose shorthand.

## Round 5 corrections (2026-12-13)

### Rollout label audit (Water)

The rollout extxyz writer stores the **initial frame's** `displacements` and
`update_velocities` arrays and never updates them. Frames 0 and 9 of the
VAL600 trajectory have identical arrays (max difference `0.0`) while positions
and velocities change. Those fields are **not** next-step labels. The earlier
normal local error of `~0.162 Å` was computed against these stale arrays and
is retracted. Using consecutive actual frames and removing the CSVR scalar
gives normal local errors of `5.0e-7 Å` (dq) and `2.4e-8 Å/fs` (dv). Formal
TRAIN/VAL cache labels are genuine endpoint labels and are unaffected.

### Resumable state

`run_dsrt_rollout.py` now supports `--save-state-at-step` / `--state-output`
alongside `--save-rng-at-step` / `--rng-output`. A resume test at step 5
(write state + RNG, continue 5 steps, compare with the uninterrupted 10-step
run) gives:

- max position difference `2.86e-6 Å`;
- max velocity difference `5.5e-7 Å/fs`.

The saved state contains coordinates, velocities, thermostat/RNG state and
the current step in a sidecar JSON. The six new formal Water traces save this
state at step 300,000 (1.5 ns).

### Water 8-trace durations

| trace | frames | duration |
|---|---:|---:|
| VAL0 seed42 (reused) | 500,001 | 2498.5 ps |
| VAL0 seed43 | 500,001 | 2500.0 ps |
| VAL300 seed42/43 | 500,001 | 2500.0 ps |
| VAL600 seed42 | 500,001 | 2500.0 ps |
| VAL600 seed43 (reused) | 500,001 | 2500.0 ps |
| VAL900 seed42/43 | 500,001 | 2500.0 ps |

The VAL0 seed42 trace is a resumed 2.5 ns run whose first frame is a 1.345 ps
partial; its protocol duration is 2498.5 ps. All other new traces are exactly
500,000 steps at 5 fs.

### Quartz structure-factor and rotation bugs

Documented in `QUARTZ_ANALYSIS_CORRECTION_V2.md`:

1. reciprocal vectors were built as `2*pi*inv(cell).T @ n`, which is not a
   reciprocal vector for the non-orthogonal hexagonal Quartz cell;
2. tetrahedral Kabsch vectors used raw wrapped coordinates, so a COM drift
   produced spurious 90–115° rotations;
3. the previous structure-factor values were therefore not translation
   invariant and are superseded by `code/analyze_quartz_stability_v2.py`.

The endpoint and RDF results are unaffected because they do not use the
reciprocal-vector construction.

### Quartz COM momentum

The corrected audit reports the mass-weighted COM velocity. Original Quartz
B and C keep it below `~1e-6 Å/fs` over 15 ns. Original A and all
independent-seed models develop `~2–4e-3 Å/fs` over 1 ns. Raw absolute-
position MSD and raw tetrahedral rotation are not valid stability metrics for
those runs; the corrected audit subtracts COM motion and uses MIC vectors.
