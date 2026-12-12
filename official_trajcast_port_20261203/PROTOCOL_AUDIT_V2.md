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
