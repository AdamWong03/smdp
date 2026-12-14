# WATER_PROTOCOL_AUDIT_V3

Read directly from each `trajectory.protocol.json` and the actual frame count. Equilibration cut in the Round-5 analysis is 4,000 frames = 20 ps.

| trace | frames | actual ps | steps | dt | seed | init frame | init velocities | T0 (K) | zero momentum | extra DOF |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| B_val0_s42 | 499731 | 2498.7 | 499730 | 5.0 | 42 | 269 | False | 306.30 | every 100, angular only | 6 |
| B_val0_s42_frame0 | 500001 | 2500.0 | 500000 | 5.0 | 42 | 0 | False | 289.12 | every 100, linear=False, angular=True | 6 |
| B_val0_s43 | 500001 | 2500.0 | 500000 | 5.0 | 43 | 0 | False | 289.12 | every 100, linear=False, angular=True | 6 |
| B_val300_s42 | 500001 | 2500.0 | 500000 | 5.0 | 42 | 300 | False | 293.17 | every 100, linear=False, angular=True | 6 |
| B_val300_s43 | 500001 | 2500.0 | 500000 | 5.0 | 43 | 300 | False | 293.17 | every 100, linear=False, angular=True | 6 |
| B_val600_s42 | 500001 | 2500.0 | 500000 | 5.0 | 42 | 600 | False | 302.06 | every 100, linear=False, angular=True | 6 |
| B_val600_s43 | 500001 | 2500.0 | 500000 | 5.0 | 43 | 600 | False | 302.06 | every 100, angular only | 6 |
| B_val900_s42 | 500001 | 2500.0 | 500000 | 5.0 | 42 | 900 | False | 318.34 | every 100, linear=False, angular=True | 6 |
| B_val900_s43 | 500001 | 2500.0 | 500000 | 5.0 | 43 | 900 | False | 318.34 | every 100, linear=False, angular=True | 6 |

## Matched v1

| trace | frames | actual ps | seed | init frame | init velocities | T0 (K) | zero momentum |
|---|---:|---:|---:|---:|---|---:|---|
| v1_val0_s42 | 500001 | 2500.0 | 42 | 0 | None | 289.12 | every 100, angular only |
| v1_val300_s42 | 500001 | 2500.0 | 42 | 300 | False | 293.17 | every 100, linear=False, angular=True |
| v1_val600_s43 | 500001 | 2500.0 | 43 | 600 | False | 302.06 | every 100, angular only |
| v1_val900_s42 | 500001 | 2500.0 | 42 | 900 | False | 318.34 | every 100, linear=False, angular=True |

## What is `initial_frame=269`?

The protocol JSON of the reused `B_val0_s42` trace records
`initial_frame=269`, but the first stored configuration is **not** equal to
official VAL frame 269. MIC RMSD to VAL frame 0 is `1.75 Å` (O `1.49 Å`,
H `1.60 Å`), and to VAL frame 269 is `4.10 Å`. It is also not equal to official
VAL frame 0. The most consistent interpretation is that 269 is a **partial
trajectory / resume index**, not an official VAL file index; the trace was
resumed from an earlier partial state whose original VAL identity is not
recorded. The only unambiguous matched VAL0/seed42 trace is the new
frame-0 run (`initial_frame=0`, first frame equal to official VAL0).
