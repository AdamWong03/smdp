# Reverse-time augmentation verification

## Label convention

Forward:

```text
(q0, v0) -> (qm, vm) -> (qh, vh)
```

Reverse:

```text
(qh, -vh) -> (qm, -vm) -> (q0, -v0)
```

Labels used by the reverse graph:

```text
final displacement       = q0 - qh = -dq
midpoint displacement    = qm - qh = mdq - dq
final velocity           = -v0
midpoint velocity        = -vm
```

The reverse neighbor graph is rebuilt from the wrapped `qh`. No parity split
or extra loss was introduced.

## Exact label checks

`data/reverse_verification.json` checks 20 VAL transitions. All fields pass
with maximum absolute error `0.0`:

- final displacement error;
- midpoint displacement error;
- final velocity error;
- midpoint velocity error;
- reverse initial velocity error.

## LAMMPS integrator check

One genuine TRAIN transition (`train_01`, frame 1000) was reversed in LAMMPS
for 10 steps at 0.5 fs from `(qh, -vh)` using the original SPC/Fw potential
and NVE integrator.

Results (`tests/lammps_reverse/result.json`):

| checkpoint | min-image RMSE |
|---|---:|
| 5 fs vs midpoint `qm` | `1.99e-5 Å` |
| 10 fs vs start `q0` | `2.25e-5 Å` |

The raw coordinate maximum difference is one periodic image; the min-image
metric is the meaningful one. The reference integrator supports the reverse
orientation within numerical integration error.
