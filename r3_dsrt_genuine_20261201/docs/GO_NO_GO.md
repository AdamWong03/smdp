# GO / NO-GO: genuine-midpoint DSRT

Date: 2026-12-02

## Decision

**Learning/target correction: success.**  
**Physical viability: NO-GO for every checkpoint in this round.**

Correct genuine 2.5 fs midpoint labels remove the shared midpoint degradation
and improve endpoint accuracy, without architecture changes. They do not fix
autonomous NVE/NVT physical behavior.

## Training result

| model | init pos/vel MAE | 10k pos/vel MAE | init mid loss | 10k mid loss |
|---|---|---|---:|---:|
| Dynamic | `0.00018699 / 7.03e-5` | **`0.00015792 / 6.06e-5`** | `0.4157` | **`0.000188`** |
| Control | `0.00023138 / 8.07e-5` | **`0.00017559 / 7.96e-5`** | `0.4135` | **`0.000165`** |

Endpoint benchmark (1,250 genuine VAL):

| checkpoint | disp RMSE | vel RMSE |
|---|---:|---:|
| Dynamic 10k | **`0.0002141 Å`** | **`8.295e-5 Å/fs`** |
| Control 10k | `0.0002390 Å` | `1.101e-4 Å/fs` |

## Physical result

### NVE

- Dynamic 5k completes 20 ps with total-energy change only `+0.47/+0.69 eV`,
  but translation/rotation/internal collapse to `0.22/0.55/6.55 eV` and
  `0.21/0.48/6.82 eV`.
- Dynamic 10k fails at `7.995 ps` and `12.73 ps`, with `+11.4/+13.6 eV`
  partial-window energy change.
- Control 5k fails at `2.38 ps` and `4.33 ps`.
- Control 10k completes 20 ps only by strong dissipation (`−13.8/−14.4 eV`)
  and near-zero translation/rotation/internal kinetic energy.

No microcanonical checkpoint.

### NVT 20 ps

| checkpoint | translation/rotation/internal | O–O RDF RMSE | H/O VDOS |
|---|---:|---:|---:|
| Dynamic 5k | `0.284/0.694/6.439` | 0.664 | 0.397/0.468 |
| Dynamic 10k | `3.104/3.055/1.331` | 0.150 | 0.729/0.915 |
| Control 5k | `1.192/1.342/5.328` | 0.349 | 0.639/0.830 |
| Control 10k | `1.727/1.758/3.568` | 0.181 | 0.825/0.917 |

Reference: `2.359/2.400/2.716`.

All are kinetically wrong. No dynamic checkpoint was advanced to 100 ps.

### Control 10k 100 ps NVT

Both starts completed stably, but remain wrong:

| metric | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation/rotation/internal | `1.450/1.554/3.998` | `1.434/1.547/4.050` | `2.373/2.429/2.604` |
| O–O / O–H RDF RMSE | `0.277/0.668` | `0.336/0.719` | — |
| H/O VDOS | `0.725/0.867` | `0.718/0.856` | — |

Numerical stability is not physical success.

## Interpretation

The midpoint-label defect was real and is corrected. It is not sufficient for
physical viability. The remaining NVE energy/partition failure and NVT kinetic
partition failure are independent of the midpoint target and were not addressed
by this experiment.

No bounded V2, architecture change, additional loss, or dataset expansion was
introduced. No 100k or 2.5 ns production was launched.
