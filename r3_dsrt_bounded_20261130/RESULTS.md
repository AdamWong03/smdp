# Bounded DSRT results

Date: 2026-12-01  
Experiment: `experiments/r3_dsrt_bounded_20261130`  
Base: DSRT commit `896194d`

## 1. Decision

**NO-GO for the first bounded DSRT version.**

The smooth saturation implementation is correct and exact on nominal
TRAIN/VAL, but the first conservative calibration does not eliminate
catastrophic dynamic-kernel amplification. The expanded tail/reverse training
also degraded endpoint accuracy, and the resulting dynamic checkpoints still
fail 20 ps NVE and produce severely wrong 20 ps NVT kinetic partitions.
No 100 ps NVT, 100k continuation, Quartz, or 2.5 ns production was launched.

## 2. Implementation and calibration

- `S_b` is odd, C1, identity on `[-b,b]`, bounded by `2b`.
- Nine relation features are saturated after standardization.
- 30 tensor-product paths per dynamic layer, each with its own `B`; 64
  weights share the path threshold. Angular kernel unchanged.
- Calibration used only the original 5,000 TRAIN states and the frozen 50k
  Dynamic checkpoint.

See `BOUNDED_DSRT_DESIGN.md`, `TRAIN_CALIBRATION.md`,
`data/train_calibration.json`.

## 3. Frozen-checkpoint verification

| check | result |
|---|---:|
| nominal TRAIN max abs vs unbounded | `1.05e-14` |
| nominal VAL max abs vs unbounded | `8.94e-15` |
| initial 1,250-state endpoint | identical to 50k unbounded |
| O(3) displacement RMS | `6.01e-8` |
| O(3) velocity RMS | `7.56e-9` |
| translation max abs | `2.61e-6` normalized |
| PBC reimage | `8.39e-14` |
| permutation | `5.71e-14` |
| zero dynamic correction | `1.33e-15` |
| gradients finite/nonzero | pass |
| physical output scales | applied and recorded |

Full data: `tests/results.json`.

## 4. Frozen failure replay

`diagnosis/failure_replay.json`.

| state | unbounded output | bounded output | dynamic disabled |
|---|---:|---:|---:|
| 25k NVE f0 frame 1095 | `4.78e6 Å` | `7.50 Å` | `0.299 Å` |
| 25k NVE f20000 frame 946 | `29.8 Å` | `0.319 Å` | `0.257 Å` |
| 50k NVT f0 frame 20077 | `2.78e16 Å` | **`7.99e6 Å`** | `16.3 Å` |

The bounded model reduces the worst 25k amplification but does not establish
physical accuracy; the 50k NVT failure still produces `~8e6 Å` one-step
displacement, and the dynamic-disabled 50k replay remains severely inaccurate
(`16.3 Å` one-step displacement). The upstream midpoint error is
already `1.93 Å` displacement / `0.617 Å/fs` velocity before the kernel. The
archived 50k failure also has standardized relation absmax `4219`, block-3 raw
`delta_W` absmax `612.5`, block-3 node RMS `349` after bounding, and block-4
node RMS `5.83e6`. This is a measured failure of the first bound, not a
tuning target.

## 5. Training

Both runs completed 25,000 additional updates with the same expanded data,
reverse augmentation, optimizer protocol, and budget.

| run | init fwd loss | final fwd loss | init pos MAE | final pos MAE |
|---|---:|---:|---:|---:|
| Dynamic bounded | `8.997e-5` | `7.853e-5` | `0.00018699` | `0.00034098` |
| Control bounded | `1.148e-4` | `8.995e-5` | `0.00023138` | `0.00037865` |

Validation combined loss is dominated by the midpoint term on tail data
(`~0.116` at 25k), so it is not comparable to the original nominal loss scale.
Best endpoint by forward position MAE:

- Dynamic: 5,000 updates, `0.00023076`; init was `0.00018699`.
- Control: 5,000 updates, `0.00022512`; init was `0.00023138`.

## 6. Endpoint benchmark, 1,250 VAL states

| checkpoint | disp RMSE (Å) | vel RMSE (Å/fs) | bond length MAE (Å) | bond angle MAE |
|---|---:|---:|---:|---:|
| Dynamic init | **0.0002478** | **9.40e-5** | **0.0002678** | **0.0276°** |
| Dynamic 5k best endpoint | 0.0003080 | 1.070e-4 | 0.0003537 | 0.0314° |
| Dynamic 25k | 0.0004965 | 1.143e-4 | — | — |
| Control init | 0.0003120 | 1.116e-4 | 0.0004599 | 0.0259° |
| Control 5k best endpoint | 0.0003100 | 1.258e-4 | 0.0003309 | 0.0295° |
| Control 25k | 0.0005486 | 1.182e-4 | 0.0009194 | 0.0407° |

**Endpoint accuracy is not preserved.** Dynamic 5k is 24% worse in
displacement than init; Dynamic 25k is about 2× worse. The combined validation
loss and the endpoint loss are separate quantities; the former is dominated by
the midpoint term on tail data. Control 5k is
approximately tied in displacement but has worse velocity; Control 25k is
substantially worse. The 25k fixed checkpoints are worse than 5k.

## 7. NVE screens, 20 ps, two fixed validation starts

### Dynamic bounded

| checkpoint | f0 | f20000 |
|---|---|---|
| 5k | failed at `2.79 ps`, min `0.445 Å`, pre-T `731.8 K` | failed at `2.015 ps`, min `0.704 Å`, pre-T `8.22e5 K` |
| 25k | failed at `15.15 ps`, min `0.262 Å`, pre-T `4.39e26 K` | failed at `9.37 ps`, min `0.284 Å`, pre-T `8.24e10 K` |

Partial-window energy/partition before failure:

| checkpoint | total energy change | translation / rotation / internal |
|---|---:|---|
| Dynamic 5k f0 | `+12.77 eV` | `2.15 / 2.21 / 7.35 eV` |
| Dynamic 5k f20000 | `+12.22 eV` | `2.03 / 2.21 / 6.15 eV` |
| Dynamic 25k f0 | `+10.59 eV` | `3.84 / 3.53 / 1.52 eV` |
| Dynamic 25k f20000 | `+8.73 eV` | `3.21 / 3.00 / 1.32 eV` |

All four dynamic bounded NVE runs still fail catastrophically. The 25k
bounded failure is later than the 25k unbounded explosion but is not stable;
the 5k bounded checkpoint is worse.

### Matched control 5k

Both starts completed 20 ps but are strongly dissipative:

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| total-energy change | `−12.77 eV` | `−12.71 eV` | — |
| translation KE | `1.609` | `1.351` | `2.216` |
| rotation KE | `1.235` | `1.112` | `2.234` |
| internal KE | `0.958` | `0.740` | `2.339` |
| O–O RDF RMSE | `0.205` | `0.255` | — |
| H/O VDOS overlap | `0.892/0.941` | `0.850/0.933` | — |

The matched control therefore also becomes physically worse under the
expanded training protocol. The comparison changes both kernel bounds and
training distribution, so the NVE degradation cannot be attributed to the
bounded kernel alone.

## 8. NVT screens, 20 ps, two fixed starts

### Dynamic 5k

Both complete but are kinetically wrong:

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| translation KE | `0.212` | `0.195` | `2.359` |
| rotation KE | `0.502` | `0.418` | `2.400` |
| internal KE | `7.042` | `7.258` | `2.716` |
| O–O RDF RMSE | `0.747` | `0.754` | — |
| O–H RDF RMSE | `1.317` | `1.373` | — |
| H/O VDOS overlap | `0.322/0.363` | `0.312/0.345` | — |

### Dynamic 25k

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| translation KE | `3.276` | `3.246` | `2.359` |
| rotation KE | `2.949` | `2.955` | `2.400` |
| internal KE | `1.248` | `1.216` | `2.716` |
| O–O RDF RMSE | `0.146` | `0.141` | — |
| O–H RDF RMSE | `1.636` | `1.633` | — |
| H/O VDOS overlap | `0.678/0.899` | `0.678/0.913` | — |

The 5k model has excessive internal kinetic energy (~7 eV) with collapsed
translation/rotation; the 25k model overheats translation/rotation and has
too little internal kinetic energy. Both complete numerically while being
physically invalid. No 100 ps NVT run was
started because the 20 ps screen does not support viability.

## 9. Saturation and kernel statistics

- Relation saturation during dynamic training: `0.0`.
- Block-3 residual path saturation: `~0.10%` (max path `0.29%`).
- Block-4 residual path saturation: `~0.017%` (max path `0.099%`).
- The bound is therefore not acting as a frequent substitute for prediction.
- The broad calibrated paths (block-3 path 6, `B=229`) leave enough residual
  range to amplify an already-bad upstream state.

## 10. Data and augmentation

- 5,000 original + 5,000 new genuine TRAIN transitions.
- 2,500 ordinary / 2,500 tail-selected, 20-frame minimum gap.
- Reverse labels exact; LAMMPS reversal min-image RMSE `1.99e-5` /
  `2.25e-5 Å`.
- See `DATA_PROVENANCE.md`, `AUGMENTATION_VERIFICATION.md`,
  `data/train_extra_manifest.json`, `data/coverage_report.json`.

## 11. Throughput

Corrected end-to-end rates from the preserved runs:

| run | rate |
|---|---:|
| Dynamic 5k NVE (failed) | `2.07 / 1.58 ns/day` |
| Dynamic 5k NVT | `1.53 / 2.34 ns/day` |
| Dynamic 25k NVE (failed) | `2.35 / 2.95 ns/day` |
| Dynamic 25k NVT | `2.37 / 1.54 ns/day` |
| Control 5k NVE | `~1.7–2.6 ns/day` (shared GPU) |

## 12. What is preserved

- All 25k/50k historical checkpoints, histories, and failure trajectories.
- New bounded init, best, best-endpoint, 5k/10k/15k/20k/25k and final
  checkpoints.
- Full training histories and saturation records.
- All NVE/NVT trajectories and analyses.
- Calibration, data manifest, reverse verification, source diff, tests.
