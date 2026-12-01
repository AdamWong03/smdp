# Bounded DSRT design

Date: 2026-12-01  
Base implementation: DSRT commit `896194d`  
Experiment: `experiments/r3_dsrt_bounded_20261130`

## 1. What is retained

The bounded model keeps the complete 50k DSRT architecture:

- four TrajCast-style interaction blocks;
- original irreps and 64-channel dimensions;
- geometry and velocity embeddings;
- 2.5 fs midpoint readout after block 2;
- relation encoder;
- angular kernel `Y_eff = Y0 + alpha * (Ym - Y0)`;
- final endpoint readout and COM conservation;
- 6 Å cutoff and periodic graph construction.

No parity-flow, impulse, GLR/GLE, rescaling, or local-thermostat component was
introduced.

## 2. Smooth saturation

For `b > 0`:

```text
S_b(x) = x                                      |x| <= b
         sign(x) * [b + b tanh((|x|-b)/b)]       |x| > b
```

`S_b` is odd, continuous, C1 at `|x|=b`, identity on `[-b,b]`, and bounded by
`2b`. The implementation uses `torch.where`, `torch.sign`, and `tanh` in FP64.
All thresholds are checked to be strictly positive.

## 3. Where saturation is applied

### Relation inputs

The nine invariant physical relation features are standardized with the
existing TRAIN-derived mean/std, then each feature is passed through its own
`S_b`:

```text
r0, rm, rm-r0, rad0, radm, speed0, speedm, corr, delta_d
```

Species one-hot and node scalar features are unchanged. Cartesian positions
and velocities are never clipped.

### Dynamic radial kernel

The residual kernel becomes

```text
W = W0 + cutoff(r0) * S_B(delta_W)
```

where `delta_W` is calibrated **before** multiplication by the cutoff. The
e3nn tensor-product weights are laid out as 30 paths × 64 weights per dynamic
layer. Each layer/path has its own scalar `B`; the 64 weights in a path share
that threshold. The angular kernel is unchanged.

## 4. TRAIN-only calibration

Calibration used the frozen 50k Dynamic checkpoint and all 5,000 original
TRAIN graphs, no VAL/TEST/failure states.

Rules:

```text
b_feature = max(4.0, 1.2 * max_abs(TRAIN standardized feature))
B_layer,path = max(1e-6, 1.2 * max_abs(TRAIN raw delta_W path))
```

Calibration file: `data/train_calibration.json`.

| item | result |
|---|---|
| relation b | `[4.0, 4.0, 8.20, 8.49, 8.95, 8.56, 9.30, 78.45, 8.73]` |
| feature 8 (`corr`) max | 65.37, unusually broad |
| delta B layer 3 | min 12.76, median 31.45, max 229.09 |
| delta B layer 4 | min 1e-6, median 15.25, max 94.47 |
| dead paths (layer 4, paths 0–2) | raw activation 0, floor 1e-6 |
| unusually broad paths | layer 3 max 229, driven by a raw TRAIN maximum of 190.9 |

The broad per-path ranges are reported rather than hidden. The first version
therefore bounds catastrophic tails but leaves a wide residual range. Raw
maximum residual weights and global mean base weights are not treated as
equivalent operator norms.

## 5. Expanded TRAIN data

- Original TRAIN: 5,000 transitions, unchanged.
- Added: 5,000 genuine transitions from `train_01..03` raw NVE trajectories.
- 2,500 ordinary (below the 80th percentile tail score).
- 2,500 tail-selected (at or above the 80th percentile), distributed over ten
  equal trajectory blocks.
- Minimum new-frame separation: 20 stored frames (10 fs).
- Exact transition identities deduplicated; existing frames excluded.
- Every sample has genuine 2.5 fs midpoint and 5 fs endpoint labels.
- No VAL, TEST, or archived failure trajectory was used.

Tail features: max atomic speed, max molecular COM speed, max molecular
rotational speed, max O–H bond deviation, max H–O–H angle deviation, max O–H
radial relative velocity.

Files:

```text
data/train_extra.pt
data/train_extra_manifest.json
data/coverage_report.json
```

## 6. Time-reversal augmentation

For a forward transition `(q0,v0)->(qm,vm)->(qh,vh)`, the reverse orientation
is `(qh,-vh)->(qm,-vm)->(q0,-v0)` with:

```text
displacement_final = -dq
midpoint_displacement = mdq - dq   (not -mdq)
update_velocity_final = -v0
midpoint_velocity = -vm
```

The reverse initial neighbor graph is rebuilt from the wrapped `qh`.
A 50% reverse probability is applied during training. No parity split,
cycle-consistency loss, or Jacobian loss was added.

Verification:

- exact label checks on 20 VAL transitions: all zero error;
- LAMMPS reverse integration for one TRAIN transition: midpoint/start
  min-image RMSE `1.99e-5` / `2.25e-5 Å` over 5 fs.
- files: `data/val_reverse.pt`, `data/reverse_verification.json`,
  `tests/lammps_reverse/result.json`.

## 7. Training protocol

- Dynamic candidate initialized from preserved 50k Dynamic checkpoint.
- Control initialized from preserved 50k Control checkpoint.
- New Adam AMSGrad optimizer, lr 0.001, no weight decay, clip 10.
- ReduceLROnPlateau factor 0.8.
- Batch 2, FP64, 25,000 additional updates.
- Original endpoint + 0.1 midpoint objective.
- Same expanded data, reverse augmentation, sample ordering, and budget for
  both arms.
- Checkpoints at init and every 5,000 updates; best combined and best
  forward-endpoint checkpoints retained.
- Forward and reverse validation errors recorded separately.
- Saturation frequencies recorded per validation interval.

## 8. Frozen-checkpoint verification

`tests/results.json` records:

- nominal TRAIN/VAL max difference vs unbounded 50k: `~1e-14`;
- initial 1,250-state endpoint identical to unbounded 50k;
- O(3) displacement/velocity equivariance `6.0e-8 / 7.6e-9`;
- translation `2.6e-6` normalized (`~1.5e-7 Å` physical);
- PBC reimage `8.4e-14`;
- permutation `5.7e-14`;
- zero dynamic correction `1.3e-15`;
- finite gradients to relation/midpoint/dynamic modules;
- physical output diagnostics after applying RMS scales.

## 9. Failure replay

`diagnosis/failure_replay.json` replays:

1. Dynamic 25k NVE f0 frame 1095;
2. Dynamic 25k NVE f20000 frame 946;
3. Dynamic 50k NVT f0 frame 20077.

For each state: unbounded model, bounded model, and the same checkpoint with
dynamic corrections disabled. Genuine reference successors are used for the
two NVE failures; none is available for the 50k NVT state.

Key result: the first conservative calibration reduces the 50k NVT failure
output from `~1e16` to `~8e6`, but does **not** eliminate catastrophic
amplification. This is preserved as a negative result and is not tuned away
using failure states.
