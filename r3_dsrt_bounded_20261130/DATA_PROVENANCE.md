# Expanded TRAIN data provenance

All new samples come from the existing TRAIN-only raw NVE trajectories:

```text
/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1/water/raw_nve/train_01/trajectory.h5
.../train_02/trajectory.h5
.../train_03/trajectory.h5
```

No VAL (`val_04`), TEST (`test_05`), failure trajectory, or archived rollout
state was used for training or threshold calibration.

## Counts and selection

| item | value |
|---|---:|
| original TRAIN | 5,000 |
| new ordinary | 2,500 |
| new tail-selected | 2,500 |
| total new | 5,000 |
| tail score threshold | 80th percentile |
| minimum new-frame gap | 20 stored frames = 10 fs |
| blocks per trajectory | 10 |
| new per trajectory | 1,666 / 1,666 / 1,668 |

Tail features: max atomic speed, max COM speed, max molecular rotational
speed, max O–H bond deviation, max H–O–H angle deviation, max O–H radial
relative velocity.

Selection excludes all existing transition identities, deduplicates exact
frames, and distributes tail and ordinary samples across ten equal time
blocks of each trajectory.

## Labels

Every sample uses stored 0.5 fs states:

- initial: frame `f`;
- genuine midpoint: frame `f+5` = 2.5 fs;
- genuine endpoint: frame `f+10` = 5.0 fs.

No artificial endpoint target, interpolation, or force-derived label was
generated.

## Files and hashes

```text
data/train_extra.pt
data/train_extra_manifest.json
data/coverage_report.json
```

Raw trajectory SHA-256:

```text
train_01  2a19bf978437c5d2a9bfd10e536faf3ab7af937e1bbc07d9899316d0a6028ac5
train_02  6774bdeac9f7c248e188afdbba63b765599980f87e766fc030aef47bb385fb46
train_03  407b22079d478cde1cb0ae3951581b07331ace93d97e4d2b41977e15e18bcd2c
```

The manifest records trajectory index, frame, physical time, selection
reason, tail score, block, source path, and a per-state hash for every new
sample.

## Diversity limitation

The new samples increase local kinematic/geometric tail coverage, but they do
not add new thermodynamic state points or new trajectories. They are not
claimed to be a broad independent dataset. The expanded set is a
coverage-weighted mixture of the same three TRAIN NVE trajectories.
