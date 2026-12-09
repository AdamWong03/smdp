# Quartz physical validation — official 30 fs environment

## System and data

- α-quartz, 162 atoms (54 Si, 108 O), BKS potential, official TrajCast Quartz
  30 fs dataset.
- Cell: `a=(14.7402,0,0)`, `b=(-4.9134,8.510258,0)`, `c=(0,0,16.2156) Å`,
  periodic in all directions.
- Splits: 5,000 TRAIN / 1,250 VAL / 1,000 TEST; independent snapshots at a
  30 fs horizon.
- Official dataset revision `71cdd22807033010bd0d7a852b84520763822e44`.
  SHA-256: TRAIN `6d7a34a1…9507`, VAL `fcd95e8c…cc60`,
  TEST `c099d1c9…f404`.
- Published checkpoint: `reference/trajcast_published_quartz/state_dict_e3nn.pt`
  SHA-256 `8c4f9f25…06786`; wrapper
  `published_checkpoint.pt` SHA-256 `6f18ac7d…6bdc4`.
- Cutoff 4.5 Å, horizon 30 fs, 64 hidden channels for the published model.

## Published baseline (official TEST)

| metric | published |
|---|---:|
| position RMSE | 1.7907e-3 Å |
| position MAE | 1.4124e-3 Å |
| velocity RMSE | 1.4471e-4 Å/fs |
| velocity MAE | 1.1370e-4 Å/fs |
| mass-weighted position RMSE | 7.7897e-3 |
| mass-weighted velocity RMSE | 6.2490e-4 |
| O position RMSE | 1.9095e-3 Å |
| Si position RMSE | 1.5256e-3 Å |

The 30 fs horizon makes these errors much larger than the Water 5 fs values;
they are the correct baseline for this system.

## DSRT training

- Config: `configs/dsrt_official_quartz_30fs_4p5_mass.json`
  SHA-256 `a6dd72f7…d13d`.
- Same core architecture and parameter count as Water: 2,357,616 trainable,
  192/48/96/16 channels, two proposal and two refinement blocks.
- Cutoff 4.5 Å, horizon 30 fs, mass-weighted endpoint objective + 0.02
  proposal, seed 20261208, 250,000 updates, VAL endpoint selection.
- Cache: `cache_quartz30` (official train/val/test, 4.5 Å, mapper O→0, Si→1).
- Training launched 2026-12-08 19:14 CST; status/log in
  `runs/dsrt_official_quartz_30fs_4p5_mass/` and
  `logs/dsrt_official_quartz_30fs_4p5_mass.log`.

Training completed; the VAL-selected checkpoint is epoch 399 / 249,375 updates
(400 epochs run, 10.17 GPU h). Single TEST read:

| metric | published | DSRT 4.5 Å mass | ratio |
|---|---:|---:|---:|
| position RMSE (Å) | 1.7907e-3 | 2.1224e-3 | 1.19× |
| velocity RMSE (Å/fs) | 1.4471e-4 | 1.4021e-4 | 0.97× |
| mass-weighted position RMSE | 7.7897e-3 | 9.3353e-3 | 1.20× |
| mass-weighted velocity RMSE | 6.2490e-4 | 6.1031e-4 | 0.98× |
| O position RMSE (Å) | 1.9095e-3 | 2.2102e-3 | 1.16× |
| Si position RMSE (Å) | 1.5256e-3 | 1.9347e-3 | 1.27× |

The DSRT endpoint is close to the published 30 fs model: slightly worse
position, slightly better velocity. This is a much smaller gap than Water's
4.5×/3.2×.

A 15 ns NVT rollout (500,000 × 30 fs, 100 fs CSVR, 3N−3, Gaussian initial
velocities) is running from official VAL frame 0/seed 42. An earlier attempt
used a hard-coded 5 fs propagation timestep and failed the model's horizon
check; the timestep is now an explicit argument and the corrected run uses
30 fs. No Quartz long-time physical result is claimed yet.

## Planned physical evaluation

- Single-step TEST: position/velocity, mass-weighted, per-species.
- 15 ns NVT rollout (500,000 × 30 fs) from an official VAL frame with the
  paper-aligned CSVR protocol (300 K, 100 fs damping, 3N−3 DOF).
- RDFs: Si–O, O–O, Si–Si over the minimum-image range (≤ 4.25 Å for this cell).
- VDOS/VACF for Si and O from separated contiguous windows at 30 fs.
- Temperature and kinetic-energy statistics, block stability, crystal
  structure (Si–O bond, O–Si–O angle, lattice order).
- BKS potential-energy distribution via `physics/bks.py` where the reference
  convention is compatible.
- Throughput and memory for 162 atoms and larger supercells.

## Reference limitation

The official release contains independent snapshots, not a contiguous
reference trajectory. RDF can be computed from the snapshot ensemble directly.
VDOS/VACF and energy distributions require either a reference trajectory or
the published checkpoint's generated trajectory; the latter is a
model-to-model comparison, not reference MD. This distinction will be stated
explicitly in the final results.
