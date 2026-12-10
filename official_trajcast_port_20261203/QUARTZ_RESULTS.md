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

## 15 ns NVT outcome — structural failure at ~8.7 ns

The corrected 15 ns run (500,000 × 30 fs, 100 fs CSVR, 3N−3, Gaussian initial
velocities, official VAL frame 0/seed 42) completed, but it does **not** remain
a crystal.

- Total temperature is controlled: `300.09 ± 19.45 K`, blocks `299.5–300.5 K`.
- COM drift is small: COM MSD ~`0.2–0.3 Å²` over 15 ns.
- The COM-removed local MSD is flat at `~0.03 Å²` (RMS `~0.1 Å`) through
  ~8.5 ns, then jumps abruptly:

| window start (ns) | 30 ps local MSD (Å²) | RMS (Å) |
|---:|---:|---:|
| 5.0 | 0.027 | 0.096 |
| 6.5 | 0.052 | 0.131 |
| 8.0 | 0.033 | 0.105 |
| 8.5 | 0.035 | 0.107 |
| 8.6 | 0.072 | 0.154 |
| 8.7 | 18.4 | 2.48 |
| 8.8 | 2576.5 | 29.3 |
| 8.9 | 6769.5 | 47.5 |

After 8.7 ns the atoms move ballistically by many cell lengths; the RDF block
errors change from Si–O/O–O/Si–Si ~`0.17/0.06/0.10` to ~`0.08/0.12/0.12`.
The full 15 ns RDF RMSE is `0.1068/0.0752/0.0794`, but it averages a stable
crystal and a melted structure and is not a meaningful equilibrium comparison.

Diagnostics from the preserved trajectory (stride 100 = 3 ps):

| time | Si–O neighbor persistence | tetrahedral rotation (mean) | structure factor (all) |
|---:|---:|---:|---:|
| 0 ns | 1.00 | ~0° | 1.01 |
| 8.5 ns | 1.00 | 13° | 1.10 |
| 8.7 ns | 1.00 | 87° | 0.72 |
| 9.0 ns | 1.00 | 102° | 0.78 |
| 15.0 ns | 1.00 | 97° | 0.91 |

Neighbor persistence stays 1.00 throughout: each Si keeps its original four O
neighbors. The tetrahedra do not break; they rotate collectively by ~90–100°,
and the structure factor drops sharply at the transition. This rules out a
simple bond-breaking artifact. Periodic continuity was also checked around the
transition: the maximum per-step minimum-image displacement is `0.45 Å` per
30 fs, far below the half-cell minimum-image limit, so the unwrapped MSD is
not a coordinate-aliasing artifact.

BKS post-processing energies on sampled frames are `-2471.96`, `-2472.77`,
`-2473.16`, `-2473.82`, `-2473.53 eV` at 0, 8.7, 9, 12, 15 ns, with force RMS
`1.70–1.87 eV/Å`. The transition is not a large potential-energy collapse;
it is a collective orientational/network rearrangement at nearly constant
local bonding.

Local bonding survives the transition: at 0, 8.7, 9 and 15 ns the Si–O
coordination is 4.0 for every Si and the mean nearest Si–O distance remains
`1.564 Å` (max `1.60–1.61 Å`). The SiO₄ tetrahedra are not dissociated; the
tetrahedral network loses long-range order and the units move/rotate
collectively. The transition is therefore an amorphization/network instability,
not bond breaking or a temperature-control failure.

This is a genuine long-time failure of the DSRT Quartz propagator. The endpoint
accuracy (1.19× published position, 0.97× velocity) does not imply 15 ns
stability.

A 9 ns control at the paper's TrajCast damping time (`75 fs`, not the 100 fs
reference-MD value) is running from the same initial state to distinguish a
protocol effect from a model failure. No Quartz long-time success is claimed.

An earlier attempt used a hard-coded 5 fs propagation timestep and failed the
model horizon check; the timestep is now an explicit argument and all corrected
runs use 30 fs.

## Historical Full checkpoint comparison

The historical mass-weighted Full checkpoint
`experiments/r3_opt_mass_20261127/quartz30/best.pt`
(SHA-256 `58b7e7b5…5166`) completed a stable 15 ns NVT trajectory on its own
reference data. It was trained on the self-generated BKS cache with cell
`a=15.1133 Å`, `b=8.7257 Å`, `c=16.6260 Å` (volume 2192.5 Å³), whereas the
official dataset uses `a=14.7402`, `b=8.5103`, `c=16.2156` (volume 2034.1 Å³,
7.8% smaller; 7.2% higher density).

Local 30 ps MSD (COM-removed) on the historical 15 ns trajectory:

| production time (ns) | historical Full (Å²) | new official Full (Å²) |
|---:|---:|---:|
| 0 | 0.136 | 0.045 |
| 5.0 | 0.100 | 0.027 |
| 8.5 | 0.144 | 0.035 |
| 8.7 | 0.065 | 18.4 |
| 9.0 | 0.063 | 6769 |
| 12.0 | 0.118 | ~6000 |

The historical model is flat throughout 15 ns, with tetrahedral rotation
`5–8°`; the new official model jumps to `87–102°` at the transition. The two are **not** evaluated on the same density or
cell: when the historical checkpoint is applied to the official TEST graphs,
its position RMSE is `9.95e-3 Å` (large domain shift), so it cannot serve as a
same-data control. The comparison establishes that a stable 15 ns DSRT
trajectory is possible for the architecture, but not whether the official-data
failure is due to training seed, data density, or an intrinsic collective-mode
limitation.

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
