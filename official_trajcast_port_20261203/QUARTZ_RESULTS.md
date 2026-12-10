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

## 75 fs CSVR control — stable 15 ns

The paper's TrajCast quartz damping is `2.5 × Δt = 75 fs`, not the 100 fs used
for the reference MD. The same official-data checkpoint, initial state
(VAL frame 0), seed and engine were run at 75 fs. The assembled trajectory
contains 499,999 frames (15.0 ns) after provenance-preserving restarts.

| quantity | 15 ns result |
|---|---:|
| T (K) | `300.20 ± 19.55` |
| local MSD, 1 / 100 / 1000 / 15000 ps (Å²) | `0.0277 / 0.0355 / 0.0356 / 0.0451` |
| O MSD, 15000 ps (Å²) | `0.0511` |
| Si MSD, 15000 ps (Å²) | `0.0330` |
| Si–O / O–O / Si–Si RDF RMSE | `0.1687 / 0.0642 / 0.1084` |
| tetrahedral rotation, 0–15 ns | `7–13°` |
| structure factor (all), 0–15 ns | `0.99–1.17` |
| neighbor persistence | 1.00 throughout |

The MSD plateaus; the tetrahedra do not rotate collectively; the structure
factor and RDF blocks remain stable. The 100 fs trajectory amorphized at
8.7 ns, while this 75 fs trajectory remains crystalline through 15 ns. The
100 fs failure is therefore **damping-protocol sensitive**. The historical
stable checkpoint was trained on a 7.8% larger cell, so data density remains a
separate factor, but the official-density 75 fs trajectory is the
paper-aligned positive result.

## Second initial state at 75 fs — early failure

The second official initial state (VAL frame 600, seed 43, 75 fs, full 15 ns)
does **not** share the val0 stability. Local 30 ps MSD is `0.028 Å²` at
0.1 ns, but `424.9 Å²` (RMS 11.9 Å) at 0.3 ns; after that the trajectory is
amorphous. Tetrahedral rotation reaches `~86°` by 5 ns and `~100–108°`
through 15 ns, while neighbor persistence remains 1.00 and T stays ~300 K.
Full 15 ns val600 metrics: T `300.04 ± 19.40 K`; Si–O/O–O/Si–Si RDF RMSE
`0.0861/0.0815/0.0751`; MSD at 1 ps/100 ps/1000 ps
`3.51/34,983/3.10e6 Å²`; tetrahedral rotation `86–108°`. This is a
non-crystalline, collectively rearranged network.

The initial BKS energy/force state of frame 600 is not anomalous
(`-2472.34 eV`, force RMS `1.709 eV/Å` vs frame 0 `-2471.96 eV`,
`1.786 eV/Å`). One-step endpoint errors are also normal on frame 600
(`pos 2.28e-3 Å`, `vel 1.47e-4 Å/fs`), so the failure is a long-time
propagator sensitivity, not a bad initial graph or label. A 1 ns control using
the frame's stored equilibrated velocities instead of Gaussian sampling also
fails at ~0.2 ns, so Gaussian initialization is not the cause.

Therefore the 75 fs result is **not a general Quartz stability result**:
- val0 is stable for 15 ns at 75 fs;
- val600 fails within ~0.3 ns at the same protocol and checkpoint;
- 100 fs fails at 8.7 ns on val0.

A small 1 ns robustness screen at 75 fs confirms this is not one outlier:

| VAL frame | 0–0.1 ns local MSD | 0.2 ns | 0.5 ns | 1 ns | outcome |
|---:|---:|---:|---:|---:|---|
| 300 | 0.04 Å² | 0.79 Å² | 8,086 Å² | ~6,700 Å² | early failure |
| 600 | 0.03 Å² | 0.87 Å² | ~6,500 Å² | — | early failure |
| 900 | 0.03 Å² | 0.04 Å² | 0.04 Å² | 0.03 Å² | stable 1 ns |

Two of four tested states fail at ~0.2 ns; one is stable through 15 ns, one
stable through 1 ns (15 ns extension running). The early failures are not
explained by initial energy, force RMS, one-step endpoint error, or Gaussian
vs stored velocities. Quartz stability is both damping- and
initial-state-sensitive, and a paper claim requires a larger initial-state
screen plus a mechanism for the early mode.

Damping and initial-state sensitivity are both real. A paper-level Quartz
claim requires a robustness screen over multiple initial states and a
mechanism for the early instability, not just the successful val0 trajectory.

No claim of exact reference-MD accuracy is made: val0 Si–O RDF RMSE is
`0.169`, and the VDOS comparison is limited by the absence of a released
reference trajectory.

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
