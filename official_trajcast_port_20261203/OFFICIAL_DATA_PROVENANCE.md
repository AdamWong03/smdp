# Official TrajCast Water data provenance and comparison with the self-generated set

## Official dataset

- Source: Hugging Face `ibm-research/trajcast.datasets-arxiv2025`,
  files `water/train.extxyz`, `water/val.extxyz`, `water/test.extxyz`.
- Format: extxyz, LAMMPS `real` units; positions Å, velocities Å/fs,
  displacements Å, update velocities Å/fs, timestep 5.0 fs.
- Composition: 192 atoms = 64 H2O, cubic cell 12.4172 Å, `pbc="T T T"`.
- Counts: 5,000 TRAIN, 1,250 VAL, 1,000 TEST.
- SHA-256:
  - TRAIN `3759073745f01e39c0a0d4f5737058ce59a4ef02c4eb2bf236c1abc083dea346`
  - VAL `7eb6a3277d0f8895d9aa965ce7a55b97692c60c31a8bee83494217676d03890d`
  - TEST `d93cdb55778c313fa3a0b618f3e9dc5e984dd9ed4a44695d738098db31f40f25`
- The local test file predates this download and matches the Hugging Face LFS
  hash exactly; it is the same official file.
- The dataset README states that the trajectories are NVE and the model setting
  is 300 K, 5 fs. The frames are independent snapshots, not contiguous time
  series (see below).
- Normalization implied by the published checkpoint
  (`0.0575 Å`, `0.0130 Å/fs`) matches the RMS of the official TRAIN split
  (`0.0575425 Å`, `0.0130437 Å/fs`) to four significant figures.

## Published checkpoint identity

- Hugging Face repo `ibm-research/trajcast.models-arxiv2025`, revision
  `621f5933a1020c68ab7f9bc5071b1362499bbfa7`.
- File `water/state_dict_e3nn.pt`, 18,717,216 bytes, SHA-256
  `769d00ab4b8836e19cffe00accb84e13ad7400c8c1065e0d57f42631bd7f59bd`.
- The local wrapper `published_checkpoint.pt` (SHA-256
  `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea`)
  contains the same 179 keys and tensors, verified element-wise (max difference
  zero).
- The official `water/config_e3nn.yaml` matches the wrapper's
  `resolved_native_model_config`: 64 channels, 4 message-passing layers,
  cutoff 6 Å, lmax 2, 8 Bessel/8 velocity RBFs, `conserve_ang_mom: false`.

## Official Figure 4 source data

- `fig4c_msd.csv` columns: `method,time_index,time,msd,msd_block0..3`.
  `time` is in fs at 5 fs spacing; `msd` is the **3D oxygen MSD** in Å².
- A linear fit over 1–10 ps with `D = slope/6` gives MD `0.1845 Å²/ps`
  (`1.845 × 10⁻⁹ m² s⁻¹`) and TrajCast `0.2175 Å²/ps`
  (`2.175 × 10⁻⁹ m² s⁻¹`), matching the paper's `1.84 ± 0.03` and
  `2.18 ± 0.19 × 10⁻⁹ m² s⁻¹`.
- The paper's water protocol is 3N−3 temperature DOF, 50 fs CSVR, no per-step
  angular-momentum removal, Gaussian 300 K initial velocities with zero net
  linear/angular momentum, and 10% of forward passes discarded as equilibration.
- `fig4b_vdos.csv` frequencies are in cm⁻¹; `fig4d_rdf.csv` is the equilibrium
  RDF reference.

## Official Quartz dataset and checkpoint

- Source: Hugging Face `ibm-research/trajcast.datasets-arxiv2025`,
  revision `71cdd22807033010bd0d7a852b84520763822e44`.
- Files: `quartz/train.extxyz` (168,620,000 bytes), `quartz/val.extxyz`
  (42,155,000), `quartz/test.extxyz` (33,724,000).
- SHA-256: TRAIN `6d7a34a1d9f21245f812a3acbed454194f140be0e5de2e8d71dd0bd8b2239507`;
  VAL `fcd95e8cad3e231714b2b364187570f29d03738f6ae3c22fe982c8ca710acc60`;
  TEST `c099d1c97c1ad48240e467173b6e57cf92680d3bae98f0204c3f656991bff404`.
- Composition: 162 atoms (54 Si, 108 O), hexagonal cell
  `a=(14.7402,0,0)`, `b=(-4.9134,8.510258,0)`, `c=(0,0,16.2156) Å`;
  timestep 30 fs; 5,000/1,250/1,000 snapshots.
- Published checkpoint: `reference/trajcast_published_quartz/state_dict_e3nn.pt`
  SHA-256 `8c4f9f25c05ee37f1c7eb64af972fea033a875456301fe6a2d5e88ab50d06786`;
  wrapper `published_checkpoint.pt` SHA-256
  `6f18ac7deb6f1b4ffd7a46f7a8a3f91164b40dc18c3fbabd3d29feb4ca56bdc4`.
- The official release provides independent snapshots, not a contiguous
  reference trajectory. RDF can be computed directly; VDOS/VACF and energy
  distributions require a reference trajectory or a model-generated
  comparison.

## Self-generated Water set (historical evidence only)

- Path: `/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1/water`.
- Model: SPC/Fw, 192 atoms, 64 molecules, cubic cell 12.4172 Å.
- Protocol: NVE, 0.5 fs, 100,000 steps per replica, five independent replicas
  (3 TRAIN, 1 VAL, 1 TEST), labels built at a 10-step / 5 fs lag.
- The historical DSRT cache used a 4.5 Å graph; the official baseline uses 6 Å.

## Measured differences

All numbers are measured from the files, not taken from documentation.
Self-generated values use the full 50 ps replica; official values use 1,000
frames unless noted.

| property | official TRAIN | official VAL | official TEST | self TRAIN_01 | self VAL_04 | self TEST_05 |
|---|---:|---:|---:|---:|---:|---:|
| mean temperature (K) | 298.1 | 301.5 | 299.1 | 296.8 | 278.4 | 277.4 |
| temperature std (K) | 14.3 | 13.9 | 15.1 | 13.7 | 13.6 | 13.6 |
| mean displacement magnitude (Å) | 0.0829 | 0.0832 | 0.0832 | — | — | 0.0803 |
| displacement magnitude std (Å) | 0.0540 | 0.0544 | 0.0543 | — | — | 0.0529 |
| mean O–H bond (Å) | 1.0338 | 1.0341 | 1.0340 | 1.0317 | — | 1.0323 |
| mean H–O–H angle (deg) | 109.12 | 109.14 | 109.15 | 107.58 | — | 107.75 |
| translation KE (eV) | 2.450 | 2.443 | 2.463 | 2.412 | — | 2.370 |
| rotation KE (eV) | 2.435 | 2.485 | 2.478 | 2.552 | — | 2.338 |
| internal KE (eV) | 2.426 | 2.513 | 2.398 | 2.582 | — | 2.321 |
| total KE (eV) | 7.311 | 7.441 | 7.339 | 7.546 | — | 7.029 |
| H velocity component std (Å/fs) | 0.01561 | 0.01572 | 0.01563 | 0.01591 | — | 0.01530 |
| O velocity component std (Å/fs) | 0.00391 | 0.00392 | 0.00392 | 0.00390 | — | 0.00376 |

Notes:

- Official splits are temperature-matched: all three are within ~2.4 K of
  300 K. The historical split is **not** temperature-matched: TRAIN is
  ~297 K, VAL ~278 K and TEST ~277 K. This is a concrete confound in all
  historical self-generated-data comparisons.
- The self-generated ensemble has a systematically lower H–O–H angle
  (~107.6–107.8°) than the official ensemble (~109.1°), despite similar
  O–H bonds and kinetic partition. The official and self-generated systems
  should therefore not be treated as the same distribution without
  qualification.
- The finite-time displacement distributions are similar in mean and width,
  but the self-generated TEST replica is ~20 K colder, so its tail is shifted.
- Official adjacent-frame RMS minimum-image displacement is `3.18 Å`,
  essentially equal to the random-pair value `3.25 Å`; the file is a set of
  independent snapshots. The self-generated HDF5 is a contiguous 0.5 fs
  trajectory and is the only one of the two that supports VACF/VDOS/diffusion
  directly.

## Intermediate states and genuine midpoints

The official dataset contains only endpoint pairs: at each snapshot it provides
positions/velocities and the 5 fs displacement/update velocity. It does **not**
provide the 2.5 fs intermediate state or the raw trajectory from which such a
state could be recovered. The self-generated raw HDF5 does contain 0.5 fs
states, but it belongs to the historical dataset and must not be mixed into the
official-data comparison.

Therefore the secondary genuine-midpoint dynamic DSRT candidate is **deferred**
for the official environment: its labels cannot be constructed without
inventing intermediate states. No midpoint averaging was performed.
