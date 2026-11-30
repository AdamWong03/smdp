# Data and checkpoint provenance

## Project data

The project reference is **SPC/Fw water**, 64 molecules / 192 atoms, 5 fs
transitions from the original raw NVE trajectories:

| split | samples | source trajectory |
|---|---:|---|
| TRAIN | 5,000 | `water/raw_nve/train_01..03/trajectory.h5` |
| VAL | 1,250 | `water/raw_nve/val_04/trajectory.h5` |
| TEST | 1,000 | `water/raw_nve/test_05/trajectory.h5` |

The transition files already contain genuine midpoint labels:

- `positions_midpoint_A`
- `velocities_midpoint_A_per_fs`

They were copied from the raw reference trajectories at 2.5 fs; no
interpolation or synthetic midpoint was generated. The midpoint displacement
is `positions_midpoint_A - positions_initial_A`.

The 6 Å graphs are built with the production Vesin periodic builder:
wrapped initial positions, `[receiver, sender]` edge orientation, periodic
shifts in Å, float64 fields, `atom_types` mapping H→0 / O→1, and official
6.0 Å cutoff. The original 4.5 Å project graph cache is not used by the
upgraded model.

## Scales

TRAIN-only scales:

| quantity | RMS |
|---|---:|
| 5 fs displacement | 0.0560818662 Å |
| 5 fs velocity | 0.0128717573 Å/fs |
| 2.5 fs displacement | 0.0280409332 Å |
| 2.5 fs velocity | 0.0098787572 Å/fs |

The official pretrained checkpoint uses its own output scales
`[0.05754249, 0.01304372]`. Those are preserved when the checkpoint is used,
and are not silently mixed with the project TRAIN scales.

## Published checkpoint compatibility

The primary TrajCast paper describes water with the **flexible SPC**
potential (Wu–Tepper–Voth SPC/Fw). FlashMD Appendix I labels its TrajCast
benchmark **SPC/E**; the secondary sources conflict. The project LAMMPS input
matches the Wu–Tepper–Voth SPC/Fw parameters exactly. The official LAMMPS
input file is not included in the checkpoint package, so the exact official
potential cannot be verified locally. See `REFERENCE_POTENTIAL_PROVENANCE.md`.

Measured evidence:

- On its own test set (`reference/trajcast_published_water/dataset/water_test.extxyz`),
  one-step physical errors are about `9.8×10⁻⁵ Å` displacement and
  `4.9×10⁻⁵ Å/fs` velocity.
- On the project validation states, the same checkpoint gives `7.48×10⁻³ Å`
  displacement RMS and `2.56×10⁻³ Å/fs` velocity RMS (full benchmark in
  `benchmark/initial.json`). This is a dataset/protocol/domain shift; it is
  **not** proven to be an SPC/E-vs-SPC/Fw potential mismatch.
- The checkpoint remains an engineering performance reference and a useful
  test of the static-equivalence path, but it is **not** a matched SPC/Fw
  baseline. The primary development model is randomly initialized because
  exact compatibility cannot be established and the domain shift is large.

No fine-tuned published-checkpoint result is mixed into the
random-initialization development result.

## Evaluation independence

- Project TRAIN/VAL/TEST are trajectory-separated; the transition files record
  source paths and source frames.
- The official checkpoint test extxyz is not used for training or checkpoint
  selection.
- Project TEST is never used for selection.
- Validation checkpoint selection uses the 1,250 project VAL states.

## Hashes

| artifact | SHA-256 |
|---|---|
| SPC/Fw TRAIN transitions | `3cbc770ba3c0dc9696cbc8bd378c16765362bb67541d076d02d2e6ef0beb0e7e` |
| SPC/Fw VAL transitions | `9b9a5d7f4777d643bd7efd61e2975c484966f11c010da64e5ebe745eae46d2fb` |
| SPC/Fw TEST transitions | `872ff65068765814579234374e2bb2f601199b03bd38c99dea713999bf203ac3` |
| official checkpoint | `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea` |
| cached TRAIN graphs | `6989cd5cee0402f77590a111cbed69d6c522fedcce098ac08c05f2e5561dcbdb` |
| cached VAL graphs | `6b8f347b2e3d6d1420f377e416de7e2450868825bd7294d1c8df2773b4b296a3` |
| cached TEST graphs | `31627dfe4df8f696311d2e6e9cec9bfabfdc58d9ea679579687734f8cc050094` |

Full source-file hashes are in `SOURCE_MANIFEST.json`.
