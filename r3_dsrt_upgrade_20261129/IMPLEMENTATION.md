# DSRT upgrade implementation

## Code map

| file | purpose |
|---|---|
| `code/dsrt_upgrade.py` | `DSRTUpgrade` with exact static/reference, static-control, and dynamic paths |
| `code/water_mid_data.py` | 6 Å SPC/Fw graphs with genuine 2.5 fs midpoint labels |
| `code/prepare_data.py` | builds/caches TRAIN/VAL/TEST graphs and scales |
| `code/benchmark_initial.py` | mandatory same-state prediction benchmark |
| `code/train_dsrt.py` | matched dynamic/control trainer, resume support |
| `tests/validate_upgrade.py` | equivalence, gradient, equivariance, cutoff, momentum checks |

## Model modes

- `mode='reference'`: calls the untouched official `EfficientTrajCastModel`
  forward. Used for the static-equivalence test.
- `mode='control'`: runs the upgraded four-block path, including the midpoint
  readout and midpoint loss, but blocks 3–4 are the original layers with
  `delta_W=0`, `alpha=0`; the dynamic relation/dynamic heads are not used.
- `mode='dynamic'`: runs the midpoint readout and both dynamic kernels.

The static control is the required matched ordinary-fine-tuning/intermediate-
supervision control; it is not the same as the `reference` mode because it
trains the midpoint readout.

## Architecture

- 4 interaction blocks, 64 channels, lmax 2, official irreps
  `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`.
- Blocks 1–2 unchanged.
- Midpoint readout after block 2: `16x1o` compression → `2x1o` polar
  displacement/velocity, official `ConservationLayer` COM/scaling semantics.
- Relation state: 64-d invariant MLP from initial/midpoint geometry, relative
  velocities, radial projections, directional correlation, species, and
  sender/receiver `0e` node features.
- Blocks 3–4: `W=W0+cutoff(r0)·ΔW(relation)` with exact weight counts
  (1,920 each), and `Y_l,eff=Y_l,0+tanh(g_l(relation))(Y_l,m−Y_l,0)`.
- Receiver-velocity tensor product, contraction, mixing, gates, residual, and
  position parameterization are unchanged.
- Parameter count: 2,807,054 total; 548,198 new.

## Initialization

`ΔW` final linear layers and `g_l` final linear layers are zero. The dynamic
path at initialization is identical to the official checkpoint; no pretrained
weight is modified by constructing the upgrade.

## Data

`prepare_data.py` builds 5,000 / 1,250 / 1,000 graphs for TRAIN / VAL / TEST.
Each graph contains:

- initial positions/velocities and periodic edges/shifts;
- final displacement and absolute velocity;
- genuine midpoint displacement and absolute velocity;
- `atom_types` H→0/O→1.

Scales in `data/scales.json` are TRAIN-only. Project final scales match the
original R3 TRAIN scales to <10⁻⁷; midpoint scales are 0.02804093 Å and
0.00987876 Å/fs.

## Verified checks

From `tests/results.json`:

| check | result |
|---|---|
| static reference vs official checkpoint | 1.78×10⁻¹⁵ max abs |
| control vs official | 1.78×10⁻¹⁵ |
| dynamic zero-init vs official | 2.22×10⁻¹⁵ |
| zero correction layers | exactly 0 |
| O(3) equivariance, displacement | 1.00×10⁻⁷ RMS |
| O(3) equivariance, velocity | 1.19×10⁻⁸ RMS |
| translation | 2.69×10⁻⁶ max abs |
| PBC reimage | 8.13×10⁻¹⁴ |
| gradient flow | finite; 22/22 new parameter tensors nonzero |
| near-zero velocity | finite |
| cutoff at 6.0 / 6.1 Å | 0 / 0 |
| parameters | 2,807,054 |

The translation residual is due to wrapped-coordinate graph rebuilding at a
finite shift; PBC reimaging is exact to 8×10⁻¹⁴.

## Training

`train_dsrt.py` uses FP64, Adam AMSGrad, batch 2, no weight decay, gradient
clip 0.5 for random initialization, ReduceLROnPlateau factor 0.8/patience 20,
and checkpoint selection on the project VAL split. It logs final and midpoint
losses and supports resume from `last.pt`.

The primary random-initialization runs are in `training/random_dynamic` and
`training/random_control`. The published checkpoint is not used as the primary
initialization because exact potential/dataset compatibility cannot be
established; the provenance and domain-shift evidence are documented in
`DATA_PROVENANCE.md` and `REFERENCE_POTENTIAL_PROVENANCE.md`.

## Reproduction

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=code/h1h2:/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107:experiments/r3_dsrt_upgrade_20261129/code
export LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib

python experiments/r3_dsrt_upgrade_20261129/code/prepare_data.py
python experiments/r3_dsrt_upgrade_20261129/tests/validate_upgrade.py
python experiments/r3_dsrt_upgrade_20261129/code/train_dsrt.py \
  --mode dynamic --random-init --head-updates 0 --joint-updates 25000 ...
```

The exact resolved commands and seeds are in `training/*/train.log` and the
run status files.
