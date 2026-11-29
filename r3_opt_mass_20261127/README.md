# R3-Opt mass-weighted training snapshot (2026-11-29)

Training-only optimization of the original R3-Opt/DSRT neural propagator.
The architecture, capacity, cutoff, horizon, data splits, and seeds are
unchanged. Only the state loss metric and offline validation checkpoint
selection were added.

## What changed

- `loss.mode = "mass_weighted"`: position/velocity errors are weighted by
  `sqrt(m)` and normalized by TRAIN-only mass-weighted RMS scales.
- Offline validation energy every 10 epochs on 32 fixed validation endpoints
  (reference potential only; never called by inference or rollout).
- `best_energy.pt` selected by lowest validation total-energy error per atom.
- Periodic checkpoints every 10 epochs.
- No architecture, block, cutoff, horizon, parameter-count, optimizer, or data
  split change. No GLR/GLE/parity/IMP/post-hoc correction was used.

Architecture: `geometry_gated`, 2 proposal + 2 refinement blocks, 192 scalar /
48 vector / 96 edge / 16 radial channels, cutoff 4.5 Å, 2,357,616 parameters.

## Checkpoints

| system | checkpoint | epoch | steps | SHA-256 |
|---|---|---:|---:|---|
| Water | `best.pt` | 399 | 249,375 | `c79e711648f2552b60bd34b6d7c1fa641312b67578085774b71bbb39b8e1a7c5` |
| Water | `best_energy.pt` | 300 | 187,500 | `48093cec58f484086b8f1a248b1937cca32fee001e06bb68921fcb7cb0951774` |
| Quartz | `best.pt` | 399 | 249,375 | `58b7e7b544b4149e9fdd43a7793442bbb8b6bb9946d468b2ca618d1166615166` |
| Quartz | `best_energy.pt` | 380 | 237,500 | `fbf234465fc59acb9d801885554064c963917a739878d9ba13d4e7b91e3b61c0` |
| Water original R3 | `best.pt` | 400 | 250,000 | `4a885a5f1b8a5acf316fe4bfae2c5db9b3b63402f8ae00738fa7e1de4488521b` |
| Quartz original R3 | `best.pt` | 364 | 227,500 | `d59c8110762e328c8c59debf60820090b6ab912fc896e675db619af02e395508` |

The new checkpoints are not stored in git. They remain at
`experiments/r3_opt_mass_20261127/{water5,quartz30}/{best.pt,best_energy.pt}`;
the original checkpoints are at
`/data1/wyd/research/foundation_mlip_adaptation/experiments/relational_transition/`.

## Endpoint test metrics

| system / checkpoint | pos RMSE (Å) | vel RMSE (Å/fs) | pos MAE (Å) | vel MAE (Å/fs) |
|---|---:|---:|---:|---:|
| Water original | 0.00065413 | 0.00023764 | 0.00045378 | 0.00016531 |
| Water `best.pt` | 0.00066668 | 0.00024220 | 0.00044878 | 0.00016350 |
| Water `best_energy.pt` | 0.00068135 | 0.00024811 | 0.00045854 | 0.00016744 |
| Quartz original | 0.00180043 | 0.00012208 | 0.00142982 | 0.000096976 |
| Quartz `best.pt` | 0.00177639 | 0.00012088 | 0.00140829 | 0.000095735 |
| Quartz `best_energy.pt` | 0.00177910 | 0.00012114 | 0.00141037 | 0.00009594 |

Mass weighting improves water O accuracy by ~35% but worsens H by ~3%; the
aggregate is nearly unchanged. Quartz improves by 1–2%.

## Physical screens

Water `val_04`, 100 ps NVT (CSVR τ=50 fs):

| metric | `best.pt` | `best_energy.pt` | original | reference |
|---|---:|---:|---:|---:|
| translation KE (eV) | 0.017 | 0.044 | 0.120 | 2.373 |
| rotation KE (eV) | 0.208 | 0.303 | 0.177 | 2.429 |
| internal KE (eV) | 7.825 | 7.558 | 7.444 | 2.604 |
| O VDOS overlap | 0.058 | 0.101 | 0.199 | — |
| O–O RDF RMSE | 0.787 | 0.879 | 0.907 | — |

Both water checkpoints fail: translation/rotation collapse, internal KE stays
near 7.6–7.8 eV, and RDF/VDOS are far from reference. No water long run was
launched.

Quartz `val_07`, 100 ps NVT (CSVR τ=100 fs):

| metric | `best.pt` | `best_energy.pt` | original | reference |
|---|---:|---:|---:|---:|
| temperature (K) | 301.37 | 301.73 | 300.23 | 301.81 |
| total KE (eV) | 6.272 | 6.279 | 6.248 | 6.281 |
| Si–O RDF RMSE | 0.140 | 0.129 | 0.180 | — |
| O VDOS overlap | 0.963 | 0.951 | 0.946 | — |
| Si VDOS overlap | 0.957 | 0.952 | 0.950 | — |

Quartz `val_07`, 15 ns NVT (1.5 ns thermalization + 15 ns production):

| metric | `best.pt` | `best_energy.pt` | original | reference |
|---|---:|---:|---:|---:|
| mean temperature (K) | 300.30 | 300.76 | 300.23 | 299.45 |
| total KE (eV) | 6.250 | 6.259 | 6.248 | 6.232 |
| Si–O RDF RMSE | 0.148 | 0.186 | 0.180 | — |
| O–O RDF RMSE | 0.024 | 0.022 | 0.024 | — |
| O VDOS overlap | 0.963 | 0.944 | 0.946 | — |
| Si VDOS overlap | 0.960 | 0.949 | 0.950 | — |

Both Quartz checkpoints are stable for 15 ns. The endpoint-selected checkpoint
is better on Si–O RDF, VDOS, and VACF and is competitive with the original R3.
The 100 ps NVE runs heat (312 K endpoint-selected, 341 K energy-selected), so
NVE is not long-time stable even though NVT is.

## Contents

- `code/h1h2/`: modified trainer, validation energy, checkpoint evaluators,
  VACF tool, architecture/propagation code, and physical analysis code.
- `configs/`: thermostat metadata.
- `runs/`: complete configs, metadata, histories, logs, and test metrics.
- `docs/`: audit, implementation, protocol, interim screen, published
  references, and final results.
- `results/final/`: all final endpoint, energy, NVE, NVT, VACF, and species
  analyses; `summary.json` is the compact aggregate.
- `results/audit/`: validation-only historical-checkpoint screens.
- `results/original_r3/`: original R3 configs, test metrics, NVE/NVT analyses,
  and trajectory summaries.
- `results/published_trajcast_2p5ns_20261126/`: published TrajCast reference
  analysis.

## Reproduction

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=code/h1h2:/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107
export LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib

python code/h1h2/train_relational.py \
  --run experiments/r3_opt_mass_20261127/water5
python code/h1h2/train_relational.py \
  --run experiments/r3_opt_mass_20261127/quartz30

python code/h1h2/evaluate_r3_checkpoint.py \
  --run experiments/r3_opt_mass_20261127/water5 \
  --checkpoint experiments/r3_opt_mass_20261127/water5/best_energy.pt \
  --split val --out <out>.json
```

The rollout commands and CSVR settings are in
`docs/EXPERIMENT_PROTOCOL.md`; the analysis commands are in the final result
directories and in `docs/RESULTS.md`.

## Caveats

- The original R3 checkpoints were trained under a different loss, so
  original-vs-new is not a controlled loss ablation. The controlled comparison
  is `best.pt` vs `best_energy.pt` within the same run.
- The Quartz 15 ns comparison uses the first 15 ns of the reference NVT
  trajectory.
- Water 100 ps NVT diffusion is not reported: the block is below the frozen
  100 ps MSD fit limit.
- The published TrajCast run uses our audited CSVR interface, not the authors'
  native code; it is a reference, not a retrained baseline.
- No potential/force evaluation is used during neural inference or autonomous
  rollout. Test data are never used for checkpoint selection.
