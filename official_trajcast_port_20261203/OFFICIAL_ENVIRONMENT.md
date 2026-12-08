# Official TrajCast Water 5 fs environment

## Pinned implementation

- Repository: `https://github.com/IBM/trajcast`
- Commit: `c52f107a02176671b21a420b2d4c67e0327b04f7`
  (`2025-09-23`, "Updating thermostat with logging and capability for temperature ramp").
- Local path: `/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107`.
- Archive dependencies originally used by the project:
  `/data1/wyd/envs/trajcast-c52f107` (torch 2.5.1+cu121, e3nn 0.5.9,
  torch_geometric 2.6.1).

The pinned environment cannot execute on the available Blackwell GPUs
(`sm_120` is not in torch 2.5.1). The official source was therefore run
unchanged under:

- `/data1/wyd/envs/mlip`
- torch 2.13.0+cu130, CUDA 13.0
- e3nn 0.4.4, torch_geometric 2.8.1, ASE 3.29.0, NumPy 2.2.6, SciPy 1.18.0
- NVIDIA RTX PRO 6000 Blackwell Server Edition.

Two compatibility shims are applied only in the launcher, never in the
official source:

1. `torch.serialization.add_safe_globals([slice])` for e3nn 0.4.x's
   `constants.pt`.
2. A `torch.load` wrapper that defaults `weights_only=False` for the official
   cache/checkpoint formats.

No model, loss, graph, thermostat, or rollout equation was changed.

## Published checkpoint

- File: `reference/trajcast_published_water/published_checkpoint.pt`
- SHA-256: `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea`
- Official source: Hugging Face `ibm-research/trajcast.models-arxiv2025`,
  revision `621f5933a1020c68ab7f9bc5071b1362499bbfa7`,
  `water/state_dict_e3nn.pt` (18,717,216 bytes), SHA-256
  `769d00ab4b8836e19cffe00accb84e13ad7400c8c1065e0d57f42631bd7f59bd`.
  The wrapper's 179 tensors match the official state dict element-wise.
- Inner state dict is identical to `state_dict_e3nn.pt` (179 tensors).
- Model type: `EfficientTrajCastModel`.
- Parameters: 2,258,856.
- Config: 64 hidden channels, 4 message-passing layers, `lmax=2`,
  cutoff 6 Å, 8 edge RBFs, 8 velocity RBFs, `vel_max=0.135`, e3nn backend,
  `conserve_ang_mom=false`, `net_lin_mom=[0,0,0]`.
- Normalization buffers: displacement RMS `0.0575 Å`,
  velocity RMS `0.0130 Å/fs`. These are exactly the RMS values of the official
  TRAIN split, confirming that the checkpoint was trained on the official split.
- The official test errors identify the published checkpoint as the seed-3
  row of `source_data/fig6b_mae.csv` (5 fs, 5,000 training configurations,
  cutoff 6).

## Official data

Downloaded from `ibm-research/trajcast.datasets-arxiv2025` (dataset repo,
`main`). Local root:
`reference/trajcast_published_water/dataset`.

| split | frames | atoms | SHA-256 |
|---|---:|---:|---|
| TRAIN | 5,000 | 192 | `3759073745f01e39c0a0d4f5737058ce59a4ef02c4eb2bf236c1abc083dea346` |
| VAL | 1,250 | 192 | `7eb6a3277d0f8895d9aa965ce7a55b97692c60c31a8bee83494217676d03890d` |
| TEST | 1,000 | 192 | `d93cdb55778c313fa3a0b618f3e9dc5e984dd9ed4a44695d738098db31f40f25` |

The pre-existing local `water_test.extxyz` hash matches the Hugging Face LFS
hash exactly. Each frame is 64 H2O, cubic cell 12.4172 Å, timestep 5.0 fs,
`pbc="T T T"`, with positions, velocities, displacements and update velocities
in LAMMPS `real` units.

The frames are independent snapshots, not a contiguous trajectory: the RMS
minimum-image displacement between adjacent file entries is 3.18 Å, essentially
the same as between random pairs (3.25 Å). They must not be used as a time
series for VACF/VDOS/diffusion.

## Endpoint reproduction

Protocol: official `AtomicGraphDataset` cache (`water_test;P:64.pt`, 6 Å),
official `EfficientTrajCastModel`, FP64, raw reference targets cloned before the
forward pass (the model's `NormalizationLayer` mutates input targets in place),
1,000 test frames.

| quantity | reproduced | published seed 3 |
|---|---:|---:|
| displacement MAE | `6.9868e-5 Å` | `6.99e-5 Å` |
| displacement RMSE | `1.0033e-4 Å` | `1.00332e-4 Å` |
| velocity MAE | `3.4564e-5 Å/fs` | `3.46e-5 Å/fs` |
| velocity RMSE | `5.0445e-5 Å/fs` | `5.04e-5 Å/fs` |

Per-species endpoint check on the first 200 test frames (batch 1):
H displacement MAE `9.255e-5 Å`, O `2.362e-5 Å`; H velocity MAE
`4.660e-5 Å/fs`, O `1.020e-5 Å/fs`.

Result files:
`results/published_endpoint_test.json`,
`results/published_endpoint_test_perspecies.json`.

## Rollout protocol

Official `Forecast` engine, 5 fs steps, `units=real`, `extra_dof=6`,
CSVR thermostat `Tdamp=50 fs` (10 × Δt, the strongest recommended setting),
target 300 K, angular momentum removed every 100 steps, linear momentum target
zero, initial state = official test frame 0 (302.79 K).

### 10 ps NVT

- 2,000 steps, no failures, wall time 12.3 min (2.7 steps/s under shared GPU).
- Production (after 1 ps) temperature: **300.88 ± 17.09 K**.
  Theoretical canonical fluctuation for 570 DOF: 17.8 K.
- Kinetic partition: translation `2.480 eV`, rotation `2.437 eV`,
  internal `2.472 eV`; official test ensemble: `2.433 / 2.502 / 2.393 eV`.
- O–H bond `1.0343 ± 0.0268 Å`, H–O–H angle `109.15 ± 4.57°`;
  official test ensemble `1.0340 Å`, `109.15°`.
- RDF vs official test ensemble (1.2–8 Å): O–O RMSE `0.0397`,
  O–H RMSE `0.0201`, H–H RMSE `0.0246`.
- O–O first peak `2.70 Å`, `g=3.18`; official ensemble `2.74 Å`, `g=3.16`.
- 10 ps COM MSD fit gives `D=0.146 Å²/ps`; this is a **screen only**, not a
  converged diffusion coefficient (the fit has a large intercept and only
  10 ps of data).

### 10 ps NVE

- 2,000 steps, no numerical failure.
- Temperature rises from 302.8 K to a 10 ps mean of `326.7 ± 22.8 K`
  (last 2 ps mean ≈ 353 K), i.e. the published checkpoint itself heats in
  unthermostatted 10 ps water NVE.
- Kinetic partition is correspondingly elevated (`2.692 / 2.647 / 2.685 eV`).
- RDF remains water-like but broadened: O–O RMSE `0.0474`,
  O–H `0.0306`, H–H `0.0269`.
- Conclusion: numerical completion is not physical accuracy; NVE success is not
  a prerequisite for the NVT evaluation.

Result files:
`results/published_nvt_10ps/analysis.json`,
`results/published_nve_10ps/analysis.json`.

## Timing

Endpoint forward, batch 1, FP64, Blackwell, shared GPU:
`0.275 s/frame` over 1,000 frames (2.58 frames/s) in the full metrics pass;
the isolated 50-repeat model-only forward is `0.2758 s` (3.63 steps/s),
peak 2.30 GB. NVT rollout including graph rebuild and thermostat:
`2.7–2.9 steps/s` (≈ `1.2–1.3 ns/day` for this 192-atom system at
5 fs/step), measured under shared-GPU contention. These are
environment-check numbers; matched DSRT timing is in `RESULTS.md`.
