# Lightweight DSRT port to the official TrajCast Water environment

## Preserved model

The model is the existing endpoint-supervised Lightweight DSRT / R3-Opt
implementation (`geometry_gated` block with predicted-future relation
conditioning). No layer, block, head, loss term, stability module or physics
constraint was added.

- Parameters: **2,357,616**.
- Scalar / vector / edge / radial channels: `192 / 48 / 96 / 16`.
- Proposal blocks: 2. Refinement blocks: 2.
- Relation conditioning: `predicted_future` (candidate endpoint feeds the
  refinement relation; no detach).
- Readouts: proposal endpoint and final correction endpoint.
- Graph cutoff: **4.5 Å**, the preserved historical Water configuration.
  The published baseline uses 6 Å; this is a recorded difference, not a hidden
  change.
- Horizon: 5.0 fs (official Water setting).

## Interface mapping

| DSRT expectation | official AtomicGraph | action |
|---|---|---|
| positions `q` [N,3], Å | `data.pos` | direct |
| velocities `v` [N,3], Å/fs | `data.velocities` | direct |
| species | `data.atomic_numbers` [N,1] | reshape to [N] |
| masses, amu | `data.atomic_masses` [N,1] | reshape to [N] |
| periodic edges | `data.edge_index` = [central, neighbor] | flip to [sender, receiver] once |
| periodic image shift, Å | `data.shifts` | direct; edge vector is `q[sender] - q[receiver] + shift`, identical to the official `pos[neighbor]-pos[central]+shifts` |
| timestep, fs | `data.timestep` | checked to equal 5.0 fs |
| targets | `data.displacements`, `data.update_velocities` | direct, physical units |
| target normalization | RMS of official TRAIN only | `0.05754249 Å`, `0.01304372 Å/fs` |

The DSRT forward already used the official edge convention after its
`edge_index.flip(0)`; no graph rebuild or sign change was required. The
official cache is FP64; the trainer casts graphs to FP32 exactly as the
historical DSRT trainer did.

## Training integration

- Launcher: `code/train_official_dsrt.py`.
- It applies only the e3nn/`torch.load` compatibility shim, then calls the
  preserved `train_relational.py` entry point.
- Cache: `cache_4p5/water_{train,val,test};P:64.pt`, built with the official
  `AtomicGraphDataset` from the official extxyz splits at 4.5 Å.
- Normalization: complete official TRAIN split, no VAL/TEST leakage.
- Loss: mass-weighted endpoint MSE, proposal weight 0.02. This is the
  historical DSRT Water recipe; the official baseline uses unweighted MSE.
- Optimizer: AdamW, AMSGrad, weight decay 0, peak LR 3e-4, initial LR 1e-5,
  5,000-step warmup + cosine to 1e-5, batch 8, FP32, gradient clip 10.
- Selection: official VAL endpoint loss. TEST is read only once, after the
  selected checkpoint is frozen.
- Budget: 250,000 updates (400 epochs × 625 updates), hard 24 GPU-hour budget.
  See `TRAINING_BUDGET.md`.

## Rollout integration

Physical comparisons use the **official `Forecast` engine**, not a private
rollout implementation. `code/dsrt_forecast_adapter.py` exposes the DSRT model
through the two attributes the official engine expects:

- `rms_targets` (buffer), and
- `edge_cutoff` (buffer).

The adapter writes DSRT's normalized `target` vector into the graph; the
official engine then applies the same position wrapping, CSVR thermostat,
`extra_dof=6`, angular-momentum removal and edge rebuild as for the published
checkpoint. The initial state, 5 fs timestep, 300 K target, `Tdamp=50 fs`,
100-step angular-momentum removal and seed are identical in both runs.

This is an interface adapter only; DSRT's physical outputs are unchanged.

## Source files

- `code/relational_transition.py` (preserved model)
- `code/train_relational.py` (preserved trainer)
- `code/dsrt_primitives.py`
- `code/selection_metrics.py`
- `code/validation_energy.py`
- `code/train_official_dsrt.py` (shim)
- `code/dsrt_forecast_adapter.py` (rollout adapter)
- `code/run_dsrt_rollout.py` (official Forecast runner)
- `code/build_official_cache*.py`
- `configs/dsrt_official_water_5fs.json`

The exact copies used by the run are archived in
`snapshot/official_trajcast_port_20261203/code_snapshot/` in the pushed branch.
