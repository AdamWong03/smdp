# R3-Opt mass-weighted training: experiment protocol

## 1. Fixed architecture and data

> Final results are in `RESULTS.md`.

- Architecture: original `RelationalTransition` with `geometry_gated` blocks,
  2 proposal + 2 refinement layers, 192 scalar / 48 vector / 96 edge / 16
  radial channels, cutoff 4.5 Å.
- Parameters: 2,357,616 in every arm.
- Water 5 fs and Quartz 30 fs, original independent NVE caches and splits:
  5,000 / 1,250 / 1,000.
- Seeds and data order match the original R3-Opt runs:
  water 20261103; quartz 20261102.
- No architecture, capacity, cutoff, horizon, or dataset change.

## 2. Training arms

`experiments/r3_opt_mass_20261127/{water5,quartz30}`:

- Mass-weighted state loss:
  \[
  \mathcal L=0.5[\mathrm{MSE}(\sqrt m\Delta q/\sigma_{q,m})+
  \mathrm{MSE}(\sqrt m v/\sigma_{v,m})]
  +0.02\,\mathcal L_{\text{proposal}}.
  \]
  TRAIN-only scales are in `config.json → normalization.mass_weighted`.
- AdamW AMSGrad, lr 3e-4, 5,000-step warmup, cosine to 1e-5, batch 8, FP32,
  clip 10, 250,000 updates, 400 epochs.
- Checkpoints every 10 epochs under `checkpoints/`.
- `best.pt`: endpoint-selected on the fixed validation normalized endpoint
  MSE, every epoch.
- `best_energy.pt`: lowest offline validation total-energy error per atom,
  evaluated every 10 epochs on 32 fixed validation endpoints.
- `validation_energy` uses the reference potential only offline:
  WaterReference for water, BKS for quartz. It is never called by the neural
  propagator or autonomous rollouts.

## 3. Validation-only diagnostics

No test trajectory is used for checkpoint selection.

- Water validation start: `water/raw_nve/val_04/trajectory.h5`, frame 0.
- Quartz validation start: `quartz/raw_nve/val_07/trajectory.h5`, frame 0.
- 20 ps NVE:
  - water 4,000 steps at 5 fs
  - quartz 667 steps at 30 fs
- 100 ps NVT screen (50 ps thermalization + 100 ps production):
  - water 10,000 + 20,000 steps at 5 fs; CSVR tau 50 fs
  - quartz 1,667 + 3,333 steps at 30 fs; CSVR tau 100 fs
- Standard CSVR only; raw neural propagation for NVE.
- Endpoint test metrics are computed only after validation-only selection.

Commands:

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=code/h1h2:/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107
export LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib

python code/h1h2/rollout_relational.py \
  --checkpoint <checkpoint> \
  --initial /data1/.../water/raw_nve/val_04/trajectory.h5 \
  --initial-frame 0 --output <run>/val04_nve20ps/trajectory.h5 \
  --ensemble nve --steps 4000 --seed 2026112801 --device cuda

python code/h1h2/rollout_relational.py \
  --checkpoint <checkpoint> \
  --initial /data1/.../water/raw_nve/val_04/trajectory.h5 \
  --initial-frame 0 --output <run>/val04_nvt100ps/trajectory.h5 \
  --ensemble nvt --thermostat-metadata experiments/r3_opt_mass_20261127/thermostat_water.json \
  --thermalization-steps 10000 --steps 20000 --seed 2026112803 --device cuda
```

Quartz uses `val_07`, 667/1,667/3,333 steps, `thermostat_quartz.json`.

Analysis:

- Water: `analyze_water.py --tasks motion rdf vdos full_energy diffusion`
  for NVE/NVT as applicable.
- Quartz: `analysis_tasks.py --tasks thermo rdf energy vdos_macro`
  (energy offline, reference BKS/raw NVE or NVT).
- RDF/VDOS bands are reported only at the sampled Nyquist limit.

## 4. Viability and long runs

A checkpoint is advanced only if the 20 ps NVE and 100 ps NVT screen are
stable and physically credible (temperature/energy, kinetic partition, RDF,
VDOS, diffusion where justified). Low endpoint error alone is not sufficient.

If viable:

- Water: 100 ps NVE and 2.5 ns NVT (CSVR tau 50 fs).
- Quartz: 100 ps NVE and 15 ns NVT (CSVR tau 100 fs).

If the model remains locally accurate but long-time physics is wrong, preserve
the result and stop; no post-hoc correction or rescue module.

## 5. Endpoint-optimal versus energy-aware selection

The two saved checkpoints from the same run are compared on identical
validation starts and on the endpoint test metrics:

- `best.pt` (endpoint-selected)
- `best_energy.pt` (offline validation-energy-selected)

The comparison is reported even if the two checkpoints are identical or one
selection is clearly worse.

## 6. Historical checkpoint diagnostics

The original R3-Opt `best.pt` checkpoints are evaluated with the same 20 ps
NVE validation starts and analysis tasks. Historical 20k/250k/Current-Only/
Phase-Space results are reused only where their cutoff, data, and protocol are
compatible; differences are stated explicitly.

## 7. Reporting

Each run reports:

- endpoint position/velocity MAE and RMSE (test, after selection)
- validation energy error (offline)
- NVE energy drift and KE partition
- species KE, water translation/rotation/internal KE
- RDF, VACF, VDOS, MSD/diffusion where statistically justified
- actual inference throughput (steps/s and ns/day, with hardware/co-tenancy)
- checkpoint provenance and hashes

Negative results are preserved.