# Provenance and timing

## Environment

- Date: 2026-11-29.
- Project: `/data2/wyd/research/foundation_mlip_adaptation`.
- Python: `/data1/wyd/envs/mlip/bin/python` (Python 3.12, PyTorch 2.x).
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, shared co-tenant load.
- LAMMPS runtime: `/data1/wyd/envs/lammps-runtime/lib`.
- Reference data: `/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1`.

## Frozen models

| model | SHA-256 |
|---|---|
| R3-Opt original water | `4a885a5f1b8a5acf316fe4bfae2c5db9b3b63402f8ae00738fa7e1de4488521b` |
| Mass-weighted Water `best.pt` | `c79e711648f2552b60bd34b6d7c1fa641312b67578085774b71bbb39b8e1a7c5` |
| Mass-weighted Water `best_energy.pt` | `48093cec58f484086b8f1a248b1937cca32fee001e06bb68921fcb7cb0951774` |
| Published TrajCast water | `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea` |

No checkpoint was modified.

## Reference engine

Water SPC/Fw and quartz BKS were verified against the stored raw NVE
trajectories before any perturbed successor was generated:

- Water `val_04`: 5 fs continuation max errors ≤1.27×10⁻⁴ Å and
  ≤1.76×10⁻⁵ Å/fs; potential/force checks passed.
- Quartz `val_07`: 30 fs continuation max errors ≤6.92×10⁻⁵ Å and
  ≤4.68×10⁻⁶ Å/fs; potential/force checks passed.

Full records: `diagnosis/reference_integrator_water.json` and
`diagnosis/reference_integrator_quartz.json`.

## Commands

All commands used the preserved R3 code and the experiment-local diagnostic
modules.

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=code/h1h2:experiments/r3_momentum_transport_20261129/code:/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107
export LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib

python experiments/r3_momentum_transport_20261129/code/gate_a.py
python experiments/r3_momentum_transport_20261129/code/gate_b_reference.py
python experiments/r3_momentum_transport_20261129/code/gate_b_models.py
python experiments/r3_momentum_transport_20261129/code/gate_c.py
python experiments/r3_momentum_transport_20261129/code/gate_c.py \
  --models r3_original --steps 1000 \
  --out experiments/r3_momentum_transport_20261129/diagnosis/gate_c_5ps_r3.json
```

## Measured timing

Single-state, batch-1 timings on the shared RTX PRO 6000 (GPU 0), after warmup:

| operation | seconds per 5 fs step | steps/s |
|---|---:|---:|
| R3-Opt original neural step | 0.0287 | 34.9 |
| Published TrajCast step | 0.2999 | 3.33 |
| SPC/Fw reference 5 fs continuation | 0.0150 | 66.7 |

These timings include a co-tenant on the GPU. They are diagnostic timings, not
a throughput claim for a newly trained candidate. Full record:
`diagnosis/timing.json`.

## Evidence map

- `MOMENTUM_TRANSPORT_DIAGNOSIS.md`: full audit, gate tables, interpretation.
- `GO_NO_GO.md`: decision and what was intentionally not run.
- `IMPLEMENTATION_DIFF.md`: proof of unchanged model code and diagnostic-only
  additions.
- `intervention_results.json`: compact combined A/B/C evidence.
- `diagnosis/gate_a_results.json`: 64-state fixed-geometry decomposition.
- `diagnosis/gate_b_reference.npz` and `.json`: genuine perturbed reference
  successors and metadata.
- `diagnosis/gate_b_*.json`: per-model controlled-response results.
- `diagnosis/gate_c_results.json`: 1 ps mixed rollouts.
- `diagnosis/gate_c_5ps_r3.json`: 5 ps failure-onset extension.
- `diagnosis/implementation_audit.json`: reverse-edge and momentum checks.
- `diagnosis/thermal_velocity.json`: TRAIN-only thermal velocity scale.
- `diagnosis/model_code_hashes.json`: model-code integrity.

## Claim boundaries

- This is a mechanism diagnosis, not a new method or a trained model.
- Mixed-state rollouts are interventions, not equilibrium trajectories.
- The 5 ps extension is a diagnostic, not a production trajectory.
- No local momentum balance is interpreted as energy conservation,
  symplecticity, hydrodynamic correctness, or equipartition.
- No external baseline was retrained.
