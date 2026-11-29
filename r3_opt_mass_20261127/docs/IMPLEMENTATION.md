# R3-Opt mass-weighted training: implementation

## 1. What changed

The architecture and data path are the original R3-Opt implementation. Only
the training loss metric and validation bookkeeping changed.

Files:

- `code/h1h2/train_relational.py`
  - optional `loss.mode = "mass_weighted"`;
  - `mass_weighted_objective`;
  - mass-weighted TRAIN scales in `train_statistics`;
  - mass-weighted validation metrics in `evaluate`;
  - optional offline validation energy every `energy_every_epochs`;
  - `best_energy.pt` and periodic `checkpoints/epoch_XXXX.pt`;
  - default behavior unchanged when the new config keys are absent.
- `code/h1h2/validation_energy.py`
  - offline WaterReference/BKS energy on fixed validation endpoints;
  - never imported/called by the neural propagator or rollouts.
- `code/h1h2/evaluate_r3_checkpoint.py`
  - endpoint and validation-energy evaluation of an arbitrary R3 checkpoint.

No model class, block, cutoff, horizon, parameter count, optimizer, or data
split was changed.

## 2. Mass-weighted loss

For a batch:

\[
\sqrt m = \mathrm{diag}(m_i)^{1/2}
\]

\[
q_{\rm err}=\frac{\sqrt m(\Delta q_{\rm pred}-\Delta q_{\rm ref})}{\sigma_{q,m}},
\quad
v_{\rm err}=\frac{\sqrt m(v_{\rm pred}-v_{\rm ref})}{\sigma_{v,m}}.
\]

\[
\mathcal L_{\rm final}=0.5(\mathrm{MSE}(q_{\rm err})+
\mathrm{MSE}(v_{\rm err})),
\]

\[
\mathcal L=\mathcal L_{\rm final}+0.02\,\mathcal L_{\rm proposal}.
\]

TRAIN-only scales:

| system | \(\sigma_{q,m}\) | \(\sigma_{v,m}\) |
|---|---:|---:|
| water | 0.0703317970 | 0.0155162346 |
| quartz | 0.3047919571 | 0.0156145887 |

The original physical `rms_targets` remain in the model buffers for decoding
and endpoint diagnostics:

| system | \(\sigma_q\) | \(\sigma_v\) |
|---|---:|---:|
| water | 0.0560818650 | 0.0128717571 |
| quartz | 0.0710899383 | 0.0036142699 |

## 3. Checkpoint selection

- `best.pt`: lowest fixed validation endpoint loss
  \(0.5(\mathrm{MSE}_q+\mathrm{MSE}_v)\) using the original physical
  normalization. Evaluated every epoch.
- `best_energy.pt`: lowest offline validation total-energy error per atom,
  evaluated every 10 epochs on 32 fixed validation endpoints.
- `checkpoints/epoch_XXXX.pt`: every 10 epochs, full model/optimizer/RNG state.
- Test data are read only after selection, by the original trainer.

The energy evaluator:

1. runs the neural model on validation batches (offline, no potential);
2. evaluates reference PE on predicted and reference endpoint coordinates
   using WaterReference (water) or BKS (quartz);
3. computes KE from predicted/reference velocities and masses;
4. reports signed/absolute total-energy error and saves the per-sample rows.

It is a validation diagnostic/selection rule, not an inference component.

## 4. Reproduction

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=code/h1h2:/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107
export LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib

python code/h1h2/train_relational.py \
  --run experiments/r3_opt_mass_20261127/water5

python code/h1h2/train_relational.py \
  --run experiments/r3_opt_mass_20261127/quartz30
```

Resume is checkpointed:

```bash
python code/h1h2/train_relational.py \
  --run experiments/r3_opt_mass_20261127/water5 --resume
```

Evaluation of an arbitrary checkpoint:

```bash
python code/h1h2/evaluate_r3_checkpoint.py \
  --run experiments/r3_opt_mass_20261127/water5 \
  --checkpoint experiments/r3_opt_mass_20261127/water5/best_energy.pt \
  --split val --out <out>.json
```

## 5. Verification before formal training

- 5k-update water smoke (`experiments/r3_opt_mass_smoke_20261127/water5`):
  - finite loss/gradients;
  - mass-weighted and original endpoint metrics both logged;
  - offline energy ran and decreased from 0.00205 to 0.000237 eV/atom;
  - checkpoint and `best_energy.pt` written;
  - no test access during the smoke.
- Formal configs use the original R3 caches and seeds; parameter count is
  2,357,616.
- The original R3 code path remains available by omitting `loss.mode` and the
  energy/checkpoint keys.

## 6. Known limitations

- The mass-weighted loss is a training metric, not a physical invariant; it
  does not guarantee improved long-time dynamics.
- The validation energy error is a one-step offline endpoint diagnostic, not a
  long NVE drift measurement.
- Energy-aware selection is evaluated alongside endpoint selection; neither is
  assumed superior.
- The model family, data, and evaluation protocol are otherwise unchanged.
