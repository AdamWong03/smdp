# Genuine-midpoint DSRT training

Date: 2026-12-01  
Base architecture/checkpoints: commit `896194d`  
Experiment: `experiments/r3_dsrt_genuine_20261201`

## Purpose

Train the original unbounded DSRT with corrected genuine 2.5 fs midpoint
labels, from the preserved 50k dynamic and static checkpoints. This is a new
authorized experiment; the previous 1,000-update recovery arms were preliminary
evidence only.

## Data

- Corrected original TRAIN: 5,000 transitions, genuine raw `f+5` midpoint.
- Corrected VAL: 1,250 transitions, genuine raw `f+5` midpoint.
- No expanded tail data, no reverse augmentation, no architecture change.
- Existing output scales, loss scales, and relation-standardization buffers
  from each 50k checkpoint.

Data files are the corrected caches built in
`experiments/r3_dsrt_recovery_20261201/data/` and linked into this experiment:
`train_genuine_mid.pt`, `val_genuine_mid.pt`.

## Training

Both runs:

```text
FP64, original unbounded DSRT, Adam AMSGrad, fresh optimizer
batch 2, lr 0.001, weight decay 0, gradient clip 0.5
loss = endpoint + 0.1 * midpoint
forward-only, identical data ordering (same seed/generator)
10,000 updates
```

| run | initialization | mode |
|---|---|---|
| dynamic_genuine | preserved Dynamic 50k `milestone_50000.pt` | dynamic |
| control_genuine | preserved Static 50k `milestone_50000.pt` | control |

Milestones and validation at 0, 1k, 2.5k, 5k, 7.5k, 10k. Endpoint and genuine
midpoint metrics are recorded separately in `history.jsonl`.

## Evaluation plan

- 5k and 10k milestone checkpoints.
- Two-start 20 ps NVE.
- Independent two-start 20 ps NVT.
- 100 ps NVT with 50 ps thermalization only for viable checkpoints.
- Standard analysis: energy, kinetic partition, RDF, VACF, VDOS, minimum
  distance, pre-thermostat temperature, corrected throughput.

## Gradient-note correction

The prior 70–80× endpoint/midpoint gradient ratio is unweighted. With the 0.1
midpoint coefficient the effective ratio is 7–8×. The measured initialization
combined gradient norm (~0.029) is below clip 0.5; those measurements do not
establish that clip 0.5 was activated.
