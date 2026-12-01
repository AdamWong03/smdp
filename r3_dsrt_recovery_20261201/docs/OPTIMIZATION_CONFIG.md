# Resolved optimization configurations

## Original 50k DSRT training (reference)

Launch configuration recorded for the random-initialization/continuation runs:

```text
FP64, Adam AMSGrad, batch 2, weight decay 0
lr-existing 0.01, lr-new 0.01
gradient clip 0.5
loss = endpoint + 0.1 * midpoint
ReduceLROnPlateau factor 0.8, patience 20
```

The 25k continuation restored model, optimizer, scheduler and update count from
the preserved checkpoint. The 50k endpoint therefore used the original
optimizer state, not a fresh optimizer.

## Bounded DSRT fine-tune (failed experiment)

Actual executable settings (explicit arguments, not defaults):

```text
FP64, Adam AMSGrad, fresh optimizer, all parameters trainable
batch 2, lr 0.001, weight decay 0
gradient clip 10.0
loss = endpoint + 0.1 * midpoint
ReduceLROnPlateau factor 0.8, patience 20
updates 25,000
expanded TRAIN: 5,000 original + 5,000 new; 50% reverse augmentation
```

The trainer's default clip is also 10.0, but the run log/command confirms
`--clip 10.0` was passed explicitly. This differs from the original 50k run's
`0.5`.

## Recovery arms (this investigation)

All arms use the preserved 50k **Static** checkpoint, fresh optimizer, and:

```text
FP64, Adam AMSGrad, batch 2, all parameters trainable
lr 0.001, weight decay 0, gradient clip 0.5
loss = endpoint + 0.1 * midpoint
ReduceLROnPlateau factor 0.8, patience 20
seed 20261201; 1,000 updates
```

Arm definitions:

| arm | data | orientation |
|---|---|---|
| A | corrected original 5,000, genuine midpoints | forward only |
| B | corrected original + 5,000 new genuine | forward only |
| C | corrected original 5,000, genuine midpoints | 50% reverse |

Validation is reported separately on:

- the original cached validation set (interpolated midpoints);
- the corrected genuine-midpoint validation set.

## Gradient norms at initialization

Measured on two-sample batches with the 50k Static checkpoint:

| batch | final loss | midpoint loss | grad final | grad midpoint | ratio |
|---|---:|---:|---:|---:|---:|
| corrected original | `5.61e-5` | `0.4683` | `0.00403` | `0.2902` | `72.1` |
| extra ordinary | `6.91e-5` | `0.4810` | `0.00410` | `0.2916` | `71.1` |
| extra tail | `5.22e-5` | `0.4791` | `0.00390` | `0.3120` | `80.0` |
| extra tail reverse | `5.43e-5` | `0.4793` | `0.00400` | `0.3207` | `80.1` |

The 70–80× ratio is **unweighted**. After the objective's midpoint coefficient
of 0.1, the effective ratio is **7–8×**. The measured initialization gradient
norms are `~0.004` (endpoint) and `~0.29` (midpoint); the combined weighted norm
is only `~0.029`, well below clip 0.5. These initialization measurements do not
establish that clip 0.5 was activated, and they do not by themselves identify
clipping as the cause. The label mismatch remains the primary finding.
