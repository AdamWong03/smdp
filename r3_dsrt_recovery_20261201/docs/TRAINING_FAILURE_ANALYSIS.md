# Training failure analysis

Date: 2026-12-01  
Scope: shared midpoint degradation in the expanded bounded experiment.

## 1. Finding

The shared static/dynamic midpoint degradation is explained by a label
convention mismatch:

- original cached TRAIN/VAL/TEST midpoints are linear interpolations
  `(q0+qh)/2`, `(v0+vh)/2`;
- the new expanded TRAIN transitions use genuine raw `f+5` midpoints.

The 50k checkpoints were trained and validated on the interpolated labels.
When the expanded protocol introduced genuine labels, the midpoint objective
switched to a different physical target while the original validation set
still used the interpolated target. Both models degraded because both share
the same midpoint head and the same label source; the dynamic kernel is not
the cause.

This is established by the data audit and frozen-model subgroup evaluation,
not inferred from the training curves alone.

## 2. Data audit

See `DATA_CONSISTENCY_AUDIT.md` for the full chain.

- Source frames/times exact, cadence 0.5 fs.
- Atom order/species/masses/cell/units exact.
- Original initial/final/displacement/edge fields reconstruct exactly.
- Original midpoint differs: position max `0.1103 Å`, RMSE `0.01338 Å`;
  velocity max `0.0770 Å/fs`, RMSE `0.00835 Å/fs`.
- New expanded graphs reconstruct exactly in every field.

## 3. Frozen 50k subgroup results

1,000 samples per group, forward orientation; static and dynamic 50k
checkpoints, no training.

| group | final disp/vel RMSE | mid disp RMSE | mid vel RMSE | mid vel NMSE |
|---|---:|---:|---:|---:|
| Original cached | `0.000322/0.000116` | `0.000611` | `0.000284` | `4.87e-4` |
| Original genuine | `0.000322/0.000116` | `0.013521` | `0.008428` | `0.4288` |
| New ordinary | `0.000321/0.000117` | `0.013441` | `0.008399` | `0.4258` |
| New tail | `0.000330/0.000120` | `0.013462` | `0.008387` | `0.4245` |

Dynamic 50k is essentially identical:

| group | final disp/vel RMSE | mid disp RMSE | mid vel RMSE | mid vel NMSE |
|---|---:|---:|---:|---:|
| Original cached | `0.000258/0.0000970` | `0.000531` | `0.000277` | `4.62e-4` |
| Original genuine | `0.000258/0.0000970` | `0.013537` | `0.008457` | `0.4317` |
| New ordinary | `0.000258/0.0000974` | `0.013457` | `0.008428` | `0.4288` |
| New tail | `0.000269/0.000100` | `0.013476` | `0.008415` | `0.4274` |

Final endpoint errors do not change between cached and genuine labels, as
expected: only the midpoint target changed.

### Position vs velocity

The failure is predominantly midpoint **velocity**:

- static mid displacement NMSE `0.058`, mid velocity NMSE `0.429`;
- dynamic mid displacement NMSE `0.058`, mid velocity NMSE `0.432`.

### Per species

Mid velocity NMSE is H-dominated:

| model/group | H | O |
|---|---:|---:|
| static, cached | `7.03e-4` | `5.51e-5` |
| static, genuine | `0.640` | `0.00538` |
| static, tail | `0.634` | `0.00535` |
| dynamic, genuine | `0.645` | `0.00539` |

Mid displacement shows the same H dominance (`0.087` H vs `0.00078` O for
genuine labels).

### Systematic, not outlier-driven

Genuine/ordinary/tail mid-velocity NMSE medians are ~`0.424–0.432`; 90th
percentiles ~`0.47–0.48`; 99th percentiles ~`0.51–0.52`. A small number of
samples do not dominate. Examples of the largest genuine/extra errors:

| group | index | trajectory | frame |
|---|---:|---:|---:|
| original genuine | 851 | 0 | 51,741 |
| original genuine | 946 | 0 | 56,703 |
| extra ordinary | 968 | 0 | 53,493 |
| extra tail | 1,188 | 0 | 70,643 |

These are different times and both ordinary/tail categories, not one corrupted
frame. Forward and reverse orientations are nearly identical (reverse NMSE
within `~0.001` of forward).

Tail selection is therefore not the cause: ordinary, tail, forward and reverse
groups all show the same genuine-vs-cached gap.

## 4. Optimization configuration

See `OPTIMIZATION_CONFIG.md`.

The bounded fine-tune used explicit `--clip 10.0`, `lr 0.001`, fresh Adam
AMSGrad, all parameters. The original 50k training used clip `0.5`.

At initialization, the **unweighted** midpoint gradient is ~70–80× the
endpoint gradient on corrected original, new ordinary, new tail, and
reverse-tail batches. After the 0.1 midpoint coefficient the effective ratio
is **7–8×**:

```text
grad_mid / grad_final (unweighted) ≈ 71–80
weighted ratio ≈ 7–8
mid loss ≈ 0.47–0.48; final loss ≈ 5–7e-5
combined weighted gradient norm ≈ 0.029
```

The initialization combined norm is below clip 0.5, so these measurements do
not establish that clip 0.5 was activated. Clipping remains a possible
secondary factor during training, but the primary cause is the label
mismatch.

## 5. Controlled recovery

Three 1,000-update arms from the static 50k checkpoint, corrected genuine
midpoint labels, fresh optimizer, lr 0.001, clip 0.5:

| arm | data | orientation |
|---|---|---|
| A | corrected original 5,000 | forward |
| B | corrected original + 5,000 new | forward |
| C | corrected original 5,000 | 50% reverse |

Results are in `results/recovery_arms.json` and
`recovery/{arm}/history.jsonl`.

## 6. Recovery arm results

All arms start from the preserved 50k Static checkpoint and use the same
fresh optimizer, lr 0.001, clip 0.5, batch 2, seed, and 1,000 updates.

Genuine-midpoint validation (the corrected target):

| update | A original mid / pos MAE | B expanded mid / pos MAE | C original+reverse mid / pos MAE |
|---:|---|---|---|
| 0 | `0.41346 / 0.0002314` | `0.41346 / 0.0002314` | `0.41346 / 0.0002314` |
| 100 | `0.008082 / 0.0004675` | `0.008377 / 0.0004623` | `0.008219 / 0.0004619` |
| 250 | `0.002486 / 0.0003402` | `0.002561 / 0.0003285` | `0.002502 / 0.0003216` |
| 500 | `0.001169 / 0.0002646` | `0.001160 / 0.0002784` | `0.001167 / 0.0002682` |
| 1000 | **0.000668 / 0.0002366** | **0.000596 / 0.0002530** | **0.000629 / 0.0002379** |

Final endpoint loss / velocity MAE at 1,000:

| arm | final loss | velocity MAE |
|---|---:|---:|
| init | `5.31e-5` | `8.07e-5` |
| A | `7.20e-5` | `9.95e-5` |
| B | `7.36e-5` | `9.81e-5` |
| C | `7.07e-5` | `9.77e-5` |

The cached (interpolated) validation midpoint loss rises to `~0.41–0.42` in
all arms. This is expected: the model now predicts genuine midpoint velocity,
not the old interpolation. The correct comparison is the genuine validation
set.

## 7. Conclusion

The shared midpoint-learning failure has an identifiable and correctable
cause: **the original transition cache contains interpolated midpoint labels
while the expanded data contains genuine raw 2.5 fs labels.** The failure is
systematic across ordinary/tail, forward/reverse, static/dynamic, and
H-dominated; it is not caused by tail selection or reverse augmentation.

After correcting the original midpoint labels, all three short arms reduce the
genuine midpoint loss from `0.413` to `0.00060–0.00067` within 1,000 updates,
while endpoint position MAE returns to `0.000237–0.000253 Å` (init
`0.000231 Å`). Endpoint velocity remains `~21–23%` above initialization at
1,000 updates, so exact endpoint restoration is not yet established. The
catastrophic shared degradation is removed and the midpoint target is
restored; a longer controlled run would be required to match the initialization
endpoint exactly.

The original DSRT training foundation is therefore restorable in the sense
that the failure has a concrete, correctable cause and corrected labels do not
reproduce it. No full-length training campaign is authorized or run in this
round.
