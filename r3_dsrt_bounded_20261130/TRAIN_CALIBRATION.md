# TRAIN calibration statistics

Source: `data/train_calibration.json`, produced by `code/calibrate_bounded.py`
using the frozen 50k Dynamic checkpoint and the original 5,000 TRAIN graphs.

Rules:

```text
b_feature = max(4.0, 1.2 * max_abs(TRAIN standardized feature))
B_layer,path = max(1e-6, 1.2 * max_abs(TRAIN raw delta_W path))
```

## Relation features

| index | feature | TRAIN max abs | b |
|---:|---|---:|---:|
| 0 | r0 | 3.202 | 4.000 |
| 1 | rm | 3.124 | 4.000 |
| 2 | rm-r0 | 6.831 | 8.197 |
| 3 | rad0 | 7.078 | 8.494 |
| 4 | radm | 7.461 | 8.953 |
| 5 | speed0 | 7.129 | 8.555 |
| 6 | speedm | 7.747 | 9.296 |
| 7 | directional correlation | 65.372 | **78.447** |
| 8 | delta_d | 7.276 | 8.731 |

The directional-correlation feature has an unusually broad nominal range.
The other features are close to their `max(4, 1.2 max)` floor.

## Dynamic residual paths

Each layer has 30 tensor-product paths × 64 weights.

| layer | raw max abs min/median/max | B min/median/max |
|---|---:|---:|
| block 3 | 10.63 / 26.21 / **190.91** | 12.76 / 31.45 / **229.09** |
| block 4 | 0.00 / 12.71 / 78.72 | 1e-06 / 15.25 / 94.47 |

- Block 3 has several unusually broad paths; the largest is path 6
  (`B=229.09`, raw max 190.91), followed by paths 8, 24, 26, and 17.
- Block 4 paths 0–2 have exactly zero TRAIN activation and use the numerical
  floor `1e-6`.
- The broad paths mean the first conservative bound still permits a wide
  residual range. Raw maximum residual weights and global mean base weights
  are different statistics and are not compared as operator norms. Thresholds
  were not retuned against VAL or failure states.

## Saturation during training

Dynamic bounded, final 2,500-update interval:

| quantity | fraction |
|---|---:|
| relation features, any feature | 0.0 |
| block 3 correction | 9.70e-4 |
| block 3 path maximum | 2.87e-3 |
| block 4 correction | 1.69e-4 |
| block 4 path maximum | 9.91e-4 |

Saturation is therefore rare in nominal training. It is not being used as a
frequent substitute for prediction. Control training has no dynamic
saturation (static mode).
