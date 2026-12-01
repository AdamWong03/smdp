# Genuine-midpoint DSRT results

Date: 2026-12-02  
Experiment: `experiments/r3_dsrt_genuine_20261201`  
Base: preserved 896194d checkpoints and original unbounded DSRT

## 1. Training

Both runs used corrected genuine 2.5 fs midpoint TRAIN/VAL, 10,000 updates,
fresh Adam AMSGrad, lr 0.001, batch 2, clip 0.5, weight decay 0, forward-only.

| model | init pos MAE | 10k pos MAE | init vel MAE | 10k vel MAE | init mid loss | 10k mid loss |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic | 0.00018699 | **0.00015792** | 7.030e-5 | **6.058e-5** | 0.41567 | **0.000188** |
| Control | 0.00023138 | **0.00017559** | 8.072e-5 | **7.962e-5** | 0.41346 | **0.000165** |

The genuine-midpoint correction removes the shared midpoint degradation
without architecture changes. Dynamic endpoint improves over its 50k
initialization; control also improves.

### 1k / 2.5k / 5k / 7.5k / 10k validation

| update | Dynamic pos/vel MAE | Control pos/vel MAE | Dynamic mid loss | Control mid loss |
|---:|---|---|---:|---:|
| 0 | 0.00018699 / 7.03e-5 | 0.00023138 / 8.07e-5 | 0.4157 | 0.4135 |
| 1000 | 0.00021949 / 8.61e-5 | 0.00023659 / 9.95e-5 | 0.000630 | 0.000668 |
| 2500 | 0.00020767 / 8.06e-5 | 0.00020903 / 9.17e-5 | 0.000338 | 0.000309 |
| 5000 | 0.00019012 / 7.48e-5 | 0.00022835 / 8.75e-5 | 0.000240 | 0.000222 |
| 7500 | 0.00017582 / 7.62e-5 | 0.00018342 / 7.95e-5 | 0.000204 | 0.000195 |
| 10000 | **0.00015792 / 6.06e-5** | **0.00017559 / 7.96e-5** | **0.000188** | **0.000165** |

## 2. Endpoint benchmark, 1,250 genuine VAL states

| checkpoint | disp RMSE (Å) | vel RMSE (Å/fs) | bond length MAE | bond angle MAE |
|---|---:|---:|---:|---:|
| Dynamic 5k | 0.0002514 | 1.018e-4 | 0.0002947 | 0.0277° |
| Dynamic 10k | **0.0002141** | **8.295e-5** | **0.0002470** | **0.0190°** |
| Control 5k | 0.0003132 | 1.201e-4 | 0.0002977 | 0.0318° |
| Control 10k | 0.0002390 | 1.101e-4 | 0.0002281 | 0.0234° |

## 3. NVE, 20 ps, two fixed starts

| checkpoint | f0 | f20000 |
|---|---|---|
| Dynamic 5k | complete; E +0.472 eV | complete; E +0.690 eV |
| Dynamic 10k | fail 7.995 ps; E +11.375 eV | fail 12.73 ps; E +13.647 eV |
| Control 5k | fail 2.38 ps; E +18.30 eV | fail 4.33 ps; E +956 eV |
| Control 10k | complete; E −13.83 eV | complete; E −14.36 eV |

Dynamic 5k NVE preserves total energy but has collapsed kinetic partition:
translation/rotation/internal `0.222/0.545/6.545` (f0) and
`0.213/0.477/6.820` (f20000) versus reference `2.216/2.234/2.339`.
Dynamic 10k fails with translation/rotation heated and internal low.
Control 10k completes only by strong dissipation (`~−14 eV`) and near-zero
translation/rotation/internal.

## 4. NVT, 20 ps, two fixed starts

| checkpoint | translation / rotation / internal (f0) | O–O RDF RMSE | H/O VDOS |
|---|---:|---:|---:|
| Dynamic 5k | `0.284 / 0.694 / 6.439` | 0.664 | 0.397/0.468 |
| Dynamic 10k | `3.104 / 3.055 / 1.331` | 0.150 | 0.729/0.915 |
| Control 5k | `1.192 / 1.342 / 5.328` | 0.349 | 0.639/0.830 |
| Control 10k | `1.727 / 1.758 / 3.568` | 0.181 | 0.825/0.917 |

Reference: `2.359 / 2.400 / 2.716`.

No 20 ps NVT checkpoint is physically accurate. Dynamic 10k overheats
translation/rotation and freezes internal motion; dynamic 5k does the opposite;
control 10k is intermediate but still off. Dynamic 10k was not advanced to
100 ps. Control 10k was advanced because it was the closest 20 ps candidate;
its 100 ps result is in section 5.

## 5. Control 10k 100 ps NVT

Both fixed starts completed 50 ps thermalization + 100 ps production stably:

| metric | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation KE | 1.450 | 1.434 | 2.373 |
| rotation KE | 1.554 | 1.547 | 2.429 |
| internal KE | 3.998 | 4.050 | 2.604 |
| O–O RDF RMSE | 0.277 | 0.336 | — |
| O–H RDF RMSE | 0.668 | 0.719 | — |
| H/O VDOS | 0.725/0.867 | 0.718/0.856 | — |
| H/O VACF RMSE | 0.082/0.047 | 0.083/0.049 | — |

Throughput: `2.05 total / 1.37 production ns/day` (f0) and
`2.08 / 1.39 ns/day` (f20000).

The 100 ps trajectory is numerically stable but still physically wrong:
translation/rotation are low and internal motion is high. Numerical completion
is not physical success. Dynamic 10k was not advanced to 100 ps because its
20 ps partition was already worse (translation/rotation ~3.1 eV, internal
~1.33 eV, O–H RDF RMSE ~1.36).

## 6. Conclusion

Genuine midpoint labels fix the **learning/target** failure: midpoint loss drops
from ~0.41 to ~1.6–1.9e-4 and endpoint accuracy improves for both models.
They do not by themselves fix autonomous physical behavior: dynamic NVE is
unstable at 10k and partition-collapsed at 5k; control NVE completes only by
strong dissipation; all 20 ps NVT screens and the stable control 100 ps NVT
remain kinetically wrong. The physical failure is therefore separate from the
midpoint-label defect.

The original DSRT foundation can be trained correctly on genuine midpoint
labels without architecture changes, but no checkpoint in this round is
physically viable. No 100k, 2.5 ns, Quartz, bounded V2, additional loss, or
dataset expansion was introduced.
