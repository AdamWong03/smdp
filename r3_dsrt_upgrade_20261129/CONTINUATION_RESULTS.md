# DSRT continuation results

Status: continuation complete. Both runs reached 50,000 cumulative optimizer
updates. Dynamic 50k is a physical NO-GO; control 50k also fails. Final
decision: `GO_NO_GO.md`.

## 1. Continuation setup

- Architecture unchanged from commit `8a3ea6b`; no kernel, midpoint readout,
  backbone, representation, or objective changes.
- Both runs resumed from the preserved 25k `last` checkpoint.
- Model, optimizer, scheduler, update count, and historical best validation
  score restored.
- Original 25k artifacts preserved as `*_25k.pt`, `history_25k.jsonl`,
  `status_25k.json`.
- Exact RNG/sampler restoration is impossible for the archived checkpoints;
  this is recorded explicitly. New checkpoints save Torch/CUDA/NumPy/Python
  RNG state and the DataLoader generator state.
- Combined validation loss remains the selection rule. Final and midpoint
  losses are now logged separately.
- Milestones saved every 5,000 updates.
- Continuation wall time: dynamic 27,602 s (7.7 h), control 38,133 s (10.6 h;
  shared GPU). Including the initial 25k runs, dynamic used ~19.6 h and control
  ~17.0 h, below the authorized 48 h/run ceiling. No 100k run was started.

## 2. Engineering corrections

- Throughput conversion corrected from `fs/1000` to `fs/1e6`; corrected
  historical table is in `ENGINEERING_FIXES.md`.
- Rollout safety distance now uses wrapped coordinates consistently; an
  independent brute-force minimum-image check gives zero difference.
- Reference-potential provenance corrected: primary TrajCast paper says
  flexible SPC/SPC-Fw; FlashMD Appendix I says SPC/E; official LAMMPS input is
  unavailable, so the observed project-domain error is not attributed to a
  proven potential mismatch. See `REFERENCE_POTENTIAL_PROVENANCE.md`.

## 3. 25k endpoint benchmark (1,250 VAL states)

| model | disp RMSE (Å) | vel RMSE (Å/fs) | momentum RMSE | bond length MAE (Å) | bond angle MAE |
|---|---:|---:|---:|---:|---:|
| R3 original | 0.000657 | 0.000238 | — | 0.000465 | — |
| Published TrajCast | 0.007502 | 0.002545 | — | 0.01102 | — |
| Control 25k | 0.000415 | 0.000145 | 0.0005965 | 0.000556 | 0.0368° |
| Dynamic 25k | **0.000306** | **0.000112** | **0.0004240** | **0.000335** | **0.0271°** |

Dynamic relative MAE: displacement 0.00564, velocity 0.00905.
Control relative MAE: displacement 0.00763, velocity 0.01172.
Dynamic is the best endpoint predictor; this is not a physical success.

## 4. 25k physical screen

Control 20 ps NVE (two starts): translation 1.068/0.859 eV, rotation
1.031/0.845, internal 7.237/7.318 vs reference 2.216/2.234/2.339; total energy
+2.68/+3.15 eV. Control 100 ps NVT: translation 0.039/0.049, rotation
0.121/0.178, internal 7.561/7.301; RDF/VDOS collapse.

Dynamic 20 ps NVE: both starts fail before 20 ps:
f0 at 5.48 ps, pre-T ≈1.23×10¹⁷ K; f20000 at 4.73 ps, pre-T ≈1.29×10⁶ K.
Before failure, partition is closer to reference (translation ~3.2,
rotation ~2.9, internal ~3.8) and O–O RDF ~0.17, but total energy rises
+15.1 eV in ~5 ps.

The independent bounded NVT screen is different. Both 25k starts are stable
for 20 ps and for the full 50 ps thermalization + 100 ps production:

| 25k NVT, 100 ps production | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation KE (eV) | 2.100 | 2.109 | 2.373 |
| rotation KE (eV) | 1.272 | 1.354 | 2.429 |
| internal KE (eV) | 4.197 | 4.128 | 2.604 |
| O–O RDF RMSE | 0.189 | 0.152 | — |
| O–H RDF RMSE | 0.828 | 0.798 | — |
| H/O VDOS overlap | 0.663/0.893 | 0.684/0.905 | — |
| H/O VACF RMSE | 0.096/0.036 | 0.087/0.031 | — |

NVT is structurally stable and much closer to reference than the control, but
rotation is still low and internal motion still high. This is an NVT-only
result; it does not make the raw NVE propagator stable.

## 5. Dynamic-kernel instrumentation

Replayed the last 80 states before each explosion and 32 ordinary reference
states. Full data: `diagnosis/dynamic_kernel_stability.json`; summary:
`DYNAMIC_KERNEL_STABILITY.md`.

Reference kernel statistics: `W0` absmean ~0.164, cutoff·ΔW ~0.127,
ΔW/W0 ~0.78, angular |α| ~1.0, block-3 node RMS ~0.233, relation
standardized absmax ~23 (q95 32), midpoint disp RMSE 5.9×10⁻⁴ Å.

Failed runs stay in that range for the 80-state window, then jump at the last
saved state: f0 relation absmax 891, ΔW/W0 0.979, node RMS 112, midpoint
disp/vel max 0.685/0.226; f20000 408, 0.857, 0.641, 0.459/0.204. At that
last state temperature and minimum distance are not yet extreme; the next
step produces the failure. This is consistent with an unbounded residual
kernel amplifying an OOD relation state, but is not asserted as causality.
No kernel modification was made.

## 6. 30k milestone endpoint

| model | disp RMSE (Å) | vel RMSE (Å/fs) | momentum RMSE | bond length MAE (Å) | bond angle MAE |
|---|---:|---:|---:|---:|---:|
| Control 25k | 0.000415 | 0.000145 | 0.0005965 | 0.000556 | 0.0368° |
| Control 30k | 0.000346 | 0.000132 | 0.000528 | 0.000471 | 0.0307° |
| Dynamic 25k | **0.000306** | **0.000112** | **0.0004240** | 0.000335 | **0.0271°** |
| Dynamic 30k | 0.000315 | 0.000117 | 0.000461 | **0.000323** | 0.0425° |

Dynamic 30k does not improve the 25k endpoint RMSE; the combined loss improved
because the midpoint term improved. This is why final and midpoint losses are
now reported separately.

## 6b. Milestone endpoint series

All checkpoints evaluated independently on the same 1,250 VAL states.
Displacement / velocity RMSE (Å, Å/fs):

| update | Control | Dynamic |
|---:|---|---|
| 25,000 | 0.000415 / 0.000145 | 0.000306 / 0.000112 |
| 30,000 | 0.000346 / 0.000132 | 0.000315 / 0.000117 |
| 35,000 | 0.000334 / 0.000135 | 0.000293 / 0.000103 |
| 40,000 | 0.000298 / 0.000120 | 0.000320 / 0.000101 |
| 45,000 | 0.000314 / 0.000115 | 0.000315 / 0.000108 |
| 50,000 | 0.000312 / 0.000112 | **0.000248 / 0.0000940** |

Bond-angle MAE at 50k: control 0.0259°, dynamic 0.0276°. Dynamic's
displacement RMSE is not monotonic (35k is better than 40k/45k), but the 50k
milestone is the best for both displacement and velocity. This is why the
fixed 50k checkpoint, not the best combined-loss checkpoint alone, is the
reported comparison.

## 7. 50k milestone endpoint (both models)

Control reached 50,000 cumulative updates with final validation:

```text
position MAE   0.00023138 Å
velocity MAE   8.072×10⁻⁵ Å/fs
final_loss     5.309×10⁻⁵
midpoint_loss  6.169×10⁻⁴
```

Control's best combined validation score was at 47,500 updates
(0.00010010); the fixed 50,000 milestone is slightly worse (0.00011478) but
is used for the milestone comparison. Dynamic's best was the 50,000 milestone
itself (0.00008997).

| model | disp RMSE (Å) | vel RMSE (Å/fs) | momentum RMSE | bond length MAE (Å) | bond angle MAE |
|---|---:|---:|---:|---:|---:|
| Control 25k | 0.000415 | 0.000145 | 0.0005965 | 0.000556 | 0.0368° |
| Control 50k | 0.000312 | 0.000112 | 0.0004170 | 0.000460 | 0.0259° |
| Dynamic 25k | 0.000306 | 0.000112 | 0.0004240 | 0.000335 | 0.0271° |
| Dynamic 50k | **0.000248** | **0.0000940** | 0.0004604 | **0.000268** | 0.0276° |

Per-species RMSE:

| model | H disp | O disp | H vel | O vel |
|---|---:|---:|---:|---:|
| Control 50k | 0.000371 | **0.000127** | 0.0001332 | **0.0000436** |
| Dynamic 50k | **0.000287** | 0.000141 | **0.0001098** | 0.0000489 |

Both models improved substantially from 25k to 50k. Dynamic 50k remains the
best overall displacement/velocity predictor, but the control nearly matches
dynamic 25k. The dynamic advantage is smaller than at 25k.

## 7b. NVE/NVT screens

All 50k 20 ps NVE/NVT screens and both control 50k 100 ps NVT runs are
complete (sections 8 and 11). The control 100 ps runs complete the matched
25k/50k comparison; the dynamic decision does not depend on them. No new
architecture or objective was introduced.

## 8. 50k Dynamic milestone

Training reached 50,000 cumulative updates. Final validation:

```text
position MAE   0.00018699 Å
velocity MAE   7.030×10⁻⁵ Å/fs
final_loss     3.643×10⁻⁵
midpoint_loss  5.354×10⁻⁴
```

Endpoint benchmark (1,250 VAL):

| metric | Dynamic 25k | Dynamic 50k |
|---|---:|---:|
| displacement RMSE | 0.000306 | **0.000248** |
| velocity RMSE | 0.000112 | **0.0000940** |
| momentum RMSE | 0.000424 | 0.000460 |
| bond length MAE | 0.000335 | **0.000268** |
| bond angle MAE | 0.0271° | 0.0276° |

### 50k NVE, 20 ps

Both starts completed; no numerical explosion, but the model is strongly
dissipative:

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| final temperature | 101.4 K | 111.1 K | ~290 K |
| translation KE | 0.380 | 0.410 | 2.216 |
| rotation KE | 0.606 | 0.590 | 2.234 |
| internal KE | 2.157 | 2.782 | 2.339 |
| O–O RDF RMSE | 0.659 | 0.689 | — |
| O–H RDF RMSE | 0.453 | 0.600 | — |
| H/O VDOS overlap | 0.652/0.832 | 0.583/0.802 | — |
| total-energy change | −10.69 eV | −9.26 eV | — |

The earlier explosion is gone, but translation/rotation collapse and energy
dissipation are not physically viable. No 100 ps NVE continuation is run.

### 50k NVT, 20 ps

Both starts are stable and improved relative to 25k:

| 50k NVT, 20 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation KE | 1.691 | 1.617 | 2.359 |
| rotation KE | 1.944 | 1.859 | 2.400 |
| internal KE | 3.647 | 3.759 | 2.716 |
| O–O RDF RMSE | 0.206 | 0.223 | — |
| O–H RDF RMSE | 0.480 | 0.518 | — |
| H/O VDOS overlap | 0.834/0.881 | 0.814/0.880 | — |

### 50k NVT, 100 ps production (50 ps thermalization)

**f0 failed during production**: at 100.385 ps total (50.385 ps production)
the minimum periodic distance reached 0.308 Å and pre-thermostat temperature
diverged to ~2.8×10³⁵ K. The 20 ps NVT screen therefore did not establish
long-NVT viability.

**f20000 completed 100 ps stably** but degraded relative to its own 20 ps
screen and to the 25k 100 ps result:

| 50k NVT, 100 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| outcome | failed at 50.385 ps production | stable | — |
| translation KE | — | 1.245 | 2.373 |
| rotation KE | — | 1.679 | 2.429 |
| internal KE | — | 4.344 | 2.604 |
| O–O RDF RMSE | — | 0.288 | — |
| O–H RDF RMSE | — | 0.801 | — |
| H/O VDOS overlap | — | 0.717/0.803 | — |
| H/O VACF RMSE | — | 0.085/0.063 | — |

This is a deterioration relative to the 25k NVT 100 ps screen, which was
stable on both starts; more endpoint training did not improve long-NVT
stability. One start now fails catastrophically and the other drifts further
from the reference partition and structure.

### 50k long-NVT dynamic-kernel replay

The 50k checkpoint was frozen and replayed on the last 80 states before the
f0 100 ps NVT failure (`diagnosis/dynamic_kernel_stability_50k_nvt.json`).
Reference-state kernel statistics are unchanged from 25k: `W0` absmean 0.161,
cutoff·ΔW 0.119, ΔW/W0 0.739, block-3 node RMS 0.233. The pre-failure window
is normal (relation absmax ~14–24, ΔW/W0 ~0.73–0.74, node RMS ~0.24). At the
last saved state, temperature is 353.8 K and minimum distance 0.976 Å, but
relation absmax is 4,219, ΔW/W0 is 3.32, block-3 node RMS is 7.3×10⁵, and the
predicted one-step displacement absmax is 5.0×10¹⁷ Å. The next step triggers
the 0.308 Å / 2.8×10³⁵ K safety failure. This repeats the 25k ordering:
kernel blow-up on a still-plausible state precedes physical divergence. No
kernel modification was made.

## 9. Autonomous short-horizon error

Free NVE propagation from the two validation starts, compared with the
reference trajectory at fixed times (no reference forces, no thermostat).
Files: `benchmark/short_horizon_{control,dynamic}_{25k,50k}.json`.

Displacement RMSE (Å):

| time | Control 25k | Control 50k | Dynamic 25k | Dynamic 50k |
|---|---:|---:|---:|---:|
| 0.1 ps | 0.0304 / 0.0298 | 0.0170 / 0.0158 | 0.0168 / 0.0184 | 0.0163 / 0.0161 |
| 0.5 ps | 0.389 / 0.441 | 0.343 / 0.233 | 0.319 / 0.209 | 0.307 / 0.225 |
| 1.0 ps | 0.731 / 0.617 | 0.726 / 0.535 | 0.691 / 0.698 | **0.567 / 0.500** |
| 2.0 ps | 1.056 / 0.983 | 0.969 / 0.963 | 1.259 / 1.143 | **0.728 / 0.726** |

Velocity RMSE (Å/fs) at 2 ps: control 25k 0.0211/0.0223, control 50k
0.0164/0.0158, dynamic 25k 0.0188/0.0200, dynamic 50k 0.0157/0.0166.

Dynamic 50k has the best 1–2 ps positional accuracy, but its temperature
falls to ~212–224 K at 2 ps. Control 50k also cools (~257/227 K), while
control 25k and dynamic 25k heat (463/491 K and 362/387 K). The positional
improvement and the increasing dissipation are the same effect: the model is
damping motion, not reproducing the reference microcanonical dynamics. This
is consistent with the 20 ps NVE energy loss and does not constitute physical
success.

## 10. Throughput

Corrected units (`fs/1e6 -> ns`; see `ENGINEERING_FIXES.md`):

| run | simulated | production | wall (s) | total ns/day | production ns/day |
|---|---:|---:|---:|---:|---:|
| Control 25k NVE | 20 ps | 20 ps | 1,316 | 1.313 | 1.313 |
| Control 25k NVT | 150 ps | 100 ps | 9,795 | 1.323 | 0.882 |
| Dynamic 25k NVE f0 (failed) | 5.48 ps | 5.48 ps | 322 | 1.469 | 1.469 |
| Dynamic 25k NVE f20000 (failed) | 4.73 ps | 4.73 ps | 371 | 1.103 | 1.103 |
| Dynamic 25k NVT 20 ps | 20 ps | 20 ps | 903/932 | 1.914/1.854 | 1.914/1.854 |
| Dynamic 25k NVT 100 ps | 150 ps | 100 ps | 6,779/6,935 | 1.912/1.869 | 1.274/1.246 |
| Dynamic 50k NVE 20 ps | 20 ps | 20 ps | 681/671 | 2.539/2.574 | 2.539/2.574 |
| Dynamic 50k NVT 20 ps | 20 ps | 20 ps | 685/742 | 2.522/2.329 | 2.522/2.329 |
| Dynamic 50k NVT 100 ps f0 (failed) | 100.385 ps | 50.385 ps | 2,946 | 2.944 | 1.477 |
| Dynamic 50k NVT 100 ps f20000 | 150 ps | 100 ps | 5,586 | 2.320 | 1.547 |
| Control 50k NVE 20 ps | 20 ps | 20 ps | 792/1,732 | 2.181/0.998 | 2.181/0.998 |
| Control 50k NVT 20 ps | 20 ps | 20 ps | 655/943 | 2.640/1.833 | 2.640/1.833 |
| Control 50k NVT 100 ps f0 | 150 ps | 100 ps | 9,197 | 1.409 | 0.939 |
| Control 50k NVT 100 ps f20000 | 150 ps | 100 ps | 13,073 | 0.991 | 0.661 |

Throughput varies with GPU contention (roughly 1.0–2.6 ns/day in these runs);
this is not a model-quality claim. The published TrajCast measured reference
was 1.80 ns/day; all values are in the same order.

## 11. Control 50k physical screens

Control 50k is the matched static baseline. Like dynamic 50k, it no longer
explodes, but it is strongly dissipative in NVE:

| Control 50k NVE, 20 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| final temperature | 89.9 K | 81.5 K | ~290 K |
| translation KE | 2.058 | 1.933 | 2.216 |
| rotation KE | 1.421 | 1.464 | 2.234 |
| internal KE | 0.740 | 0.762 | 2.339 |
| O–O RDF RMSE | 0.152 | 0.133 | — |
| O–H RDF RMSE | 0.823 | 0.798 | — |
| H/O VDOS overlap | 0.796/0.927 | 0.798/0.937 | — |
| total-energy change | −11.56 eV | −11.32 eV | — |

Control 50k NVT 20 ps is numerically stable but kinetically wrong:

| Control 50k NVT, 20 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation KE | 3.213 | 3.202 | 2.359 |
| rotation KE | 2.768 | 2.772 | 2.400 |
| internal KE | 1.409 | 1.371 | 2.716 |
| O–O RDF RMSE | 0.125 | 0.121 | — |
| O–H RDF RMSE | 1.029 | 1.035 | — |
| H/O VDOS overlap | 0.785/0.923 | 0.782/0.929 | — |

Translation/rotation are too hot and internal motion is frozen.

Control 50k 100 ps NVT f0 completed stably but drifted further:

| Control 50k NVT, 100 ps f0 | value | Reference |
|---|---:|---:|
| translation KE | 3.355 | 2.373 |
| rotation KE | 2.983 | 2.429 |
| internal KE | 1.036 | 2.604 |
| O–O RDF RMSE | 0.160 | — |
| O–H RDF RMSE | 1.448 | — |
| H/O VDOS overlap | 0.690/0.906 | — |
| H/O VACF RMSE | 0.078/0.043 | — |

The f20000 start behaves the same at 100 ps: translation/rotation 3.378/
2.992 eV, internal 1.041 eV, O–O RDF RMSE 0.160, O–H 1.444, H/O VDOS
0.690/0.905, H/O VACF 0.078/0.042. The control 100 ps runs are numerically
stable but physically wrong; they do not rescue the control baseline or
change the dynamic NO-GO.

### 11b. 50k VACF summary

Normalized VACF curve RMSE (H / O), 0–1 ps matched band:

- Dynamic 50k NVE: 0.124/0.054 (f0), 0.160/0.070 (f20000).
- Control 50k NVE: **0.052/0.033** (f0), **0.053/0.022** (f20000).
- Dynamic 50k NVT 20 ps: 0.051/0.040 (f0), 0.055/0.038 (f20000).
- Control 50k NVT 20 ps: 0.055/0.034 (f0), 0.057/0.032 (f20000).

Control 50k has the better raw-NVE VACF/VDOS despite losing more total energy;
dynamic 50k has the better O–O RDF. Neither is physically viable, and the
metrics do not point to a single failure mode.
