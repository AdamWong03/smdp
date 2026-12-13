# WATER_STABILITY_DIAGNOSTICS_V2

## Scope and protocol

Existing Water B (`spectral_future`) trajectories were analyzed without
re-running the full simulations:

- VAL0/seed42, 2.5 ns, NVT, 5 fs, Tdamp 50 fs, angular removal every 100,
  initial frame 0 of official `water/val.extxyz`.
- VAL600/seed43, 2.5 ns, same protocol, initial frame 600.

Reference MD: official SPC/Fw NVE test replica 5, 0.5 fs, 100,001 frames
(50 ps), T `275.4 ± 13.5 K`. It is an NVE, lower-temperature reference, so it
is used for structural/fluctuation comparison rather than as the 300 K
transport target. The published 300 K source MD (`D = 0.1845 Å²/ps`) remains
the transport reference.

All times below are simulation times from the original rollout start.

## Reference MD comparison

The official SPC/Fw NVE reference (replica 5, 50 ps) gives:

| quantity | reference MD |
|---|---:|
| T | 275.4 ± 13.5 K |
| kinetic energy | 6.799 ± 0.332 eV |
| potential energy | -28.981 ± 0.334 eV |
| total energy | -22.182 ± 0.007 eV |
| total-energy drift | -4.8e-6 eV/ps |
| O–H mean / max | 1.032 / 1.158 Å |
| H–O–H mean / max | 107.6 / 132.0° |
| D 1–10 / 10–40 ps | 0.101 / 0.081 Å²/ps |

This is an NVE, 275 K reference, not the 300 K D target. It establishes the
normal bond/angle/energy scale: the DSRT normal windows (O–H < 1.19 Å, angle
< 131°, T ~300 K) are consistent, while the VAL600 transition (O–H 10 Å,
angle 179°) is far outside it.

## Time-resolved timeline

VAL600 windows (0.25 ps sampling for the diagnostic series):

| window (ps) | T (K) | trans / rot / int KE (eV) | max O–H (Å) | max H–O–H (deg) | min O–O (Å) | abnormal molecules | O–O RDF RMSE |
|---|---:|---|---:|---:|---:|---:|---:|
| 0–1000 | 299.71 | 2.461 / 2.444 / 2.456 | 1.178 | 128.9 | 2.397 | 0.000 | 0.0242 |
| 1000–1500 | 299.29 | 2.441 / 2.449 / 2.461 | 1.174 | 129.5 | 2.400 | 0.000 | 0.0266 |
| 1500–1700 | 300.30 | 2.453 / 2.459 / 2.463 | 1.154 | 127.8 | 2.398 | 0.000 | 0.0303 |
| 1700–1900 | 308.96 | 2.715 / 2.374 / 2.500 | 10.148 | 178.0 | 0.883 | 0.482 | 0.0794 |
| 1900–2200 | 307.40 | 2.449 / 2.117 / 2.984 | 10.508 | 179.0 | 0.875 | 1.000 | 0.1409 |
| 2200–2500 | 306.96 | 2.488 / 2.124 / 2.928 | 10.448 | 178.8 | 0.880 | 1.000 | 0.1455 |

VAL0 remains normal through 2.5 ns: T `300.1–300.5 K`, trans/rot/int
`2.44–2.47 / 2.44–2.48 / 2.42–2.49`, max O–H `1.16–1.19 Å`, max angle
`127–131°`, min O–O `2.34–2.41 Å`, abnormal fraction `0.000–0.003`, O–O RDF
RMSE `0.025–0.028`.

The first sustained anomaly in VAL600 is at **1803.48 ps** (frame 360,696; O–H > 1.3 Å). The native 5 fs audit in `WATER_LOCAL_TRANSITION_V2.md` supersedes the earlier coarse 3 ps sampling and corrects the stale rollout-label issue.
Before that, bonds and angles are indistinguishable from VAL0. The event is
abrupt: by 1806 ps two H atoms are assigned to the wrong oxygen, and by
1820 ps eight are. T is `299.85 K` in 1750–1800 ps; it spikes to `353.45 K`
in 1800–1810 ps with translation KE `4.38 eV` (normal `~2.46 eV`), then
decays under the thermostat to `307.04 K` by 1830–1900 ps. The thermostat
responds after the H topology change; it does not initiate it.

## Hydrogen identity exchange, not simple dissociation

For every H we compared its distance to its original O with its distance to
the nearest O image:

| time (ps) | assigned O–H max (Å) | nearest O distance max (Å) | assigned > 2 Å | nearest > 2 Å |
|---:|---:|---:|---:|---:|
| 1803 | 1.118 | 1.118 | 0 | 0 |
| 1806 | 4.318 | 1.073 | 2 | 0 |
| 1820 | 8.313 | 1.113 | 8 | 0 |
| 1900 | 8.022 | 1.116 | 10 | 0 |

At 1806 ps the first two exchanges are:

- H atom 64: original O 63, distance `4.32 Å`; nearest O 141, distance `1.07 Å`.
  O 63–O 141 was `2.70 Å` at 1803 ps (hydrogen-bonded) and `4.99 Å` at 1806 ps.
- H atom 181: original O 180, distance `4.19 Å`; nearest O 63, distance `1.05 Å`.
  The two exchanges form a cooperative relay; O 180–O 63 is `4.78 Å` at
  1806 ps.

Every H remains bound to some oxygen at ~`1.0 Å`; there is **no free
hydrogen**. Counting H within 1.3 Å of each O gives:

| time (ps) | H-per-O distribution |
|---:|---|
| 1803 | 64 O with 2 H |
| 1806 | 62 × 2 H, 1 × 1 H, 1 × 3 H |
| 1820 | 56 × 2 H, 6 × 3 H, 2 × 4 H (some H shared/bridging) |
| 1900 | same as 1820 |

The apparent bond breaking is a **spurious hydrogen identity exchange /
bridging-defect cascade**. This is outside the training distribution of the
non-reactive SPC/Fw data. Once a defect exists, the fixed O–H topology used by
molecular analysis becomes invalid, and the network subsequently distorts
(min O–O falls to `0.88 Å`, O–O RDF RMSE rises to `0.14`).

## Discriminating the four candidate causes

1. **COM drift / total linear momentum** — ruled out as the trigger.
   Total momentum norm stays below `2.7e-5 amu Å/fs` through the transition;
   COM displacement is negligible. The VAL600 event is not a centre-of-mass
   flow artifact.
2. **Thermostat feedback** — not the trigger. T is normal through 1.7 ns;
   it rises only after the H topology has changed. The legacy trajectory did
   not log the CSVR rescale factor, so the exact thermostat work cannot be
   reconstructed; the controlled branches in `STABILITY_CONTROLS_V2.md`
   instrumented it.
3. **Structural/local instability** — present, but secondary. The first
   event is H identity exchange; O–O collapse and the abnormal fraction
   follow. The O density stays near `2.52` and neighbour persistence remains
   1.00, so this is not simple void formation or bond dissociation.
4. **Cumulative propagator distribution shift** — supported. The proposal
   displacement norm remains normal across the transition (`1.34–1.46`), while
   the refinement correction norm jumps from `0.043` at 1803 ps to `0.187` at
   1806 ps and `0.258` at 1820 ps. The collective residual norm rises from
   `3.7` to `7.7`. The local backbone is not producing a large proposal
   change; the predicted-future refinement/collective correction responds to
   the already-corrupted H geometry and amplifies it.

### Correction/collective timeline

| time (ps) | proposal disp norm | correction disp norm | collective Δs norm |
|---:|---:|---:|---:|
| 1500 | 1.320 | 0.042 | 4.19 |
| 1600 | 1.330 | 0.041 | 3.85 |
| 1700 | 1.364 | 0.043 | 3.86 |
| 1800 | 1.343 | 0.048 | 3.97 |
| 1803 | 1.366 | 0.043 | 3.75 |
| 1806 | 1.340 | **0.187** | 4.43 |
| 1820 | 1.457 | **0.258** | **7.70** |
| 1900 | 1.353 | 0.259 | 6.85 |

## Reproducibility / RNG

The original run did not save the thermostat RNG state. A replay from the
same initial frame and seed diverged from the original at the numerical
round-off level: MIC position difference `9.5e-7 Å` at frame 1,
`3.7e-4 Å` at frame 100 (0.5 ps), and `5.9 Å` at frame 1000 (5 ps). The
propagator is chaotic on these timescales, so a seed alone does not reproduce
a specific trajectory across processes/GPUs. The partial replay is preserved
under `results/water_B_controls/replay_failed/`.

Consequently, the event is best described as a **rare stochastic escape**
from a marginally stable state, not a deterministic thermostat bias. Future
runs save `torch` CPU/CUDA RNG state at branch points; see
`IMPLEMENTATION_AUDIT_V2.md`.

## Limitations

- The Forecast extxyz output has no potential energy, total energy or
  thermostat-work record. PE/KE/total-energy decomposition is therefore
  unavailable for legacy trajectories; new control runs log T, kinetic
  energy, COM momentum and the CSVR rescale factor per step.
- The reference MD is NVE at 275 K, while DSRT runs are NVT at 300 K.
- The H-exchange metric assumes the initial O–H/H–O–H topology; it is a
  diagnostic of identity, not a quantum proton-transfer calculation.

## Conclusion

The VAL600 late transition is a **propagator-side hydrogen identity-exchange
cascade** at ~1.80 ns, followed by refinement/collective amplification and
network distortion. It is not caused by COM drift or by the thermostat
acting before the event. The event is rare and chaotic; a single seed cannot
be used to reproduce it. This points to a next-round fix at the level of H
bonding/identity and long-horizon training, not to a thermostat parameter
change.
