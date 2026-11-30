# Dynamic-kernel stability instrumentation

Source: `diagnosis/dynamic_kernel_stability.json`. Frozen 25k Dynamic
checkpoint replayed on the last 80 states before each failed NVE run, plus 32
ordinary reference states with genuine midpoint labels.

## Reference states

| statistic | mean | q95 | max |
|---|---:|---:|---:|
| standardized relation absmax | 23.02 | 32.39 | 38.03 |
| directional correlation min | 0.9928 | 0.9949 | — |
| block-3 `W0` absmean | 0.1639 | 0.1653 | 0.1655 |
| block-3 cutoff·ΔW absmean | 0.1274 | 0.1282 | 0.1283 |
| ΔW / W0 absmean ratio | 0.778 | 0.786 | 0.787 |
| angular |α| max | ~1.0 | ~1.0 | 1.0 |
| block-3 node RMS after | 0.2327 | 0.2343 | 0.2354 |
| midpoint displacement max | 0.1085 Å | 0.1242 | 0.1581 |
| midpoint velocity max | 0.0395 Å/fs | 0.0448 | 0.0598 |
| minimum periodic distance | 0.967 Å | 0.984 | 0.984 |
| temperature | 288.5 K | 303.1 | 317.8 |
| midpoint displacement RMSE | 5.94×10⁻⁴ Å | 6.61×10⁻⁴ | 7.06×10⁻⁴ |

## 50k NVT long-run failure

The same replay was applied to the 50k Dynamic checkpoint on the last 80 states
before the 100 ps NVT f0 failure (`diagnosis/dynamic_kernel_stability_50k_nvt.json`).
Reference statistics are essentially unchanged from the 25k checkpoint
(`W0` absmean 0.161, cutoff·ΔW 0.119, ΔW/W0 0.739, node RMS 0.233).

The pre-failure window is again normal: through frame 20069, temperature
~250–320 K, minimum distance ~0.92–0.97 Å, relation absmax ~14–24, ΔW/W0
~0.73–0.74, node RMS ~0.24, midpoint displacement/velocity max ~0.13 Å /
0.04 Å/fs. At the last saved state (frame 20077), temperature is 353.8 K and
minimum distance 0.976 Å — not extreme — but relation absmax is 4,219,
ΔW/W0 is 3.32, block-3 node RMS is 7.3×10⁵, midpoint displacement/velocity
max is 1.93 Å / 0.617 Å/fs, and the predicted one-step displacement absmax is
5.0×10¹⁷ Å. The next step is the recorded safety failure (minimum 0.308 Å,
pre-thermostat T ~2.8×10³⁵ K).

This is the same qualitative ordering as the 25k NVE failures: normal kernel
statistics through the window, then a one-state blow-up while the physical
state is still plausible, then divergence. It supports the unbounded residual
kernel hypothesis but is still not proof of causality. No kernel modification
was made.

## Failed runs (25k NVE)

For both failed trajectories, the kernel and hidden-state statistics remain in
the reference range for the entire 80-state window and then jump at the last
saved state, before the next propagated state becomes the extreme-temperature
failure:

| run | last frame | T (K) | min distance (Å) | relation absmax | ΔW/W0 | block-3 node RMS after | midpoint disp/vel max |
|---|---:|---:|---:|---:|---:|---:|---:|
| f0 | 1095 | 481.2 | 0.944 | 890.8 | 0.979 | 112.0 | 0.685 Å / 0.226 Å/fs |
| f20000 | 946 | 559.2 | 0.949 | 408.2 | 0.857 | 0.641 | 0.459 Å / 0.204 Å/fs |

At the preceding frames (e.g. f0 frames 1015–1090), temperature stays
~480–525 K, minimum distance ~0.92–0.96 Å, standardized relation absmax
~24–60, ΔW/W0 ~0.79–0.80, and node RMS ~0.25. The jump to relation absmax 890
and node RMS 112 occurs in the last saved state, whose temperature and minimum
distance are not yet extreme. The next forward step produces the
pre-thermostat failure (1.2×10¹⁷ K for f0, 1.3×10⁶ K for f20000).

This is consistent with an unbounded dynamic residual kernel amplifying an
out-of-distribution relation state before the physical state visibly diverges.
It is not proof of causality: the last saved state may already contain a
large unobserved velocity/geometry excursion, and a large activation observed
after the failure would not be sufficient. The measured ordering is: normal
kernel statistics for the whole pre-failure window, then a one-state kernel
blow-up at a still-plausible temperature/distance, then the physical failure.

No kernel clipping, normalization, stability loss, or other modification was
made in this round. The offset is recorded as the source-grounded hypothesis
for a later, separately justified intervention.
