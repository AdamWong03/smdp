# WATER_LOCAL_TRANSITION_V2 (corrected)

## Label audit: why the earlier 0.162 Å number was wrong

The rollout extxyz writer stores the **initial frame's** `displacements` and
`update_velocities` arrays and never updates them during propagation. In the
VAL600 trajectory, frames 0 and 9 have identical `displacements` and
`update_velocities` (max difference `0.0`), while positions and velocities
change. Those fields are therefore not next-step rollout labels.

The earlier local analysis used those stale arrays as “true” labels and
reported a normal local relative-dq error of ~0.162 Å. That number is
**retracted**. The formal VAL error (~0.00087 Å) uses the official cached
endpoint labels, which are genuine per-sample endpoint labels. The rollout
arrays are not.

Corrected diagnostics (`code/analyze_local_transition_corrected.py`) use
consecutive actual rollout frames:

- position increment: `MIC(q_{t+1} - q_t)`;
- velocity comparison: next-frame velocity divided by the CSVR scalar
  `alpha = sqrt(KE_{t+1}/KE_{model})`;
- model forward at frame `t`, not the stale labels.

With this correction, the normal VAL0 pair at 0.4 ns gives local relative
errors of `5.02e-7 Å` (dq) and `2.39e-8 Å/fs` (dv), consistent with the formal
VAL scale. The discrepancy is fully explained by the stale rollout labels.

## First topology anomaly at native 5 fs resolution

Scanning frames 360,000–361,500 (1800–1807.5 ps) at every 5 fs frame:

- First input frame with an assigned O–H > 1.3 Å and a different nearest O:
  **frame 360,696 = 1803.48 ps**.
- The one exchange at that frame is H64: assigned O63 distance `1.505 Å`,
  nearest O141 `1.044 Å`.
- H181 first exceeds 1.3 Å at **frame 360,855 = 1804.275 ps**, nearest O63
  (`1.227 Å`).

Local sequence for H64:

| frame / time | H64–O63 | H64–O141 | proposal H64–O63 | final H64–O63 | correction H64 |
|---|---:|---:|---:|---:|---:|
| 360694 / 1803.470 | 1.206 | 1.152 | — | — | — |
| 360695 / 1803.475 | 1.244 | 1.143 | **1.370** | **1.505** | **0.128 Å** |
| 360696 / 1803.480 | 1.505 | 1.044 | 1.594 | 1.704 | 0.137 Å |

At frame 360695 the proposal already stretches H64–O63 from `1.244` to
`1.370 Å`; the final/refinement step crosses to `1.505 Å` while H64–O141
shortens from `1.143` to `1.044 Å`. The first topological change is therefore
generated inside the 360695→360696 propagation, with both proposal stretch
and refinement crossing. The next frame continues the transfer; by frame
360696 the input state itself is already exchanged.

CSVR scalar at these steps is `1.0039`, `1.0008`, `0.9840`. It rescales all
velocities uniformly and does not change positions; the relative-velocity
comparison removes it. The thermostat is not the source of the position
topology change.

## Normal and TRAIN local motion

| quantity | mean | p95 | p99 |
|---|---:|---:|---:|
| corrected normal local dq error (Å) | 5.02e-7 | 9.74e-7 | 1.13e-6 |
| corrected normal local dv error (Å/fs) | 2.39e-8 | 4.41e-8 | 5.78e-8 |
| TRAIN relative dq label norm (Å) | 0.1107 | 0.1989 | 0.2418 |
| TRAIN relative dv label norm (Å/fs) | 0.0256 | 0.0449 | 0.0540 |

The first exchange is not a large global proposal outlier. It is a local
barrier crossing inside one 5 fs step, followed by rapid H64 transfer and
then H181. The previous “normal error 0.162 Å” was a label artifact, not a
model error.

## Evidence boundary

The corrected analysis is a self-consistency check of the rollout: the model
generated the next frame, so agreement at `1e-6` is expected and does not
constitute independent accuracy validation. It does, however, resolve the
first topology step to 5 fs and proves that the stale rollout labels, not the
propagator, caused the earlier 0.162 Å diagnostic discrepancy.

The original stale-label script is retained for provenance but must not be
used for quantitative error claims.
