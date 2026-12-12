# DSRT-C v2 Round 4 report

Date: 2026-12-13. Starting snapshot: `1108c15`.
Architecture unchanged: DSRT-C v2 Spectrum-Future (B).

## 1. Local Water instability: generation vs amplification

Full data: `WATER_STABILITY_DIAGNOSTICS_V2.md` and
`WATER_LOCAL_TRANSITION_V2.md`; raw local outputs:
`results/dsrt_c_v2_water_B/nvt_2p5ns_val600/local_transition.json`.

At 1803 ps the two first-exchanging hydrogens are:

- H64: original O63. Initial O–H `1.001 Å`; proposal `1.085 Å`; final
  `1.084 Å`; next-label `0.909 Å`. At 1806 ps the assigned O–H is `4.318 Å`
  while the nearest O is O141 at `1.073 Å`.
- H181: original O180. Initial O–H `1.072 Å`; proposal `1.008 Å`; final
  `1.008 Å`; next-label `1.152 Å`. At 1806 ps the assigned O–H is `4.194 Å`
  while the nearest O is O63 at `1.046 Å`.

The first input frame with an exchanged H is 1806 ps. Proposal and final both
already carry the exchange (H64 proposal bond `4.261 Å`, final `4.357 Å`); the
refinement correction on H64 jumps to `0.099 Å` and the future relation norm
for the new O–H edge rises from `1.94` to `18.4` (cosine to initial `0.373`).
H181 has a small correction (`0.003 Å`) and stable relation. This separates:

- **generation**: the local proposal/refinement trajectory between 1803 and
  1806 crosses the H identity barrier; the proposal norm is not anomalous.
- **amplification**: after the exchange, the new-edge future relation and
  refinement correction for H64 become large.

H-per-O counts: 1803 all 64 O have 2 H; 1806 one O has 1 H and one has 3 H;
1820 56 O have 2 H, 6 have 3 H, 2 have 4 H (some H bridging). This is a
hydrogen identity/bridging-defect cascade, not free-H dissociation.

Normal VAL0 (0.4 ns) local model errors are mean/p95/p99
`0.162/0.272/0.340 Å` (dq) and `0.036/0.063/0.081 Å/fs` (dv). TRAIN local
relative labels are `0.111/0.199/0.242 Å` and `0.026/0.045/0.054 Å/fs`.
The 1803–1806 local errors are within the normal tail; there is no single
large pre-event outlier that would have been obvious from a global norm. The
event is a rare barrier crossing followed by amplification.

## 2. Relative Motion Loss

Implementation and tests: `RELATIVE_MOTION_LOSS_V2.md`.

- Edges: initial-geometry intramolecular O–H (Water), Si–O first neighbour
  (Quartz support); PBC minimum-image discovery.
- Loss: unweighted mean relative `dq` and `dv` error, TRAIN-only normalization
  `0.122177 Å / 0.028098 Å/fs`.
- λ calibration on three TRAIN batches: old/relative gradient norm
  `2.385`; target 15% → `λ=0.3578028`.
- PBC/λ=0/gradient/empty-edge tests pass. Full-model relative backward is
  finite.

## 3. Water D0/D1 training and screen

Matched 20k, LR 3e-5, from frozen B.

| model | TEST pos/vel | VAL pos/vel | local dq | local dv | bond MAE | angle MAE |
|---|---:|---:|---:|---:|---:|---:|
| B | 4.2592e-4 / 1.5147e-4 | 7.434e-4 / 2.633e-4 | 8.716e-4 | 3.096e-4 | 3.186e-4 | 0.03857° |
| D0 | 4.1865e-4 / 1.4733e-4 | 7.311e-4 / 2.562e-4 | 8.580e-4 | 3.013e-4 | 3.205e-4 | 0.03772° |
| D1 | **4.1286e-4** / 1.4772e-4 | **7.217e-4** / 2.572e-4 | **8.460e-4** | 3.016e-4 | **3.047e-4** | **0.03764°** |

The local term improves D1 endpoint position, local displacement and O–H bond
geometry. It does not improve local velocity.

0.5 ns screen (details in `WATER_D0_D1_RESULTS_V2.md`):

| state | model | T (K) | internal KE | O–O RDF | D block | VDOS H/O |
|---|---|---:|---:|---:|---:|---:|
| VAL0 | B seed42 | 300.45 | 2.447 | 0.0166 | 0.2006 | 0.987/0.991 |
| VAL0 | D0 | 300.73 | 2.669 | 0.0364 | 0.1323 | 0.963/0.981 |
| VAL0 | D1 | 306.08 | 2.797 | 0.0454 | 0.1362 | 0.958/0.975 |
| VAL600 | B | 300.19 | 2.444 | 0.0145 | 0.1911 | 0.990/0.992 |
| VAL600 | D0 | 300.43 | 2.672 | 0.0316 | 0.1392 | 0.961/0.981 |
| VAL600 | D1 | 305.89 | 2.779 | 0.0449 | 0.1162 | 0.960/0.975 |

No H exchange occurred in any 0.5 ns screen; the failure is a transport /
kinetic-partition loss from the 20k continuation, not an H event. D1 is not
better than D0 physically. **Neither candidate passed screening; no 2.5 ns
D0/D1 expansion was launched.** The existing B 2.5 ns results remain the
long-time Water reference. This is a negative result for the tested budget,
not evidence that the relative term is useless locally.

## 4. Quartz B formal long-time extension

Existing: VAL300/VAL600 15 ns stable. New pre-fixed states VAL0 and VAL900
also completed 15 ns (30 fs timestep, 75 fs Tdamp, seed42):

| state | T (K) | rotation at 15 ns | S range | Si/O MSD at 5 ns | RDF Si–O/O–O |
|---|---:|---:|---:|---:|---:|
| VAL0 | 300.96 ± 19.17 | 22.3–23.8° | 1.02–1.30 | 0.132/0.204 Å² at 15 ns | 0.0745/0.0207 |
| VAL900 | 300.93 ± 19.13 | 19.9–22.2° | 1.01–1.20 | 0.148/0.193 Å² at 15 ns | 0.0776/0.0183 |

B now has **4/4 stable 15 ns states** (VAL0/300/600/900), all 500,001
frames = 15.000 ns, with no neighbor loss or tetrahedral collapse.

## 5. Protocol correction

`PROTOCOL_AUDIT_V2.md` records that Quartz uses a **30 fs propagation
timestep** and **75 fs CSVR damping**, not a 75 fs timestep. All audited
500k-step trajectories are exactly 15 ns. The Water seed-0 VAL0 0.5 ns run is
labelled separately from the matched seed-42 control. The A VAL150 combined
file has 1.0617 ns because of resume assembly; this is documented rather than
silently treated as 1 ns.

## 6. Implementation and efficiency

- Full-model equivariance/batch/cache/old-new/gradient tests pass.
- Relative loss PBC/λ=0/gradient tests pass.
- End-to-end overhead remains 5.4% Water / 8.9% Quartz; D1 training cost
  1.65 h vs D0 1.15 h at 20k; inference cost unchanged.

## 7. Readiness

- **Water:** not ready for a paper claim or freeze. The local relative term
  improves endpoint/local geometry but the 20k LR-3e-5 continuation loses the
  B transport basin. Next round should use parameter isolation or a
  preservation/rehearsal constraint at a lower learning rate; no architecture
  search is justified by this result.
- **Quartz:** B is validated on 4/4 15 ns states and is ready for the formal
  independent-seed/multi-state protocol; C remains rejected for 15 ns.
- Do not freeze the training scheme yet. The Round-4 evidence does not support
  replacing B with D1.
