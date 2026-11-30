# DSRT dynamic-relation upgrade: results

Date: 2026-11-30  
Decision: **NO-GO for the dynamic-relation candidate as a physically viable
water propagator.** The endpoint improvement is real, but the selected dynamic
checkpoint fails raw NVE with a numerical explosion at 25k.

**Update:** the supervisor-authorized 25k→50k continuation is complete. At
50k the NVE explosion is gone but both dynamic and control are strongly
dissipative, and Dynamic 50k NVT f0 fails during the 100 ps protocol. The
final decision and evidence are in `GO_NO_GO.md` and
`CONTINUATION_RESULTS.md`.

## 1. What was built

- 4-block TrajCast-style DSRT operator, 64 channels, lmax 2, official
  irreps `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`, cutoff 6 Å, 5 fs horizon.
- Midpoint readout at 2.5 fs from block 2.
- Dynamic relation state (64-d invariant) from initial/midpoint geometry,
  relative velocities, radial projections, directional correlation, species,
  and endpoint scalar node features.
- Blocks 3–4: residual radial kernel
  `W=W0+cutoff(r0)ΔW(relation)` and effective SH
  `Y_l,eff=Y_l,0+tanh(g_l(relation))(Y_l,m−Y_l,0)`.
- Static/reference mode is the untouched official computation.
- Parameters: **2,807,054** total; **548,198** new.
- Exact static equivalence: **1.78×10⁻¹⁵** max abs (batched FP64).
- Zero-dynamic equivalence: **2.22×10⁻¹⁵**.
- O(3) equivariance: 1.0×10⁻⁷ (displacement), 1.2×10⁻⁸ (velocity).
- PBC reimage: 8.1×10⁻¹⁴. Gradient flow to all new modules verified.

## 2. Data and checkpoint compatibility

Project water is **SPC/Fw** (Wu–Tepper–Voth); the primary TrajCast paper says
flexible SPC, while FlashMD Appendix I labels its comparison SPC/E. The
secondary labels conflict, and the official LAMMPS input is unavailable, so
exact checkpoint-potential identity cannot be verified. The checkpoint is
exact on its own test set (≈10⁻⁴ Å) but has project-val one-step error
7.50×10⁻³ Å (domain/protocol shift), so it is not a matched primary
initialization. The primary runs use random initialization with the verified
architecture. The published checkpoint is reported only as an engineering
reference. See `REFERENCE_POTENTIAL_PROVENANCE.md`.

TRAIN-only scales:

| scale | value |
|---|---:|
| 5 fs displacement RMS | 0.05608187 Å |
| 5 fs velocity RMS | 0.01287176 Å/fs |
| 2.5 fs displacement RMS | 0.02804093 Å |
| 2.5 fs velocity RMS | 0.00987876 Å/fs |

## 3. Same-state prediction benchmark

All models evaluated on the same 1,250 project VAL states. Values are RMSE
unless marked.

| model | disp RMSE (Å) | vel RMSE (Å/fs) | momentum RMSE | bond length MAE (Å) | bond angle MAE (deg) |
|---|---:|---:|---:|---:|---:|
| R3-Opt original | 0.0006571 | 0.0002385 | — | 0.000465 | — |
| R3-Opt mass-weighted `best` | 0.0006712 | 0.0002440 | — | 0.000475 | — |
| Published TrajCast (engineering ref) | 0.007502 | 0.002545 | — | 0.01102 | — |
| Upgraded, published weights | 0.007502 | 0.002545 | — | 0.01102 | — |
| Upgraded, random init | 0.056981 | 0.012690 | — | 0.04609 | — |
| **Control final** | 0.0004146 | 0.0001450 | 0.0005965 | 0.0005557 | 0.03684 |
| **Dynamic final** | **0.0003059** | **0.0001124** | **0.0004240** | **0.0003348** | **0.02710** |

Relative MAE (sum absolute error / sum absolute reference):

| model | displacement | velocity |
|---|---:|---:|
| Control final | 0.007633 | 0.011721 |
| Dynamic final | **0.005636** | **0.009051** |

Per-species RMSE:

| model | H disp | O disp | H vel | O vel |
|---|---:|---:|---:|---:|
| Control final | 0.000494 | 0.000165 | 0.000172 | 0.0000627 |
| Dynamic final | 0.000362 | 0.000138 | 0.000134 | 0.0000443 |

Ballistic-residual errors are in `benchmark/control_final.json` and
`benchmark/dynamic_final.json`.

The dynamic model is a genuinely better **one-step endpoint predictor** than
the control and the original R3. That is not sufficient for physical viability.

## 4. Training curves

Both arms: random initialization, FP64, Adam AMSGrad, batch 2, no weight
decay, clip 0.5, lr 0.01, ReduceLROnPlateau 0.8/20, 25,000 updates.

| update | Control pos/vel MAE | Dynamic pos/vel MAE |
|---:|---|---|
| 2,500 | 0.000976 / 0.000305 | 0.000879 / 0.000286 |
| 5,000 | 0.000728 / 0.000209 | 0.000476 / 0.000183 |
| 7,500 | 0.000474 / 0.000177 | 0.000386 / 0.000154 |
| 10,000 | 0.000472 / 0.000162 | 0.000496 / 0.000158 |
| 12,500 | 0.000369 / 0.000149 | 0.000323 / 0.000130 |
| 15,000 | 0.000324 / 0.000134 | 0.000318 / 0.0000999 |
| 17,500 | 0.000338 / 0.000132 | 0.000309 / 0.000108 |
| 20,000 | 0.000414 / 0.000133 | 0.000244 / 0.0000908 |
| 22,500 | 0.000291 / 0.000120 | 0.000228 / 0.0000848 |
| 25,000 | **0.000304 / 0.000106** | **0.000225 / 0.0000817** |

Dynamic is consistently better at matched update counts from 5k onward.

## 5. Physical screening

### Control, 20 ps raw NVE (two starts)

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| translation KE (eV) | 1.068 | 0.859 | 2.216 |
| rotation KE (eV) | 1.031 | 0.845 | 2.234 |
| internal KE (eV) | 7.237 | 7.318 | 2.339 |
| O–O RDF RMSE | 0.468 | 0.563 | — |
| O–H RDF RMSE | 1.488 | 1.485 | — |
| H/O VDOS overlap | 0.538/0.817 | 0.474/0.772 | — |
| total-energy change | +2.68 eV | +3.15 eV | — |

Control is numerically stable but physically wrong.

### Control, 100 ps NVT (two starts)

| metric | f0 | f20000 | reference |
|---|---:|---:|---:|
| translation KE (eV) | 0.039 | 0.049 | 2.373 |
| rotation KE (eV) | 0.121 | 0.178 | 2.429 |
| internal KE (eV) | 7.561 | 7.301 | 2.604 |
| O–O RDF RMSE | 1.046 | 0.759 | — |
| H/O VDOS overlap | 0.250/0.139 | 0.257/0.169 | — |

The thermostat collapses translation/rotation while internal modes stay hot.

### Dynamic, 20 ps raw NVE

Both starts **failed before 20 ps**:

| start | last step | simulated | failure |
|---|---:|---:|---|
| f0 | 1,095 | 5.48 ps | pre-thermostat T ≈ 1.23×10¹⁷ K safety stop |
| f20000 | 946 | 4.73 ps | pre-thermostat T ≈ 1.29×10⁶ K safety stop |

Before the blow-up (first ~5 ps), the partition was substantially better than
control:

| metric | dynamic f0 | dynamic f20000 | reference window |
|---|---:|---:|---:|
| translation KE | 3.259 | 3.156 | 2.300 |
| rotation KE | 2.994 | 2.883 | 2.194 |
| internal KE | 3.811 | 3.799 | 2.328 |
| O–O RDF RMSE | 0.169 | 0.168 | — |
| O–H RDF RMSE | 0.581 | 0.598 | — |
| H/O VDOS overlap | 0.870/0.893 | 0.867/0.909 | — |
| total-energy change | +15.08 eV | +15.15 eV | — |

The dynamic kernel partially repairs the kinetic partition and RDF/VDOS in the
first few ps, but it injects catastrophic energy and becomes numerically
unstable. No valid 20 ps NVE statistics exist.

Because the 25k NVE gate failed, the 25k dynamic model was not advanced to a
long run in the first round. The supervisor later authorized an independent
bounded NVT evaluation; those 25k/50k NVT results are in
`CONTINUATION_RESULTS.md`. Control NVT was completed as the matched
engineering control.

## 6. Throughput

Same L40S/RTX PRO 6000 hardware, 5 fs, 6 Å graphs:

| run | simulated | production | wall | total ns/day | production-only ns/day |
|---|---:|---:|---:|---:|---:|
| Control NVE | 20 ps | 20 ps | 1,316 s | 1.313 | 1.313 |
| Control NVT | 150 ps | 100 ps | 9,795 s | 1.323 | 0.882 |
| Dynamic NVE f0 (failed) | 5.48 ps | 5.48 ps | 322 s | 1.469 | 1.469 |
| Dynamic NVE f20000 (failed) | 4.73 ps | 4.73 ps | 371 s | 1.103 | 1.103 |

These are corrected values: the earlier archive used `fs/1000` and reported
1,313/1,323/1,469/1,103 ns/day; the correct `fs/1e6` conversion gives
1.31/1.32/1.47/1.10 ns/day. The measured published TrajCast 2.5 ns run was 1.80 ns/day. Corrected DSRT
values span roughly 1.0–2.9 ns/day depending on run length and GPU load, so
they are in the same order. Systems, implementations, and hardware loads
differ; no controlled speedup is claimed.

## 7. Decision

- Endpoint prediction: **dynamic > control > R3**.
- Physical NVE: **control stable but wrong; dynamic numerically unstable**.
- Physical NVT: **control wrong; dynamic not run**.
- Operational criteria are not met: no stable 20 ps NVE, no ≥50% aggregate
  kinetic-partition improvement with stable energy, no credible long-time
  candidate.
- **NO-GO.** Stop at 25k. Do not run 50k, 2.5 ns, or Quartz.

The useful positive result is diagnostic: dynamic relation conditioning does
change the local motion/partition in the right direction (translation and
rotation move toward reference, internal overheating drops), but it also
destabilizes energy conservation. The next methodological decision should
target NVE stability/energy behavior, not endpoint accuracy or another
architecture family.

## 8. Preservation

- `training/random_control/`: 25k static control, history, best/final
  checkpoints.
- `training/random_dynamic/`: 25k dynamic candidate, history, best/final
  checkpoints.
- `screens/control_nve20ps_*`, `screens/control_nvt100ps_*`: complete control
  screens.
- `screens/dynamic_nve20ps_*`: failed dynamic NVE trajectories and analyses.
- `benchmark/`: full same-state benchmark.
- `tests/results.json`: static/equivariance/gradient checks.
- `SOURCE_MANIFEST.json`, `DATA_PROVENANCE.md`: revisions, hashes,
  compatibility limitation.

## 9. Dynamic-kernel stability instrumentation

`DYNAMIC_KERNEL_STABILITY.md` and
`diagnosis/dynamic_kernel_stability.json` replay the last 80 states before
each failed Dynamic NVE run and 32 ordinary reference states.

Reference kernel statistics are stable: `W0` absmean ~0.164, cutoff·ΔW
~0.127, ΔW/W0 ~0.78, |α| ~1.0, block-3 node RMS ~0.233, relation
standardized absmax ~23 (q95 32). Both failed windows remain in that range
until the last saved state, then jump: f0 relation absmax 891, ΔW/W0 0.979,
node RMS 112, midpoint disp/vel max 0.685 Å / 0.226 Å/fs; f20000 408, 0.857,
0.641, 0.459 / 0.204. At that last state temperature/minimum distance are not
yet extreme; the next step produces the pre-thermostat failure. This is
consistent with an unbounded residual kernel amplifying an out-of-distribution
relation state, but is not asserted as causality. No kernel modification was
made in this round.

## 10. Continuation

The 25k checkpoint-level physical screen is a NO-GO for the tested candidate,
but the supervisor authorized continuation of the same architecture. The
25k→50k continuation, corrected timing/safety/provenance, and updated
milestones are recorded in `CONTINUATION_RESULTS.md`, `ENGINEERING_FIXES.md`,
and `REFERENCE_POTENTIAL_PROVENANCE.md`.
