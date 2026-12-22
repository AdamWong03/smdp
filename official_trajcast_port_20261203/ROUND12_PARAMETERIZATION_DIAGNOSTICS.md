# ROUND12_PARAMETERIZATION_DIAGNOSTICS

Task E — ballistic parameterization and optimal linear diagnostics. Zero training; raw official Water TRAIN (5000 frames) and VAL (1250 frames) snapshots parsed from `reference/trajcast_published_water/dataset/water/{train,val}.extxyz` (targets `displacements=q_{t+h}-q_t`, `update_velocities=v_{t+h}`, `velocities=v_t`, horizon `h=5 fs`; 192 atoms = 64 O,H,H triplets). All coefficients are closed-form least squares on TRAIN only; VAL is evaluation only; bootstrap resamples independent molecular configurations (frames, n=5000 TRAIN, B=200, seed 20261222; molecules within a frame are not treated as independent). Outputs: `results/round12/parameterization/` (`target_parameterization_stats.json`, `optimal_linear_coefficients.csv/json`, `parameterization_comparison.csv/json`, `harmonic_unit_test.json`, `parameterization_summary.json`, `train_frame_sufficient_stats.npz`). Script: `code/round12_parameterization.py`; config: `configs/round12_diagnostics.json`.

## 1. E1 — Direct vs ballistic targets on real data

Define `Δq = q_{t+h} − q_t`, `r_q = Δq − h·v_t`, `r_v = v_{t+h} − v_t`, direct velocity target `v_{t+h}`, and position-residual ratio `R_q = RMS(r_q)/RMS(Δq)`, velocity-residual ratio `R_v = RMS(r_v)/RMS(v_{t+h})`; RMS is over all atom×Cartesian components (unweighted; same definition as checkpoint `rms_targets`).

| Split | Subset | RMS Δq (Å) | RMS h·v (Å) | RMS r_q (Å) | R_q | cos(Δq,h·v) | cos(r_q,h·v) | RMS v_n (Å/fs) | RMS r_v (Å/fs) | R_v | cos(v_n,v) | cos(r_v,v) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | global | 0.057542 | 0.065241 | 0.048579 | 0.844 | 0.6936 | −0.5214 | 0.013044 | 0.016739 | **1.283** | 0.1768 | −0.6417 |
| TRAIN | H | 0.069129 | 0.078679 | 0.059361 | 0.859 | 0.6845 | −0.5284 | 0.015730 | 0.020453 | **1.300** | 0.1550 | −0.6502 |
| TRAIN | O | 0.019383 | 0.019702 | 0.005691 | 0.294 | 0.9577 | −0.2000 | 0.003942 | 0.001987 | 0.504 | 0.8734 | −0.2511 |
| VAL | global | 0.057406 | 0.065174 | 0.048676 | 0.848 | 0.6914 | −0.5235 | 0.013029 | 0.016781 | **1.288** | 0.1709 | −0.6441 |
| VAL | H | 0.068976 | 0.078548 | 0.059489 | 0.862 | 0.6826 | −0.5292 | 0.015708 | 0.020501 | **1.305** | 0.1497 | −0.6521 |
| VAL | O | 0.019331 | 0.019621 | 0.005676 | 0.294 | 0.9575 | −0.1997 | 0.003936 | 0.001982 | 0.503 | 0.8731 | −0.2513 |

Key E1 results:
- **Position ballistic baseline `h·v`:** reduces global residual RMS to `84.4%` of direct (`R_q=0.844 TRAIN/0.848 VAL`), and strongly helps O atoms (`R_q=0.294`), but **not H atoms** (`R_q=0.859`). The baseline `h·v` has RMS `0.06524 Å`, actually **13.4% larger** than the direct displacement target RMS `0.05754 Å`, with cos(Δq,hv)=0.694.
- **Velocity increment baseline `v`:** **increases** residual RMS globally to `1.283×` direct (`1.288×` VAL), and to `1.300×` for H (`1.305×` VAL). O atoms benefit (`R_v=0.504`; cos(v_n,v)=0.873), but H atoms—and hence the global target—have weak correlation between `v_{t+h}` and `v_t` (cos=0.177). The residual network under the current DSRT `vn = v + rms_v·correction` parameterization must model a target whose RMS (`0.01674 Å/fs`) is **28.3% larger** than the physical endpoint velocity target (`0.01304 Å/fs`, or 28.8% larger on VAL), because the network correction around `v_t` adds an unrepresented component with cos(vn,v) only ~0.17-0.18.
- `cos(r_q,h·v) = −0.52` confirms the position residual is a correction *against* the entire ballistic extrapolation (under-flying relative to `h·v`), not small noise.

### Per-molecule mode decomposition (TRAIN; same for VAL within ~0.003)

Using mass-weighted molecular translation/rotation/internal decomposition with minimum-image geometry (`code/round12_common.decompose_velocity_fixed_geometry` and displacement decomposition):

| Mode | RMS Δq | RMS h·v | RMS r_q | R_q | RMS v_n | RMS r_v | R_v | cos Δq,hv | cos vn,v |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| translation | 0.03211 | 0.03216 | 0.00310 | **0.0964** | 0.006432 | 0.001233 | **0.1917** | ~0.996 | ~0.982 |
| rotation | 0.07073 | 0.07148 | 0.02090 | 0.2955 | 0.014229 | 0.007906 | 0.5556 | ~0.958 | ~0.842 |
| internal | 0.06117 | 0.08030 | 0.08177 | **1.3367** | 0.016115 | 0.027829 | **1.7269** | 0.651 | −0.498 |
| O–H stretch | 0.02976 | — | 0.05636 | **1.894** | 0.009476 | 0.018691 | **1.972** | — | −0.974 |
| O–H bending (perp.) | 0.06384 | — | 0.02920 | 0.457 | 0.013161 | 0.011363 | 0.863 | — | +0.628 |

**High-frequency internal motion is actively anti-correlated at 5 fs:** O–H stretch displacement/velocity correlation with initial `v` is near zero/negative on average (`alpha*≈−0.021`, `beta*≈−0.974`), because a ~5 fs interval is close to a half-period of the O–H stretch; the current `+h·v` and `+v` baselines therefore **amplify** the stretch residual (position residual RMS `1.89×` direct; velocity residual `1.97×` direct; explained-variance fraction negative). Rotation and translation are well approximated by the ballistic baseline at 5 fs (`R_q=0.096/0.296`, `R_v=0.192/0.556`), explaining why global averages mask the internal-mode problem. Note the O atom's smaller total displacement error is dominated by being heavy/mass-weighted and moving mainly with molecular translation/rotation, not because its local H-like bond motion is better predicted.

### Target quantiles (per-atom Euclidean norms, TRAIN; VAL nearly identical)

| Subset | Target | p5 | p50 | p95 | p99 |
|---|---|---:|---:|---:|---:|
| global | Δq (Å) | 0.0170 | 0.0746 | 0.1839 | 0.2292 |
| global | r_q (Å) | 0.0044 | 0.0530 | 0.1702 | 0.2265 |
| global | v_n (Å/fs) | 0.0035 | 0.0174 | 0.0413 | 0.0508 |
| global | r_v (Å/fs) | 0.0016 | 0.0192 | 0.0577 | 0.0762 |
| H | Δq / r_q | 0.0399 / 0.0265 | 0.1048 / 0.0806 | 0.1963 / 0.1855 | 0.2392 / 0.2393 |
| H | v_n / r_v | 0.0094 / 0.0098 | 0.0242 / 0.0285 | 0.0439 / 0.0627 | 0.0529 / 0.0802 |
| O | Δq / r_q | 0.0115 / 0.0028 | 0.0298 / 0.0083 | 0.0542 / 0.0168 | 0.0651 / 0.0207 |
| O | v_n / r_v | 0.0023 / 0.0010 | 0.0061 / 0.0029 | 0.0110 / 0.0059 | 0.0132 / 0.0072 |

The H-atom `r_v` tail is substantially fatter than the direct `v_n` tail (`p99 0.0802` vs `0.0529 Å/fs`), while O improves. The checkpoint `rms_targets` stored in all DSRT configs (`0.0575425/0.0130437`) equal the unweighted direct target RMS values above (not residual RMS), confirming these scales are **target normalization constants**, not residual-scale estimates of the current ballistic decoder.

## 2. E2 — Optimal scalar linear coefficients (TRAIN fit, 200-frame bootstrap 95% CI; VAL evaluation)

`alpha* = E[Δq·v]/(h E[||v||²])` (position baseline `alpha*·h·v`), `beta* = E[v_n·v]/E[||v||²]` (velocity baseline `beta*·v`); expectation sums over atom×Cartesian components of all TRAIN frames.

| Group / motion | alpha* (95% CI) | beta* (95% CI) |
|---|---:|---:|
| Global | **0.6117** [0.6108, 0.6129] | **0.1768** [0.1752, 0.1787] |
| H atoms | 0.6014 [0.6004, 0.6025] | 0.1549 [0.1533, 0.1569] |
| O atoms | 0.9422 [0.9416, 0.9428] | 0.8734 [0.8723, 0.8744] |
| Molecular translation | 0.9939 [0.9937, 0.9941] | 0.9817 [0.9813, 0.9821] |
| Molecular rotation | 0.9467 [0.9462, 0.9473] | 0.8424 [0.8413, 0.8437] |
| Molecular internal | 0.2717 [0.2702, 0.2732] | **−0.4980** [−0.4999, −0.4956] |
| O–H stretch (radial) | **−0.0209** [−0.0224, −0.0191] | **−0.9736** [−0.9743, −0.9729] |
| O–H bending (perp.) | 0.8687 [0.8680, 0.8695] | 0.6276 [0.6261, 0.6290] |
| H absolute, parallel (O–H axis) | 0.0419 [0.0404, 0.0437] | −0.8537 [−0.8552, −0.8524] |
| H absolute, perpendicular | 0.8798 [0.8792, 0.8806] | 0.6570 [0.6558, 0.6585] |
| H COM-relative, parallel | −0.0170 [−0.0186, −0.0152] | −0.9680 [−0.9687, −0.9672] |
| H COM-relative, perpendicular | 0.8742 [0.8734, 0.8749] | 0.6409 [0.6394, 0.6424] |
| H–O relative, parallel | −0.0209 [−0.0224, −0.0191] | −0.9736 [−0.9743, −0.9729] |
| H–O relative, perpendicular | 0.8687 [0.8680, 0.8695] | 0.6276 [0.6261, 0.6290] |

- The current implicit DSRT baselines are `alpha=1` and `beta=1`; the TRAIN-optimal scalar coefficients are far from 1 for H velocity (`beta=0.155`) and moderately different for global (`alpha=0.612, beta=0.177`). `beta*≈0.98` for translation and `0.84` for rotation, but `beta*≈−0.50` for internal motion and `−0.974` for O–H stretch/parallel motion.
- Absolute H, COM-relative H and relative H–O decompose almost identically because the heavy O atom moves little relative to H at 5 fs; the molecular COM translation contributes negligibly to the H parallel beta. The parallel/perp asymmetry is large: O–H radial stretching reverses sign strongly in 5 fs, whereas perpendicular bending correlates positively with `beta≈0.63–0.66`.
- Directional coefficients use the *initial O–H unit vector at the current frame* (`n_0 = (q_H−q_O)/|q_H−q_O|`), not future geometry; they are deployable input-only features. Fixed reference geometry was used for all velocity mode projections to avoid mixing predicted geometry changes into the decomposition.

## 3. E4 — Four parameterization baselines on identical TRAIN→VAL split

Residual RMS after subtracting baseline from the target; explained fraction `1 − (residual RMS/target RMS)²`; comparison is purely statistical target representation, not proof of training ease or long-time dynamics. “Current ballistic” uses DSRT's actual baselines `h·v` and `v` (equivalently alpha=beta=1); “optimal scalar” uses the group-specific TRAIN-fit alpha*, beta*; “optimal directional” uses parallel/perp H O–H-axis TRAIN coefficients.

| Group | Parameterization | Position residual RMS (Å) | Position explained | Velocity residual RMS (Å/fs) | Velocity explained |
|---|---|---:|---:|---:|---:|
| global | direct (zero baseline) | 0.05741 | 0 | 0.013029 | 0 |
| global | current ballistic (h·v, v) | 0.04868 | 0.281 | **0.016781** | **−0.659** |
| global | optimal scalar linear | 0.04147 | 0.478 | 0.012837 | 0.029 |
| H | direct | 0.06898 | 0 | 0.015714 | 0 |
| H | current ballistic | 0.05948 | 0.256 | 0.020504 | −0.703 |
| H | optimal scalar linear | 0.05042 | 0.466 | 0.015539 | 0.022 |
| O | direct | 0.01926 | 0 | 0.003920 | 0 |
| O | current ballistic | 0.00570 | 0.912 | 0.001991 | 0.742 |
| O | optimal scalar linear | 0.00559 | 0.916 | 0.001926 | 0.759 |
| translation | direct | 0.01840 | 0 | 0.003686 | 0 |
| translation | current ballistic | 0.00177 | 0.991 | 0.000705 | 0.963 |
| translation | optimal scalar | 0.00177 | 0.991 | 0.000702 | 0.964 |
| rotation | direct | 0.04060 | 0 | 0.008169 | 0 |
| rotation | current ballistic | 0.01205 | 0.912 | 0.004562 | 0.688 |
| rotation | optimal scalar | 0.01185 | 0.915 | 0.004370 | 0.714 |
| internal | direct | 0.03545 | 0 | 0.009338 | 0 |
| internal | current ballistic | 0.04731 | **−0.781** | 0.016113 | **−1.977** |
| internal | optimal scalar | 0.03309 | 0.128 | 0.008116 | 0.244 |
| O–H stretch | direct | 0.02976 | 0 | 0.009476 | 0 |
| O–H stretch | current ballistic | 0.05636 | **−2.585** | 0.018691 | **−2.890** |
| O–H stretch | optimal scalar | 0.02975 | 0.001 | 0.002500 | **0.930** |
| O–H bend | direct | 0.06384 | 0 | 0.013161 | 0 |
| O–H bend | current ballistic | 0.02920 | 0.791 | 0.011363 | 0.255 |
| O–H bend | optimal scalar | 0.02786 | 0.810 | 0.010227 | 0.396 |
| H abs parallel | current ballistic | 0.05295 | −2.086 | 0.017570 | −2.665 |
| H abs parallel | optimal directional | 0.03008 | 0.004 | 0.004858 | 0.720 |
| H abs perp | current ballistic | 0.02709 | 0.809 | 0.010570 | 0.313 |
| H abs perp | optimal directional | 0.02595 | 0.825 | 0.009599 | 0.434 |

**What the numbers support:**
- Relative to a direct parameterization, current ballistic baselines improve target residual variance only for O atoms, molecular translation/rotation, and O–H bending. They **worsen** residual variance for global velocity (by ~65% of target variance), internal modes (~198%), O–H stretch velocity (~289%) and stretch position (~259%), and H parallel motion; the optimal linear velocity coefficient for stretch is nearly `−1`, not `+1`.
- A single global scalar beta=0.177 reduces velocity target residual below direct slightly; mode/directional baselines already cut residual variance substantially for stretch (93% velocity variance explained; 72% for absolute H parallel with directional linear baseline) and rotation/translation. Position mode-specific optimal linear improves internal position variance only 13% and stretch ~0% (because alpha*≈0), whereas direction-aware position residual helps perpendicular more (0.81 explained) than parallel (~0).
- **What this does NOT prove:** lower residual RMS after a baseline does not prove a neural network will train more easily or that long-time dynamics will improve; residual variance/correlation structure, target scaling, and optimization interactions must be tested by controlled training experiments. It does identify a concrete mismatch between the current fixed `(1,1)` ballistic residual parameterization and the conditional mean structure of 5 fs targets, strongest in velocity and internal/high-frequency modes.

## 4. E5 — Harmonic-oscillator numerical sanity check

Analytic test (`h=1`, phase uniform over 20000 points, `ωh=π`): exact `q=cosθ`, `v=−ω sinθ`, `Δq=q(t+h)−q(t)`, `R_q=sqrt(1+π²/4)=1.86210`, `R_v=2`, `α*=0`, `β*=−1`. Code output: `R_q=1.862095889`, `R_v=2.0`, `alpha=7.37e-17`, `beta=−1.0`, within tolerance 2e-3; saved `harmonic_unit_test.json` with `pass=true`. This confirms the implementation reproduces the analytically derived ballistic ratios; the water numbers above are measured from actual data, not inferred from the toy model.

## 5. Scaling implications and limitations

- DSRT's `rms_targets` (0.057542/0.013044) equal direct target RMS, while the physical residual head targets under the current baseline have RMS 0.0486 Å (84.8% of direct) for position but **0.01678 Å/fs (128.8% of direct)** for velocity (TRAIN 0.01674). Velocity correction residual scale is therefore ~1.29× the stored `rms_targets[1]`; the network's correction head is asked to output a larger-amplitude residual distribution than the target it ultimately reconstructs. This is a **hypothesis/strong diagnostic** for output parameterization difficulty, not proof of causality; the official model predicts absolute targets directly (see code audit) and therefore does not face this residual amplification.
- Training loss uses mass-weighted normalization (separate TRAIN mass-weighted scales), further complicating direct scale interpretation; no coefficient/architecture was changed and no new tensor/head was implemented in Round 12.
- Coefficients are conditional on the official TRAIN snapshot distribution and 5 fs horizon; they are not guaranteed to transfer to other systems/horizons, and correlations are not causal proofs of model capacity limits. The directional analysis uses current initial O–H axes as permitted inputs; no future labels were used to construct features.
