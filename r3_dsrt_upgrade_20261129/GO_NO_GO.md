# GO / NO-GO

Date: 2026-11-30

## Decision

**NO-GO at 50,000 cumulative updates for the dynamic relation-conditioned
DSRT candidate as a physically viable water propagator.** Stop this
continuation round at 50k. Do not advance to 100k, Quartz, 2.5 ns, or long
production.

The matched static control also fails the physical screen. The dynamic model
remains the better one-step predictor, but more optimization improved endpoint
accuracy while worsening long-NVT stability relative to 25k. That is the
pre-defined stop condition.

## Endpoint result (1,250 VAL states)

| model | disp RMSE (Å) | vel RMSE (Å/fs) | bond length MAE (Å) | bond angle MAE |
|---|---:|---:|---:|---:|
| R3-Opt original | 0.000657 | 0.000239 | 0.000465 | — |
| Published TrajCast (engineering ref) | 0.007502 | 0.002545 | 0.01102 | — |
| Control 25k | 0.000415 | 0.000145 | 0.000556 | 0.0368° |
| Control 50k | 0.000312 | 0.000112 | 0.000460 | 0.0259° |
| Dynamic 25k | 0.000306 | 0.000112 | 0.000335 | 0.0271° |
| **Dynamic 50k** | **0.000248** | **0.0000940** | **0.000268** | 0.0276° |

Dynamic 50k is the best overall endpoint predictor. Control 50k improved
substantially and is close to dynamic 25k. The dynamic advantage over the
matched control is smaller at 50k than at 25k.

Validation (combined loss, unchanged selection rule):

| update | Control pos/vel MAE | Dynamic pos/vel MAE |
|---:|---|---|
| 25,000 | 0.000304 / 1.058×10⁻⁴ | 0.000225 / 8.17×10⁻⁵ |
| 50,000 | 0.000231 / 8.07×10⁻⁵ | **0.000187 / 7.03×10⁻⁵** |

Control's best combined score was at 47,500 updates; the 50k fixed milestone
is slightly worse. Dynamic's best was the 50k milestone. Learning rate stayed
at 0.01 for both; the scheduler never reduced it.

## Autonomous short-horizon check

Free NVE propagation from the fixed starts (no reference forces or
thermostat) shows the same split. At 1–2 ps, Dynamic 50k has the lowest
positional RMSE (0.500–0.728 Å) versus Control 50k (0.535–0.963 Å) and the
25k models (0.617–1.259 Å). But Dynamic 50k cools to ~212–224 K by 2 ps
(Control 50k ~227–257 K; the 25k models heat). The positional gain and the
dissipation are the same effect: the model damps motion instead of
reproducing the reference microcanonical dynamics.

## NVE result: 20 ps, two fixed validation starts

| metric | Dynamic 25k | Dynamic 50k | Control 50k | Reference |
|---|---:|---:|---:|---:|
| outcome | exploded 5.48/4.73 ps | completed 20 ps | completed 20 ps | — |
| final temperature | — | 101.4 / 111.1 K | 89.9 / 81.5 K | ~290 K |
| translation KE (eV) | — | 0.380 / 0.410 | 2.058 / 1.933 | 2.216 |
| rotation KE (eV) | — | 0.606 / 0.590 | 1.421 / 1.464 | 2.234 |
| internal KE (eV) | — | 2.157 / 2.782 | 0.740 / 0.762 | 2.339 |
| total-energy change | — | −10.69 / −9.26 eV | −11.56 / −11.32 eV | — |
| O–O RDF RMSE | — | 0.659 / 0.689 | 0.152 / 0.133 | — |
| H/O VDOS overlap | — | 0.652/0.832, 0.583/0.802 | 0.796/0.927, 0.798/0.937 | — |

The 25k numerical explosion is gone at 50k, but both 50k models are strongly
dissipative. Dynamic 50k loses translation/rotation and about 10 eV in 20 ps;
control 50k loses internal motion and about 11 eV. Control has the better
raw-NVE VACF/VDOS and O–O RDF; dynamic preserves internal motion better but
not translation/rotation. No single metric explains the failure, and neither
model is a microcanonical propagator. No 100 ps NVE run was made.

## NVT result: standard CSVR, τ = 50 fs, 300 K

### Dynamic 25k: 20 ps and 100 ps

Both starts were stable for 20 ps and for 50 ps thermalization + 100 ps
production. The 100 ps partition was still off reference (rotation low,
internal high), but there was no numerical failure.

### Dynamic 50k: 20 ps passes, 100 ps f0 fails

Both 20 ps starts were stable and improved relative to 25k:

| 50k NVT, 20 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| translation KE | 1.691 | 1.617 | 2.359 |
| rotation KE | 1.944 | 1.859 | 2.400 |
| internal KE | 3.647 | 3.759 | 2.716 |
| O–O RDF RMSE | 0.206 | 0.223 | — |
| O–H RDF RMSE | 0.480 | 0.518 | — |
| H/O VDOS overlap | 0.834/0.881 | 0.814/0.880 | — |

The 100 ps continuation then failed on f0: at 100.385 ps total (50.385 ps
production) the minimum periodic distance reached 0.308 Å and the
pre-thermostat temperature diverged to ~2.8×10³⁵ K. f20000 completed 100 ps
but degraded:

| 50k NVT, 100 ps | f0 | f20000 | Reference |
|---|---:|---:|---:|
| outcome | failed at 50.385 ps production | stable | — |
| translation KE | — | 1.245 | 2.373 |
| rotation KE | — | 1.679 | 2.429 |
| internal KE | — | 4.344 | 2.604 |
| O–O RDF RMSE | — | 0.288 | — |
| O–H RDF RMSE | — | 0.801 | — |
| H/O VDOS overlap | — | 0.717/0.803 | — |

**This is worse than 25k, where both 100 ps NVT starts were stable.** More
endpoint training did not buy long-NVT stability.

### Control 50k

Control 50k NVE completed but lost ~11 eV. Its 20 ps NVT was numerically
stable but kinetically wrong: translation/rotation ~3.21/2.77 eV (too hot),
internal ~1.40 eV (frozen), O–H RDF RMSE ~1.03. The 100 ps f0 NVT run
completed but drifted further: translation/rotation 3.355/2.983 eV, internal
1.036 eV, O–H RDF RMSE 1.448, H/O VDOS 0.690/0.906. The f20000 start is
nearly identical (translation/rotation 3.378/2.992 eV, internal 1.041 eV,
O–H 1.444, VDOS 0.690/0.905). Numerical completion is not physical
viability.

### NVE vs NVT distinction

NVT at 20 ps looked viable for dynamic 50k; the 100 ps protocol did not.
A thermostat masking a short-window failure is not a stable propagator. NVE
is not stable, and NVT is not credible at 100 ps because one of the two fixed
starts fails catastrophically. Therefore no long production is authorized.

## Why the stop criterion is met

- Endpoint accuracy improved from 25k to 50k (disp 0.000306 → 0.000248 Å;
  vel 0.000112 → 0.0000940 Å/fs).
- Long-NVT stability worsened: 25k completed 100 ps on both starts; 50k failed
  on f0 at 50.4 ps production and drifted on f20000.
- Raw NVE remained physically invalid: no explosion, but ~9–11 eV energy loss
  and collapsed translational/rotational or internal motion.
- The 50k dynamic-kernel replay shows normal kernel statistics through the
  pre-failure window, then a one-state blow-up (relation absmax 4,219,
  ΔW/W0 3.32, node RMS 7.3×10⁵, predicted displacement 5.0×10¹⁷ Å) at a
  still-plausible state (353.8 K, 0.976 Å), followed by the safety failure.
  This is consistent with an unbounded residual kernel amplifying an
  out-of-distribution relation state, but causality is not claimed.

## Numerical failure summary

| run | outcome |
|---|---|
| Dynamic 25k NVE f0 | exploded at 5.48 ps, pre-T ~1.23×10¹⁷ K |
| Dynamic 25k NVE f20000 | exploded at 4.73 ps, pre-T ~1.29×10⁶ K |
| Dynamic 50k NVE | completed 20 ps on both starts, no numerical failure |
| Dynamic 25k NVT 100 ps | completed on both starts |
| Dynamic 50k NVT 100 ps | f0 failed at 50.385 ps production; f20000 completed |
| Control 50k NVE | completed 20 ps, no numerical failure |
| Control 50k NVT 100 ps | both starts completed, but kinetically wrong |

Completion is not success: the 50k NVE runs complete only by dissipating
energy, and the 25k NVT completion still had the wrong kinetic partition.

## Criteria

| criterion | status |
|---|---|
| stable 20 ps NVE on both starts | dynamic 50k and control 50k complete, but strongly dissipative; **fail** |
| no worse absolute NVE energy drift | dynamic −9.3/−10.7 eV, control −11.3/−11.6 eV in 20 ps; **fail** |
| recovery of translation/rotation without internal overheating | dynamic 50k loses translation/rotation; control 50k loses internal; **fail** |
| no substantial RDF/VDOS deterioration | 20 ps NVE dynamic O–O RMSE 0.66–0.69; **fail** |
| stable 20 ps NVT | dynamic 50k passes; control 50k numerically stable but unphysical |
| stable 100 ps NVT on both starts | dynamic 50k f0 fails; **fail** |
| endpoint improvement without physical worsening | endpoint improves, long-NVT stability worsens; **fail** |
| numerical failure eliminated | NVE explosion eliminated; long-NVT failure remains; **fail** |

## What is preserved

- Original 25k checkpoints, histories, and logs (`*_25k.pt`,
  `history_25k.jsonl`, `status_25k.json`).
- Control and dynamic 50k checkpoints, 5k milestones, full histories,
  continuation logs, and RNG/sampler provenance for new checkpoints.
- All 25k/50k NVE and NVT trajectories, summaries, analyses, and failed-run
  evidence.
- Dynamic-kernel replay on the 25k NVE failures and the 50k NVT failure.
- Benchmark JSON for 25k/30k/50k endpoints and autonomous short-horizon runs.
- Corrected throughput, wrapped safety-distance test, and reference-potential
  provenance.
- Exact static/zero-dynamic equivalence and symmetry tests.

## Next decision

Stop within the authorized budget. Do not start 100k, Quartz, 2.5 ns, or a new
architecture family in this round. The measured evidence supports a future,
separately justified intervention on the unbounded residual kernel (clipping,
bounding, or normalization), but none was implemented here and no such change
is claimed to work.

The dynamic relation module has a real endpoint benefit. It does not yet have
a demonstrated physical benefit.
