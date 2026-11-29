# R3-Opt mass-weighted training: results

Date: 2026-11-29  
Scope: training-only optimization of the original R3-Opt/DSRT neural
propagator. Architecture, capacity, cutoff, horizon, data splits, and seeds are
unchanged. Only the state loss metric and offline validation checkpoint
selection were added.

Architecture: `geometry_gated`, 2 proposal + 2 refinement blocks, 192 scalar /
48 vector / 96 edge / 16 radial channels, cutoff 4.5 Å, 2,357,616 parameters.

## 1. Training and checkpoint selection

Both runs trained from random initialization for 400 epochs / 250,000
optimizer steps. The endpoint-selected checkpoint is from epoch 399
(249,375 steps) because epoch 400 was marginally worse.

| item | Water 5 fs | Quartz 30 fs |
|---|---:|---:|
| seed | 20261103 | 20261102 |
| training wall time | 114,048 s (31.7 h) | 30,057 s (8.35 h) |
| final train mass-weighted loss | 2.274×10⁻⁴ | 1.239×10⁻³ |
| endpoint-selected `best.pt` epoch | 399 | 399 |
| endpoint `best.pt` SHA-256 | `c79e7116…e1a7c5` | `58b7e7b5…61665166` |
| energy-selected `best_energy.pt` epoch | 300 | 380 |
| energy `best_energy.pt` SHA-256 | `48093cec…951774` | `fbf23446…e3b61c0` |
| best validation endpoint loss | 2.5136×10⁻⁴ | 8.4786×10⁻⁴ |
| best validation energy error | 5.2337×10⁻⁵ eV/atom | 1.2038×10⁻⁴ eV/atom |

The energy-selected checkpoint is 100 epochs earlier for water and 19 epochs
earlier for quartz. At the end of training the endpoint and energy rankings are
nearly tied; at mid-training they selected visibly different models.

## 2. Endpoint test metrics

Selection used validation only. Test metrics were computed after selection.

| system / checkpoint | pos RMSE (Å) | vel RMSE (Å/fs) | pos MAE (Å) | vel MAE (Å/fs) |
|---|---:|---:|---:|---:|
| Water original R3 | 0.00065413 | 0.00023764 | 0.00045378 | 0.00016531 |
| Water `best.pt` | 0.00066668 | 0.00024220 | 0.00044878 | 0.00016350 |
| Water `best_energy.pt` | 0.00068135 | 0.00024811 | 0.00045854 | 0.00016744 |
| Quartz original R3 | 0.00180043 | 0.00012208 | 0.00142982 | 0.000096976 |
| Quartz `best.pt` | 0.00177639 | 0.00012088 | 0.00140829 | 0.000095735 |
| Quartz `best_energy.pt` | 0.00177910 | 0.00012114 | 0.00141037 | 0.00009594 |

Mass weighting does not materially change endpoint accuracy. Water RMSE is
about 2% worse while MAE is about 1% better; Quartz improves by about 1–2%.
The energy-selected checkpoints are within 2% of the endpoint-selected ones on
test endpoints despite being earlier.

Per-species validation errors show the expected mass-weighting tradeoff:

| system / species | original pos / vel RMSE | `best.pt` pos / vel RMSE | `best_energy.pt` pos / vel RMSE |
|---|---:|---:|---:|
| Water H | 0.000795 / 0.0002885 | 0.000818 / 0.0002974 | 0.000835 / 0.0003044 |
| Water O | 0.000177 / 0.0000646 | 0.000113 / 0.0000418 | 0.000116 / 0.0000428 |
| Quartz O | 0.001837 / 0.0001254 | 0.001844 / 0.0001266 | 0.001847 / 0.0001269 |
| Quartz Si | 0.001652 / 0.0001087 | 0.001564 / 0.0001024 | 0.001566 / 0.0001026 |

Mass weighting improves oxygen accuracy in water by 36% in position and 35%
in velocity, at the cost of about 3% worse hydrogen accuracy. In quartz, Si
improves by about 5% while O is essentially unchanged. The aggregate endpoint
therefore hides a real species-dependent redistribution of accuracy.

Offline validation total-energy error:

| system | `best.pt` | `best_energy.pt` |
|---|---:|---:|
| Water | 5.5914×10⁻⁵ eV/atom | 5.2340×10⁻⁵ eV/atom |
| Quartz | 1.2110×10⁻⁴ eV/atom | 1.2038×10⁻⁴ eV/atom |

At the final epoch the energy advantage of `best_energy.pt` is only 0.6–6.4%.
This is much smaller than the mid-training differences and is not sufficient to
imply better dynamics.

## 3. 20 ps NVE validation screen

Water `val_04` frame 0, 4,000 steps at 5 fs:

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| translation KE (eV) | 1.503 | 3.647 | 1.301 | 2.216 |
| rotation KE (eV) | 1.230 | 3.543 | 1.025 | 2.234 |
| internal KE (eV) | 7.834 | 2.322 | 6.001 | 2.339 |
| total KE (eV) | 10.567 | 9.511 | 8.326 | 6.790 |
| O–O RDF RMSE | 0.241 | 0.231 | 0.273 | — |
| O–H RDF RMSE | 1.334 | 0.608 | 1.141 | — |
| H–H RDF RMSE | 0.096 | 0.113 | 0.104 | — |
| H VDOS overlap | 0.497 | 0.822 | 0.557 | — |
| O VDOS overlap | 0.798 | 0.875 | 0.827 | — |
| total-energy change (eV) | +11.014 | +9.853 | +2.866 | — |
| PE change (eV) | +3.844 | +6.596 | −0.396 | — |

Both water checkpoints heat strongly in NVE. The energy-selected checkpoint
balances internal kinetic energy (2.32 vs 2.34 eV) and greatly improves the
O–H RDF and H VDOS, but over-energizes translation and rotation (3.65/3.54 eV)
and still heats by 9.85 eV. The endpoint-selected checkpoint keeps the original
failure pattern: internal KE 7.83 eV and total-energy heating of 11.0 eV.
Neither is physically viable.

Quartz `val_07` frame 0, 667 steps at 30 fs:

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| temperature (K) | 297.67 | 321.66 | 289.75 | 290.71 |
| total KE (eV) | 6.195 | 6.694 | 6.030 | 6.050 |
| Si–O RDF RMSE | 0.067 | 0.195 | 0.112 | — |
| O–O RDF RMSE | 0.022 | 0.034 | 0.020 | — |
| O VDOS overlap | 0.959 | 0.957 | 0.951 | — |
| Si VDOS overlap | 0.957 | 0.955 | 0.947 | — |
| total-energy drift (meV/atom/ps) | 0.437 | 0.868 | 0.417 | ~0 |
| 20 ps energy change (eV) | +1.101 | +2.399 | −0.039 | −0.003 |

The endpoint-selected Quartz checkpoint is structurally better than the
energy-selected one and close to the original R3 drift. The energy-selected
checkpoint is hotter and less stable. Both are less energy-stable than the
original checkpoint.

## 4. 100 ps NVT screen

Water `val_04`, 50 ps thermalization + 100 ps production, CSVR τ = 50 fs:

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| translation KE (eV) | 0.017 | 0.044 | 0.120 | 2.373 |
| rotation KE (eV) | 0.208 | 0.303 | 0.177 | 2.429 |
| internal KE (eV) | 7.825 | 7.558 | 7.444 | 2.604 |
| total KE (eV) | 8.051 | 7.905 | 7.741 | 7.406 |
| O–O RDF RMSE | 0.787 | 0.879 | 0.907 | — |
| O–H RDF RMSE | 1.218 | 1.347 | 1.440 | — |
| H–H RDF RMSE | 0.324 | 0.306 | 0.295 | — |
| H VDOS overlap | 0.183 | 0.204 | 0.220 | — |
| O VDOS overlap | 0.058 | 0.101 | 0.199 | — |
| H VACF curve RMSE | 0.611 | 0.563 | — | — |
| O VACF curve RMSE | 0.657 | 0.594 | — | — |

Both water checkpoints fail the NVT screen. The thermostat removes essentially
all translational and rotational kinetic energy while internal kinetic energy
stays near 7.6–7.8 eV, more than twice the reference. As fractions of total
KE, the endpoint-selected checkpoint has 0.2% translation / 2.6% rotation /
97.2% internal; the energy-selected checkpoint has 0.6% / 3.8% / 95.6%. The
reference is 32.0% / 32.8% / 35.2%. RDF and VDOS are far from the reference;
the endpoint-selected checkpoint has the worst O VDOS overlap (0.058). Mass
weighting shifted the failure but did not fix it. No 2.5 ns water NVT run was
launched.

Quartz `val_07`, 50 ps thermalization + 100 ps production, CSVR τ = 100 fs:

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| temperature (K) | 301.37 | 301.73 | 300.23 | 301.81 |
| total KE (eV) | 6.272 | 6.279 | 6.248 | 6.281 |
| Si–O RDF RMSE | 0.140 | 0.129 | 0.180 | — |
| O–O RDF RMSE | 0.029 | 0.034 | 0.024 | — |
| O VDOS overlap | 0.963 | 0.951 | 0.946 | — |
| Si VDOS overlap | 0.957 | 0.952 | 0.950 | — |
| O VACF curve RMSE | 0.0115 | 0.0132 | — | — |
| Si VACF curve RMSE | 0.0151 | 0.0162 | — | — |

The Quartz VACF uses eight 12.48 ps windows over the 100 ps production
segment, normalized per species, maximum lag 9.99 ps.

Both Quartz checkpoints pass the 100 ps NVT screen. Temperature and total KE
match the reference; RDF and VDOS are as good as or better than the original R3
checkpoint. The endpoint-selected checkpoint has slightly better O–O RDF and
VDOS; the energy-selected checkpoint has slightly better Si–O RDF. Both advance
to the 15 ns NVT long run.

## 5. Quartz 100 ps NVE long run

`val_07` frame 0, 3,333 steps at 30 fs:

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| temperature (K) | 311.84 | 340.58 | 298.6 | 291.26 |
| total KE (eV) | 6.490 | 7.088 | 6.215 | 6.061 |
| Si–O RDF RMSE | 0.211 | 0.437 | 0.274 | — |
| O–O RDF RMSE | 0.022 | 0.044 | 0.0158 | — |
| O VDOS overlap | 0.963 | 0.941 | 0.954 | — |
| Si VDOS overlap | 0.963 | 0.951 | 0.955 | — |
| total-energy drift (meV/atom/ps) | 0.087 | 0.084 | 0.058 | ~0 |
| 100 ps energy change (eV) | +1.794 | +2.269 | +1.300 | +0.005 |

The 20 ps screen underestimated the accumulated NVE heating. Over 100 ps the
endpoint-selected model reaches 311.8 K (+20 K) and the energy-selected model
340.6 K (+49 K); both are worse than the original R3 checkpoint. The endpoint-
selected model retains good RDF/VDOS; the energy-selected model degrades
structurally. NVE is therefore not a credible long-time ensemble for either
Quartz checkpoint, even though both pass the thermostatted NVT screen.

## 6. Quartz 15 ns NVT long run

Both checkpoints use `val_07` frame 0, 1.5 ns thermalization (50,000 steps) +
15 ns production (500,000 steps), 30 fs, CSVR τ = 100 fs, seed 2026110301.
The 15 ns production is compared with the first 15 ns of the reference NVT
trajectory.

| metric | endpoint `best.pt` | energy `best_energy.pt` | original R3 | reference |
|---|---:|---:|---:|---:|
| mean temperature (K) | 300.30 | 300.76 | 300.23 | 299.45 |
| temperature block-mean std (K) | 1.06 | 1.23 | — | — |
| total KE (eV) | 6.250 | 6.259 | 6.248 | 6.232 |
| Si–O RDF RMSE | 0.148 | 0.186 | 0.180 | — |
| O–O RDF RMSE | 0.024 | 0.022 | 0.024 | — |
| O VDOS overlap | 0.963 | 0.944 | 0.946 | — |
| Si VDOS overlap | 0.960 | 0.949 | 0.950 | — |
| O VACF curve RMSE | 0.0047 | 0.0057 | — | — |
| Si VACF curve RMSE | 0.0066 | 0.0079 | — | — |

The VACF uses eight 100 ps windows spread over the 15 ns production, maximum
lag 99.96 ps. The final stored frame (324 K endpoint-selected, 315 K
energy-selected) is a single-frame fluctuation; the production mean and
block-mean stability are at 300 K.

Both Quartz checkpoints are stable for 15 ns. The endpoint-selected checkpoint
is better on Si–O RDF, VDOS, and VACF and is at least as good as the original
R3 result. The energy-selected checkpoint is slightly better only on O–O RDF.
This confirms the 100 ps screen ranking at long time: endpoint selection is the
better choice for Quartz, and energy-aware selection is not justified there.

## 7. Throughput

Final evaluations on an NVIDIA L40S, FP32, including graph construction and I/O:

| run | simulated | wall time | throughput |
|---|---:|---:|---:|
| Water 20 ps NVE, `best.pt` | 20.0 ps | 53.5 s | 32.3 ns/day |
| Water 20 ps NVE, `best_energy.pt` | 20.0 ps | 53.5 s | 32.3 ns/day |
| Water 100 ps NVT, `best.pt` | 150 ps | 402 s | 32.2 ns/day |
| Water 100 ps NVT, `best_energy.pt` | 150 ps | 402 s | 32.2 ns/day |
| Quartz 20 ps NVE, `best.pt` | 20.0 ps | 8.68 s | 199 ns/day |
| Quartz 20 ps NVE, `best_energy.pt` | 20.0 ps | 8.66 s | 200 ns/day |
| Quartz 100 ps NVE, `best.pt` | 100 ps | 41.5 s | 208 ns/day |
| Quartz 100 ps NVE, `best_energy.pt` | 100 ps | 41.5 s | 208 ns/day |
| Quartz 100 ps NVT, `best.pt` | 150 ps | 63.5 s | 204 ns/day |
| Quartz 100 ps NVT, `best_energy.pt` | 150 ps | 63.5 s | 204 ns/day |
| Quartz 15 ns NVT, `best.pt` | 16.5 ns | 5,339 s | 267 ns/day |
| Quartz 15 ns NVT, `best_energy.pt` | 16.5 ns | 5,576 s | 256 ns/day |

Historical R3: Water 37.5 ns/day, Quartz 106 ns/day on a shared L40S. The new
Quartz runs are about 2–2.5× faster on a free L40S; the water runs are slightly
slower. The published TrajCast reference measured 1.80 ns/day on water. The new
R3 water runs are therefore about 18× faster than that reference, and the
quartz runs are much faster still (different system, not a like-for-like
speed comparison). The water physics remains wrong.

## 8. Interpretation

1. **Mass-weighted state supervision does not fix Water R3.** It improves
   oxygen endpoint accuracy by about 35% but worsens hydrogen accuracy by about
   3%, and changes the failure mode: endpoint selection leaves internal KE
   high; energy selection balances internal KE but over-energizes
   translation/rotation. Both heat in NVE and both fail the NVT
   partition/RDF/VDOS screen. The remaining water failure is therefore not
   simply an oxygen fitting problem. No water long run is justified.

2. **Energy-aware selection is not universally better.** On Water, the
   energy-selected checkpoint is far less bad than endpoint selection in NVE
   and slightly better in NVT VDOS. On Quartz, the endpoint-selected checkpoint
   is better in 20 ps NVE, 100 ps NVE, 100 ps NVT VDOS, and O/Si VACF; the
   energy-selected checkpoint is slightly better only in Si–O RDF. Offline
   one-step energy is not a reliable proxy for long-time dynamical quality.

3. **Quartz remains the strong case.** Both Quartz checkpoints pass the 15 ns
   NVT run at 300 K with stable block means. The endpoint-selected checkpoint
   improves Si–O RDF and VDOS over the original R3 result, matches O–O RDF,
   and has slightly better endpoint accuracy. The energy-selected checkpoint
   is slightly worse on Si–O RDF/VDOS/VACF. However, 100 ps NVE heating is
   larger than the original, so the improvement is not uniform across
   ensembles.

4. **Endpoint accuracy is not sufficient.** All four checkpoints are within a
   few percent of the original endpoint errors, yet their long-time physics
   ranges from acceptable (Quartz NVT) to catastrophic (Water NVT). The
   selection criterion and the evaluation protocol matter more than the last
   decimal of endpoint RMSE.

5. **The next methodological decision should target the water failure mode.**
   The observed problem is not endpoint accuracy but the inability of the
   learned propagator to maintain the correct translational/rotational/internal
   kinetic partition under both raw NVE and CSVR. A candidate method should be
   judged first on that partition and on NVE energy stability, not on endpoint
   RMSE.

## 9. Decision for the next round (not implemented here)

The water failure is not a checkpoint-selection problem: endpoint selection and
energy selection produce different failure modes, and neither is viable.
Endpoint selection leaves internal KE high; energy selection balances internal
KE but over-energizes translation/rotation; both collapse translation/rotation
under CSVR and heat in NVE. The remaining limitation is the learned autonomous
stationary distribution, not the last few percent of endpoint accuracy.

Quartz is the opposite case: endpoint selection is at least as good as energy
selection in 20 ps and 100 ps NVE and in 15 ns NVT, with better VDOS/VACF and
Si–O RDF, and the endpoint-selected checkpoint is competitive with the
original R3 result. Energy-aware selection is therefore not justified as a
general replacement.

The next methodological decision should therefore be based on a direct test of
the autonomous kinetic partition and NVE stability, not another endpoint/loss
sweep. If a future training change is considered, it must be judged first on
whether it produces a viable water checkpoint under the same validation
protocol; endpoint RMSE alone is not an acceptance criterion. No new method is
implemented or claimed in this round.

## 10. Caveats

- The water 100 ps NVT analysis does not report diffusion; the 100 ps block is
  below the frozen 100 ps MSD fit limit. This is a protocol limit, not a
  diffusion result.
- The Quartz 15 ns NVT comparison uses the first 15 ns of the reference NVT
  trajectory. The 15 ns model runs are stable by block-mean temperature; the
  final stored frame is not used as a stability criterion.
- The published TrajCast run uses our CSVR rollout interface, not the authors'
  native code; it is a performance/physics reference, not a retrained baseline.
- The original R3 checkpoints were trained under a different loss, so the
  original-vs-new comparison is not a controlled loss ablation. The controlled
  comparison is `best.pt` vs `best_energy.pt` within the same run.
- No test data were used for checkpoint selection. No potential or force
  evaluation was used during neural inference or autonomous rollout.
