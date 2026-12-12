# STABILITY_CONTROLS_V2

## Design

Frozen checkpoint: `runs/dsrt_c_v2_water_B_50k/best.pt` (selected epoch 76 /
47,500). Initial state: frame 300,000 of the original VAL600 2.5 ns trajectory
(1.500 ns), which is before the 1.803 ns H-exchange event. Seed 43, 5 fs,
NVT, 192 atoms, batch 1, 160,000 steps (800 ps), same model weights and
initial velocities. The only changes are thermostat damping and linear
momentum removal:

| run | Tdamp (fs) | linear removal | angular removal | branch |
|---|---:|---|---:|---:|
| B0 | 50 | no | every 100 | 1.500 ns |
| B1a | 100 | no | every 100 | 1.500 ns |
| B1b | 250 | no | every 100 | 1.500 ns |
| B2 | 50 | every 100 | every 100 | 1.500 ns |
| B3 | 100 | every 100 | every 100 | 1.500 ns |
| B0late | 50 | no | every 100 | 1.790 ns |

Per-step diagnostics logged T, kinetic energy, total COM momentum and the
CSVR rescale factor (`diagnostics.csv` in each directory).

## Results

| run | T (K) | trans / rot / int KE (eV) | O–O / O–H / H–H RDF | block D (Å²/ps) | VDOS H/O vs MD | max O–H (Å) | abnormal | max COM momentum | CSVR α std | Σ thermostat ΔKE (eV) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 300.21 | 2.468 / 2.458 / 2.437 | 0.0160 / 0.0088 / 0.0089 | 0.1919 ± 0.0113 | 0.9886 / 0.9905 | 1.181 | 0.001 | 2.2e-5 | 0.0131 | +1.39 |
| B1a | 300.67 | 2.452 / 2.451 / 2.475 | 0.0145 / 0.0092 / 0.0099 | 0.1829 ± 0.0289 | 0.9871 / 0.9904 | 1.190 | 0.000 | 2.5e-5 | 0.0094 | -1.19 |
| B1b | 301.80 | 2.479 / 2.468 / 2.462 | 0.0173 / 0.0098 / 0.0091 | 0.1970 ± 0.0313 | 0.9864 / 0.9898 | 1.192 | 0.001 | 2.1e-5 | 0.0059 | -1.65 |
| B2 | 300.25 | 2.469 / 2.454 / 2.441 | 0.0160 / 0.0091 / 0.0094 | 0.1859 ± 0.0267 | 0.9881 / 0.9907 | 1.189 | 0.001 | **6.5e-7** | 0.0131 | +2.11 |
| B3 | 300.70 | 2.463 / 2.456 / 2.467 | 0.0142 / 0.0081 / 0.0091 | 0.1905 ± 0.0320 | 0.9868 / 0.9897 | 1.180 | 0.000 | **7.9e-7** | 0.0093 | -1.93 |
| B0late | 300.84 | 2.462 / 2.457 / 2.470 | — | — | — | 1.169 | 0.002 | 1.8e-5 | 0.0135 | — |

`block D` is 100 ps blocks with 10–90 ps fits; VDOS is 7 × 100 ps windows
against the published MD reference. `Σ thermostat ΔKE` is the sampled net
CSVR energy input, computed as `KE(1 − 1/α²)` at 100-step intervals; it is a
proxy, not a full energy audit, because the model has no potential-energy
output. `B0late` is 200 ps from 1.790 ns.

## Interpretation

- **No transition occurred in any control branch.** All 800 ps branches
  (total time 1.5–2.3 ns) and the 200 ps late branch remain normal: max O–H
  < 1.2 Å, no H identity exchange, RDF and D inside the target, VDOS
  preserved. The original VAL600 event is not reproduced by reinitializing
  at 1.5 or 1.79 ns with a fresh thermostat stream.
- **Longer damping is not a fix.** Tdamp 100/250 reduces the CSVR rescale
  noise (α std 0.013 → 0.009 → 0.006) but leaves T slightly higher
  (`300.7–301.8 K` vs `300.2 K`) and produces no structural benefit. It
  would reduce the thermostat's ability to correct drift, not remove the
  propagator's H-transfer failure.
- **Linear-momentum removal is safe but not a fix.** B2/B3 suppress the total
  COM momentum by 30–300× while preserving D, RDF, VDOS and kinetic
  partition. But the original B transition has negligible COM momentum, so
  this cannot address its cause. B2 is a reasonable diagnostic/default
  hygiene setting, not a stability solution.
- **The event is rare/chaotic.** Branching at 1.5 ns with a new RNG stream
  produces a different realization; a replay from the same initial frame and
  seed diverges at 0.5 ps (see `WATER_STABILITY_DIAGNOSTICS_V2.md`). One
  seed per control is therefore underpowered for event prevention; the
  normal-state observables are still a valid matched protocol comparison.

## Verdict

B1/B2/B3 do not improve long-time stability in this controlled screen, and
they do not degrade the target physics. The VAL600 failure is not explained
by thermostat damping or COM drift. A future fix must target the H
identity/bonding behavior of the propagator, not the thermostat.
