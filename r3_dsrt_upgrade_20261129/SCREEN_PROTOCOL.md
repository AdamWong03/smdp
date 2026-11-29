# Physical screen protocol

The physical screens use the existing validated water protocol and the same
5 fs endpoint model. Reference potentials are offline analysis only; they are
never called during neural propagation.

## Starts

- `val_04` frame 0
- `val_04` frame 20000 (10 ps into the validation trajectory)

Both are validation-only starts; TEST is not used.

## NVE

- 4000 steps × 5 fs = 20 ps
- raw neural propagation, no thermostat
- seeds 2026112901 / 2026112902
- output: `screens/<arm>_nve20ps_f{0,20000}/trajectory.h5`

## NVT

- 10,000 thermalization steps (50 ps) + 20,000 production steps (100 ps)
- standard CSVR, τ = 50 fs, 300 K
- same starts, seeds 2026112903 / 2026112904
- output: `screens/<arm>_nvt100ps_f{0,20000}/trajectory.h5`

## Analysis

Water analysis uses `code/h1h2/analyze_water.py` with the `val_04` raw
trajectory as reference and the equilibrated topology `water_5.data`:

- motion / kinetic partition
- RDF
- VDOS
- VACF
- full energy (NVE)
- diffusion only when the trajectory length supports the frozen 100 ps MSD
  fit limit

## Viability gate

A checkpoint advances only if:

- NVE energy drift is within reference/block uncertainty and no safety stop;
- translation/rotation/internal kinetic partition is credible, not just better
  than the failed historical R3 baseline;
- RDF and VDOS do not collapse;
- NVT remains structurally stable.

## Long runs

Only a viable checkpoint advances to 100 ps NVE and 2.5 ns NVT. The static
control is screened as a matched engineering control; the dynamic arm is the
candidate.
