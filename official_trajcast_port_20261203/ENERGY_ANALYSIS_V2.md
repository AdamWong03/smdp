# ENERGY_ANALYSIS_V2

Potential energies from LAMMPS reruns of sampled neural frames with the
reference potentials. **Water is converted from LAMMPS `real` kcal/mol to eV
by dividing by 23.060548; Quartz `metal` eV is unchanged.** Production
statistics use the last 80% of frames. NVT energy distributions are not NVE
energy conservation.

Potential energies from LAMMPS reruns of sampled neural frames with the reference potentials. Production statistics use the last 80% of frames. NVT energy **distributions** are not NVE energy conservation.

| run | kind | PE mean (eV) | PE std (eV) | KE mean (eV) | Etot mean (eV) | T mean (K) |
|---|---|---:|---:|---:|---:|---:|
| quartz.B300 | neural-rerun | -3139.112 | 0.562 | 6.238 | -3132.874 | 299.72 |
| quartz_ind_A300 | neural-rerun | -3139.232 | 0.512 | 6.210 | -3133.022 | 298.40 |
| quartz_ind_A600 | neural-rerun | -3139.337 | 0.469 | 6.199 | -3133.138 | 297.87 |
| quartz_ind_B300 | neural-rerun | -3138.758 | 0.570 | 6.172 | -3132.586 | 296.56 |
| quartz_ind_B600 | neural-rerun | -3139.027 | 0.601 | 6.172 | -3132.855 | 296.58 |
| quartz_ind_C300 | neural-rerun | -3138.838 | 0.631 | 6.203 | -3132.635 | 298.08 |
| quartz_ind_C600 | neural-rerun | -3138.691 | 0.621 | 6.207 | -3132.484 | 298.26 |
| quartz_orig_A300 | neural-rerun | -3138.687 | 0.464 | 6.175 | -3132.512 | 296.72 |
| quartz_orig_A600 | neural-rerun | -3138.693 | 0.472 | 6.187 | -3132.506 | 297.32 |
| quartz_orig_B300 | neural-rerun | -3139.112 | 0.562 | 6.238 | -3132.874 | 299.72 |
| quartz_orig_B600 | neural-rerun | -3139.283 | 0.515 | 6.272 | -3133.011 | 301.39 |
| quartz_orig_C300 | neural-rerun | -3139.364 | 0.481 | 6.259 | -3133.105 | 300.75 |
| quartz_orig_C600 | neural-rerun | -3139.298 | 0.501 | 6.240 | -3133.058 | 299.84 |
| water.B0 | neural-rerun | -28.165 | 0.619 | 7.341 | -20.823 | 297.35 |
| water_A0 | neural-rerun | -28.802 | 0.630 | 7.390 | -21.411 | 299.33 |
| water_A600 | neural-rerun | -28.802 | 0.645 | 7.384 | -21.418 | 299.10 |
| water_B0 | neural-rerun | -28.165 | 0.619 | 7.341 | -20.823 | 297.35 |
| water_B600 | neural-rerun | -28.063 | 0.619 | 7.343 | -20.719 | 297.44 |
| water_C0 | neural-rerun | -28.175 | 0.621 | 7.299 | -20.876 | 295.64 |
| water_C600 | neural-rerun | 27288.364 | 54903.167 | 7.565 | 27295.928 | 306.40 |
| reference_water_nve_50ps | reference-short | -28.176 | 0.343 | 7.331 | -20.845 | 296.94 |
| reference_quartz_pppm_20ps | reference-short | -3140.187 | 0.382 | 6.283 | -3133.904 | 301.92 |

Long corrected Water 2.5 ns NVT CSVR reference (thermo production block,
`reference_md/out.water.nvt_2p5ns_fixed`): PE `-28.149 eV`, KE `7.403 eV`,
Etot `-20.746 eV`, T `299.86 K` (DOF `3N−3`). This is an NVT distribution,
not NVE conservation.

## Interpretation (unit-corrected)

- **Water:** the 50 ps NVE reference has `PE = -28.176 ± 0.343 eV`,
  `KE = 7.331 eV`, `Etot = -20.845 eV`, `T = 296.9 K`.
  B VAL0/VAL600 are `-28.165/-28.063 eV`, C VAL0 is `-28.175 eV`: B/C match
  the reference potential-energy distribution to `<0.12 eV`. A is
  `-28.802 eV`, `0.63 eV` too low, consistent with its wrong local structure.
  C VAL600 is excluded because its post-309.5 ps H-transfer collapse produces
  overlapping configurations and a meaningless positive PE.
- **Quartz:** short PPPM-BKS reference `PE = -3140.187 ± 0.382 eV`; neural
  means `-3138.69` to `-3139.36 eV`, i.e. `0.8–1.5 eV` above the reference,
  with similar fluctuation width. A/B/C are not separated by energy.
- The previous Round-7 table compared Water kcal/mol numbers against eV
  reference values; those numbers are retracted. The corrected table above is
  the source of truth.
