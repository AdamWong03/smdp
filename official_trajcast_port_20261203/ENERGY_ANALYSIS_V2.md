# ENERGY_ANALYSIS_V2

Potential energies from LAMMPS reruns of sampled neural frames with the reference potentials. Production statistics use the last 80% of frames. NVT energy **distributions** are not NVE energy conservation.

| run | kind | PE mean | PE std | KE mean | Etot mean | T mean |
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
| water.B0 | neural-rerun | -649.492 | 14.279 | 169.291 | -480.201 | 297.35 |
| water_A0 | neural-rerun | -664.179 | 14.537 | 170.421 | -493.758 | 299.33 |
| water_A600 | neural-rerun | -664.194 | 14.883 | 170.286 | -493.908 | 299.10 |
| water_B0 | neural-rerun | -649.492 | 14.279 | 169.291 | -480.201 | 297.35 |
| water_B600 | neural-rerun | -647.147 | 14.285 | 169.344 | -477.802 | 297.44 |
| water_C0 | neural-rerun | -649.732 | 14.325 | 168.319 | -481.412 | 295.64 |
| water_C600 | neural-rerun | 629284.621 | 1266097.115 | 174.443 | 629459.063 | 306.40 |
| reference_water_short | reference-short | -640.910 | 6.315 | 170.921 | -469.989 | 300.21 |
| reference_quartz_short | reference-short | -3140.187 | 0.382 | 6.283 | -3133.904 | 301.92 |

## Interpretation

- **Quartz NVT:** neural PE means are `-3138.7` to `-3139.4 eV`, within
  ~1.5 eV of the short reference (`-3140.2 eV`) and with similar fluctuation
  width (`0.46–0.63` vs `0.38 eV`). A/B/C differences are small; the current
  spectra do not separate the models on energy.
- **Water NVT:** B/C means are `-647` to `-650 eV`, within ~9 eV of the short
  reference (`-640.9 eV`). A is `-664 eV`, ~23 eV below the reference,
  consistent with its wrong local structure. C VAL600 is excluded from the
  distribution because its post-309.5 ps H-transfer collapse produces
  overlapping configurations and a meaningless positive PE.
- **NVE:** the neural propagator is **not** energy-conserving at reference
  accuracy. Over 10 ps, original Quartz B/C drift `+0.11–0.18 eV/ps`
  (`+0.1–1.4 eV` total); independent B/C drift `-0.46–-0.47 eV/ps`
  (`-4.4–-4.8 eV`). Water B heats (`+2.7–4.9 eV/ps`), Water C cools
  (`-8.2–-9.6 eV/ps`). NVT distributions can look reasonable while NVE
  conservation fails; the two are reported separately.
