# ROUND8_QUARTZ_15NS

Pre-fixed Quartz B/C 15 ns paired runs (VAL300/VAL600, original and independent training seeds, `round6-com-v1` protocol). RDF is against the official Quartz TEST snapshot RDF (verified identical to `results/quartz_reference_rdf.json`); the candidate PPPM-BKS MD control is separate. Retracted crystal-collapse/structure-factor claims are not used.

| model | VAL | T (K) | Si–O/O–O/Si–Si RDF | rotation | internal MSD (Å²) | min neighbor persistence |
|---|---:|---:|---|---:|---:|---:|
| orig_B | 300 | 300.86 | 0.053/0.020/0.078 | 13.3° | 0.146 | 1.000 |
| orig_B | 600 | 301.06 | 0.094/0.023/0.071 | 11.6° | 0.036 | 1.000 |
| orig_C | 300 | 300.72 | 0.041/0.023/0.046 | 13.9° | 0.149 | 1.000 |
| orig_C | 600 | 300.68 | 0.033/0.011/0.029 | 10.1° | 0.032 | 1.000 |
| ind_B | 300 | 298.48 | 0.104/0.052/0.132 | 13.0° | 0.129 | 1.000 |
| ind_B | 600 | 298.60 | 0.110/0.054/0.156 | 25.5° | 0.316 | 1.000 |
| ind_C | 300 | 298.15 | 0.060/0.030/0.061 | 23.6° | 0.363 | 1.000 |
| ind_C | 600 | 298.41 | 0.073/0.025/0.052 | 28.3° | 0.297 | 1.000 |

## Paired B − C differences (negative = B lower)

| seed | VAL | metric | B−C |
|---|---:|---|---:|
| orig | 300 | rdf_Si_O | +0.0124 |
| orig | 300 | rdf_O_O | -0.0025 |
| orig | 300 | rdf_Si_Si | +0.0324 |
| orig | 300 | rotation_deg | -0.5726 |
| orig | 300 | internal_msd_A2 | -0.0034 |
| orig | 300 | neighbor_persistence | +0.0000 |
| orig | 600 | rdf_Si_O | +0.0606 |
| orig | 600 | rdf_O_O | +0.0117 |
| orig | 600 | rdf_Si_Si | +0.0416 |
| orig | 600 | rotation_deg | +1.4778 |
| orig | 600 | internal_msd_A2 | +0.0041 |
| orig | 600 | neighbor_persistence | +0.0000 |
| ind | 300 | rdf_Si_O | +0.0440 |
| ind | 300 | rdf_O_O | +0.0215 |
| ind | 300 | rdf_Si_Si | +0.0711 |
| ind | 300 | rotation_deg | -10.6347 |
| ind | 300 | internal_msd_A2 | -0.2342 |
| ind | 300 | neighbor_persistence | +0.0000 |
| ind | 600 | rdf_Si_O | +0.0371 |
| ind | 600 | rdf_O_O | +0.0287 |
| ind | 600 | rdf_Si_Si | +0.1042 |
| ind | 600 | rotation_deg | -2.8435 |
| ind | 600 | internal_msd_A2 | +0.0191 |
| ind | 600 | neighbor_persistence | +0.0000 |

## Trajectory integrity and provenance

| model | VAL | frames | nominal (ns) | analysis duration (ps) | initial file / frame | checkpoint | seed / tdamp | continuation QC |
|---|---:|---:|---:|---:|---|---|---|---|
| orig_B | 300 | 500001 | 15000.000 | 15000.0 | `val300_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | seg1→2 pos/vel step 0.289 Å / 0.022; seg2→3 duplicate 0.0e+00 / 0.0e+00 |
| orig_B | 600 | 500001 | 15000.000 | 15000.0 | `val600_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | native single trajectory (no merge) |
| orig_C | 300 | 500001 | 15000.000 | 15000.0 | `val300_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | seg1→2 pos/vel step 0.251 Å / 0.017; seg2→3 duplicate 0.0e+00 / 0.0e+00 |
| orig_C | 600 | 500001 | 15000.000 | 15000.0 | `val600_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | native single trajectory (no merge) |
| ind_B | 300 | 500001 | 15000.000 | 15000.0 | `val300_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | native single trajectory (no merge) |
| ind_B | 600 | 500001 | 15000.000 | 15000.0 | `val600_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | seg1→2 pos/vel step 0.226 Å / 0.022; seg2→3 duplicate 0.0e+00 / 0.0e+00 |
| ind_C | 300 | 500001 | 15000.000 | 15000.0 | `val300_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | native single trajectory (no merge) |
| ind_C | 600 | 500001 | 15000.000 | 15000.0 | `val600_seed42.extxyz` / 0 | `best.pt` | 42 / 75.0 fs | native single trajectory (no merge) |

All eight trajectories have 500,001 frames and nominal duration 15.000 ns. The three resumed cases have explicit duplicate-boundary QC (`continuation.json`); native runs have a single protocol provenance. No run was selected on outcome; all are finite and structurally persistent.


## Summary

- orig_B: Si–O mean 0.0736, max rotation 13.3°, MSD end 0.091 Å².
- orig_C: Si–O mean 0.0371, max rotation 13.9°, MSD end 0.091 Å².
- ind_B: Si–O mean 0.1067, max rotation 25.5°, MSD end 0.222 Å².
- ind_C: Si–O mean 0.0662, max rotation 28.3°, MSD end 0.330 Å².
