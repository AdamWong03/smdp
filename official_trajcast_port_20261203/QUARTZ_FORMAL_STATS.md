# QUARTZ_FORMAL_STATS

Uniform statistics over the eight pre-fixed VAL states (0,150,300,450,600,750,900,1050) for original and independent B/C seeds. Errors are against the official Quartz TEST snapshot RDF (`results/quartz_reference_rdf_official_snapshot.json`); candidate PPPM-BKS MD control is in `QUARTZ_RDF_REFERENCE_AUDIT.md`. Retracted crystal-collapse and structure-factor claims are not used.

## Per-model summary (mean / median / std / max)

| model | metric | mean | median | std | max |
|---|---|---:|---:|---:|---:|
| orig_B | rdf_Si_O | 0.0904 | 0.0766 | 0.0373 | 0.1553 |
| orig_B | rdf_O_O | 0.0302 | 0.0276 | 0.0132 | 0.0548 |
| orig_B | rdf_Si_Si | 0.0838 | 0.0690 | 0.0564 | 0.1834 |
| orig_B | rdf_mean | 0.0681 | 0.0562 | 0.0351 | 0.1312 |
| orig_B | rotation_deg | 9.6276 | 9.6998 | 1.6117 | 12.2041 |
| orig_B | internal_msd_A2 | 0.0927 | 0.0860 | 0.0401 | 0.1700 |
| orig_C | rdf_Si_O | 0.0645 | 0.0436 | 0.0485 | 0.1883 |
| orig_C | rdf_O_O | 0.0293 | 0.0236 | 0.0224 | 0.0872 |
| orig_C | rdf_Si_Si | 0.0661 | 0.0331 | 0.0802 | 0.2672 |
| orig_C | rdf_mean | 0.0533 | 0.0338 | 0.0499 | 0.1809 |
| orig_C | rotation_deg | 11.7415 | 9.3626 | 5.9183 | 26.7180 |
| orig_C | internal_msd_A2 | 0.1200 | 0.0896 | 0.1044 | 0.3774 |
| ind_B | rdf_Si_O | 0.1076 | 0.1060 | 0.0150 | 0.1295 |
| ind_B | rdf_O_O | 0.0468 | 0.0490 | 0.0097 | 0.0602 |
| ind_B | rdf_Si_Si | 0.1279 | 0.1393 | 0.0372 | 0.1695 |
| ind_B | rdf_mean | 0.0941 | 0.0974 | 0.0199 | 0.1197 |
| ind_B | rotation_deg | 11.1399 | 11.2958 | 1.4247 | 12.9437 |
| ind_B | internal_msd_A2 | 0.1172 | 0.1174 | 0.0416 | 0.1858 |
| ind_C | rdf_Si_O | 0.1071 | 0.1165 | 0.0245 | 0.1332 |
| ind_C | rdf_O_O | 0.0527 | 0.0577 | 0.0136 | 0.0678 |
| ind_C | rdf_Si_Si | 0.1455 | 0.1379 | 0.0440 | 0.2050 |
| ind_C | rdf_mean | 0.1018 | 0.1040 | 0.0269 | 0.1334 |
| ind_C | rotation_deg | 10.9598 | 11.7398 | 1.8636 | 13.8906 |
| ind_C | internal_msd_A2 | 0.1066 | 0.1014 | 0.0454 | 0.1824 |

## Paired B − C differences (negative = B lower/better for error metrics)

| seed | metric | mean | median | std | max abs | B better |
|---|---|---:|---:|---:|---:|---:|
| orig | rdf_Si_O | +0.0259 | +0.0256 | 0.0600 | 0.1173 | 1/8 |
| orig | rdf_O_O | +0.0009 | +0.0048 | 0.0235 | 0.0543 | 3/8 |
| orig | rdf_Si_Si | +0.0177 | +0.0141 | 0.0883 | 0.1677 | 3/8 |
| orig | rdf_mean | +0.0148 | +0.0129 | 0.0568 | 0.1084 | 2/8 |
| orig | rotation_deg | -2.1140 | -0.8273 | 5.9692 | 16.8337 | 5/8 |
| orig | internal_msd_A2 | -0.0273 | -0.0011 | 0.1174 | 0.2843 | 4/8 |
| ind | rdf_Si_O | +0.0004 | -0.0011 | 0.0333 | 0.0542 | 4/8 |
| ind | rdf_O_O | -0.0059 | -0.0143 | 0.0186 | 0.0326 | 5/8 |
| ind | rdf_Si_Si | -0.0177 | -0.0080 | 0.0678 | 0.1588 | 4/8 |
| ind | rdf_mean | -0.0077 | -0.0082 | 0.0387 | 0.0819 | 5/8 |
| ind | rotation_deg | +0.1801 | -0.4638 | 1.5418 | 3.6737 | 5/8 |
| ind | internal_msd_A2 | +0.0106 | -0.0057 | 0.0356 | 0.0818 | 5/8 |

## Pooled paired B − C over 16 state pairs

| metric | mean | median | std | max abs | B better |
|---|---:|---:|---:|---:|---:|
| rdf_Si_O | +0.0132 | +0.0175 | 0.0502 | 0.1173 | 5/16 |
| rdf_O_O | -0.0025 | +0.0001 | 0.0215 | 0.0543 | 8/16 |
| rdf_Si_Si | -0.0000 | +0.0035 | 0.0807 | 0.1677 | 7/16 |
| rdf_mean | +0.0035 | +0.0071 | 0.0499 | 0.1084 | 7/16 |
| rotation_deg | -0.9669 | -0.5758 | 4.5078 | 16.8337 | 10/16 |
| internal_msd_A2 | -0.0084 | -0.0057 | 0.0888 | 0.2843 | 9/16 |

## Interpretation

- B and C have no consistent average accuracy ordering. Pooled over 16 state pairs, the paired B−C Si–O RDF mean is `+0.0132 Å` (median `+0.0175`, B better on 5/16); original seed favors C (`+0.0259`) while the independent seed is near zero (`+0.0004`). O–O/Si–Si paired means are near zero.
- B has lower worst-case distortion metrics (`max` Si–O `0.129` vs C `0.188`; max rotation `12.9°` vs `26.7°`; max MSD `0.186` vs `0.377 Å²`). This is preliminary robustness evidence from 16 state pairs, not a fully validated robustness claim.
- The original-seed C VAL150/VAL750 distortions drive the C worst-case metrics. On the independent seed both models are stable and comparable, with B slightly lower mean RDF (`0.094` vs `0.102`).
