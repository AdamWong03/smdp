# QUARTZ_ABC_8STATE

Complete eight-state 1 ns Quartz matrix under `round6-com-v1` for original and independent A/B/C seeds. A VAL300/600 and B/C VAL300/600 are the Round-6 corrected runs; the remaining states are Round-7 matched runs. RDF is RMSE against the official Quartz TEST snapshot RDF; candidate PPPM-BKS MD control is in `QUARTZ_RDF_REFERENCE_AUDIT.md`. Retracted crystal-collapse / structure-factor claims are not used.

## Per-state metrics

| model | VAL | T (K) | Si–O/O–O/Si–Si RDF | rotation | internal MSD (Å²) |
|---|---:|---:|---|---:|---:|
| orig_A | 0 | 299.47 | 0.140/0.074/0.093 | 6.2° | 0.039 |
| orig_A | 150 | 298.20 | 0.179/0.024/0.085 | 8.8° | 0.115 |
| orig_A | 300 | 297.54 | 0.228/0.032/0.153 | 6.5° | 0.030 |
| orig_A | 450 | 299.53 | 0.121/0.068/0.112 | 5.9° | 0.025 |
| orig_A | 600 | 297.90 | 0.210/0.032/0.151 | 5.9° | 0.033 |
| orig_A | 750 | 298.29 | 0.195/0.036/0.148 | 5.6° | 0.035 |
| orig_A | 900 | 300.18 | 0.134/0.072/0.124 | 5.5° | 0.027 |
| orig_A | 1050 | 298.51 | 0.228/0.031/0.149 | 7.7° | 0.034 |
| orig_B | 0 | 300.48 | 0.155/0.055/0.183 | 10.0° | 0.137 |
| orig_B | 150 | 299.74 | 0.083/0.033/0.102 | 9.9° | 0.093 |
| orig_B | 300 | 300.36 | 0.070/0.016/0.033 | 12.2° | 0.088 |
| orig_B | 450 | 301.37 | 0.042/0.022/0.036 | 6.9° | 0.043 |
| orig_B | 600 | 301.82 | 0.068/0.019/0.031 | 8.6° | 0.082 |
| orig_B | 750 | 299.74 | 0.130/0.045/0.151 | 9.5° | 0.045 |
| orig_B | 900 | 300.23 | 0.119/0.034/0.103 | 8.4° | 0.084 |
| orig_B | 1050 | 300.13 | 0.056/0.018/0.031 | 11.6° | 0.170 |
| orig_C | 0 | 298.80 | 0.038/0.025/0.016 | 6.4° | 0.036 |
| orig_C | 150 | 299.41 | 0.188/0.087/0.267 | 26.7° | 0.377 |
| orig_C | 300 | 301.43 | 0.041/0.023/0.010 | 11.2° | 0.066 |
| orig_C | 450 | 299.39 | 0.040/0.023/0.039 | 9.1° | 0.088 |
| orig_C | 600 | 300.43 | 0.046/0.016/0.046 | 9.6° | 0.105 |
| orig_C | 750 | 299.57 | 0.078/0.025/0.098 | 12.9° | 0.161 |
| orig_C | 900 | 300.13 | 0.049/0.025/0.027 | 9.0° | 0.035 |
| orig_C | 1050 | 300.11 | 0.035/0.011/0.025 | 9.0° | 0.091 |
| ind_A | 0 | 297.94 | 0.110/0.016/0.037 | 7.0° | 0.044 |
| ind_A | 150 | 296.93 | 0.172/0.069/0.217 | 27.5° | 0.407 |
| ind_A | 300 | 298.82 | 0.128/0.020/0.027 | 11.3° | 0.120 |
| ind_A | 450 | 299.21 | 0.137/0.020/0.072 | 7.8° | 0.064 |
| ind_A | 600 | 298.01 | 0.122/0.019/0.069 | 8.7° | 0.087 |
| ind_A | 750 | 298.52 | 0.118/0.023/0.037 | 10.4° | 0.041 |
| ind_A | 900 | 298.61 | 0.133/0.026/0.090 | 8.5° | 0.087 |
| ind_A | 1050 | 297.24 | 0.140/0.019/0.050 | 12.0° | 0.034 |
| ind_B | 0 | 297.52 | 0.129/0.060/0.170 | 9.8° | 0.044 |
| ind_B | 150 | 297.83 | 0.118/0.048/0.144 | 11.6° | 0.103 |
| ind_B | 300 | 297.12 | 0.100/0.052/0.134 | 12.9° | 0.158 |
| ind_B | 450 | 297.21 | 0.105/0.045/0.148 | 12.5° | 0.133 |
| ind_B | 600 | 296.95 | 0.077/0.031/0.046 | 11.0° | 0.186 |
| ind_B | 750 | 296.97 | 0.107/0.050/0.112 | 10.4° | 0.086 |
| ind_B | 900 | 298.21 | 0.102/0.032/0.106 | 8.5° | 0.132 |
| ind_B | 1050 | 297.82 | 0.122/0.055/0.163 | 12.4° | 0.097 |
| ind_C | 0 | 297.49 | 0.078/0.036/0.091 | 8.3° | 0.053 |
| ind_C | 150 | 297.69 | 0.133/0.065/0.190 | 12.0° | 0.128 |
| ind_C | 300 | 298.61 | 0.127/0.068/0.195 | 13.9° | 0.162 |
| ind_C | 450 | 297.67 | 0.124/0.061/0.146 | 8.8° | 0.051 |
| ind_C | 600 | 298.25 | 0.131/0.064/0.205 | 11.7° | 0.182 |
| ind_C | 750 | 298.13 | 0.067/0.028/0.083 | 11.8° | 0.093 |
| ind_C | 900 | 297.61 | 0.087/0.046/0.124 | 9.0° | 0.074 |
| ind_C | 1050 | 297.05 | 0.109/0.055/0.130 | 12.2° | 0.109 |

## Summary (mean / median / std / max)

| model | metric | mean | median | std | max |
|---|---|---:|---:|---:|---:|
| orig_A | rdf_Si_O | 0.1793 | 0.1870 | 0.0401 | 0.2278 |
| orig_A | rdf_O_O | 0.0462 | 0.0343 | 0.0197 | 0.0737 |
| orig_A | rdf_Si_Si | 0.1270 | 0.1359 | 0.0257 | 0.1530 |
| orig_A | rdf_mean | 0.1175 | 0.1180 | 0.0159 | 0.1377 |
| orig_A | rotation_deg | 6.5201 | 6.0737 | 1.0983 | 8.8477 |
| orig_A | internal_msd_A2 | 0.0424 | 0.0339 | 0.0277 | 0.1148 |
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
| ind_A | rdf_Si_O | 0.1324 | 0.1301 | 0.0177 | 0.1723 |
| ind_A | rdf_O_O | 0.0265 | 0.0201 | 0.0163 | 0.0689 |
| ind_A | rdf_Si_Si | 0.0750 | 0.0598 | 0.0573 | 0.2173 |
| ind_A | rdf_mean | 0.0780 | 0.0699 | 0.0297 | 0.1528 |
| ind_A | rotation_deg | 11.6479 | 9.5440 | 6.1924 | 27.4528 |
| ind_A | internal_msd_A2 | 0.1104 | 0.0753 | 0.1153 | 0.4069 |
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

## Paired differences (negative = first model lower)

| seed | pair | metric | mean | median | max abs | first better |
|---|---|---|---:|---:|---:|---:|
| orig | B-A | rdf_Si_O | -0.0889 | -0.0877 | 0.1719 | 7/8 |
| orig | B-A | rdf_mean | -0.0494 | -0.0458 | 0.1013 | 7/8 |
| orig | B-A | rotation_deg | +3.1075 | +3.3213 | 5.7395 | 0/8 |
| orig | B-A | internal_msd_A2 | +0.0503 | +0.0529 | 0.1356 | 1/8 |
| orig | C-A | rdf_Si_O | -0.1148 | -0.1093 | 0.1923 | 7/8 |
| orig | C-A | rdf_mean | -0.0642 | -0.0762 | 0.1129 | 7/8 |
| orig | C-A | rotation_deg | +5.2215 | +3.6275 | 17.8703 | 0/8 |
| orig | C-A | internal_msd_A2 | +0.0776 | +0.0599 | 0.2627 | 1/8 |
| orig | B-C | rdf_Si_O | +0.0259 | +0.0256 | 0.1173 | 1/8 |
| orig | B-C | rdf_mean | +0.0148 | +0.0129 | 0.1084 | 2/8 |
| orig | B-C | rotation_deg | -2.1140 | -0.8273 | 16.8337 | 5/8 |
| orig | B-C | internal_msd_A2 | -0.0273 | -0.0011 | 0.2843 | 4/8 |
| ind | B-A | rdf_Si_O | -0.0249 | -0.0292 | 0.0543 | 7/8 |
| ind | B-A | rdf_mean | +0.0161 | +0.0267 | 0.0652 | 3/8 |
| ind | B-A | rotation_deg | -0.5080 | +1.0088 | 15.8950 | 2/8 |
| ind | B-A | internal_msd_A2 | +0.0068 | +0.0446 | 0.3040 | 2/8 |
| ind | C-A | rdf_Si_O | -0.0253 | -0.0316 | 0.0508 | 7/8 |
| ind | C-A | rdf_mean | +0.0238 | +0.0211 | 0.0714 | 1/8 |
| ind | C-A | rotation_deg | -0.6881 | +1.1784 | 15.5015 | 1/8 |
| ind | C-A | internal_msd_A2 | -0.0038 | +0.0257 | 0.2788 | 3/8 |
| ind | B-C | rdf_Si_O | +0.0004 | -0.0011 | 0.0542 | 4/8 |
| ind | B-C | rdf_mean | -0.0077 | -0.0082 | 0.0819 | 5/8 |
| ind | B-C | rotation_deg | +0.1801 | -0.4638 | 3.6737 | 5/8 |
| ind | B-C | internal_msd_A2 | +0.0106 | -0.0057 | 0.0818 | 5/8 |

## Interpretation

- B reduces Si–O RDF relative to A on 7/8 states for both seeds (mean paired B−A Si–O: orig −0.0889 Å, ind −0.0249 Å). C also reduces Si–O vs A on 7/8 states both seeds (orig −0.1148, ind −0.0253), but C−A rdf_mean is not consistently better on the independent seed (+0.0238, C better 1/8) because O–O/Si–Si trade off.
- B vs C remains state/seed-dependent: original C has lower typical Si–O RDF (mean 0.0645 vs B 0.0904) but distorted VAL150/VAL750; independent B/C are comparable (Si–O mean 0.1076 vs 0.1071; B rdf_mean 0.0941 vs 0.1018); pooled Si–O paired B−C +0.0132 Å, no uniform ordering.
- A has the largest mean Si–O error (orig 0.1793, ind 0.1324) and an independent-seed VAL150 distortion (rotation 27.5°, MSD 0.407 Å²); all 1 ns runs remain finite; no crystal-collapse claim is made.
