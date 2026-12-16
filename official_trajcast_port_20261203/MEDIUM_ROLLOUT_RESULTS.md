# MEDIUM_ROLLOUT_RESULTS

Supercell medium-duration zero-shot rollouts: Water 50 ps (10,000 x 5 fs), Quartz 100 ps (3,333 x 30 fs), same initial state/thermostat/seed/reference potential as short tests. Water 50 ps is still far below diffusion-convergence duration; no long-time diffusion claim is made.

## Water

| variant | duration (ps) | T (K) | RDF RMSE | kinetic partition / MSD | velocity std ratio |
|---|---:|---:|---|---|---|
| A | 50.0 | 301.42 ± 6.25 | 0.049/0.036/0.110 | trans/rot/int 18.71/18.78/22.38 eV; MSD(1,10,end ps) 1.54/9.09/42.25 Å² | O 0.974, H 1.012 |
| orig_B | 50.0 | 298.83 ± 6.35 | 0.056/0.032/0.112 | trans/rot/int 21.63/20.61/17.10 eV; MSD(1,10,end ps) 2.73/22.39/112.08 Å² | O 1.037, H 0.980 |
| fixed_B | 50.0 | 300.11 ± 6.26 | 0.033/0.022/0.109 | trans/rot/int 20.89/20.17/18.59 eV; MSD(1,10,end ps) 2.33/17.54/79.28 Å² | O 1.019, H 0.989 |

## Quartz

| variant | duration (ps) | T (K) | RDF RMSE | kinetic partition / MSD | velocity std ratio |
|---|---:|---:|---|---|---|
| A | 100.0 | 306.25 ± 9.42 | 0.747/0.210/0.327 | atomic KE 51.26 eV; Si MSD 0.065 Å²; min Si–O 1.46 Å | Si 0.965, O 1.016 |
| orig_B | 100.0 | 307.41 ± 8.25 | 1.009/0.203/0.212 | atomic KE 51.46 eV; Si MSD 0.059 Å²; min Si–O 1.49 Å | Si 1.004, O 0.997 |
| fixed_B | 100.0 | 302.59 ± 6.95 | 0.859/0.217/0.385 | atomic KE 50.65 eV; Si MSD 0.086 Å²; min Si–O 1.48 Å | Si 0.983, O 1.008 |

