# ROUND6_QUARTZ_TABLE

Matched 1 ns NVT, 30 fs, 75 fs CSVR, VAL300/600, seed 42, Gaussian 300 K initial velocities. Corrected protocol removes linear momentum every step. RDF is RMSE against the official snapshot RDF; VDOS is internal-velocity overlap with the first 100 ps window.

| model | state | T total | T internal | K_COM mean | RDF Si–O / O–O / Si–Si | rotation | S_Si | internal MSD | VDOS Si/O |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| orig_A | 300 | 297.54 | 297.54 | 0.000 | 0.228/0.032/0.153 | 6.5° | 0.267 | 0.030 | 0.9770/0.9781 |
| orig_A | 600 | 297.90 | 297.90 | 0.000 | 0.210/0.032/0.151 | 5.9° | 0.268 | 0.033 | 0.9763/0.9747 |
| orig_B | 300 | 300.36 | 300.36 | 0.000 | 0.070/0.016/0.033 | 12.2° | 0.267 | 0.088 | 0.9828/0.9833 |
| orig_B | 600 | 301.82 | 301.82 | 0.000 | 0.068/0.019/0.031 | 8.6° | 0.273 | 0.082 | 0.9580/0.9541 |
| orig_C | 300 | 301.43 | 301.43 | 0.000 | 0.041/0.023/0.010 | 11.2° | 0.267 | 0.066 | 0.9735/0.9748 |
| orig_C | 600 | 300.43 | 300.43 | 0.000 | 0.046/0.016/0.046 | 9.6° | 0.273 | 0.105 | 0.9503/0.9544 |
| ind_A | 300 | 298.82 | 298.82 | 0.000 | 0.128/0.020/0.027 | 11.3° | 0.267 | 0.120 | 0.9845/0.9781 |
| ind_A | 600 | 298.01 | 298.01 | 0.000 | 0.122/0.019/0.069 | 8.7° | 0.273 | 0.087 | 0.9435/0.9330 |
| ind_B | 300 | 297.12 | 297.12 | 0.000 | 0.100/0.052/0.134 | 12.9° | 0.267 | 0.158 | 0.9708/0.9767 |
| ind_B | 600 | 296.95 | 296.95 | 0.000 | 0.077/0.031/0.046 | 11.0° | 0.270 | 0.186 | 0.9611/0.9648 |
| ind_C | 300 | 298.61 | 298.61 | 0.000 | 0.127/0.068/0.195 | 13.9° | 0.267 | 0.162 | 0.9633/0.9645 |
| ind_C | 600 | 298.25 | 298.25 | 0.000 | 0.131/0.064/0.205 | 11.7° | 0.266 | 0.182 | 0.9770/0.9800 |

## Original protocol (existing screens)

| model | state | T | RDF Si–O/O–O | rotation | S_Si | internal MSD | COM velocity |
|---|---:|---:|---|---:|---:|---:|---:|
| original A | 300 | 298.99 | 0.126/0.087 | 6.7° | 0.267 | 0.032 | 2.7e-03 |
| original A | 600 | 299.13 | 0.103/0.081 | 6.0° | 0.272 | 0.035 | 3.2e-03 |
| original B | 300 | 300.56 | 0.087/0.027 | 9.5° | 0.267 | 0.089 | 9.4e-09 |
| original B | 600 | 300.78 | 0.104/0.040 | 8.4° | 0.273 | 0.105 | 2.9e-08 |
| original C | 300 | 300.34 | 0.046/0.015 | 10.0° | 0.267 | 0.092 | 6.8e-09 |
| original C | 600 | 300.22 | 0.040/0.022 | 9.0° | 0.273 | 0.057 | 6.7e-09 |
| independent A | 300 | 299.43 | 0.209/0.195 | 7.6° | 0.261 | 0.080 | 3.8e-03 |
| independent A | 600 | 299.59 | 0.078/0.122 | 8.5° | 0.273 | 0.097 | 2.6e-03 |
| independent B | 300 | 299.65 | 0.379/0.213 | 12.0° | 0.264 | 0.167 | 4.3e-03 |
| independent B | 600 | 299.41 | 0.374/0.203 | 11.5° | 0.270 | 0.105 | 4.1e-03 |
| independent C | 300 | 299.64 | 0.311/0.186 | 12.1° | 0.267 | 0.147 | 4.3e-03 |
| independent C | 600 | 299.64 | 0.355/0.180 | 8.4° | 0.265 | 0.066 | 4.1e-03 |

## Interpretation

- All corrected runs have `K_COM=0` and `T_internal=T_total`; the CSVR
  feedback is removed.
- **B is consistently better than A on both seeds** (Si–O RMSE
  `0.068–0.100` vs `0.122–0.228`).
- **C is better than A on the original seed** (`0.041–0.046` vs
  `0.21–0.23`) **but not on the independent seed** (`0.127–0.131` vs
  `0.122–0.128`). The C > A gain does not reproduce.
- **B vs C is seed-dependent**: C is better on the original seed, B on the
  independent seed. No consistent structural advantage is established.
- The independent-seed RDF degradation in the original protocol
  (`0.31–0.38` Si–O) is largely a COM artifact; corrected values are
  `0.077–0.131`.
