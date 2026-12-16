# WATER_TWO_SEED_SYNTHESIS

Frozen DSRT-C v2 Water A/B/C on the original training seed (20261204) and independent seed (20261214), matched 0.5 ns `round6-com-v1` screens (VAL0/VAL600, stored velocities, seed 42). TEST endpoints are read once per checkpoint.

## Endpoints

| seed | model | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | selected epoch |
|---|---|---:|---:|---:|
| original | A | 4.447226e-04 | 1.579853e-04 | 79 |
| original | B | 4.259240e-04 | 1.514729e-04 | 76 |
| original | C | 4.230283e-04 | 1.504421e-04 | 79 |
| independent | A | 4.251366e-04 | 1.504235e-04 | 79 |
| independent | B | 4.199783e-04 | 1.481104e-04 | 79 |
| independent | C | 4.320286e-04 | 1.523890e-04 | 79 |

## 0.5 ns physical metrics

| seed | model | VAL | T (K) | O–O/O–H/H–H RDF | D 50–400 / block D | trans/rot/int KE (eV) | VDOS H/O | H event |
|---|---|---:|---:|---|---:|---|---:|---|
| original | A | 0 | 301.0 | 0.0933/0.0539/0.0491 | 0.071 / 0.072±0.008 | 2.161/2.270/2.960 | 0.993/0.991 | — |
| original | A | 600 | 301.1 | 0.0890/0.0523/0.0453 | 0.081 / 0.078±0.020 | 2.160/2.304/2.931 | 0.989/0.990 | — |
| original | B | 0 | 299.3 | 0.0151/0.0095/0.0101 | 0.200 / 0.178±0.016 | 2.420/2.439/2.490 | 0.993/0.990 | — |
| original | B | 600 | 299.6 | 0.0187/0.0117/0.0124 | 0.197 / 0.201±0.012 | 2.454/2.458/2.443 | 0.990/0.987 | — |
| original | C | 0 | 297.4 | 0.0144/0.0094/0.0086 | 0.184 / 0.202±0.030 | 2.451/2.417/2.437 | 0.991/0.990 | — |
| original | C | 600 | 305.7 | 0.0690/0.0429/0.0559 | 0.593 / 0.345±0.225 | 2.771/2.405/2.342 | 0.905/0.827 | 309.5 ps |
| independent | A | 0 | 303.4 | 0.2169/0.1200/0.1030 | 0.012 / 0.014±0.007 | 1.850/2.349/3.255 | 0.870/0.892 | — |
| independent | A | 600 | 303.3 | 0.2103/0.1176/0.1005 | 0.021 / 0.020±0.009 | 1.840/2.352/3.258 | 0.876/0.897 | — |
| independent | B | 0 | 300.7 | 0.0652/0.0368/0.0345 | 0.107 / 0.115±0.028 | 2.250/2.392/2.745 | 0.956/0.971 | — |
| independent | B | 600 | 301.2 | 0.0555/0.0308/0.0305 | 0.104 / 0.116±0.043 | 2.254/2.425/2.717 | 0.959/0.970 | — |
| independent | C | 0 | 302.8 | 0.1736/0.0974/0.0819 | 0.023 / 0.031±0.014 | 1.894/2.353/3.193 | 0.889/0.909 | — |
| independent | C | 600 | 303.2 | 0.2179/0.1187/0.0996 | 0.016 / 0.019±0.011 | 1.817/2.360/3.269 | 0.872/0.889 | — |

## Interpretation

- B relative physical gains over A and C reproduce on the independent seed: B is the only independent model with reference-like RDF, diffusion and kinetic partition; A/C collapse to low D and excess internal KE.
- Absolute magnitude caveat: independent B block D `0.115–0.116 Å²/ps` is about **37% below** the official source MD `0.1845 Å²/ps` (and ~39% below the corrected 192-atom NVT reference `0.1895 ± 0.0291 Å²/ps`). Do not describe independent B as matching `0.1845`; it reproduces relative ranking but has an absolute diffusion deficit.
- Endpoint rankings: original seed A/B/C `4.4472e-04`/`4.2592e-04`/`4.2303e-04` Å (C marginally best); independent seed A/B/C `4.2514e-04`/`4.1998e-04`/`4.3203e-04` Å (B best, C worst). Single-step ranking does not uniformly predict long-time stability/transport.
- Original C VAL600 0.5 ns realization failed at 309.5 ps; independent C shows no H event in 0.5 ns but still collapses in D/KE partition. The later 2.5 ns original matrix is in `ROUND8_WATER_2P5NS.md`.
- Kinetic partition: reference-like partition is near trans/rot/int ~2.44/2.44/2.44 eV; B matches (2.44–2.49 range), A/C have excess internal KE (2.93–3.27) and suppressed translation (1.82–1.89).

