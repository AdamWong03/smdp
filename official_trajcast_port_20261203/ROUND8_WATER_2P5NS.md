# ROUND8_WATER_2P5NS

Water B/C VAL0/VAL600 2.5 ns under `round6-com-v1` (resumed from verified 300k states; 500,001 frames; 5 fs). Full trajectory metrics and normal-state conditioned metrics are reported separately. RDF is against the official endpoint test ensemble; VDOS overlap is against source MD windows before the first event.

## Full 2.5 ns trajectory

| tag | T (K) mean ± std [min,max] | K_COM | O–O/O–H/H–H RDF | D fits 50–400/100–400/200–2000 | block D | trans/rot/int KE | H event |
|---|---:|---:|---|---:|---:|---|---|
| B_val0 | 300.6 ± 17.8 [221.2,395.5] | 1.97e-14 | 0.0136/0.0084/0.0083 | 0.192/0.192/0.160 | 0.194 ± 0.026 | 2.439/2.445/2.466 | — (max exch 0) |
| B_val600 | 300.6 ± 17.8 [219.4,403.2] | 1.95e-14 | 0.0158/0.0088/0.0090 | 0.190/0.190/0.203 | 0.179 ± 0.025 | 2.441/2.447/2.458 | — (max exch 0) |
| C_val0 | 476.1 ± 228.7 [227.2,1856.5] | 2.40e-14 | 0.2331/0.1598/0.3725 | 4.336/4.302/4.298 | 4.363 ± 4.192 | 6.525/2.538/2.419 | 864.8 ps (max exch 128) |
| C_val600 | 298.5 ± 17.7 [220.3,383.7] | 2.00e-14 | 0.0128/0.0076/0.0079 | 0.190/0.190/0.197 | 0.189 ± 0.029 | 2.451/2.416/2.429 | — (max exch 0) |

## Normal-state conditioned statistics

For C VAL0 the window is 20–800 ps (before the 865 ps sustained exchange; `normal_state/analysis_v2.json`). VDOS columns use only windows ending before the first event.

| tag | normal duration (ps) | T (K) | RDF O–O/O–H/H–H | D fits | block D | trans/rot/int KE | VDOS H/O vs MD |
|---|---:|---:|---|---:|---:|---|---:|
| B_val0 | 2480 | 300.6 | 0.0136/0.0084/0.0083 | 0.192/0.192/0.160 | 0.194 ± 0.026 | 2.439/2.445/2.466 | 0.9878/0.9907 |
| B_val600 | 2480 | 300.6 | 0.0158/0.0088/0.0090 | 0.190/0.190/0.203 | 0.179 ± 0.025 | 2.441/2.447/2.458 | 0.9864/0.9902 |
| C_val0 | 780 | 298.6 | 0.0153/0.0096/0.0091 | 0.224/0.225/0.250 | 0.204 ± 0.033 | 2.457/2.429/2.423 | 0.9840/0.9887 |
| C_val600 | 2480 | 298.5 | 0.0128/0.0076/0.0079 | 0.190/0.190/0.197 | 0.189 ± 0.029 | 2.451/2.416/2.429 | 0.9870/0.9891 |

## Interpretation

- B VAL0/VAL600 are stable for the full 2.5 ns (no H exchange; T ~300.6 K; O–O RDF 0.014–0.016; block D 0.195/0.179 Å²/ps, close to the corrected 192-atom NVT reference 0.190 ± 0.029 Å²/ps; kinetic partition near equipartition 2.44/2.45/2.46 eV).
- C VAL0 has a genuine long-time topology collapse: first sustained exchange at 865 ps, full-trajectory T mean 476 K and fails normal-state conditioning; before 800 ps its normal-state metrics are still reference-like (O–O RDF 0.0153, block D 0.204, KE partition equal). Reporting only full or only normal state would misrepresent it; both are required.
- C VAL600 stability in this 2.5 ns realization must be read together with the earlier 0.5 ns realization failure at 309.5 ps: long-time outcome is realization-sensitive under GPU FP32 nondeterminism.
- Corrected 192-atom Water NVT reference: `D = 0.1895 ± 0.0291 Å²/ps`; 1536-atom supercell reference `D = 0.2249 ± 0.0163 Å²/ps` (finite-size effect).
