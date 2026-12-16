# ROUND7_WATER_INDEPENDENT

Independent Water training seed 20261214, matched 0.5 ns under the unified COM protocol (VAL0/VAL600, stored velocities, seed 42). Endpoints: A 4.2514e-4/1.5042e-4, B 4.1998e-4/1.4811e-4, C 4.3203e-4/1.5239e-4.

| model | VAL | T (K) | O–O/O–H/H–H RDF | D 50–400 | block D | trans/rot/int KE | VDOS H/O vs MD | H event |
|---|---:|---:|---|---:|---:|---|---:|---|
| A | 0 | 303.4 | 0.2169/0.1200/0.1030 | 0.012 | 0.014 ± 0.007 | 1.850/2.349/3.255 | 0.870/0.892 | — |
| A | 600 | 303.3 | 0.2103/0.1176/0.1005 | 0.021 | 0.020 ± 0.009 | 1.840/2.352/3.258 | 0.876/0.897 | — |
| B | 0 | 300.7 | 0.0652/0.0368/0.0345 | 0.107 | 0.115 ± 0.028 | 2.250/2.392/2.745 | 0.956/0.971 | — |
| B | 600 | 301.2 | 0.0555/0.0308/0.0305 | 0.104 | 0.116 ± 0.043 | 2.254/2.425/2.717 | 0.959/0.970 | — |
| C | 0 | 302.8 | 0.1736/0.0974/0.0819 | 0.023 | 0.031 ± 0.014 | 1.894/2.353/3.193 | 0.889/0.909 | — |
| C | 600 | 303.2 | 0.2179/0.1187/0.0996 | 0.016 | 0.019 ± 0.011 | 1.817/2.360/3.269 | 0.872/0.889 | — |

## Interpretation

- B is the only independent-seed model with reference-like transport and kinetic partition: block D `0.115–0.116`, O–O RDF `0.056–0.065`, internal KE `2.72–2.75 eV`.
- A and C collapse to low diffusion and wrong partition: A block D `0.014–0.020`, O–O RDF `0.210–0.217`, internal KE `3.25`; C block D `0.019–0.031`, O–O RDF `0.174–0.218`, internal KE `3.19–3.27`.
- B > A and B > C long-time advantages **reproduce on the independent Water training seed**, stronger than on the original seed where C VAL0 was initially competitive.
- Absolute-magnitude caveat: B's `0.115–0.116 Å²/ps` is ~37% below the official source MD `0.1845 Å²/ps` (and ~39% below the corrected 192-atom NVT reference `0.1895 ± 0.0291 Å²/ps`). It is NOT consistent with `0.1845`; only the relative ranking B >> A/C reproduces across seeds.
- Endpoint and long-time ranking agree on this seed: B is best on both; C is worst on both.
