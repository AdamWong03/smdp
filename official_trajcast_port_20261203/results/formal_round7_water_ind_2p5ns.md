# ROUND9_WATER_IND_2P5NS

Independent-seed Water B/C VAL0/VAL600 matched long runs under `round6-com-v1` (5 fs, 50 fs CSVR, linear every step, angular every 100, stored official VAL velocities). Two 1.25 ns segments with state/RNG saved at 250k; 500,001 frames = 2.5 ns. RDF is against the official endpoint test ensemble; VDOS uses pre-event source-MD windows. Full and normal-state statistics are reported separately when a sustained event occurs.

## Full 2.5 ns trajectory

| tag | frames | T (K) mean ± std [min,max] | K_COM | O–O/O–H/H–H RDF | D fits 50–400/100–400/200–2000 | block D | trans/rot/int KE | H event |
|---|---:|---:|---:|---|---:|---:|---|---|
| B_val0 | 500001 | 302.0 ± 17.9 [227.5,398.4] | 1.99e-14 | 0.0711/0.0398/0.0354 | 0.099/0.098/0.103 | 0.102 ± 0.032 | 2.207/2.403/2.771 | — (max exch 0) |
| B_val600 | 500001 | 301.9 ± 17.9 [228.6,393.9] | 1.97e-14 | 0.0610/0.0339/0.0313 | 0.116/0.116/0.097 | 0.113 ± 0.028 | 2.228/2.408/2.750 | — (max exch 0) |
| C_val0 | 500001 | 303.9 ± 18.1 [231.2,399.0] | 1.95e-14 | 0.1928/0.1067/0.0891 | 0.022/0.023/0.023 | 0.021 ± 0.013 | 1.854/2.362/3.227 | — (max exch 0) |
| C_val600 | 500001 | 304.4 ± 18.2 [231.2,396.9] | 1.94e-14 | 0.2419/0.1336/0.1112 | 0.011/0.010/0.010 | 0.012 ± 0.009 | 1.759/2.361/3.333 | — (max exch 0) |

## Normal-state conditioned statistics

For a run with a sustained event, the window ends before the event and uses the same analysis rule as Round-8 C VAL0; VDOS uses only windows ending before the event.

| tag | normal duration (ps) | T (K) | RDF O–O/O–H/H–H | D fits | block D | trans/rot/int KE | VDOS H/O vs MD |
|---|---:|---:|---|---:|---:|---|---:|
| B_val0 | 2480 | 302.0 | 0.0711/0.0398/0.0354 | 0.099/0.098/0.103 | 0.102 ± 0.032 | 2.207/2.403/2.771 | 0.9492/0.9662 |
| B_val600 | 2480 | 301.9 | 0.0610/0.0339/0.0313 | 0.116/0.116/0.097 | 0.113 ± 0.028 | 2.228/2.408/2.750 | 0.9533/0.9692 |
| C_val0 | 2480 | 303.9 | 0.1928/0.1067/0.0891 | 0.022/0.023/0.023 | 0.021 ± 0.013 | 1.854/2.362/3.227 | 0.8830/0.9026 |
| C_val600 | 2480 | 304.4 | 0.2419/0.1336/0.1112 | 0.011/0.010/0.010 | 0.012 ± 0.009 | 1.759/2.361/3.333 | 0.8582/0.8735 |

## Interpretation

- B relative physical gains over C persist through the full 2.5 ns on both VAL0/VAL600: B O–O RDF `0.061–0.071`, block D `0.102–0.113 Å²/ps`, internal KE `2.75–2.77 eV`, VDOS H/O `0.949–0.969`; C has O–O RDF `0.193–0.242`, block D `0.012–0.021 Å²/ps`, internal KE `3.23–3.33 eV`, VDOS `0.858–0.903`. No H-exchange event is detected in any of the four 2.5 ns runs (max exchange count 0); C's failure is transport/kinetic-partition collapse, not a topology exchange event.
- Absolute diffusion caveat: B block D `0.102–0.113 Å²/ps` remains about 39–45% below official source MD `0.1845` and 40–46% below corrected 192-atom NVT `0.1895 ± 0.0291 Å²/ps`. B is NOT consistent with those reference magnitudes; only the relative B>A/C ranking and reference-like partition/RDF trend reproduce.
- Kinetics: B's internal KE (`2.75–2.77 eV`) is higher than the near-equipartition ~2.44 eV reference (moderate residual deficit), while C is strongly over-populated in internal motion (~3.23–3.33 eV) with suppressed translation (~1.76–1.85 eV).
- 2.5 ns is still a finite-length estimate; report block variability and do not extrapolate to infinite-time diffusion.

## Endpoint inventory

| tag | initial frame | checkpoint | host duration (ps) |
|---|---:|---|---:|
| B_val0 | 0 | `best.pt` | 2500 |
| B_val600 | 600 | `best.pt` | 2500 |
| C_val0 | 0 | `best.pt` | 2500 |
| C_val600 | 600 | `best.pt` | 2500 |

## Segment integrity and boundary QC

| tag | part1/part2 frames | combined frames | part1→part2 duplicate dpos/dvel | state250k vs part1 last | state500k vs part2 last | nominal duration |
|---|---:|---:|---|---|---|---:|
| B_val0 | 250001/250001 | 500001 | 0.0e+00 Å / 0.0e+00 Å/fs | 0.0e+00 Å | 0.0e+00 Å | 2500 ps |
| B_val600 | 250001/250001 | 500001 | 0.0e+00 Å / 0.0e+00 Å/fs | 0.0e+00 Å | 0.0e+00 Å | 2500 ps |
| C_val0 | 250001/250001 | 500001 | 0.0e+00 Å / 0.0e+00 Å/fs | 0.0e+00 Å | 0.0e+00 Å | 2500 ps |
| C_val600 | 250001/250001 | 500001 | 0.0e+00 Å / 0.0e+00 Å/fs | 0.0e+00 Å | 0.0e+00 Å | 2500 ps |

Both segments use the same frozen checkpoint, protocol, thermostat seed, stored VAL frame and saved RNG; part2 starts from state_250k. The duplicate boundary frame is skipped by the analyzers.

