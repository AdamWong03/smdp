# ROUND6_WATER_COMPARISON

Matched 0.5 ns Water runs, VAL0/VAL600, 5 fs, 50 fs CSVR, stored initial
velocities, thermostat seed 42. Original protocol: angular removal every 100
steps, no linear removal. Corrected protocol: linear removal every step plus
angular removal every 100 steps.

## Original vs corrected C VAL0 (same state/seed)

| quantity | original C | corrected C |
|---|---:|---:|
| K_COM mean (eV) | 0.695 | 0.000 |
| T_total mean (K) | 298.3 | 297.4 |
| T_internal mean (K) | 270.0 | 297.4 |
| O–O RDF RMSE | 0.1081 | 0.0144 |
| O–H RDF RMSE | 0.0659 | 0.0094 |
| D 50–400 (Å²/ps) | 596.7 | 0.184 |
| block D (Å²/ps) | 95.2 ± 86.2 | 0.2015 ± 0.0305 |
| VDOS H/O | 0.878/0.827 (last window) | 0.991/0.991 |

The old C VAL0 failure is a COM–thermostat artifact. Corrected C VAL0 is
stable and reference-like.

## Corrected A/B/C, both states

| model | VAL | K_COM | T_int | O–O RDF | block D | internal KE | H event |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0 | 0.000 | 301.0 | 0.0933 | 0.072 ± 0.008 | 2.960 | none |
| B | 0 | 0.000 | 299.3 | 0.0151 | 0.178 ± 0.016 | 2.490 | none |
| C | 0 | 0.000 | 297.4 | 0.0144 | 0.202 ± 0.031 | 2.437 | none |
| A | 600 | 0.000 | 301.2 | 0.0890 | 0.078 ± 0.020 | 2.931 | none |
| B | 600 | 0.000 | 299.6 | 0.0187 | 0.202 ± 0.012 | 2.443 | none |
| C | 600 | 0.000 | 305.7 | 0.0690 | 0.345 ± 0.225 | 2.342 | **309.5 ps** |

- A is stable under the corrected protocol but has the wrong transport and
  kinetic partition (D ~0.07, internal KE ~2.95).
- B is stable and reference-like on both states.
- C is stable on VAL0 but fails on VAL600: first H exchange at 309.5 ps
  (10 H reassigned), T spike to 451 K around 400 ps, O–O peak collapse.
- Full-trajectory VDOS overlap with source MD: B `0.988–0.990 / 0.991–0.993`
  (H/O), C VAL0 `0.991/0.993`, C VAL600 `0.959/0.936`, A `0.922–0.926 /
  0.955`.
- B is therefore the only model that is both stable and physically accurate
  on the two pre-fixed Water states; the B > C advantage is state-specific
  (VAL600) and is not the old VAL0 COM failure.
