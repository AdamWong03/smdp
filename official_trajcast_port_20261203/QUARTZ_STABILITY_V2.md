> **Round-6 note:** these are original-protocol trajectories (no linear
> momentum removal). The corrected-protocol 1 ns comparison is in
> `ROUND6_QUARTZ_TABLE.md`; all corrected A/B/C runs have `K_COM=0`. The
> original-protocol metrics remain the record of what the old protocol
> produced, not the recommended protocol.

# QUARTZ_STABILITY_V2

Corrected audit (`code/analyze_quartz_stability_v2.py`): MIC tetrahedral rotation, COM-subtracted internal MSD, and the structure factor on strong allowed reflections with the correct reciprocal vectors.

## 1 ns, eight VAL states

| model | stable | rotation range | S_Si range | internal MSD range (Å²) | max COM velocity (Å/fs) |
|---|---:|---|---|---|---:|
| original A | 8/8 | 5.5–9.6° | 0.267–0.276 | 0.023–0.135 | 3.2e-03 |
| original B | 8/8 | 7.1–11.9° | 0.266–0.273 | 0.056–0.121 | 5.3e-08 |
| original C | 8/8 | 6.8–10.4° | 0.267–0.274 | 0.034–0.122 | 2.6e-07 |
| independent A | 8/8 | 5.4–11.1° | 0.261–0.274 | 0.030–0.153 | 3.9e-03 |
| independent B | 8/8 | 9.3–15.2° | 0.264–0.270 | 0.051–0.207 | 4.3e-03 |
| independent C | 8/8 | 7.3–12.3° | 0.265–0.271 | 0.042–0.210 | 4.3e-03 |

## 15 ns

| run | T (K) | rotation | S_Si | internal MSD end (Å²) | max COM velocity (Å/fs) |
|---|---:|---|---|---:|---:|
| v2_B_val0_15ns | 301.05 | 10.9° | 0.271 | 0.081 | 9.8e-09 |
| v2_B_val300_15ns | 300.92 | 12.8° | 0.264 | 0.086 | 4.9e-08 |
| v2_B_val600_15ns | 301.01 | 10.4° | 0.273 | 0.083 | 1.0e-08 |
| v2_B_val900_15ns | 301.01 | 8.7° | 0.270 | 0.076 | 3.5e-08 |
| v2_C_val300_15ns | 300.54 | 10.6° | 0.267 | 0.097 | 9.9e-07 |
| v2_C_val600_15ns | 300.55 | 9.4° | 0.266 | 0.116 | 4.0e-08 |
| independent_B_val300_15ns | 300.02 | 13.8° | 0.265 | 0.128 | 4.2e-03 |
| independent_B_val600_15ns | 300.03 | 11.7° | 0.268 | 0.073 | 4.0e-03 |

Interpretation: the corrected metrics show no structural collapse in any 1 ns screen. The earlier A/B/C stability difference was an artifact of the two analysis bugs documented in `QUARTZ_ANALYSIS_CORRECTION_V2.md`. Raw absolute-position MSD and raw tetrahedral rotation are invalid in the presence of a COM drift; internal metrics are the structural criterion, and COM drift is reported separately as a momentum-conservation defect.
