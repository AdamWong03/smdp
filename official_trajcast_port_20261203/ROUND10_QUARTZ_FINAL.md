# ROUND10_QUARTZ_FINAL

Round 10 section 5: corrected Quartz summary and claim boundaries. No new
Quartz 1 ns or 15 ns trajectories were run; existing 48 × 1 ns and 8 × 15 ns
trajectories were used (`QUARTZ_ABC_8STATE.md`, `QUARTZ_FORMAL_STATS.md`,
`ROUND8_QUARTZ_15NS.md`).

## 15 ns paired matrix (corrected protocol, 8/8, 500,001 frames each)

| model | VAL | T (K) | Si–O / O–O / Si–Si RDF RMSE | rotation | internal MSD (Å²) | min neighbor persistence |
|---|---:|---:|---|---:|---:|---:|
| orig_B | 300 | 300.86 | 0.053 / 0.020 / 0.078 | 13.3° | 0.146 | 1.000 |
| orig_B | 600 | 301.06 | 0.094 / 0.023 / 0.071 | 11.6° | 0.036 | 1.000 |
| orig_C | 300 | 300.72 | 0.041 / 0.023 / 0.046 | 13.9° | 0.149 | 1.000 |
| orig_C | 600 | 300.68 | 0.033 / 0.011 / 0.029 | 10.1° | 0.032 | 1.000 |
| ind_B | 300 | 298.48 | 0.104 / 0.052 / 0.132 | 13.0° | 0.129 | 1.000 |
| ind_B | 600 | 298.60 | 0.110 / 0.054 / 0.156 | 25.5° | 0.316 | 1.000 |
| ind_C | 300 | 298.15 | 0.060 / 0.030 / 0.061 | 23.6° | 0.363 | 1.000 |
| ind_C | 600 | 298.41 | 0.073 / 0.025 / 0.052 | 28.3° | 0.297 | 1.000 |

## Corrections to earlier statements

1. **C has lower Si–O RDF error than B in all four 15 ns pairings**
   (orig VAL300 `0.041 vs 0.053`, orig VAL600 `0.033 vs 0.094`,
   ind VAL300 `0.060 vs 0.104`, ind VAL600 `0.073 vs 0.110`). Earlier text
   claiming an independent-seed B mean Si–O advantage was wrong and is
   corrected in `PAPER_EVIDENCE.md`, `FORMAL_EXPERIMENTS.md`,
   `RESEARCH_DECISION.md`, `RESEARCH_STATUS_V2.md` and `ROUND9_REPORT.md`.
2. **B/C trade off different structural and dynamical metrics:** C is lower
   in Si–O RDF; B is lower in rotation on 3/4 pairings (orig VAL300 and both
   independent states), while rotation/original VAL600 favors C; independent
   B has lower mean internal MSD than C (`0.222` vs `0.330 Å²`).
3. **Lower MSD is not evidence of closer-to-Reference MD:** there is no
   matched 15 ns/state Reference MD (and the available short references do
   not define a 15 ns MSD target), so the MSD ordering cannot be converted
   into a Reference-MD accuracy claim.
4. **All original and independent B/C retain crystal nearest-neighbor
   structure** (min neighbor persistence 1.000 in every 15 ns run; all
   finite). Original C is not structurally unstable on these corrected 15 ns
   runs; old C long-time instability claims must be tied to their original
   protocol/state and are not reused.

## Reference provenance and remaining limitation

- Legacy `results/quartz_reference_rdf.json` is verified to be the official
  Quartz TEST **snapshot** RDF (1000 snapshots, stride 5 → 200 frames), not a
  contiguous trajectory.
- Candidate PPPM-BKS NVT MD reference (`results/quartz_reference_rdf_candidate_pppm.json`,
  20 ps, first 5 ps skipped) is a separate control. Its broad Si–O peak gives
  mean Si–O RMSE `0.776` over 48 1 ns trajectories vs `0.107` against the
  official snapshot; model rankings use one consistent reference.
- The exact official truncated-Coulomb reference details remain unresolved.
  We do not fit or search for a potential that matches the RDF by
  construction; all absolute Quartz RDF claims remain tied to the reference
  explicitly named, and all 15 ns statements above use the official TEST
  snapshot RDF.
