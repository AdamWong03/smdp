# QUARTZ_RDF_REFERENCE_AUDIT

48 Quartz 1 ns trajectories (A/B/C × both training seeds × 8 states). Existing `results/quartz_reference_rdf.json` is **verified** to be the official Quartz TEST snapshot RDF (1000-frame test.extxyz, stride 5 -> 200 frames), NOT a candidate PPPM-BKS MD RDF. Earlier reports that described it as the candidate PPPM-BKS short reference were mislabeled; the numbers themselves used the official snapshot RDF.

Controls regenerated:
- Official snapshot: `results/quartz_reference_rdf_official_snapshot.json`.
- Candidate PPPM-BKS MD: `results/quartz_reference_rdf_candidate_pppm.json` (20 ps NVT trajectory, first 5 ps skipped; not the official truncated-Coulomb MD).

| reference | metric | mean RMSE | min | max |
|---|---|---:|---:|---:|
| official snapshot | Si-O | 0.1073 | 0.0298 | 0.2023 |
| official snapshot | O-O | 0.0360 | 0.0114 | 0.0703 |
| official snapshot | Si-Si | 0.0966 | 0.0137 | 0.2020 |
| candidate PPPM MD | Si-O | 0.7763 | 0.7071 | 0.8254 |
| candidate PPPM MD | O-O | 0.2142 | 0.2019 | 0.2530 |
| candidate PPPM MD | Si-Si | 0.1875 | 0.1665 | 0.2385 |

Rows: see `QUARTZ_RDF_REFERENCE_AUDIT.json` for per-state official-vs-candidate reference RMSE. Differences are small for relative model comparisons, but absolute RMSE values are explicitly tied to the reference ensemble.
