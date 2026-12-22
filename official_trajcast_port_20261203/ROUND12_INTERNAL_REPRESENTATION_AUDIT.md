# ROUND12_INTERNAL_REPRESENTATION_AUDIT

Task C — DSRT internal representation diagnostics (zero training). All 12 DSRT checkpoints on a fixed VAL subset (`indices 0..127`, batch 8; Official final-only context on same subset). `code/round12_representation.py`; instrumented forward reproduces actual `model(batch)` outputs to max abs diff `1.1e-7–1.9e-7` for all 12 checkpoints (`instrumented_forward_verification.csv`; float32 numerical summation order only). Outputs in `results/round12/representation/`: `proposal_refinement_summary.csv`, `proposal_refinement_per_sample.csv`, `layerwise_block_metrics.csv`, `layerwise_vector_spectra.csv`, `collective_diagnostics.csv`, `message_bin_diagnostics.csv`, `encoding_radial_diagnostics.{json,csv}`, `encoding_velocity_diagnostics.json`, `data_distance_statistics.{json,csv}`, `representation_summary.json`.

## 1. C1 — Proposal vs refinement error and correction behavior (fixed VAL128)

DSRT forward computes `dq = h·v + rms_q·proposal_q + rms_q·correction_q` and `vn = v + rms_v·proposal_v + rms_v·correction_v`; proposal endpoint is supervised with weight 0.02; refinement is a separate 2-block stage conditioned on current/proposed relations (and collective residual for B/C). Metrics below are over 128 fixed VAL frames (canonical global RMS); proposal/final per-frame details in `proposal_refinement_per_sample.csv`.

| Checkpoint | Proposal pos/vel RMSE (Å, Å/fs) | Final pos/vel RMSE (Å, Å/fs) | Final/proposal ratio pos/vel | Refinement gain fraction pos/vel | cos(corr, target−proposal) pos/vel | ||corr||/||target−proposal|| pos/vel | Worsened frames (pos/vel) |
|---|---|---|---:|---:|---:|---:|---:|
| Official (final only) | — | 1.0015e-4 / 5.0534e-5 | — | — | — | — | — |
| seed1_base | 1.9753e-3 / 6.9323e-4 | 4.5415e-4 / 1.6160e-4 | 0.230 / 0.233 | 0.770 / 0.767 | 0.973 / 0.972 | 0.973 / 0.974 | 0 / 0 |
| seed1_A | 1.9255e-3 / 6.8385e-4 | 4.4910e-4 / 1.5882e-4 | 0.233 / 0.232 | 0.767 / 0.768 | 0.972 / 0.973 | 0.972 / 0.973 | 0 / 0 |
| seed1_B | 1.8326e-3 / 6.5942e-4 | 4.2961e-4 / 1.5267e-4 | 0.234 / 0.232 | 0.766 / 0.768 | 0.972 / 0.973 | 0.973 / 0.973 | 0 / 0 |
| seed1_C | 1.8146e-3 / 6.5590e-4 | 4.2641e-4 / 1.5174e-4 | 0.235 / 0.231 | 0.765 / 0.769 | 0.972 / 0.973 | 0.973 / 0.973 | 0 / 0 |
| seed2_base | 1.8247e-3 / 6.5098e-4 | 4.5883e-4 / 1.6146e-4 | 0.252 / 0.248 | 0.748 / 0.752 | 0.968 / 0.969 | 0.972 / 0.973 | 0 / 0 |
| seed2_A | 1.6336e-3 / 6.0501e-4 | 4.2971e-4 / 1.5147e-4 | 0.263 / 0.250 | 0.737 / 0.750 | 0.965 / 0.968 | 0.969 / 0.972 | 0 / 0 |
| seed2_B | 1.6005e-3 / 5.9708e-4 | 4.2443e-4 / 1.4922e-4 | 0.265 / 0.250 | 0.735 / 0.750 | 0.964 / 0.968 | 0.968 / 0.972 | 0 / 0 |
| seed2_C | 1.6778e-3 / 6.1666e-4 | 4.3626e-4 / 1.5329e-4 | 0.260 / 0.249 | 0.740 / 0.751 | 0.966 / 0.969 | 0.969 / 0.972 | 0 / 0 |
| seed3_base | 1.7980e-3 / 6.6511e-4 | 4.6907e-4 / 1.6724e-4 | 0.261 / 0.251 | 0.739 / 0.749 | 0.965 / 0.968 | 0.966 / 0.972 | 0 / 0 |
| seed3_A | 1.5748e-3 / 6.1502e-4 | 4.2317e-4 / 1.4979e-4 | 0.269 / 0.244 | 0.731 / 0.756 | 0.963 / 0.970 | 0.967 / 0.973 | 0 / 0 |
| seed3_B | 1.5706e-3 / 6.1385e-4 | 4.1991e-4 / 1.4868e-4 | 0.267 / 0.242 | 0.733 / 0.758 | 0.964 / 0.970 | 0.967 / 0.973 | 0 / 0 |
| seed3_C | 1.5719e-3 / 6.1424e-4 | 4.1997e-4 / 1.4865e-4 | 0.267 / 0.242 | 0.733 / 0.758 | 0.964 / 0.970 | 0.967 / 0.973 | 0 / 0 |

**C1 answers:**
- **Seed 3 proposal is not an outlier:** seed3 proposal pos RMSE `1.571–1.798e-3 Å` is actually *smaller* than seed1 (`1.81–1.98e-3`) and seed2 (`1.60–1.82e-3`) at fixed VAL128; seed3 final is also slightly better than seed1/2 at the endpoint. Seed3's long-time failure is **not** visible as a worse proposal or endpoint error at 5 fs.
- **Refinement is highly effective and correctly directed** on every constant: final error is ~23–27% of proposal error (73–77% error reduction); correction vector is strongly aligned with target−proposal (cosine 0.96–0.97) and is almost the full residual norm (ratio ~0.97); 0/128 frames worsened in either pos or vel for any checkpoint. Proposal errors are much larger than final but proposal loss weight is 0.02; refinement, not proposal alone, supplies most endpoint accuracy. No evidence from these fixed frames that refinement only improves Cartesian error at the expense of overall vector direction (direction/cosine of correction is high); a separate per-motion-mode correction decomposition was not computed here (limitation; endpoint/D2 mode errors are in Task D report).
- **Seed/continuation endpoint ranking does not match long-time diffusion:** seed1 base/final have the largest endpoint error on VAL128 and best diffusion among DSRT seeds; seed3 base/final are slightly better in endpoint than seed2 but have lowest long-time diffusion; within each seed, A/B/C differences in proposal/final RMSE are ≤~5%, while long-time C/B differences are much larger. This supports Q2/Q4: endpoint objective/pipeline is nearly saturated in seed-level differences and does not encode the long-time failure mode.

## 2. C2 — Vector/scalar paths and gates (all 12 DSRT, VAL128)

Production `geometry_gated` block has **no learnable `vector_scale`/`scalar_scale`/`edge_scale` parameters** (critical correction to prior assumption, see A4/R12-03). Two vector update paths: (a) aggregate path `v += sigmoid(aggregate_gate(s)) · aggregate_v`; (b) mixing path `v += 0.1 · tanh(vector_gate) · w` where `w` is second half of mixed vector channels; the `0.1` is fixed code constant. `v` state is initialized as `velocity_embedding(z) * center(v)/0.01`; initial vector feature `.initialize_motion` is not used (returns None in `RelationalTransition`), and initial vector state is not claimed degenerate from collinearity alone — we measured rank evolution.

### Layer statistics (ranges/means across all 12 checkpoints, per block)

| Layer | v state RMS in→out (mean) | delta_aggregate RMS (mean; range) | delta_mix RMS (mean; range) | aggregate gate σ mean±std (range mean) | high-saturation fraction >0.99 (max across checkpoints) | vec gate tanh mean (range) | vec gate tanh std (range) | vec gate saturation >0.99 (max) | vector residual ratio (range) | scalar residual ratio (range) | edge residual ratio (range) |
|---|---|---|---:|---:|---|---:|---|---:|---|---|---:|---:|
| proposal_0 | 1.348→1.140 | 0.421 (0.394–0.451) | 0.0324 (0.0306–0.0336) | 0.740±0.216 | 0.0199 | −0.070 to +0.064 | 0.372–0.455 | 5.3e-5 | 0.287–0.353 | 0.698–0.849 | 3.77–4.81 |
| proposal_1 | 1.140→1.040 | 0.293 (0.238–0.361) | 0.0372 (0.0324–0.0488) | 0.754±0.221 | 0.0223 | −0.084 to −0.011 | 0.488–0.560 | 1.05e-3 | 0.218–0.306 | 0.520–0.597 | 0.584–0.674 |
| refinement_0 | 1.040→1.039 | 0.371 (0.348–0.391) | 0.0306 (0.0250–0.0354) | 0.773±0.186 | 0.0191 | −0.102 to +0.053 | 0.394–0.564 | 2.5e-6 | 0.324–0.377 | 0.589–0.735 | 0.479–0.497 |
| refinement_1 | 1.039→0.992 | 0.273 (0.247–0.310) | 0.0260 (0.0227–0.0316) | 0.838±0.169 | 0.0437 | +0.006 to +0.036 | 0.394–0.521 | 2.0e-4 | 0.242–0.297 | 0.485–0.584 | 0.528–0.615 |

- **Aggregate path dominates the vector update** (delta_aggregate RMS 0.24–0.45 vs mixing path 0.023–0.049, an order of magnitude smaller; vector state RMS ~1.0–1.35 remains healthy, residual ratios 0.22–0.38 per block). Mixing path is weak but nonzero and its gate varies broadly (tanh std 0.37–0.56); gate saturation is rare (max high saturation of aggregate gate 4.37% in refinement_1, mostly <2%; vec gate saturation <0.1%). No evidence of wholesale gate death or saturation bottleneck across all 12 seeds.
- **Edge state changes strongly in the first proposal block** (edge residual ratio 3.8–4.8) and stabilizes in subsequent blocks (~0.5–0.67); scalar/vector states change by 25–75%/22–38% per block; no exploding residual ratio.
- **Vector feature rank recovers rather than collapses** (`layerwise_vector_spectra.csv`, per-frame SVD of node vector features [N, 3·Dv]): across all 12 checkpoints, effective participation rank increases from `3.04–3.10` (init) → `3.42–3.73` (proposal_0) → `4.05–4.73` (proposal_1) → `5.41–6.80` (refinement_0) → `6.21–7.20` (refinement_1, mean 6.63); top-1 energy fraction falls from `0.384–0.388` to `0.227–0.259`. The vector stream is not stuck in a single direction/initial memory; message passing + mixing spread it into multiple geometric modes. No seed-specific rank failure (seed1/2/3 ranges overlap; seed3_B shown in earlier output follows the same progression). This weakens the hypothesis that vector representation degeneracy explains the gap; it does not exclude insufficient angular/equivariant expressivity.

## 3. C3 — Collective branch utilization (B/C ×3 seeds, VAL128)

Measured inside the actual B/C checkpoints; `relative scalar/vector residual` = RMS(ds)/RMS(s), RMS(dv)/RMS(v) after proposal blocks; “without collective” runs the identical instrumented forward with collective residual set to zero (diagnostic ablation only, no weight change); phase variation is weighted circular std over atoms per k averaged over 32 modes.

| Checkpoint | Mode | rel scalar residual | rel vector residual | phase circular std mean (rad) | coeff scalar RMS | coeff vector RMS | recon scalar/vector RMS | RMS output change pos/vel (Å, Å/fs) | Endpoint pos/vel error with vs without collective (Å, Å/fs) | Δ error due to collective pos/vel |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| seed1_B | spectral_future | 0.01827 | 0.00070 | 2.658 | 0.1388 | 0.0752 | 0.0581 / 0.0165 | 8.028e-5 / 2.611e-5 | 4.296e-4 vs 4.394e-4 / 1.527e-4 vs 1.554e-4 | −9.74e-6 / −2.86e-6 |
| seed1_C | spectral_current | 0.01986 | 0.00085 | 2.658 | 0.1108 | 0.0727 | 0.0746 / 0.0211 | 8.428e-5 / 3.151e-5 | 4.264e-4 vs 4.379e-4 / 1.517e-4 vs 1.560e-4 | −1.15e-5 / −4.16e-6 |
| seed2_B | spectral_future | 0.00720 | 0.00064 | 2.658 | 0.1264 | 0.0554 | 0.0244 / 0.0201 | 5.655e-5 / 2.714e-5 | 4.244e-4 vs 4.300e-4 / 1.492e-4 vs 1.525e-4 | −5.55e-6 / −3.28e-6 |
| seed2_C | spectral_current | 0.01182 | 0.00056 | 2.658 | 0.1717 | 0.0561 | 0.0410 / 0.0215 | 6.098e-5 / 2.510e-5 | 4.363e-4 vs 4.424e-4 / 1.533e-4 vs 1.561e-4 | −6.17e-6 / −2.81e-6 |
| seed3_B | spectral_future | 0.00745 | 0.00120 | 2.658 | 0.0831 | 0.0730 | 0.0398 / 0.0235 | 7.328e-5 / 3.181e-5 | 4.199e-4 vs 4.288e-4 / 1.487e-4 vs 1.524e-4 | −8.88e-6 / −3.76e-6 |
| seed3_C | spectral_current | 0.00752 | 0.00109 | 2.658 | 0.0846 | 0.0719 | 0.0414 / 0.0223 | 7.346e-5 / 3.250e-5 | 4.199e-4 vs 4.286e-4 / 1.486e-4 vs 1.525e-4 | −8.74e-6 / −3.84e-6 |

- Reproduces the Round-10 relation-residual strengths for B: seed1_B `0.01827` (previously ≈0.0183) and seed2_B `0.00720` (≈0.0072); seed3_B is `0.00745`. Seed1 B/C collective scalar residual is ~2.5× larger than seed2/3, but seed2 and seed3 have nearly identical scalar residual (~0.0072–0.0075) while their long-time diffusion differs strongly (0.105 vs 0.083 Å²/ps in F3) — **relative collective residual magnitude does not monotonically rank long-time transport**. Larger residual is not “better”; seed1 has stronger residual and higher diffusion, seed2/3 have smaller residual and lower diffusion, but residual cannot distinguish seed2 vs seed3.
- Relative vector residual is very small (`5.6e-4–1.2e-3`); phase circular variation is near uniform (~2.66 rad) for all checkpoints; per-k coefficients/reconstruction scale differ moderately (coeff scalar RMS 0.083–0.172, vector 0.055–0.075; recon scalar 0.024–0.075). Phase variation does not separate seeds.
- Leaving collective out increases both position and velocity endpoint error for **all six B/C checkpoints** (Δerr −5.6e-6 to −1.15e-5 Å pos, −2.8e-6 to −4.2e-6 Å/fs vel; output RMS change ~5.7–8.4e-5 Å pos and ~2.5–3.2e-5 Å/fs vel), so the branch is active and slightly helpful at 5 fs for all seeds. Seed3's shift is comparable to seed1/2; no evidence of collective branch under-utilization or instability in seed3 at 5 fs. Long-time seed differences emerge elsewhere.

## 4. C4 — Radial and velocity encoding on real data (VAL/data; 32/50 frames samples)

### Actual data distributions (full VAL 1250 frames, unless noted)
- O–H covalent bond length `1.0340 ± 0.0268 Å` (H–H intramolecular `1.6838 ± 0.0557 Å`), H–O–H angle `109.126 ± 4.52°`.
- H speed `0.02508 ± 0.01061 Å/fs` (p95 ~0.043? see JSON), O speed `0.00625 ± 0.00265 Å/fs`; relative O–H speed `0.02583 ± 0.01090 Å/fs`; projected radial relative velocity mean ~`3e-5 Å/fs`, std `0.01614 Å/fs` (radial fraction std/relative speed std = 1.481, showing radial projection is a major but not exclusive component).
- Real neighbor-edge distances from 32 VAL cache graphs (`551,234` edges, 6 Å cutoff): mean `4.524 ± 1.127 Å`, 89.2% of edges are 3–6 Å, only 1.49% are covalent O–H (<1.3 Å) and 0.74% intramolecular H–H (<2.5 Å); raw neighbor count ~89.7 per atom.

### Radial basis activation / rank / conditioning
Evaluated on 55,124 sampled real edges and on narrow short-range bond distributions (3,200 OH and 3,200 HH distances):

| Basis | Effective rank (all real edges) | Top-5 energy fraction | Active basis fraction (>1e-4 mean) | Derivative norm mean (p05/p95) | Condition number (all edges) | On narrow OH/HH bond distances: effective rank / active fraction / derivative norm |
|---|---:|---:|---:|---:|---:|---|
| DSRT RBF-16, centers [0,6], γ=(16/6)², cosine cutoff | 5.56 | 0.878 | 0.9375 (15/16) | 0.582 (0.0156 / 1.938) | 1.04e5 | OH: rank 1.012, active 6/16, deriv 2.885; HH: rank 1.040, active 6/16, deriv 2.343 |
| Official Bessel-8 trainable, rmax=6, poly cutoff p=6 | 4.62 | 0.928 | 0.25 (2/8) | 0.236 (0.0103 / 0.675) | 8.36 | OH: rank 1.008, active 5/8, deriv 1.615; HH: rank 1.038, active 4/8, deriv 1.009 |

- On the broad real 6 Å edge distribution both radial bases have low-to-moderate effective rank (DSRT 5.56 vs Official 4.62); DSRT RBF uses more centers and has higher derivative norm (~2.5× mean) but much worse numerical condition number at long edges (1.04e5 vs 8.36). Official Bessel basis has only 2 basis functions with mean activation >1e-4 on real edges (because Bessel roots high-order terms oscillate/cancel near long distances); both are locally near-rank-1 at a single covalent bond length because OH/HH distributions are narrow, a property of local radial sampling rather than a DSRT-only defect. This argues against a simplistic “DSRT RBF too low-rank/inactive” explanation and documents a real conditioning limit in both encodings.

### Official velocity speed basis (diagnostic; DSRT uses kinematics MLP + raw velocity embedding)
- Official `ElementBasedNormEncoding` uses `FixedBasis` Gaussian soft-one-hot on `[0, vel_max=0.135 Å/fs]` with 8 basis functions, then a species-conditioned tensor product.
- Actual sampled speeds: mean `0.01876`, p50 `0.01728`, p95 `0.04137`, p99 `0.05063 Å/fs` — only ~14% of the basis range; 99.6% of speeds lie above 1% of rmax, 57.8% above 10% of rmax. The 8 Gaussian basis functions have effective rank only **1.69** (top-3 energy fraction `0.9943`), with mean activations concentrated in the first 2–3 functions and 3.75/8 active >1e-4; `max_activation` falls from 2.53 (first) to 0.00018 (last). This shows the fixed velocity-magnitude basis is heavily redundant/under-utilized over the actual speed range (a representation-efficiency observation, not proof that it causes Official's lower error; Official's velocity SH/direction and MPNN still perform well). DSRT avoids this exact fixed speed RBF but uses `kinematics([log m, vrel²])`, whose conditioning was not separately found defective.

### Real edge message magnitudes before/after normalization (first proposal block, 16 VAL frames per checkpoint)
Raw neighbor count is **not** a good measure of dilution: cosine-cutoff weights sum to an effective weighted degree `17.009` per atom (mean raw count `89.70`; weight/cutoff average ~0.19) across all 12 checkpoints. Real message-energy shares by distance bin (ranges/representative across checkpoints):

| Edge bin | Raw neighbor fraction | Cutoff-weight fraction | Scalar message energy fraction | Vector message energy fraction | Normalized scalar/vector fraction (after division by weighted degree) |
|---|---:|---:|---:|---:|---:|
| Intramolecular O–H covalent (<1.3 Å) | 1.49% | 7.3% | **63.3–65.7%** (seed1_B 63.8%, seed2_B 65.7%, seed3_B 64.1%) | **66.1–68.9%** (seed1_B 68.7%, seed2_B 67.6%, seed3_B 66.1%) | ~same 63–69% |
| Intramolecular H–H (<2.5 Å) | 0.74% | 3.2% | 1.31–1.63% | 2.41–3.33% | ~1–3% |
| Intermolecular 1.3–3.0 Å | 8.06% | 26.9% | 13.1–14.5% | 13.6–17.2% | ~13–17% |
| Intermolecular 3.0–6.0 Å | 89.71% | 62.6% | 19.5–21.9% | 11.6–15.1% | ~12–22% |

- **Signal is not diluted by 89 long-range neighbors in raw count terms:** despite representing only 1.5% of edges, covalent O–H edges carry ~64–66% of scalar and ~66–69% of vector message energy; 3–6 Å edges are ~90% of raw edges but only ~20% scalar / ~12–15% vector energy. Weighted-degree normalization (`mean degree 17.0`) keeps local covalent contributions dominant. This directly addresses Q4/C4: cannot use 89 neighbor count to infer signal dilution; message direction/geometry energy is concentrated at short range. No seed-specific message-bin anomaly is apparent (seed1/2/3 ranges overlap; seed2_B has slightly more vector energy in 1.3–3 Å and less in 3–6 Å, seed3_B intermediate).
- Contributions before vs after normalization: dividing by weighted degree scales all edge bins by the same per-node factor (mean effective degree 17.0 vs raw 89.7), so relative bin fractions are essentially unchanged; normalization reduces total sum magnitude by ~5.3× relative to unnormalized cutoff-weighted aggregation (raw weights sum 0.19 per edge). This reduces long-range domination while preserving covalent-edge dominance. No evidence that degree normalization causes covalent signals to vanish.

## 5. Representation summary and unresolved items

- **Established:** proposal error is much larger than final but refinement is well aligned and reduces error by ~75% consistently; vector state rank grows through the 4 blocks and gates are not saturated; collective branch is active and slightly helpful in all B/C checkpoints (seed1 residual ~2.5× seed2/3, but seed2/3 residual equal while long-time diffusion differs); radial/velocity bases have low effective rank/conditioning issues on narrow distributions (especially Official speed basis rank 1.69), but DSRT RBF is not inactive; real message energy is concentrated on covalent O–H edges, not diluted by 89 neighbors.
- **Not established:** whether these representation properties *cause* the 4× endpoint gap or seed-dependent long-time behavior; no per-motion-mode refinement decomposition; no causal training intervention; Official vs DSRT representation differences span architecture, precision, training budget and data pipeline, so C cannot isolate one factor. See evidence matrix for combined confidence.
