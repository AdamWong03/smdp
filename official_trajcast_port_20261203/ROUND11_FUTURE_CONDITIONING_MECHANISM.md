# ROUND11_FUTURE_CONDITIONING_MECHANISM

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization; all D/E trainings and 8×500 ps rollouts complete; single-step summary recomputed and verified from saved raw float64 arrays). Scope: frozen DSRT-C v2 Spectrum-Future, protocol `round6-com-v1`. This report separates (i) code-level mechanism audit and exact implementation equivalence tests, (ii) frozen-checkpoint single-step and short-rollout sensitivity diagnostics, and (iii) matched D/E training + completed 500 ps factorial evaluation. No training, architecture, loss, optimizer, schedule, dataset, split, selection or production protocol was changed beyond the explicitly authorized D/E collective-input source switch.

## 1. D1 — Code-level mechanism audit

### 1.1 Actual B/C data flow (`relational_transition.py` + `spectral_collective.py`)

In `RelationalTransition.forward(data)` (frozen implementation, `/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/relational_transition.py`, synchronized copy in experiment `code/`):

1. Current state inputs: `q` (positions, `[N,3]`, Å), `vel` (velocities, `[N,3]`, Å/fs), `masses` (`[N]`, amu), `batch` (`[N]`), `cell` (`[G,3,3]`), edges from neighbor graph (`src,dst`).
2. Proposal blocks produce `proposal = proposal_head(s,v)` and proposed endpoint residuals:
   - `dq0 = horizon_fs * vel + rms_targets[0] * center(proposal[:,0])`
   - `v0 = vel + rms_targets[1] * center(proposal[:,1])`
   - `q_pred = q + dq0`, `vel_pred = v0` (all centered per graph; `rms_targets=(0.057542..., 0.013043...)` for Water).
3. The **only** consumer of proposed endpoint for refinement conditioning has two paths (both frozen; A is off, B/C have collective):
   - **Local relations (all A/B/C, including B/C)**: `d1 = d0 + dq0[src] - dq0[dst]`, `u1 = (v0[src] - v0[dst]) / velocity_scale`, then `future = relations(d0,u0,d1,u1)` is passed to refinement blocks. This is unchanged for B/C and does not depend on D/E source switches.
   - **Collective branch (only B/C)**: `ds, dv = collective(s, v, q+dq0, v0, q, vel, masses, batch, cell)`, then `s = s + ds`, `v = v + dv`; refinement blocks and final correction head follow. No other conditioning path bypasses the explicit inputs; A has no collective module; no ground-truth future target is ever passed into the model forward.
4. Inside `SpectralCollective.forward` (tensor dimensions):
   - `q_use = q_pred` if `position_source == "proposed"` else `q_current`; `vel_use = vel_pred` if `velocity_source == "proposed"` else `vel_current`.
   - Scalar feature `s_feat = s_proj(scalar) ∈ R^{N×C_s}` (`C_s=16`); vector feature `v_feat = mix_vector(v_proj(vector)) ∈ R^{N×C_v×3}` (`C_v=8`).
   - `vc = vel_use - mass_center(vel_use, masses, batch)[batch]`; `v_feat ← v_feat + vc[:,None,:] * vel_gate(s_feat)[:,:,None]`.
   - Reciprocal modes `K` are selected from the cell lattice with the explicit operator (`relative` for original B/C: cutoff `2 k_min(cell)`; or `spectral_fixed_physical` for scaled diagnostics), including both positive/negative modes; cell is normalized per graph `[G,3,3]`.
   - Mass weights `w_i = m_i / Σ_i m_i`. Phase `θ_{ik} = q_use,i · k_k` (`[G,N,K]`), basis `[cosθ; sinθ]` (`[G,2K,N]`).
   - Coefficients: features `[s_b, v_b.reshape(N,3C_v)]` multiplied by `w_i` and contracted with basis → `coefficients ∈ R^{G,2K,C_s+3C_v}`, multiplied by learned per-mode norm filters `f_s(||k||), f_v(||k||)` (same for cos and sin).
   - Inverse reconstruction: `reconstructed = basis^T coefficients` (`[G,N,C_s+3C_v]`), divided by normalization `norm` (`K_train` for fixed-physical S2; `K_current` for S3; current-cell mode count for relative operator). Then learned output maps `s_out` and `v_out` produce `ds ∈ R^{N×C_s_channel}` and `dv ∈ R^{N×D_v×3}` (`D_s=192, D_v=48` residual channels by default), added to `s,v`.
   - `mode="spectral_future"` (B) sets default `position_source="proposed", velocity_source="proposed"`; `mode="spectral_current"` (C) sets both `"current"`; the new backward-compatible explicit fields `collective_position_source` / `collective_velocity_source` override only these two selections and default to preserving B/C exactly. Thus:
     - C = current position / current velocity
     - D = proposed position / current velocity
     - E = current position / proposed velocity
     - B = proposed position / proposed velocity
   - **Gradients:** no `.detach()` on `q_pred`/`v0`/collective inputs; proposed endpoint gradients flow through the collective residual into the refinement/final correction as in original B/C. Source switches change only which state tensor enters phase and velocity aggregation; parameter set is identical (`B/C` total `2,365,642`, spectral module `8,026` vs A `2,357,616`).
   - Proposal endpoints are mathematically identical across C/D/E/B at fixed inputs because the switch lives after the proposal head (`proposal_identical_across_variants=True`, verified again from raw arrays).

### 1.2 Implementation equivalence tests (`code/test_round11_interventions.py`, `code/test_spectral_collective.py`)

All tests loaded frozen real Water checkpoints and official VAL graphs on CPU; parameter hashes were verified before/after; no ground-truth future labels were used. Outputs on seed-1 B/C checkpoints (max abs difference):

| Test | Result |
|---|---:|
| B native vs explicit proposed/proposed | disp `0.0`, vel `0.0` |
| C native vs explicit current/current | disp `0.0`, vel `0.0` |
| D intervention on C checkpoint vs C native | disp `8.443e-5 Å`, vel `3.172e-5 Å/fs` |
| E intervention on C checkpoint vs C native | disp `2.026e-6 Å`, vel `7.227e-7 Å/fs` |
| B vs C native | disp `3.484e-4 Å`, vel `9.918e-5 Å/fs` |
| Parameter state hashes unchanged across overrides | PASS |
| Ground-truth future labels scrambled → outputs unchanged | PASS (exact equality) |
| S2 vs S3 normalization on training cell (`K=K_train`) | exact equality `0.0`/`0.0` |

## 2. D2 — Frozen-checkpoint interventions (no training)

### 2.1 Single-step diagnostics (recomputed/verified from raw float64 arrays)

Source: `code/round11_mechanism_single_step.py`; outputs `results/round11/mechanism/frozen_intervention_single_step.{json,csv}`, `frozen_intervention_per_k.json`, and raw arrays `runs/round11_mechanism_single_step_raw/raw_seed20261204_B.npz`, `raw_seed20261204_C.npz`, `raw_seed20261214_B.npz`, `raw_seed20261214_C.npz` (4×69 MB, kept outside Git). 64 official VAL graphs (Water 6 Å cache, 8 graphs/batch), four frozen checkpoints (seed 1/2 B/C). These are **distribution-shift sensitivity diagnostics**, not causal evidence of trained-model advantage: D/E are evaluated on B/C-trained weights, while D/E training is separate in §3.

Verification: `code/round11_recompute_mechanism_summary.py` reloads the saved raw arrays and recomputes every one of the 16 summary rows plus per-k/narrative statistics; outputs `results/round11/mechanism/recomputed_summary.json`. Max abs field difference vs pre-recompute backup JSON/CSV is `5.75e-9` (collective scalar residual reduction float rounding); all delta/label/collective-change fields match to ≤1.5e-10. `proposal_identical_across_variants=True` for all four checkpoints. Pre-recompute backups are in `runs/round11_mechanism_single_step_raw/pre_recompute/`.

Per-checkpoint output deltas relative to variant C (RMS over atoms/frames; max abs displacement; collective residual change; label RMSE for reference only):

| Checkpoint | Variant | pos/vel source | Δdisp RMS (Å) | Δvel RMS (Å/fs) | Δmax disp (Å) | Δcollective scalar RMS | Δcollective vector RMS | label pos RMSE (Å) | label vel RMSE (Å/fs) |
|---|---|---|---:| ---:|---:|---:|---:|---:|---:|---:|
| seed1 B | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.225567e-4 | 1.504563e-4 |
| seed1 B | D | prop/cur | 1.032e-5 | 5.287e-6 | 1.009e-4 | 1.039e-3 | 3.500e-5 | 4.226663e-4 | 1.502006e-4 |
| seed1 B | E | cur/prop | 7.026e-7 | 2.383e-7 | 4.215e-6 | 0.0 | 6.084e-6 | 4.225496e-4 | 1.504503e-4 |
| seed1 B | B | prop/prop | 1.034e-5 | 5.292e-6 | 9.992e-5 | 1.039e-3 | 3.552e-5 | 4.226593e-4 | 1.501946e-4 |
| seed1 C | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.182844e-4 | 1.491492e-4 |
| seed1 C | D | prop/cur | 1.150e-5 | 5.698e-6 | 8.443e-5 | 1.498e-3 | 4.273e-5 | 4.186776e-4 | 1.490965e-4 |
| seed1 C | E | cur/prop | 4.801e-7 | 1.608e-7 | 2.574e-6 | 0.0 | 4.517e-6 | 4.182888e-4 | 1.491466e-4 |
| seed1 C | B | prop/prop | 1.150e-5 | 5.699e-6 | 8.406e-5 | 1.498e-3 | 4.297e-5 | 4.186812e-4 | 1.490939e-4 |
| seed2 B | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.174402e-4 | 1.472810e-4 |
| seed2 B | D | prop/cur | 4.136e-6 | 1.888e-6 | 3.627e-5 | 5.588e-4 | 3.485e-5 | 4.174263e-4 | 1.472269e-4 |
| seed2 B | E | cur/prop | 1.230e-6 | 5.088e-7 | 7.546e-6 | 0.0 | 1.086e-5 | 4.174487e-4 | 1.472708e-4 |
| seed2 B | B | prop/prop | 4.320e-6 | 1.955e-6 | 3.955e-5 | 5.588e-4 | 3.652e-5 | 4.174354e-4 | 1.472167e-4 |
| seed2 C | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.295071e-4 | 1.513673e-4 |
| seed2 C | D | prop/cur | 4.378e-6 | 1.684e-6 | 4.956e-5 | 8.260e-4 | 3.046e-5 | 4.294946e-4 | 1.513774e-4 |
| seed2 C | E | cur/prop | 2.258e-7 | 7.068e-8 | 1.296e-6 | 0.0 | 1.422e-6 | 4.295058e-4 | 1.513663e-4 |
| seed2 C | B | prop/prop | 4.384e-6 | 1.686e-6 | 4.938e-5 | 8.260e-4 | 3.050e-5 | 4.294934e-4 | 1.513764e-4 |

Observations (raw-verified):
- Across all four checkpoints, D (proposed position) has much larger single-step displacement effect than E (proposed velocity): mean Δdisp RMS `7.58e-6 Å` (D) vs `6.60e-7 Å` (E), and mean Δvel `3.64e-6 Å/fs` vs `2.45e-7 Å/fs`; B is almost identical to D (`7.64e-6 Å` / `3.66e-6 Å/fs`), indicating the frozen-B checkpoint's refinement is dominated by the proposed-position phase/coefficient change with little additional velocity contribution at the single-step level.
- Collective scalar residual change is nonzero only for D/B (position source); E changes only vector features (mean Δcolvector `5.72e-6`, D `3.58e-5`, B `3.64e-5`). Because scalar coefficients depend on scalar features and not on velocity aggregation, `Δcollective scalar RMS` is exactly 0 for E across all four checkpoints.
- **Corrected magnitude statement (R11-09):** the maximum absolute change of single-step label RMSE relative to variant C is **`3.9686e-7 Å`** for position (seed1 C variant B; D `3.9328e-7 Å`) and **`2.6166e-7 Å/fs`** for velocity (seed1 B variant B), not `≤4e-8 Å / ≤1.4e-8 Å/fs` as an earlier narrative summary claimed. Per-row table values were already correct; the narrative range was wrong by ~10× (position) and ~20× (velocity) and is retracted. Relative to typical DSRT test RMSE (~4.2e-4 Å / 1.5e-4 Å/fs), these changes are ~0.09% / ~0.17% — still tiny, so frozen-weight single-step accuracy remains an insensitive mechanism discriminator and motivates short rollouts plus matched D/E training.
- Per-k diagnostics (`frozen_intervention_per_k.json`; ranges over four checkpoints, recomputed): D and B produce identical phase and scalar coefficient changes relative to C: phase |Δ| mean `0.032150–0.032167 rad`, max `0.042719–0.042742` across 32 modes; scalar coefficient change RMS `0.005533–0.008099` (mean `0.005406–0.007911`); vector coefficient change RMS D `0.001239–0.001427`, B `0.001260–0.001444` (means D `0.001213–0.001395`, B `0.001234–0.001413`). E has exactly zero phase and scalar change, vector RMS `0.000150–0.000259` (mean `0.000150–0.000258`). B's vector coefficient change is approximately D+E additive to first order (e.g., seed1_B D 0.001395 + E 0.000222 vs B 0.001413).
- The proposed endpoints themselves are identical across C/D/E/B, confirming the intervention is confined to collective conditioning.

### 2.2 Short rollouts (20 ps, two initial states)

Protocol: same frozen `round6-com-v1` Water protocol, 20 ps = 4000 steps, VAL frames 0 and 600, all four variants C/D/E/B on both seed 1/2 B/C checkpoints (32 planned runs; `results/round11/mechanism/rollouts/`). All **32/32 runs completed** and were analyzed by `code/round11_analyze_short_rollouts.py` (20 ps production start at 4 ps, 0.1 ps sampling, same topology criterion; 20 ps is far shorter than 100 ps formal diffusion blocks so no diffusion coefficient is claimed). Outputs: `results/round11/mechanism/short_rollout_analysis.json`, `short_rollout_summary.csv` (32 rows). Stats below recomputed from the 32-row CSV in `recomputed_summary.json`.

| Variant (source) | Completed runs | T mean (K) | KE internal mean (eV) | KE total mean (eV) | Final pos RMS diff vs same-group C (Å) | Final vel RMS diff vs C (Å/fs) | Sustained topology events |
|---|---:|---:|---:|---:|---:|---:|---|
| C (current/current) | 8 | 299.270 | 2.7141 | 7.4631 | 0 (reference) | 0 | 0 |
| D (proposed/current) | 8 | 299.019 | 2.6463 | 7.4307 | 2.9959 (range 2.380–3.519) | 0.018389 (range 0.01716–0.01912) | 0 |
| E (current/proposed) | 8 | 299.444 | 2.6610 | 7.4320 | 2.8915 (range 2.193–3.459) | 0.018801 (range 0.01773–0.01946) | 0 |
| B (proposed/proposed) | 8 | 299.093 | 2.6928 | 7.4515 | 2.8556 (range 2.124–3.296) | 0.018723 (range 0.01795–0.02024) | 0 |

All 32 completed 20 ps runs are finite and event-free (max assigned O–H `1.1858 Å`, max exchange count 0). Per-group T means range across the 8 checkpoint×initial-state groups from `295.97` to `302.12 K`; the overall variant means differ by <0.45 K. Final-state RMS coordinate/velocity differences relative to same-group C grow to ~2.9–3.0 Å / ~0.018 Å/fs by 20 ps due to sensitive divergence of trajectories under tiny single-step interventions (per-step collective residual changes accumulate chaotically; sensitivity observation, not a physical accuracy ranking). These 20 ps frozen-weight results are **distribution-shift sensitivity diagnostics only**, not causal trained-model mechanism evidence.

### 2.3 D/E matched training (completed)

Pre-registered configs (created before launch, identical to seed-1/2 B continuation templates except explicit source switches and status):
- `configs/dsrt_round11_water_D_seed20261204_50k.json` (proposed position, current velocity; init seed-1 base `runs/dsrt_official_water_5fs_6A_mass/best.pt`)
- `configs/dsrt_round11_water_E_seed20261204_50k.json` (current position, proposed velocity; same seed-1 base)
- `configs/dsrt_round11_water_D_seed20261214_50k.json` (proposed/current; init seed-2 base `runs/dsrt_independent_water_v1_seed20261214/best.pt`)
- `configs/dsrt_round11_water_E_seed20261214_50k.json` (current/proposed; same seed-2 base)

Every config has `seed` inherited from its base (`20261204` / `20261214`), `collective_context="spectral_future"`, `lr=1e-4`, 50000 updates/80 epochs, warmup 2000, mass-weighted endpoint loss, batch 8, FP32, identical cache/splits/selection (`best.pt` by official VAL endpoint selection). Initialization log line 1 confirms `initialized_from_checkpoint` correct base path with `missing_collective_keys=18` for all four; metadata init_checkpoint matches. All four trained 80/80 epochs = 50,000 trained updates each; selected epoch 79 / 49,375 updates by VAL endpoint selection. Both seed-2 jobs hit an initial shared-GPU OOM at 15:49 CST on 2026-12-18 and were cleanly relaunched at 15:52 with same config/seed/init (R11-04); all completed 21:07–21:12 CST.

| Training run | Source pos/vel | Selected epoch / updates | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | Selection loss | Actual train time (s, shared GPU) |
|---|---|---:|---:|---:|---:|---:|
| seed1 D | proposed / current | 79 / 49375 | 4.3163e-4 | 1.5383e-4 | 9.7674e-5 | 18782.9 |
| seed1 E | current / proposed | 79 / 49375 | 4.2795e-4 | 1.5201e-4 | 9.5558e-5 | 18804.0 |
| seed2 D | proposed / current | 79 / 49375 | 4.2603e-4 | 1.5053e-4 | 9.4001e-5 | 16670.4 |
| seed2 E | current / proposed | 79 / 49375 | 4.2020e-4 | 1.4814e-4 | 9.1158e-5 | 18924.7 |

Endpoint factorial effects (seed-level; `de_endpoint_factorial.csv`) are tiny and seed-dependent: seed1 position effect `+3.29e-6 Å` (D worse than C), velocity effect `−3.94e-7 Å`; seed2 position `−3.11e-6 Å`, velocity `−8.94e-6 Å`; interaction `−1.06e-5` (seed1) / `+5.78e-6` (seed2) Å; similar for velocity RMSE and selection loss. Single-step endpoint accuracy differences do not explain the large long-time factorial effects below.

## 3. D4 factorial results (completed)

### 3.1 Completed 500 ps evaluation matrix (seed1/2 × initial state × C/D/E/B)

Sources: existing formal 500 ps B/C runs (`results/round6_water_linear/`, `results/round7_water_ind05/`) plus 8 new D/E 500 ps runs (`results/round11/mechanism/rollouts/500ps/{D,E}_seed{20261204,20261214}_val{0,600}_500ps`) analyzed with the same unified formal scripts (`analysis_v2/com_coupling/events/vdos_windows` all present). D/E rollouts completed 2026-12-18 22:51 to 2026-12-19 00:03 CST; all 8 D/E runs are event-free. The existing seed1 C VAL600 500 ps baseline has a sustained topology event at 309.5 ps (max count 64, max assigned O–H 10.569 Å); its row is retained and explicitly flagged, not dropped.

| Seed | Model (source) | VAL | T_prod (K) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err | signed D err | KE internal / total (eV) | VDOS H/O vs MD |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| seed1 | B (prop/prop) | 0 | 300.60 | 0.0151 / 0.0095 / 0.0101 | 0.1781 ± 0.0158 | 0.0114 | −0.0114 | 2.490 / 7.349 | NA (no window file) |
| seed1 | B (prop/prop) | 600 | 300.47 | 0.0187 / 0.0117 / 0.0124 | 0.2015 ± 0.0122 | 0.0120 | +0.0120 | 2.443 / 7.355 | NA (no window file) |
| seed1 | C (cur/cur) | 0 | 298.49 | 0.0144 / 0.0094 / 0.0086 | 0.2015 ± 0.0305 | 0.0121 | +0.0121 | 2.437 / 7.305 | NA (no window file) |
| seed1 | C (cur/cur) | 600 | 307.75 | 0.0690 / 0.0429 / 0.0559 | 0.3446 ± 0.2250 | 0.1552 | +0.1552 | 2.342 / 7.519 | NA; **event 309.5 ps** |
| seed1 | D (prop/cur) | 0 | 299.54 | 0.0537 / 0.0315 / 0.0283 | 0.1182 ± 0.0160 | 0.0712 | −0.0712 | 2.744 / 7.314 | 0.9488 / 0.9738 |
| seed1 | D (prop/cur) | 600 | 299.23 | 0.0422 / 0.0257 / 0.0221 | 0.1499 ± 0.0179 | 0.0396 | −0.0396 | 2.683 / 7.326 | 0.9580 / 0.9804 |
| seed1 | E (cur/prop) | 0 | 299.66 | 0.0340 / 0.0197 / 0.0182 | 0.1188 ± 0.0336 | 0.0706 | −0.0706 | 2.624 / 7.333 | 0.9655 / 0.9814 |
| seed1 | E (cur/prop) | 600 | 299.66 | 0.0320 / 0.0200 / 0.0188 | 0.1638 ± 0.0074 | 0.0257 | −0.0257 | 2.611 / 7.325 | 0.9699 / 0.9837 |
| seed2 | B (prop/prop) | 0 | 301.79 | 0.0652 / 0.0368 / 0.0345 | 0.1145 ± 0.0281 | 0.0749 | −0.0749 | 2.745 / 7.386 | 0.9558 / 0.9714 |
| seed2 | B (prop/prop) | 600 | 301.76 | 0.0555 / 0.0308 / 0.0305 | 0.1161 ± 0.0426 | 0.0733 | −0.0733 | 2.717 / 7.397 | 0.9592 / 0.9702 |
| seed2 | C (cur/cur) | 0 | 303.71 | 0.1736 / 0.0974 / 0.0819 | 0.0310 ± 0.0135 | 0.1585 | −0.1585 | 3.193 / 7.440 | 0.8887 / 0.9090 |
| seed2 | C (cur/cur) | 600 | 303.97 | 0.2179 / 0.1187 / 0.0996 | 0.0192 ± 0.0105 | 0.1703 | −0.1703 | 3.269 / 7.446 | 0.8716 / 0.8888 |
| seed2 | D (prop/cur) | 0 | 304.01 | 0.2070 / 0.1145 / 0.0983 | 0.0161 ± 0.0087 | 0.1734 | −0.1734 | 3.292 / 7.447 | 0.8732 / 0.9006 |
| seed2 | D (prop/cur) | 600 | 304.01 | 0.1937 / 0.1075 / 0.0922 | 0.0173 ± 0.0023 | 0.1721 | −0.1721 | 3.298 / 7.465 | 0.8770 / 0.9040 |
| seed2 | E (cur/prop) | 0 | 302.08 | 0.0836 / 0.0480 / 0.0437 | 0.0815 ± 0.0100 | 0.1080 | −0.1080 | 2.838 / 7.390 | 0.9380 / 0.9560 |
| seed2 | E (cur/prop) | 600 | 302.03 | 0.0822 / 0.0454 / 0.0401 | 0.0891 ± 0.0168 | 0.1004 | −0.1004 | 2.810 / 7.393 | 0.9466 / 0.9624 |

VDOS caveat: comparable `vdos_windows.json` 4-window H/O overlaps exist for seed2 B/C (from earlier independent-seed analysis), all D/E runs, and seed3; the seed1 B/C 500 ps trajectories use a different full-production estimator and have no matching window file, so the VDOS factorial is computed on the 2 seed2 cells only and is descriptive. All D/E 8 runs and all seed2 B/C runs are event-free.

### 3.2 Factorial contrast definitions

For each seed and initial state, with X ∈ {C,D,E,B} and a physical metric M:
- Position effect: `[(M_D − M_C) + (M_B − M_E)] / 2`
- Velocity effect: `[(M_E − M_C) + (M_B − M_D)] / 2`
- Interaction: `M_B − M_D − M_E + M_C`

With only two training seeds (and four seed×initial-state cells), these are descriptive paired summaries, not significance-tested population claims.

### 3.3 Aggregate factorial effects over the four seed×initial-state cells

Values are means over 4 cells (sign counts in parentheses); for `D_abs_error` and `RDF_rmse` negative is an improvement; for `KE_internal` negative means closer to the source-MD snapshot internal KE (2.398 eV); for `D_block` / signed-D the C seed1 VAL600 event distorts the baseline.

| Metric | Position effect mean (neg/pos) | Velocity effect mean (neg/pos) | Interaction mean (neg/pos) |
|---|---:|---:|---:|
| D absolute error vs 0.189463 | **−0.02158** (4/0) | **−0.05950** (4/0) | **−0.02335** (3/1) |
| RDF RMSE O–O | −0.00696 (2/2) | **−0.07315** (4/0) | −0.02474 (3/1) |
| KE internal (eV) | +0.03602 (1/3) | **−0.24769** (3/1) | **−0.31584** (4/0) |
| KE total (eV) | −0.01409 (1/3) | −0.04188 (3/1) | +0.05060 (2/2) |
| D block mean (signed) | −0.01723 (2/2) | +0.02070 (2/2) | +0.11297 (0/4) — event-distorted |
| T_prod mean (K) | −0.73974 (2/2) | −1.58256 (3/1) | +2.07877 (3/1) — event-distorted |
| VDOS H vs MD (2 seed2 cells only) | +0.00507 (0/2) | +0.07227 (0/2) | +0.02023 (0/2) |
| VDOS O vs MD (2 seed2 cells only) | +0.00750 (0/2) | +0.06442 (0/2) | +0.00820 (1/1) |

Per-cell contrasts for the three primary physical metrics (negative abs-D/RDF/KE effects are improvements):

| Seed / VAL | abs D error: pos / vel / int | RDF O–O: pos / vel / int | KE internal: pos / vel / int |
|---|---:|---:|---:|
| seed1 VAL0 | −0.00005 / −0.00064 / −0.11839 | +0.01013 / −0.00949 / −0.05817 | +0.08680 / −0.03362 / −0.44107 |
| seed1 VAL600 | −0.06462 / −0.07854 / +0.10191 | −0.02006 / −0.03020 / +0.01349 | +0.08668 / +0.01395 / −0.50938 |
| seed2 VAL0 | −0.00906 / −0.07451 / −0.04795 | +0.00751 / −0.11592 / −0.05180 | +0.00254 / −0.45100 / −0.19214 |
| seed2 VAL600 | −0.01259 / −0.08434 / −0.02896 | −0.02544 / −0.13699 / −0.00246 | −0.03194 / −0.52009 / −0.12076 |

### 3.4 Mechanistic interpretation (qualified)

- **Proposed-velocity source (E/B) is the primary driver of long-time improvement.** Across all four seed×initial-state cells the velocity effect is negative for absolute D error (mean −0.0595) and RDF O–O error (mean −0.0732). E (current position / proposed velocity) already moves seed2 from C-like collapse (D 0.019–0.031, abs err 0.159–0.170, internal KE 3.19–3.27 eV, RDF O–O 0.174–0.218) to much closer-to-reference behavior (D 0.082–0.089, abs err 0.100–0.108, internal KE 2.81–2.84 eV, RDF O–O 0.082–0.084); on seed1 E also improves over the event-contaminated C VAL600 baseline and gives seed1 VAL0 behavior similar to D while B is best.
- **Proposed-position source alone (D) does not rescue C.** D (proposed position / current velocity) on seed2 remains C-like/low-D/high-internal-KE (D 0.016–0.017, abs err 0.172–0.173, KE internal 3.29–3.30 eV, RDF 0.194–0.207), and on seed1 VAL0 D abs error 0.0712 vs C 0.0121 (B/C good on that state). Position-only single-step effects are large (phase change) but do not translate into the long-time transport/KE improvement; velocity conditioning is what matters empirically.
- **Negative interaction for absolute error and internal KE:** interaction is negative in 3/4 cells for abs D error and RDF O–O, and 4/4 for internal KE (mean −0.3158 eV), meaning B (both proposed) is better than the additive combination of the two single-source effects, especially in seed2 (interaction −0.048 abs D, −0.192/−0.121 eV KE internal). Proposed position adds complementary benefit on top of proposed velocity for B.
- **Event caveat:** the seed1 C VAL600 baseline has a 309.5 ps event (D 0.3446, T 307.75 K, RDF O–O 0.069), which shifts the signed-D, block-D, and T factorial means (e.g., signed-D interaction +0.113, T interaction +2.08 K). Absolute-D error velocity effect remains negative in all four cells even with this row included; we do not interpret the signed-D interaction mean as a physical synergy claim. D/E/B runs are all event-free; the event is confined to the existing C baseline.
- **Short-window/frozen single-step vs trained factorial contrast:** frozen-weight single-step sensitivity was dominated by position phase (D≈B) with tiny label-RMSE change (`3.97e-7 Å / 2.62e-7 Å/fs` max), while trained 500 ps factorial shows velocity source as the main driver of long-time improvement; endpoint training factorial differences are ~1e-6–1e-5 Å (seed-dependent) and do not predict the ~0.06 Å²/ps absolute-D effect. This supports the report's design premise that single-step endpoint accuracy and frozen single-step output sensitivity are not sufficient proxies for long-time MD quality.
- **Scope limits:** two training seeds × two initial states (4 cells), 500 ps only (no matched D/E 2.5 ns extension), descriptive paired contrasts, no collective density/current correlation arrays computed for the new D/E runs (only standard T/RDF/MSD/KE/VDOS/events metrics); no population-level significance or universal mechanism claim.

## 4. Deliverables / paths

- Code & tests: `code/round11_mechanism_single_step.py`, `code/round11_recompute_mechanism_summary.py`, `code/test_round11_interventions.py`, `code/round11_short_rollouts.sh`, `code/round11_analyze_short_rollouts.py`, `code/run_round11_train_mech.sh`, `code/round11_watch_de_rollouts.sh`, `code/round11_analyze_water_rollout.sh`, `code/round11_completion_analysis.py`.
- Core backwards-compatible edits: `/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/{spectral_collective.py,relational_transition.py}` and `code/run_dsrt_rollout.py`; synchronized `code/spectral_collective.py`.
- Results: `results/round11/mechanism/frozen_intervention_single_step.{json,csv}`, `frozen_intervention_per_k.json`, `recomputed_summary.json`, `de_training_endpoints.csv`, `de_500ps_runs_summary.csv`, `de_500ps_factorial_contrasts.csv`, `de_endpoint_factorial.csv`, `de_factorial_analysis.json`, `short_rollout_summary.csv`, `short_rollout_analysis.json`, `rollouts/500ps/*`, `rollouts/*_20ps/*`; plot_data copies `mechanism_*` and `de_*`.
- Raw arrays (outside Git): `runs/round11_mechanism_single_step_raw/raw_seed20261204_B.npz`, `raw_seed20261204_C.npz`, `raw_seed20261214_B.npz`, `raw_seed20261214_C.npz`, plus `pre_recompute/` backups (273 MB total).
- Logs: `logs/round11_mech_*`, `logs/round11_de_*`, `logs/round11_short_*`, `logs/round11_mech_single_step_recompute.log`.
