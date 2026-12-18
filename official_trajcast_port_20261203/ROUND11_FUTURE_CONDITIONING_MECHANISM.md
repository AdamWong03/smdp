# ROUND11_FUTURE_CONDITIONING_MECHANISM

Snapshot time: **2026-12-18 ~18:02 CST** (short-rollout statuses finalized; D/E training statuses are updated in `ROUND11_FINAL_REPORT.md` and `results/round11/SUMMARY.json` at commit time).

Scope: frozen DSRT-C v2 Spectrum-Future, protocol `round6-com-v1`. This report separates (i) code-level mechanism audit and exact implementation equivalence tests, (ii) frozen-checkpoint single-step and short-rollout sensitivity diagnostics, and (iii) matched D/E training + full 500 ps factorial evaluation. No training, architecture, loss, optimizer, schedule, dataset, split, selection or production protocol was changed beyond the explicitly authorized D/E collective-input source switch.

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
   - Proposal endpoints are mathematically identical across C/D/E/B at fixed inputs because the switch lives after the proposal head (`proposal_identical_across_variants=True` in tests).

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

`code/test_round11_interventions.py` passes all assertions. The earlier `code/test_spectral_fixed_physical.py` suite remains passing for fixed-physical mapping/tiling; S2 vs S3 exact tiling difference is documented in `ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md`.

## 2. D2 — Frozen-checkpoint interventions (no training)

### 2.1 Single-step diagnostics

Source: `code/round11_mechanism_single_step.py`; outputs `results/round11/mechanism/frozen_intervention_single_step.{json,csv}` and `frozen_intervention_per_k.json`; 64 official VAL graphs (Water 6 Å cache, 8 graphs/batch), four frozen checkpoints (seed 1/2 B/C). These are **distribution-shift sensitivity diagnostics**, not causal evidence of trained-model advantage: D/E are evaluated on B/C-trained weights, while D/E training is separate in §3.

Per-checkpoint output deltas relative to variant C (RMS over atoms/frames; max abs displacement; collective residual change; label RMSE for reference only):

| Checkpoint | Variant | pos/vel source | Δdisp RMS (Å) | Δvel RMS (Å/fs) | Δmax disp (Å) | Δcollective scalar RMS | Δcollective vector RMS | label pos RMSE (Å) | label vel RMSE (Å/fs) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| seed1 B | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.2256e-4 | 1.5046e-4 |
| seed1 B | D | prop/cur | 1.032e-5 | 5.287e-6 | 1.009e-4 | 1.039e-3 | 3.500e-5 | 4.2267e-4 | 1.5020e-4 |
| seed1 B | E | cur/prop | 7.026e-7 | 2.383e-7 | 4.215e-6 | 0.0 | 6.084e-6 | 4.2255e-4 | 1.5045e-4 |
| seed1 B | B | prop/prop | 1.034e-5 | 5.292e-6 | 9.992e-5 | 1.039e-3 | 3.552e-5 | 4.2266e-4 | 1.5019e-4 |
| seed1 C | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.1828e-4 | 1.4915e-4 |
| seed1 C | D | prop/cur | 1.150e-5 | 5.698e-6 | 8.443e-5 | 1.498e-3 | 4.273e-5 | 4.1868e-4 | 1.4910e-4 |
| seed1 C | E | cur/prop | 4.801e-7 | 1.608e-7 | 2.574e-6 | 0.0 | 4.517e-6 | 4.1829e-4 | 1.4915e-4 |
| seed1 C | B | prop/prop | 1.150e-5 | 5.699e-6 | 8.406e-5 | 1.498e-3 | 4.297e-5 | 4.1868e-4 | 1.4909e-4 |
| seed2 B | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.1744e-4 | 1.4728e-4 |
| seed2 B | D | prop/cur | 4.136e-6 | 1.888e-6 | 3.627e-5 | 5.588e-4 | 3.485e-5 | 4.1743e-4 | 1.4723e-4 |
| seed2 B | E | cur/prop | 1.230e-6 | 5.088e-7 | 7.546e-6 | 0.0 | 1.086e-5 | 4.1745e-4 | 1.4727e-4 |
| seed2 B | B | prop/prop | 4.320e-6 | 1.955e-6 | 3.955e-5 | 5.588e-4 | 3.652e-5 | 4.1744e-4 | 1.4722e-4 |
| seed2 C | C | cur/cur | 0 | 0 | 0 | 0 | 0 | 4.2951e-4 | 1.5137e-4 |
| seed2 C | D | prop/cur | 4.378e-6 | 1.684e-6 | 4.956e-5 | 8.260e-4 | 3.046e-5 | 4.2949e-4 | 1.5138e-4 |
| seed2 C | E | cur/prop | 2.258e-7 | 7.068e-8 | 1.296e-6 | 0.0 | 1.422e-6 | 4.2951e-4 | 1.5137e-4 |
| seed2 C | B | prop/prop | 4.384e-6 | 1.686e-6 | 4.938e-5 | 8.260e-4 | 3.050e-5 | 4.2949e-4 | 1.5138e-4 |

Observations:
- Across all four checkpoints, D (proposed position) has much larger single-step displacement effect than E (proposed velocity): mean Δdisp RMS `7.58e-6 Å` (D) vs `6.60e-7 Å` (E), and mean Δvel `3.64e-6 Å/fs` vs `2.45e-7 Å/fs`; B is almost identical to D (`7.64e-6 Å` / `3.66e-6 Å/fs`), indicating the frozen-B checkpoint's refinement is dominated by the proposed-position phase/coefficient change with little additional velocity contribution.
- Collective scalar residual change is nonzero only for D/B (position source); E changes only vector features (mean Δcolvector `5.72e-6`, D `3.58e-5`, B `3.64e-5`). Because scalar coefficients depend on scalar features and not on velocity aggregation, `Δcollective scalar RMS` is exactly 0 for E across all four checkpoints.
- Single-step label RMSE changes are tiny (≤ ~4e-8 Å position, ≤ ~1.4e-8 Å/fs velocity in table; compare test RMSE ~4e-4 Å / 1.5e-4 Å/fs), so frozen-weight single-step accuracy is not a sensitive mechanism discriminator; this motivates short rollouts and matched D/E training.
- Per-k diagnostics (`frozen_intervention_per_k.json`): D and B produce identical phase and scalar coefficient changes relative to C (phase |Δ| mean ~0.03215–0.03217 rad, max 0.04272–0.04274 across 32 modes; scalar coefficient RMS change ~0.0054–0.0079; vector coefficient RMS change ~0.00135–0.00141). E has exactly zero phase and scalar coefficient change, with vector coefficient change ~0.00016–0.00029. B's vector coefficient change is ~D+E additive to first order (e.g. seed1_B D 0.001395 + E 0.000222 vs B 0.001413). The phase change from proposed positions is ~6–20× larger than the E velocity effect on scalar coefficients? (scalar zero for E; on vector coefficients D change ~4.5–6× E change).
- The proposed endpoints themselves are identical across C/D/E/B (proposal/refinement local branch unchanged), confirming the intervention is confined to collective conditioning.

### 2.2 Short rollouts (20 ps, two initial states)

Protocol: same frozen rounded-6-com-v1 Water protocol, 20 ps = 4000 steps, VAL frames 0 and 600, all four variants C/D/E/B on both seed 1/2 B/C checkpoints (32 planned runs; `results/round11/mechanism/rollouts/`, `code/round11_short_rollouts.sh`). All **32/32 runs completed** (`COMPLETED` markers, 8 groups × 4 variants) and were analyzed by `code/round11_analyze_short_rollouts.py` (20 ps production start at 4 ps, 0.1 ps sampling, same topology criterion; 20 ps is far shorter than 100 ps formal diffusion blocks so no diffusion coefficient is claimed). Outputs: `results/round11/mechanism/short_rollout_analysis.json`, `short_rollout_summary.csv` (32 rows).

Summary over all 32 completed runs (8 groups; per-variant means; values are descriptive across groups, not independent training replicates):

| Variant (source) | Completed runs | T mean (K) | KE internal mean (eV) | KE total mean (eV) | Final pos RMS diff vs same-group C (Å) | Final vel RMS diff vs C (Å/fs) | Sustained topology events |
|---|---:|---:|---:|---:|---:|---:|---|
| C (current/current) | 8 | 299.27 | 2.714 | 7.463 | 0 (reference) | 0 | 0 |
| D (proposed/current) | 8 | 299.02 | 2.646 | 7.431 | 2.996 | 0.0184 | 0 |
| E (current/proposed) | 8 | 299.44 | 2.661 | 7.432 | 2.892 | 0.0188 | 0 |
| B (proposed/proposed) | 8 | 299.09 | 2.693 | 7.452 | 2.856 | 0.0187 | 0 |

All 32 completed 20 ps runs are finite and event-free under the frozen topology criterion (max assigned O–H `1.186 Å`, max exchange count 0), with per-group T means within ~0.2–0.5 K and overall variant internal KE means within ~0.07 eV of C; final-state RMS coordinate/velocity differences relative to same-group C grow to ~2.9–3.0 Å / ~0.018 Å/fs by 20 ps due to sensitive divergence of trajectories under tiny single-step interventions (tiny collective residual changes at each step accumulate chaotically; this is a sensitivity observation, not a physical accuracy ranking). The completed 32-run matrix covers both training seeds (seed1/seed2), both frozen B/C source checkpoints, both VAL initial states, and all four C/D/E/B input variants. These 20 ps frozen-weight results are **distribution-shift sensitivity diagnostics only**, not causal evidence about trained-model mechanism advantages; trained D/E factorial results await training + 500 ps rollout completion (no D/E factorial claims in this report).

### 2.3 D/E matched training

Pre-registered configs (created before launch, identical to seed-1/2 B continuation templates except explicit source switches and status):
- `configs/dsrt_round11_water_D_seed20261204_50k.json` (proposed position, current velocity; init seed-1 base `runs/dsrt_official_water_5fs_6A_mass/best.pt`)
- `configs/dsrt_round11_water_E_seed20261204_50k.json` (current position, proposed velocity; same seed-1 base)
- `configs/dsrt_round11_water_D_seed20261214_50k.json` (proposed/current; init seed-2 base `runs/dsrt_independent_water_v1_seed20261214/best.pt`)
- `configs/dsrt_round11_water_E_seed20261214_50k.json` (current/proposed; same seed-2 base)

Every config has `seed` inherited from its base (`20261204` / `20261214`), `collective_context="spectral_future"`, `lr=1e-4`, 50000 updates/80 epochs, warmup 2000, mass-weighted endpoint loss, batch 8, FP32, identical cache/splits/selection (`best.pt` by official VAL endpoint selection). Initialization log lines confirm `initialized_from_checkpoint` correct base path with `missing_collective_keys=18` (expected new collective module) for all four. Training launched 2026-12-18 ~15:49; D/E seed-2 initial parallel placement on shared GPU5 hit CUDA OOM and was cleanly restarted on separate GPUs (anomaly R11-04); at snapshot time all four runs are **running** (epoch ~31–35/80), no `test_metrics.json` yet, no 500 ps rollouts started yet. The 8 × 500 ps evaluation rollouts are queued via `code/round11_watch_de_rollouts.sh` (`results/round11/mechanism/rollouts/500ps/<model>_val<frame>_500ps`) and will be analyzed by the same scripts as B/C; **D4 factorial results are not yet available and must not be claimed.** C/D/E/B B/C existing assets from seed1/2 500 ps (12 trajectories per seed? 6 each: B/C × val0/600 × 2 seeds) provide the frozen B/C columns once D/E complete.

## 3. Planned D4 factorial definitions (for completion, not results)

For each seed and initial state, with X ∈ {C,D,E,B} and a physical metric M:
- Position effect: `[(M_D − M_C) + (M_B − M_E)] / 2`
- Velocity effect: `[(M_E − M_C) + (M_B − M_D)] / 2`
- Interaction: `M_B − M_D − M_E + M_C`

These are evaluated on signed D error, absolute D error, translational/rotational/internal KE deviations, RDF RMSE, collective density correlation error, longitudinal/transverse current correlation errors, and endpoint error; common 500 ps windows, all paired runs, no exclusion of event trajectories (events analyzed separately). With only two training seeds, these factorial contrasts are descriptive paired summaries, not significance-tested population claims.

## 4. Deliverables / paths

- Code & tests: `code/round11_mechanism_single_step.py`, `code/test_round11_interventions.py`, `code/round11_short_rollouts.sh`, `code/round11_analyze_short_rollouts.py`, `code/run_round11_train_mech.sh`, `code/round11_watch_de_rollouts.sh`, `code/round11_analyze_water_rollout.sh`.
- Core backwards-compatible edits: `/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/{spectral_collective.py,relational_transition.py}` and `code/run_dsrt_rollout.py`; synchronized `code/spectral_collective.py`.
- Results: `results/round11/mechanism/frozen_intervention_single_step.{json,csv}`, `frozen_intervention_per_k.json`, `results/round11/mechanism/short_rollout_summary.csv` (when available), `results/round11/mechanism/rollouts/`, `results/round11/plot_data/mechanism_*`.
- Logs: `logs/round11_mech_*`, `logs/round11_short_*`, `logs/round11_de_*`.
