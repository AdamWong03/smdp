# ROUND11_OFFICIAL_TRAJCAST_COMPARISON

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization). Both Round-11 matched-protocol Official TrajCast runs (VAL0/VAL600, 500 ps) are **complete** (`COMPLETED`: VAL0 2026-12-18 22:13:56 CST; VAL600 23:45:00 CST) and analyzed with the same unified formal scripts as DSRT (analysis_v2 finished 22:24/23:55 CST). Matched Official-vs-DSRT comparison results are reported below with explicit protocol/precision/training-budget caveats. Existing native-protocol results and endpoint/implementation audits are reported separately and never relabeled as matched.

## 1. Official assets, provenance and implementation contract

- Reference: Thiemann et al., *Force-free molecular dynamics through autoregressive equivariant networks*, Nature Machine Intelligence 2026, DOI `10.1038/s42256-026-01227-7`.
- Published Water checkpoint wrapper: `/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt`, SHA-256 `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea`; matches Hugging Face `ibm-research/trajcast.models-arxiv2025` `state_dict_e3nn.pt` elementwise per prior provenance audit. No retraining of TrajCast was performed.
- Official Water VAL initial file: `/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz`, SHA-256 `7eb6a3277d0f8895d9aa965ce7a55b97692c60c31a8bee83494217676d03890d`; frames 0 and 600, stored velocities (positions and velocities arrays, not Gaussian re-draw).
- Both Official and DSRT rollouts use the pinned official `trajcast.model.forecast.Forecast` engine (`upstream/trajcast-c52f107`), units `real` (positions Å, velocities Å/fs, timestep fs), 5 fs horizon, same 192-atom cubic cell `12.4172 Å`, 6 Å graph cutoff, masses in amu, CSVR `Tdamp=50 fs`, target 300 K, `extra_dof=6` (3N−6=570 DOF), same stored initial velocities.
- Model contract: target semantics `displacements = q(t+h) − q(t)` and `update_velocities = absolute v(t+h)`; DSRT adapter writes normalized target vector for Forecast compatibility, while the DSRT model itself outputs physical displacement/velocity. No silent unit changes.
- Precision caveat: Official native inference uses **FP64** (`torch.set_default_dtype(torch.float64)`), DSRT native uses **FP32**. Reported as a system/precision difference; no exact matched hardware numerics claim.
- Training-budget caveat: Official checkpoint is pretrained on the official Water dataset with its own published budget/architecture; our A/B/C checkpoints are trained on the same official 6 Å Water cache with our frozen budget. This is a **pretrained external-checkpoint comparison**, not an equal-training-budget architecture ablation. Endpoint comparison also reported under this caveat.

## 2. C1 — Existing official artifacts audit: native vs matched protocol

The historical 500 ps trajectory `results/long_published_val0_500ps/` (2026-12-05) is an **official native-protocol sanity artifact**, not matched `round6-com-v1`:

- Its `trajectory.protocol.json` records `zero_momentum = "every 100, angular only"`, i.e. linear momentum removal was **not** applied every step, and angular removal only every 100 steps. Existing `code/run_official_rollout.py` before Round 11 also hard-coded official `Forecast` default angular-only-every-100 behavior.
- Formal Water `round6-com-v1` requires linear momentum removal every step and angular every 100 steps. Round 11 added backward-compatible arguments to `code/run_official_rollout.py`:
  - `--zero-linear-every` (default `0` = off, preserving native default),
  - `--zero-angular-every` (default `100`),
  - `_MixedMomentum` wrapper installed only when both linear and angular cadences are requested with different periods (linear `ZeroMomentum({"every":1,"linear":True,"angular":False})` every step; angular `{every:1, linear:False, angular:True}` every `zero_angular_every` steps),
  - metadata records actual `zero_linear_every`/`zero_angular_every` and a descriptive `zero_momentum` string.
- Native historical artifacts are retained unchanged (`results/long_published_val0_500ps/`, `results/endpoint_metrics_published.json`), and are never labeled matched-protocol results.

## 3. C2 — Official endpoint/implementation sanity checks

- Published endpoint metrics (`results/endpoint_metrics_published.json`, official Water TEST 1000 samples, checkpoint wrapper above): position RMSE `1.003316e-4 Å`, position MAE `6.9868e-5 Å`, velocity RMSE `5.044469e-5 Å/fs`, velocity MAE `3.4564e-5 Å/fs`; mass-weighted normalized position/velocity MSE `2.8745e-6 / 1.3760e-5`; motion KE MAE translation/rotation/internal/total `0.001818 / 0.001366 / 0.001337 / 0.002708 eV`. Reproduces published endpoint sanity numbers without tuning.
- Matched-protocol implementation smoke test (`/tmp/offtest`, 2026-12-18, 5 steps, `--zero-linear-every 1 --zero-angular-every 100`): completed rc=0, protocol JSON recorded `zero_momentum="mixed: linear every 1, angular every 100"`, initial temperature `289.121 K` (frame 0), initial COM speed `4.1895e-9 Å/fs` matching the historical native run. No inference hyperparameters were tuned.
- Historical native 500 ps trajectory (`results/long_published_val0_500ps/analysis_v2.json`, frame 0, 100001 frames / 500 ps, protocol `zero_momentum="every 100, angular only"`):
  - Temperature production mean ± SD: `300.630 ± 17.969 K`.
  - RDF RMSE vs official Water TEST snapshot: O–O `0.02220`, O–H `0.01349`, H–H `0.01218`. Source-MD Figure-4 RDF curve RMSE (from `official_source_comparison.json`): O–O `0.02429`, O–H `0.01170`, H–H `0.02052`.
  - Oxygen MSD fit D (slope/6) from historical analysis: 50–400 ps `0.18960`, 100–400 ps `0.18690`, 200–400 ps `0.18454 Å²/ps`. Historical 50 ps block analysis (10–40 ps, 9 blocks): block D `0.21110 ± 0.03510 Å²/ps`; not the formal 100 ps/10–90 ps definition and not matched protocol.
  - Round-11 formal reanalysis of the same native trajectory with 100 ps blocks/10–90 ps and unified scripts (`results/round11/official_trajcast/native_val0_500ps_reanalysis/analysis_v2.json` and `events.json`): T `300.630 ± 17.969 K`; RDF RMSE `0.02220 / 0.01349 / 0.01218`; MSD fits 50–400 `0.18960`, 100–400 `0.18690`, 200–500 `0.18174 Å²/ps`; **block D (4×100 ps, fit 10–90 ps) `0.207424 ± 0.025963 Å²/ps`** (abs error vs formal reference `0.017961`, signed `+0.017961`; individual blocks `0.1651 / 0.2226 / 0.2086 / 0.2333`); KE partition (motion stride 100) `2.4658 / 2.4722 / 2.3997 / 7.3378 eV` (historical different motion sampling gave `2.4837 / 2.4748 / 2.4015 / 7.3600 eV`; both near source snapshot `2.463 / 2.478 / 2.398 / 7.339 eV`); topology events none (`max_exchange_count=0`, max assigned O–H `1.174 Å`); geometry bond `1.0338 Å`, angle `109.14°`. This gives a formally comparable matrix for the **native-protocol** official trajectory, but it is still not matched `round6-com-v1`.
  - VDOS vs source MD curves (`official_source_comparison.json`): spectral overlap H `0.9877`, O `0.9903`; vs TC curves H `0.9933`, O `0.9922`. Historical source-MD Figure-4 MSD short-time fit (1–10 ps) D `0.18448 Å²/ps`; external short-time context only, not the formal 192-atom block-D reference `0.189463 ± 0.029100`.

## 4. C3/C4 — Matched-protocol runs (completed) and comparison

Launched 2026-12-18 ~15:45–15:53 CST via `code/run_round11_official_matched.sh`:
- `results/round11/official_trajcast/traj_published_matched_val0_500ps/` completed 2026-12-18 22:13:56 CST on shared GPU1 (L40S); the initial GPU0 attempt was killed externally (rc=137) at 15:52 CST and cleanly restarted on GPU1 (anomaly R11-08), no trajectory from the killed attempt used.
- `results/round11/official_trajcast/traj_published_matched_val600_500ps/` completed 2026-12-18 23:45:00 CST on shared GPU4 (L40S).
- Command flags: `--ensemble nvt --steps 100000 --tdamp 50 --temperature 300 --seed 42 --write-every 1 --zero-linear-every 1 --zero-angular-every 100`; same published checkpoint, FP64 official Forecast engine and `val.extxyz` frames 0/600 with stored velocities. Protocol metadata records `zero_momentum="mixed: linear every 1, angular every 100"`.
- Both trajectories analyzed by the same formal suite as DSRT (`com_coupling`, `analysis_v2`, `events`, `vdos_windows`; outputs in each run directory and unified rows in `results/round11/official_trajcast/matched_unified_summary.json`, `matched_unified_comparison.csv`, `matched_contrasts.csv`). The unified comparison CSV contains 30 unique 500 ps rows: 4 Official rows (native historical, native formal reanalysis, matched VAL0, matched VAL600) + 18 DSRT A/B/C 500 ps/nested rows + 8 D/E 500 ps rows.

### 4.1 Matched Official 500 ps results

| Row | Protocol | VAL | T_prod (K, mean ± SD) | RDF RMSE O–O / O–H / H–H | D block mean ± SD (Å²/ps) | abs D err vs 0.189463 | signed D err | KE trans/rot/int/total (eV) | Event | VDOS vs MD H/O (4×100 ps windows, 20–420 ps) |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| Official native historical (50 ps block analysis) | native angular-only/100, not matched | 0 | 300.630 ± 17.969 | 0.02220 / 0.01349 / 0.01218 | 0.21110 ± 0.03510 (9×50 ps, 10–40 ps; not formal) | n/a (incomparable block) | n/a | 2.484 / 2.475 / 2.401 / 7.360 | none (historical analysis lacked events file) | unavailable in this estimator |
| Official native formal reanalysis | native angular-only/100, not matched | 0 | 300.630 ± 17.969 | 0.02220 / 0.01349 / 0.01218 | 0.207424 ± 0.025963 (4×100 ps, 10–90 ps) | 0.017961 | +0.017961 | 2.466 / 2.472 / 2.400 / 7.338 | none (max count 0, max O–H 1.174 Å) | unavailable in this estimator |
| **Official matched** | **round6-com-v1 (linear every 1, angular every 100)** | 0 | 300.6285 ± 17.8670 | 0.022339 / 0.012154 / 0.011885 | **0.192410 ± 0.029409** | **0.002947** | +0.002947 | 2.454 / 2.471 / 2.407 / 7.332 | none (max count 0, max O–H 1.1831 Å) | 0.986121 / 0.989143 |
| **Official matched** | **round6-com-v1 (linear every 1, angular every 100)** | 600 | 300.6355 ± 17.8709 | 0.022329 / 0.013078 / 0.012743 | **0.216792 ± 0.013279** | **0.027329** | +0.027329 | 2.438 / 2.478 / 2.407 / 7.323 | none (max count 0, max O–H 1.1875 Å) | 0.989092 / 0.990456 |

Contrasts (`matched_contrasts.csv`):
- Matched VAL0 minus native reanalysis: ΔD `−0.015014 Å²/ps` (abs error 0.002947 vs 0.017961), ΔRDF O–H `−0.001339` (0.012154 vs 0.013493), ΔRDF O–O `+0.000140`, ΔRDF H–H `−0.000297`, ΔT `−0.00165 K`, ΔKE internal `+0.007016 eV`, ΔKE total `−0.005988 eV`. The matched momentum protocol moves the Official trajectory closer to the formal 192-atom reference on block-D and slightly improves O–H/H–H RDF, confirming that native vs matched protocol matters for Official comparison (R11-02).
- Matched VAL600 minus matched VAL0: ΔD `+0.024382 Å²/ps` (0.216792 vs 0.192410; both near reference), ΔRDF O–H `+0.000924`, H–H `+0.000858`, O–O `−0.000010`, ΔT `+0.0070 K`, ΔKE internal `+0.000696 eV`, ΔKE total `−0.008961 eV`, ΔVDOS H `+0.002971`, O `+0.001313`. Both matched initial states are stable, event-free, and structurally plausible; block-D is higher on VAL600 by 0.024 but absolute error remains 0.027 (14.4% of reference).

### 4.2 Unified 500 ps comparison with DSRT (formal `round6-com-v1` rows)

The full 30-row unified table is `results/round11/official_trajcast/matched_unified_comparison.csv` (also copied to `results/round11/plot_data/matched_unified_comparison.csv`). Representative DSRT rows (all 500 ps; seed3 B/C are nested first-500 ps of 2.5 ns runs):

| Model / seed | VAL | T_prod K | RDF RMSE O–O / O–H / H–H | D block ± SD (Å²/ps) | abs D err | KE internal / total (eV) | Event |
|---|---:|---:|---|---:|---:|---|---|
| DSRT seed1 A | 0 / 600 | 302.15 / 302.01 | 0.093/0.054/0.049 ; 0.089/0.052/0.045 | 0.0719±0.0078 ; 0.0777±0.0202 | 0.1175 / 0.1118 | 2.960/7.391 ; 2.931/7.396 | none |
| DSRT seed1 B | 0 / 600 | 300.60 / 300.47 | 0.015/0.010/0.010 ; 0.019/0.012/0.012 | 0.1781±0.0158 ; 0.2015±0.0122 | 0.0114 / 0.0120 | 2.490/7.349 ; 2.443/7.355 | none |
| DSRT seed1 C | 0 / 600 | 298.49 / 307.75 | 0.014/0.009/0.009 ; 0.069/0.043/0.056 | 0.2015±0.0305 ; 0.3446±0.2250 | 0.0121 / 0.1552 | 2.437/7.305 ; 2.342/7.519 | none ; **309.5 ps event** |
| DSRT seed2 A/B/C ranges (0.5 ns, fully in CSV) | 0,600 | 301.76–304.43 | O–O 0.056–0.218 | 0.0142–0.1161 | 0.0733–0.1753 | internal 1.82–3.27 | none |
| DSRT seed3 A | 0 / 600 | 301.23 / 301.11 | 0.101/0.057/0.049 ; 0.084/0.048/0.043 | 0.0769±0.0037 ; 0.0867±0.0105 | 0.1126 / 0.1028 | 2.917/7.372 ; 2.902/7.368 | none |
| DSRT seed3 B nested | 0 / 600 | 301.04 / 301.07 | 0.083/0.048/0.043 ; 0.090/0.052/0.048 | 0.0842±0.0100 ; 0.0708±0.0149 | 0.1053 / 0.1186 | 2.856/7.372 ; 2.887/7.381 | none |
| DSRT seed3 C nested | 0 / 600 | 301.06 / 301.08 | 0.083/0.048/0.043 ; 0.076/0.044/0.043 | 0.0871±0.0097 ; 0.0792±0.0081 | 0.1023 / 0.1102 | 2.876/7.377 ; 2.869/7.361 | none |
| Matched reference MD (formal) | — | 299.90 ± 17.78 | snapshot reference used for RDF | 0.189463 ± 0.029100 (25×100 ps, 10–90 ps) | — | source snapshot KE 2.463/2.478/2.398/7.339 | — |

Interpretation with caveats:
- **Matched Official 500 ps is near-reference on both initial states:** block D `0.1924 ± 0.0294` (VAL0 abs err 0.00295) and `0.2168 ± 0.0133` (VAL600 abs err 0.02733), T ~300.63 K with expected ±17.87 K fluctuations, RDF O–O 0.0223 / O–H 0.0122–0.0131 / H–H 0.0119–0.0127, no topology events, KE partition within ~0.01–0.04 eV of the source snapshot (`2.454/2.471/2.407/7.332` and `2.438/2.478/2.407/7.323` vs `2.463/2.478/2.398/7.339`), VDOS overlaps `0.986–0.989` (H) / `0.989–0.990` (O).
- **Compared with DSRT in this frozen project:** Official matched abs D error is smaller than all seed2/seed3 DSRT models (0.073–0.175) and comparable to or better than the best seed1 B/C normal-state runs (seed1 B/C abs error 0.011–0.012; seed1 C VAL600 0.5 ns event row excluded as normal baseline). Official RDF O–O error 0.022 is slightly higher than seed1 B/C 500 ps (0.014–0.019) but much lower than seed2/seed3 A/B/C (0.055–0.218). Official endpoint RMSE (`1.0033e-4 Å / 5.0445e-5 Å/fs`) is ~4× lower position and ~3× lower velocity than DSRT checkpoints (`4.19–4.70e-4 Å / 1.48–1.68e-4 Å/fs`). Official single-step advantage was already known; what the matched runs add is that its long-time 500 ps transport/structure/KE/VDOS are also reference-like and stable on both initial states.
- **Caveats:** Official is a pretrained external checkpoint (FP64, different/unspecified training budget, published architecture) vs DSRT local-budget FP32 models; only 2 initial states × 500 ps on one deterministic seed (42) are tested; DSRT seed1/2/3 heterogeneity and seed3 all-model low-D failure show that model/seed/budget factors are confounded in this external comparison; no matched 2.5 ns extension was run. Therefore this is a matched-protocol **reference comparison at 500 ps**, not an equal-budget architecture ablation, not a universal long-horizon superiority proof, and not a claim that Official satisfies our project's collective-mechanism criteria beyond the reported metrics.

## 5. Efficiency / memory observations relevant to official comparison

From Round-11 model-only benchmark (`results/round11/efficiency/efficiency_benchmark.json`; shared NVIDIA L40S GPU2, 2026-12-18 16:20, concurrent cluster load — shared-load latency, not clean exclusive hardware):

| Model (Water 192 atoms) | Precision | Params | Forward median (ms) | Collective median (ms) | Peak allocated (MB) |
|---|---:|---:|---:|---:|---:|
| Official TrajCast | FP64 native | 2,258,856 | 310.02 | — | 2260 |
| DSRT A | FP32 native | 2,357,616 | 28.80 | — | 160 |
| DSRT original B | FP32 native | 2,365,642 (spectral 8,026) | 50.07 | 14.66 | 160 |
| DSRT original C | FP32 native | 2,365,642 (spectral 8,026) | 88.03 | 25.92 | 160 |

Caveat: precision difference (FP64 vs FP32) and shared GPU load mean this table is an observed-cost comparison, not an equal-precision speedup proof. End-to-end 20-step propagation benchmark is completed in `results/round11/efficiency/efficiency_propagation.json` and discussed in `ROUND11_EFFICIENCY_AND_SCALING.md` (Official ~450 ms/step shared-load observed vs DSRT A ~150 / orig_B ~100 / orig_C ~150 ms/step, quantized/shared-load caveat). Do not infer speedup multiples solely from parameter counts or propagation interval.

## 6. Status and remaining actions

- **Completed:** official asset/hash audit; endpoint sanity metrics; code extension for matched momentum with native default preserved; 5-step matched smoke test; historical native 500 ps analysis and source comparison; formal native reanalysis; matched VAL0/VAL600 500 ps rollouts + unified analysis (matched/com_coupling/events/vdos_windows) + unified comparison/contrast tables; model-only and 20-step propagation efficiency benchmarks; postprocess watcher stopped after all outputs verified.
- **Not launched / deferred:** matched Official 2.5 ns extension (no MATCHED 2.5 ns evidence; no performance-based selection or new long run launched); no official retraining.
- **Anomalies:** R11-02 native official protocol not matched; R11-08 initial matched VAL0 GPU0 launch killed rc=137 and cleanly restarted on GPU1; both documented in `results/round11/anomaly_register.csv`.
- **Deliverables/paths:** `results/round11/official_trajcast/` (`traj_published_matched_val{0,600}_500ps/`, `native_val0_500ps_reanalysis/`, `matched_unified_summary.json`, `matched_unified_comparison.csv`, `matched_contrasts.csv`), `results/round11/plot_data/official_comparison.csv`, `endpoint_metrics.csv`, `matched_unified_comparison.csv`, `code/run_official_rollout.py`, `code/run_round11_official_matched.sh`, `code/round11_analyze_official_matched.sh`, `code/round11_completion_analysis.py`, `logs/round11_official_matched_*`.
