# ROUND11_OFFICIAL_TRAJCAST_COMPARISON

Snapshot time: **2026-12-18 ~18:02 CST**. The Round-11 matched-protocol Official TrajCast runs are **running**, not complete at snapshot time; no matched-protocol scientific trajectory result is claimed below. Existing native-protocol results and endpoint/implementation audits are complete and reported separately.

## 1. Official assets, provenance and implementation contract

- Reference: Thiemann et al., *Force-free molecular dynamics through autoregressive equivariant networks*, Nature Machine Intelligence 2026, DOI `10.1038/s42256-026-01227-7`.
- Published Water checkpoint wrapper: `/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt`, SHA-256 `a7f189542d655b7675ebc74bfce11b4e36772e68b448fae4ba5a3f1eb15a62ea`; matches Hugging Face `ibm-research/trajcast.models-arxiv2025` `state_dict_e3nn.pt` elementwise per prior provenance audit. No retraining of TrajCast was performed.
- Official Water VAL initial file: `/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz`, SHA-256 `7eb6a3277d0f8895d9aa965ce7a55b97692c60c31a8bee83494217676d03890d`; frames 0 and 600, stored velocities (positions and velocities arrays, not Gaussian re-draw).
- Both Official and DSRT rollouts use the pinned official `trajcast.model.forecast.Forecast` engine (`upstream/trajcast-c52f107`), units `real` (positions Å, velocities Å/fs, timestep fs), 5 fs horizon, same 192-atom cubic cell `12.4172 Å`, 6 Å graph cutoff, masses in amu, CSVR `Tdamp=50 fs`, target 300 K, `extra_dof=6` (3N−6=570 DOF), same stored initial velocities.
- Model contract: target semantics `displacements = q(t+h) − q(t)` and `update_velocities = absolute v(t+h)`; DSRT adapter writes normalized target vector for Forecast compatibility, while the DSRT model itself outputs physical displacement/velocity. No silent unit changes.
- Precision caveat: Official native inference uses **FP64** (`torch.set_default_dtype(torch.float64)`), DSRT native uses **FP32**. This is reported as a system/precision difference; we do not claim exact matched hardware numerics.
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

- Published endpoint metrics (`results/endpoint_metrics_published.json`, official Water TEST 1000 samples, checkpoint wrapper above): position RMSE `1.003316e-4 Å`, position MAE `6.9868e-5 Å`, velocity RMSE `5.044469e-5 Å/fs`, velocity MAE `3.4564e-5 Å/fs`; mass-weighted normalized position/velocity MSE `2.8745e-6 / 1.3760e-5`; motion KE MAE translation/rotation/internal/total `0.001818 / 0.001366 / 0.001337 / 0.002708 eV`. These reproduce the published endpoint sanity numbers without tuning.
- Matched-protocol implementation smoke test (`/tmp/offtest`, 2026-12-18, 5 steps, `--zero-linear-every 1 --zero-angular-every 100`): completed rc=0, protocol JSON recorded `zero_momentum="mixed: linear every 1, angular every 100"`, initial temperature `289.121 K` (frame 0), initial COM speed `4.1895e-9 Å/fs` matching the historical native run. No inference hyperparameters were tuned.
- Historical native 500 ps trajectory (`results/long_published_val0_500ps/analysis_v2.json`, frame 0, 100001 frames / 500 ps, protocol `zero_momentum="every 100, angular only"`):
  - Temperature production mean ± SD: `300.63 ± 17.97 K`.
  - RDF RMSE vs official Water TEST snapshot: O–O `0.02220`, O–H `0.01349`, H–H `0.01218`. Source-MD Figure-4 RDF curve RMSE (from `official_source_comparison.json`): O–O `0.02429`, O–H `0.01170`, H–H `0.02052`.
  - Oxygen MSD fit D (slope/6) from historical analysis: 50–400 ps `0.18960`, 100–400 ps `0.18690`, 200–400 ps `0.18454 Å²/ps`. The historical analysis used **50 ps blocks, fit 10–40 ps, 9 blocks**: block D `0.21110 ± 0.03510 Å²/ps`. That block definition is not the formal 100 ps/10–90 ps block-D definition and its momentum protocol is not matched; it is not placed in a matched block-D comparison column.
  - Round-11 formal reanalysis of this same native trajectory with 100 ps blocks/10–90 ps and unified scripts (`code/round11_reanalyze_native_official.sh` → `results/round11/official_trajcast/native_val0_500ps_reanalysis/analysis_v2.json` and `events.json`; completed): T `300.63 ± 17.97 K`; RDF RMSE `0.02220 / 0.01349 / 0.01218`; MSD fits 50–400 `0.18960`, 100–400 `0.18690`, 200–500 `0.18174 Å²/ps`; **block D (4×100 ps, fit 10–90 ps) `0.20742 ± 0.02596 Å²/ps`** (abs error vs formal 192-atom reference `0.0180`, signed `+0.0180`; individual blocks `0.1651 / 0.2226 / 0.2086 / 0.2333`); KE partition (motion stride 100) `2.4658 / 2.4722 / 2.3997 / 7.3378 eV` (historical analysis with different motion sampling gave `2.4837 / 2.4748 / 2.4015 / 7.3600 eV`; both in same illustrative range vs source snapshot `2.463 / 2.478 / 2.398 / 7.339 eV`); topology events none (`max_exchange_count=0`, max assigned O–H `1.174 Å`); geometry bond `1.0338 Å`, angle `109.14°`. This gives a formally comparable matrix for the **native-protocol** official trajectory, but it is still not matched `round6-com-v1` because native linear momentum removal was not every step; matched rows remain running.
  - VDOS vs source MD curves (`official_source_comparison.json`): spectral overlap H `0.9877`, O `0.9903`; vs TC curves H `0.9933`, O `0.9922`. Historical source-MD Figure-4 MSD short-time fit (1–10 ps) D `0.18448 Å²/ps`; this is external short-time context, not the formal 192-atom block-D reference `0.189463 ± 0.029100`.
  - Historical native artifact lacked `events.json`/`com_coupling.json`; Round-11 reanalysis now provides `events.json` (none) and formal block-D as above. Do not retroactively alter the historical protocol label.

## 4. C3/C4 — Round-11 matched-protocol runs and comparison status

Launched 2026-12-18 ~15:45 (VAL600) and restarted ~15:53 (VAL0) in background via `code/run_round11_official_matched.sh`:
- `results/round11/official_trajcast/traj_published_matched_val0_500ps/` on shared GPU1 (L40S);
- `results/round11/official_trajcast/traj_published_matched_val600_500ps/` on shared GPU4 (L40S).
- Command flags: `--ensemble nvt --steps 100000 --tdamp 50 --temperature 300 --seed 42 --write-every 1 --zero-linear-every 1 --zero-angular-every 100`; same published checkpoint and `val.extxyz` frames 0/600 with stored velocities. Both use the pinned official Forecast engine and matched momentum schedule; protocol metadata verified in smoke test.
- At final snapshot both are **running** under shared-GPU contention: VAL0 ~17% (~3.3 it/s reported at last progress line) and VAL600 ~23% (~3.3 it/s), after earlier slower shared-load intervals (progress logs `logs/round11_official_matched_val{0,600}_500ps.log`). No `COMPLETED` marker, no matched `analysis_v2.json`, and no matched scientific comparison numbers exist yet. `code/round11_postprocess_watcher.sh` will run the same formal analysis suite (`analyze_com_coupling.py`, `analyze_rollout_v2.py`, `detect_water_events.py`, `analyze_vdos_windows.py`) automatically when each trajectory completes; `code/round11_analyze_official_matched.sh` is the manual equivalent.
- Decision on 2.5 ns extension: not launched; only launch if both matched 500 ps trajectories complete cleanly and resources allow. The 2.5 ns decision will not be based on 500 ps performance.

### 4.1 Completed 500 ps DSRT context (not a matched-official claim)

The table below places completed formal DSRT 0.5 ns results next to the formal 192-atom block-D reference (`0.189463 ± 0.029100`) and the official endpoint sanity metrics; the Official matched rows are blank/running until completion. It is **not** a matched Official-vs-DSRT scientific comparison because the only completed official trajectory uses the native angular-only momentum protocol; the Round-11 native reanalysis supplies a common block-D definition for context only and must not be relabeled matched.

| Model/checkpoint | Protocol | VAL | T prod (K) | RDF RMSE O–O/O–H/H–H | D block (Å²/ps) | abs D err vs 0.189463 | KE trans/rot/int/total (eV) | Event | Endpoint TEST pos/vel RMSE |
|---|---|---:|---:|---|---:|---:|---|---|---|
| Official TrajCast pretrained | native (angular-only/100; not matched), historical 50 ps block analysis | 0 | 300.63 ± 17.97 | 0.0222 / 0.0135 / 0.0122 | 0.2111 ± 0.0351 (50 ps blocks, 10–40 ps; not formal) | n/a (incomparable block) | 2.484 / 2.475 / 2.401 / 7.360 | unavailable in historical analysis | 1.0033e-4 / 5.0445e-5 |
| Official TrajCast pretrained | native (angular-only/100; not matched), Round-11 formal reanalysis | 0 | 300.63 ± 17.97 | 0.0222 / 0.0135 / 0.0122 | 0.2074 ± 0.0260 (4×100 ps, 10–90 ps) | 0.0180 | 2.466 / 2.472 / 2.400 / 7.338 | none (max count 0, max assigned O–H 1.174 Å) | 1.0033e-4 / 5.0445e-5 |
| Official TrajCast pretrained | **matched round6-com-v1** | 0 | **running** | **running** | **running** | **running** | **running** | **running** | 1.0033e-4 / 5.0445e-5 |
| Official TrajCast pretrained | **matched round6-com-v1** | 600 | **running** | **running** | **running** | **running** | **running** | **running** | 1.0033e-4 / 5.0445e-5 |
| DSRT seed1 A | formal round6-com-v1 | 0 | 302.15 ± 17.88 | 0.0933 / 0.0539 / 0.0491 | 0.0719 ± 0.0078 | 0.1175 | 2.161 / 2.270 / 2.960 / 7.391 | none | 4.4472e-4 / 1.5799e-4 |
| DSRT seed1 B | formal | 0 | 300.60 ± 17.79 | 0.0151 / 0.0095 / 0.0101 | 0.1781 ± 0.0158 | 0.0114 | 2.420 / 2.439 / 2.490 / 7.349 | none | 4.2592e-4 / 1.5147e-4 |
| DSRT seed1 C | formal | 0 | 298.49 ± 17.69 | 0.0144 / 0.0094 / 0.0086 | 0.2015 ± 0.0305 | 0.0121 | 2.451 / 2.417 / 2.437 / 7.305 | none | 4.2303e-4 / 1.5044e-4 |
| DSRT seed2 B | formal | 0 | 301.79 ± 17.97 | 0.0652 / 0.0368 / 0.0345 | 0.1145 ± 0.0281 | 0.0749 | 2.250 / 2.392 / 2.745 / 7.386 | none | 4.1998e-4 / 1.4811e-4 |
| DSRT seed2 B | formal | 600 | 301.76 ± 17.93 | 0.0555 / 0.0308 / 0.0305 | 0.1161 ± 0.0426 | 0.0733 | 2.254 / 2.425 / 2.717 / 7.397 | none | same checkpoint |
| DSRT seed2 C | formal | 0 | 303.71 ± 18.02 | 0.1736 / 0.0974 / 0.0819 | 0.0310 ± 0.0135 | 0.1585 | 1.894 / 2.353 / 3.193 / 7.440 | none | 4.3203e-4 / 1.5239e-4 |
| Matched reference MD (formal) | corrected 192-atom NVT CSVR 2.5 ns | — | 299.90 ± 17.78 | snapshot reference used for RDF | 0.1895 ± 0.0291 (25×100 ps, 10–90 ps) | — | source snapshot KE 2.463/2.478/2.398/7.339 | — | — |

The existing evidence already shows Official TrajCast has much better single-step endpoint accuracy (~4.2× lower position RMSE, ~3× lower velocity RMSE) and a completed native run with plausible water structure/diffusion, while its protocol differs from our formal protocol and its model is FP64/pretrained. Whether its matched-protocol 500 ps long-time physical accuracy/collective dynamics/cost beats or trails our models must wait for the matched trajectories; **no matched-protocol superiority claim is made now.**

## 5. Efficiency / memory observations relevant to official comparison

From Round-11 model-only benchmark (`results/round11/efficiency/efficiency_benchmark.json`; shared NVIDIA L40S GPU2, 2026-12-18 16:20, concurrent cluster load — shared-load latency, not clean exclusive hardware):

| Model (Water 192 atoms) | Precision | Params | Forward median (ms) | Collective median (ms) | Peak allocated (MB) |
|---|---:|---:|---:|---:|---:|
| Official TrajCast | FP64 native | 2,258,856 | 310.02 | — | 2260 |
| DSRT A | FP32 native | 2,357,616 | 28.80 | — | 160 |
| DSRT original B | FP32 native | 2,365,642 (spectral 8,026) | 50.07 | 14.66 | 160 |
| DSRT original C | FP32 native | 2,365,642 (spectral 8,026) | 88.03 | 25.92 | 160 |

Caveat: the precision difference (FP64 vs FP32) and shared GPU load mean this table is an observed-cost comparison, not an equal-precision speedup proof. End-to-end propagation benchmark (including neighbor rebuild, thermostat, momentum, trajectory I/O to `/dev/shm`) is provided separately via `code/round11_propagation_benchmark.py` when GPU capacity allows; its results go to `results/round11/efficiency/efficiency_propagation.json` and `ROUND11_EFFICIENCY_AND_SCALING.md`. Do not infer speedup multiples solely from parameter counts or propagation interval.

## 6. Status and next actions

- **Completed:** official asset/hash audit; endpoint sanity metrics; code extension for matched momentum with native default preserved; 5-step matched smoke test; historical native 500 ps analysis and source comparison; model-only efficiency benchmark.
- **Running:** matched official × 2 initial states × 500 ps (VAL0 on shared GPU1, VAL600 on shared GPU4); formal native reanalysis for comparable block-D windows; automatic postprocess watcher.
- **Not started / deferred:** matched official 2.5 ns extension (only after both 500 ps complete cleanly; no performance-based selection); no official retraining.
- **Deliverables/paths:** `results/round11/official_trajcast/`, `results/round11/plot_data/official_comparison.csv`, `results/round11/plot_data/endpoint_metrics.csv`, `code/run_official_rollout.py`, `code/run_round11_official_matched.sh`, `code/round11_analyze_official_matched.sh`, `logs/round11_official_matched_*`.
