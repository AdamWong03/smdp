# ROUND10_REPORT

Round 10 (2026-12-16/17): NMI core evidence strengthening and final spectral
operator decision. Frozen checkpoints, architecture, training objective and
hyperparameters are unchanged; no new large-scale method search.

## 1. Priority: 1536-atom Water supercell matched 500 ps

`ROUND10_WATER_SUPER_500PS.md/.json`; same independently equilibrated initial
state (`size_generalization/water_super_initial.extxyz`), Water
`round6-com-v1` protocol (5 fs, 50 fs CSVR, linear every step, angular every
100), seed 42, frozen A/B checkpoints. Reference is the length-matched
1536-atom Reference MD (500 ps), not 192-atom diffusion.

| config | T (K) | O–O/O–H/H–H RDF RMSE | KE trans/rot/int (eV) | block D ± std (Å²/ps) | H events | bond / angle |
|---|---:|---|---:|---|---:|---|
| Reference MD | 300.2 ± 6.2 | 0.0109/0.0066/0.0065 | 19.91/19.88/19.63 | 0.2259 ± 0.0164 | none | 1.031 Å / 107.7° |
| A | 420.5 ± 61.9 | 0.578/0.266/0.723 | 55.80/14.44/13.64 | 4.666 ± 1.620 | first 43.0 ps (max 1019) | 9.37 Å / 91.7° |
| orig_B | 316.2 ± 40.0 | 0.091/0.059/0.106 | 26.28/20.10/16.07 | 1.018 ± 1.357 | first 408.8 ps (max 832) | 2.04 Å / 106.7° |
| fixed_B | 300.1 ± 6.4 | 0.033/0.021/0.107 | 20.77/20.13/18.43 | 0.284 ± 0.020 | none | 1.034 Å / 109.2° |

- **A** (no spectral module) and **orig_B** (relative cutoff) both undergo
  catastrophic structural collapse/overlap within 500 ps (first sustained
  events 43.0 ps and 408.8 ps; bond lengths 9.37 Å and 2.04 Å; translational
  overheating).
- **fixed_B** remains stable for the full 500 ps with no topology events;
  kinetic partition `20.77/20.13/18.43 eV` is much closer to reference
  `19.91/19.88/19.63` than orig_B `26.28/20.10/16.07`; block D is
  `0.284 ± 0.020` vs Reference `0.226 ± 0.016` (26% high); H–H RDF RMSE
  `0.107` and internal KE `1.20 eV` low remain residual deviations.
- Shared-k collective dynamics at 500 ps (10 equal 50 ps windows): fixed_B
  F RMSE `0.036` vs orig_B `0.083`/A `0.104`; CL `0.014` vs `0.017/0.046`;
  CT `0.011` vs `0.039/0.102`; spectrum RMSE `0.005` vs `0.008/0.009`;
  fixed_B lower than orig_B/A in all four reciprocal shells. Reference
  same-length 50 ps-window natural F std is `0.027` (fixed_B ~1.3× vs ~3.1×
  orig_B / ~3.8× A).
- Modes/cost: 32→256 (8×); fixed_B forward benchmark 77.5 ms vs orig_B
  97.3 ms (shared-GPU noisy), peak ~1.12 GB unchanged; full-step log timing
  0.108 s vs 0.120/0.141 s (noisy). Theoretical Fourier work O(NK)/O(NKC),
  not linear because K grows with cell volume at fixed cutoff.
- **Extension (running, not complete):** fixed_B 2.5 ns supercell and a
  second independent initial state (Reference MD frame 250 ps, 500 ps
  fixed_B) were launched after confirming the 500 ps benefit; they are not
  claimed as completed results in this report.

## 2. Collective dynamics mechanism analysis

`ROUND10_COLLECTIVE_DYNAMICS.md/.json`; `analyze_collective_dynamics_v2.py`.
Definitions: connected density correlation
`F_conn(k,τ)=Re<δρ_k(t+τ)δρ_k*(t)>/<|δρ_k|²>`, δρ=ρ-<ρ>;
longitudinal/transverse normalized velocity currents `CL/CT`; static connected
structure factor and coherent background fraction; Hann-windowed density
spectrum; all symmetry-related directions per shell.

- Water supercell 500 ps reproduces and strengthens the 50 ps ordering across
  all four shells, all selected lags (0.1–2 ps), velocity components,
  density spectra, and 10 equal 50 ps time windows; fixed_B residual is only
  ~1.3× the natural Reference-MD window fluctuation.
- Water primitive 500 ps windows: original B tracks primitive Reference MD
  (F RMSE 0.019); A slow (0.116); independent B slow at both VAL0/VAL600
  (0.089 each); independent C much slower (0.233), consistent with their
  diffusion/kinetic-partition differences across independent trajectories and
  initial states.
- Quartz: anisotropic reciprocal shells (multiplicities 2/4) reported
  individually; connected density correlations subtract static background
  (background fraction shell-dependent, up to ~0.20 for one fixed_B shell);
  supercell model vs 200 ps Reference MD F RMSE 0.30–0.35 with 2 model / 4
  reference windows. No claim that spectral features are phonon modes.

## 3. Water training-seed sensitivity

`ROUND10_TRAINING_SEED_REPORT.md/.json`. Original and independent B both
converge to nearly identical official-VAL minima (epoch 76 loss 9.57e-5;
epoch 79 loss 9.20e-5). Preselected stages epoch20/40/60/best/last evaluated
on official VAL single-step and matched 50 ps NVT (VAL0).

- Late-stage single-step VAL: independent best slightly lower position/velocity
  RMSE (`4.24e-4/1.49e-4` vs `4.29e-4/1.52e-4 Å, Å/fs`) and mass-weighted loss
  (`7.41e-5` vs `7.80e-5`); original higher refinement gain
  (`0.767/0.773` vs `0.737/0.755`) and ~2.5× larger spectral relative residual
  (`0.0183` vs `0.0072`).
- Molecular mode errors at best: translation ~`2.3–2.5e-5`, rotation
  ~`1.11–1.13e-4`, internal ~`9.5e-5` Å/fs; one-step kinetic biases per mode
  are tiny (<0.003 eV), inconsistent with explaining the ~0.2–0.3 eV long-time
  internal-KE difference.
- Matched 50 ps NVT: epoch20 not converged (original collapses; independent
  anomalous high D/translation KE); later stages converge. Best original
  block D `0.194 ± 0.045`, O–O RDF `0.023`, internal KE `2.55 eV`;
  independent best `0.135 ± 0.088`, O–O RDF `0.072`, internal KE `2.76 eV`;
  direction matches 2.5 ns seed difference though 50 ps errors are large.
  Molecular-COM VACF integrals are `0.023–0.030 ps` at late stages.
- Correlations across stages are descriptive (2 seeds × stages): single-step
  internal KE bias vs NVT internal KE r≈+0.82 all stages but +0.19 late;
  endpoint-error/transport correlations weak/noisy. Long-time partition
  discrepancy emerges dynamically, not as a static one-step bias.
  No checkpoint was selected using TEST or formal long runs; no production
  checkpoint changed.

## 4. Local dynamic relation ablation audit

`ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md`. Historical Full vs Current-Only
is strictly parameter-matched (2,357,616), same data/seed/budget (250k)/loss/
selection; config diff only `relation_conditioning`. It is reused as the local
relation-design ablation; final A/B/C all inherit predicted-future local
conditioning and isolate only the spectral module. No new architecture/loss
or new training branch was introduced. Full/Current-Only results: endpoint
`4.506e-4/1.602e-4` vs `4.724e-4/1.768e-4`; refinement gain `77.0/77.0%` vs
`74.4/71.8%`; 0.5 ns val600 block D `0.145` vs `0.107±0.018`, O–O RDF
`0.033` vs `0.054`. A 50k-continuation current-only sibling is the minimal
extension if continuation-level ablation is later required.

## 5. Quartz final corrections

`ROUND10_QUARTZ_FINAL.md`. C has lower Si–O RDF error than B in all four
15 ns pairings; B/C trade off rotation/internal-MSD; independent B lower mean
internal MSD than C is not evidence of closer Reference MD; all original and
independent B/C keep crystal nearest-neighbor structure (persistence 1.000).
Official TEST snapshot RDF and candidate PPPM-BKS MD controls remain distinct;
the truncated-Coulomb ambiguity is retained without fitting a potential to
the RDF.

## 6. Formal statistics and efficiency

- Matched Water B/C VAL300/VAL900 2.5 ns controls (`round6-com-v1`, seed 42)
  are running/partial; they are not mixed into completed VAL0/VAL600
  statistics. Initial-state controls are distinguished from training seeds,
  thermostat seeds, and within-trajectory time blocks.
- `ROUND10_EFFICIENCY.md`: fixed operator mode counts Water 32→256, Quartz
  18→142; explicit cutoff/K_train/units; no parameter increase; O(NK)/O(NKC)
  theoretical cost and measured forward/full-step timings; no claim of linear
  scaling from constant parameters or two sizes.

## 7. Final RQ answers and recommendation

- **RQ1 (endpoint vs long-time): supported.** Nearly identical single-step
  VAL/TEST accuracy and validation loss coexist with large long-time
  diffusion/kinetic-partition/stability differences (training seeds, A/B/C,
  supercell collapse).
- **RQ2 (local and collective relations): supported with bounds.** Local
  predicted-future conditioning contributes refinement and long-time physical
  fidelity (matched Full vs Current-Only); spectral collective context
  B vs A strongly improves long-time physics; collective density/velocity
  correlations reproduce the mechanism ordering fixed_B < orig_B/A vs
  Reference MD.
- **RQ3 (value of future conditioning): nuanced.** Local predicted-future
  conditioning is supported. Spectral future vs spectral-current B/C is
  state/seed-dependent (Quartz C lower Si–O RDF in all four 15 ns pairings,
  tradeoffs elsewhere; Water C long-time failures). Do not claim uniform
  spectral-future advantage.
- **RQ4 (scale-consistent operator): fixed_B clearly outperforms relative
  cutoff in the 1536-atom Water supercell 500 ps test.** Both A and orig_B
  collapse; fixed_B stays physically stable with much better collective
  dynamics, no new parameters and comparable memory; residual D/internal-KE
  deviations remain and 2.5 ns extension is running. **Recommendation:** adopt
  the training-cell-defined fixed physical wavevector cutoff + K_train
  normalization as the final spectral operator definition, while reporting
  the bounded 500 ps evidence and residual quantitative gaps; do not claim
  general long-time size transfer beyond tested conditions.
