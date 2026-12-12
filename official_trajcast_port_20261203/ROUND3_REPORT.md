# DSRT-C v2 Round 3 report

Date: 2026-12-12. Starting snapshot: `9a6b802`.
Main model unchanged: DSRT-C v2 Spectrum-Future (B), Water 6 Å and Quartz
4.5 Å frozen checkpoints.

## 1. Water VAL600 instability: timeline and root cause

Full time-resolved diagnostics: `WATER_STABILITY_DIAGNOSTICS_V2.md`.

- Normal through 1.70 ns: T `299–300 K`, max O–H `1.15–1.18 Å`, max H–O–H
  `128–130°`, min O–O `2.40 Å`, abnormal molecules 0, O–O RDF RMSE
  `0.024–0.030`.
- First sustained anomaly at **1803.5 ps** (O–H > 1.3 Å). By 1806 ps two
  hydrogens have exchanged oxygens; by 1820 ps eight; by 1900 ps ten.
- Every H remains ~`1.0 Å` from its **nearest** oxygen; there is no free
  hydrogen. The event is a **spurious hydrogen identity exchange /
  proton-transfer cascade**, not simple bond dissociation.
- Total COM momentum stays below `2.7e-5 amu Å/fs`; COM drift is not the
  cause.
- T and translation KE rise only after the H topology changes; the thermostat
  is not the trigger.
- The proposal displacement norm stays normal (`1.34–1.46`), while the
  refinement correction norm jumps from `0.043` to `0.187` (1806 ps) and
  `0.258` (1820 ps); collective Δs norm rises from `3.7` to `7.7`. The
  corrupted H geometry is amplified in refinement, not in the proposal.
- The event is rare/chaotic. A replay from the same initial state and seed
  diverges at numerical round-off (`9.5e-7 Å` at frame 1, `5.9 Å` by frame
  1000). The legacy trajectory did not save the RNG state.
- Four candidate causes: COM drift (ruled out), thermostat feedback (not the
  trigger), local structural instability (secondary, follows H exchange),
  cumulative propagator distribution shift (supported).

## 2. B0–B3 controlled experiments

Full table: `STABILITY_CONTROLS_V2.md`. All branches start at 1.500 ns
(frame 300,000) of the original VAL600 trajectory, same B checkpoint, seed 43,
5 fs, 800 ps. B0late starts at 1.790 ns for 200 ps.

| run | Tdamp | linear removal | T (K) | D block (Å²/ps) | RDF O–O | VDOS H/O | max O–H | max COM p | α std |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 50 | no | 300.21 | 0.1919 | 0.0160 | 0.989/0.991 | 1.181 | 2.2e-5 | 0.0131 |
| B1a | 100 | no | 300.67 | 0.1829 | 0.0145 | 0.987/0.990 | 1.190 | 2.5e-5 | 0.0094 |
| B1b | 250 | no | 301.80 | 0.1970 | 0.0173 | 0.986/0.990 | 1.192 | 2.1e-5 | 0.0059 |
| B2 | 50 | every 100 | 300.25 | 0.1859 | 0.0160 | 0.988/0.991 | 1.189 | 6.5e-7 | 0.0131 |
| B3 | 100 | every 100 | 300.70 | 0.1905 | 0.0142 | 0.987/0.990 | 1.180 | 7.9e-7 | 0.0093 |
| B0late | 50 | no | 300.84 | — | — | — | 1.169 | 1.8e-5 | 0.0135 |

All controls remained normal for the full branch; none reproduced the event.
Longer damping reduces thermostat noise but does not improve structure and
slightly raises T. Linear-momentum removal suppresses COM momentum by 30–300×
but has no structural effect. Since the original event has negligible COM
momentum, B2/B3 cannot address its cause. No protocol change is a validated
fix.

## 3. Water multi-initial-state long-time results

| state | run | result |
|---|---|---|
| VAL0/seed42 | B 2.5 ns | clean: T `300.55 ± 17.75 K`, KE `2.467/2.453/2.460`, RDF `0.0134/0.0080/0.0090`, D `0.1923/0.1911/0.1820/0.1815` on 1–10/50–400/100–1000/500–2000 ps, block `0.1883 ± 0.0368` |
| VAL600/seed43 | B 0.5 ns | normal: T `300.19`, KE `2.460/2.467/2.444`, RDF `0.0145/0.0089/0.0087`, block D `0.1911 ± 0.0310` |
| VAL600/seed43 | B 2.5 ns | first 1.7 ns D `0.15–0.24`; last 7 × 100 ps blocks `0.40–0.93`; T rises `298.75 → 307.33 K`; full-window RDF `0.0449/0.0198/0.0408`; H identity exchange at 1.803 ns |
| VAL0/VAL600 | 0.5 ns | both within target before transition; VDOS H/O `0.9868/0.9909` and `0.9902/0.9920` |

Water B therefore has one clean 2.5 ns state and one state that undergoes a
rare H-transfer cascade after ~1.7 ns. The model is a development candidate,
not a universal long-time Water propagator.

## 4. Implementation correctness

Full audit: `IMPLEMENTATION_AUDIT_V2.md`.

- Full-model translation, rotation, reflection, permutation, batch isolation,
  interleaved-batch fallback, nonorthogonal Quartz cell, cache repeat,
  old/new numerical consistency and collective gradients pass.
- `max_index=4` is complete: Water 32 modes and Quartz 18 modes are identical
  for max_index 4/5/6.
- Added graph-major batch guard; interleaved batches fall back to per-graph
  evaluation. No production PyG batch is affected.
- Old vs new full model: <`1e-8` (float64); module-level `2.8e-17`.
- Existing checkpoints load strictly; no retraining needed.
- RNG save/load and per-step thermostat diagnostics added. Exact replay is
  blocked by non-bitwise GPU/process determinism, not by a checkpoint issue.

## 5. Quartz A/B/C mechanism ablation

Full table: `QUARTZ_ABC_ABLATION_V2.md`.

- Endpoint: A `2.0755e-3/1.3675e-4`, B `2.0165e-3/1.3032e-4`,
  C `2.0268e-3/1.3111e-4`; B is best by 0.5%/0.6% over C.
- 1 ns, 8 VAL states: A strict stable **3/8** (0/450/900; VAL750 shows a
  62.7° late rotation), B **8/8**, C **8/8**.
- B/C both remove the initial-state instability. Future conditioning is not
  required for 1 ns Quartz stability.
- C has lower 1 ns RDF RMSE than B on most states; B has slightly lower O MSD
  on several states and better endpoint.
- C 15 ns VAL300: T `300.91 ± 19.52 K`, rotation `48.5–56.7°` at 15 ns,
  structure-factor dip to `0.77` at 5 ns, Si/O MSD at 15 ns `1.575/1.617 Å²`.
- C 15 ns VAL600: T `300.82 ± 19.13 K`, rotation `46.5–46.7°`, S `1.03–1.25`,
  Si/O MSD at 15 ns `1.636/1.680 Å²`.
- B remains a slow subdiffusive creep (Si/O `0.131–0.193 / 0.179–0.326 Å²` at
  15 ns). C is stable at 1 ns but **not** at 15 ns; predicted-future
  conditioning is required for the long-time Quartz plateau.

## 6. Remaining problems

- Water H identity exchange/proton transfer at long time. This is the main
  blocker for a paper-level Water claim.
- No potential-energy/total-energy head; exact energy conservation and
  thermostat work cannot be audited for legacy trajectories.
- Rare-event statistics: one seed is not enough to estimate the Water event
  rate; exact trajectories are not bitwise reproducible across processes.
- Quartz C is stable at 1 ns but creeps to ~1.6 Å² MSD and 47–57° rotation at
  15 ns; it is not a long-time replacement.
- Endpoint gap to published TrajCast remains (Quartz ~1.13× position,
  Water ~0.95× as reported in v1/v2).

## 7. Readiness for formal training/paper experiments

**Not ready for a paper-level Water claim.** The B model is ready for a
targeted next-round optimization of H bonding/identity and long-horizon
training. Quartz B is ready for a formal multi-state long-time validation
(8/8 at 1 ns, 2/2 at 15 ns) but still needs a matched published-checkpoint
protocol comparison. Quartz C is rejected for long-time use.

Recommended next round (no architecture search): add an H-bond/topology
consistency term or proton-transfer rejection to the training objective,
train only the affected head(s), and require a 2.5 ns multi-seed Water screen
including VAL0/VAL600 before any paper experiment.
