# Project status — 2026-12-08

## Complete

- Frozen primary candidate: 6 Å mass-weighted Lightweight DSRT,
  `runs/dsrt_official_water_5fs_6A_mass/best.pt`, 2,357,616 trainable
  parameters, selected epoch 400 / 250,000 updates, 14.53 GPU h.
- Endpoint TEST (single frozen read): pos RMSE `4.5063e-4 Å`, vel RMSE
  `1.6022e-4 Å/fs`; corrected all-molecule COM d/v RMSE `7.092e-5 Å` /
  `2.679e-5 Å/fs` (2.65×/2.32× published); motion total-KE RMSE `0.007886 eV`.
- 2.5 ns NVT on VAL frame 0 complete and stable; corrected 3D D 1–10 ps
  `0.1327`, 50–400 ps `0.1357`, 100 ps block `0.1285 ± 0.0189 Å²/ps`.
- Second independent 2.5 ns NVT on VAL frame 600/seed 43 complete and stable:
  T `300.22 ± 17.74 K`, O–O RDF RMSE `0.0402`, D 1–10 ps `0.1305`,
  50–400 ps `0.1386`, block `0.1278 ± 0.0233 Å²/ps`.
- Diffusion discrepancy closed: corrected 3D published-checkpoint D is
  `0.203` (main protocol) and `0.240–0.247` (paper-matched A/B), bracketing the
  source MD/TC range.
- Paper-matched 100 ps control of the frozen DSRT: D `0.1379`; protocol does
  not remove the under-diffusion.
- Current-Only control complete: TEST pos `4.7236e-4 Å`, vel
  `1.7678e-4 Å/fs` (5–10% worse than Full); long-time O–O RDF ~55–66% worse,
  D ~30–41% lower, internal-mode error ~13% higher. The control proposal is
  slightly better, so the future relation acts in refinement and long-time
  physics.
- Full proposal→final refinement gain: ~77% position and velocity.
- Official Quartz 30 fs Full training complete: TEST pos `2.1224e-3 Å`,
  vel `1.4021e-4 Å/fs`; published `1.7907e-3` / `1.4471e-4` (1.19× position,
  0.97× velocity).
- Corrected code, endpoint metrics, Quartz data/config/cache/reference RDF,
  and research records pushed to GitHub at `f4a3f39`.

- Quartz 15 ns NVT at 30 fs timestep / 75 fs Tdamp is stable for **VAL frame 0**:
  T `300.20 ± 19.55 K`, MSD plateau `~0.045 Å²`, tetrahedral rotation
  `7–13°`, structure factor `0.99–1.17`. But the second initial state
  (VAL frame 600/seed 43, same 75 fs) fails within ~0.3 ns (MSD 425 Å²,
  tetrahedral rotation ~86° by 5 ns), and also fails with stored equilibrated
  velocities. A 1 ns screen shows VAL300 also fails at ~0.2 ns, while VAL900
  is stable through 1 ns (15 ns extension running). Quartz stability is
  therefore both damping- and initial-state-sensitive; 2/4 tested states fail
  early at 75 fs. See `QUARTZ_RESULTS.md`.

## In progress

- VAL900 15 ns extension at 75 fs (stable through 1 ns so far).
- Quartz initial-state robustness mechanism and a larger screen.
- DSRT-C collective-context training/evaluation.
- Larger-system scaling and multi-horizon efficiency.

## Claim boundary

- The 6 Å mass model is a genuine long-time-stable DSRT variant, not a
  reference-accurate replacement for published TrajCast.
- Remaining limitations: 4.5×/3.2× endpoint gap, persistent ~0.25 eV
  internal-mode/equipartition offset, and ~30–40% under-diffusion.
- The 2.5 ns run is one initial state; val600 0.5 ns is the independent second
  state. A full 2.5 ns independent-state replication is still needed for a
  paper claim.
- TEST exposure: published and 4.5 Å earlier; 6 Å unweighted earlier; 6 Å mass
  once after VAL selection; Current-Only will read TEST once after VAL
  selection. No TEST-guided tuning.

## DSRT-C v2 update (2026-12-11)

DSRT-C v2 adds a periodic spectral collective-context module between the
proposal and refinement stages while preserving the frozen local backbone and
the predicted-future local relation. Matched 50k A/B runs show B
(`spectral_future`) improves endpoint over A (`off`) by 4.2%/4.1% on Water and
2.8%/4.7% on Quartz. At 100 ps/0.5 ns, B restores near-reference Water kinetic
partition, RDF and diffusion, where A degrades them. Quartz B is stable on
8/8 VAL states in the 1 ns screen (30 fs timestep, 75 fs Tdamp); A is stable on 4/8.

Efficiency after optimization is +4.4% per Water MD step and +8.2% per Quartz
MD step, inside the <10% target. Full details, configs and tests are in
`METHOD_V2.md`, `IMPLEMENTATION_V2.md`, `INVARIANCE_TESTS_V2.md`,
`WATER_RESULTS_V2.md`, `QUARTZ_RESULTS_V2.md`, `EFFICIENCY_V2.md` and
`RESEARCH_STATUS_V2.md`.

## Round 3 update (2026-12-12)

Water VAL600 late transition diagnosed as a hydrogen identity/proton-transfer
cascade at ~1.803 ns: H atoms remain bound to the nearest O but exchange
oxygens, followed by refinement/collective amplification. COM drift and
thermostat feedback are not the trigger. B0–B3 controlled branches from 1.5 ns
all remained normal for 800 ps and preserved D/RDF/VDOS; longer damping and
linear-momentum removal do not fix the propagator failure.

Full-model correctness tests pass (equivariance, batch, cache, old/new,
gradients, max_index completeness). Quartz A/B/C at 1 ns: A 3/8 strict,
B 8/8, C 8/8. C 15 ns on VAL300/600 is running. Details:
`ROUND3_REPORT.md`, `WATER_STABILITY_DIAGNOSTICS_V2.md`,
`STABILITY_CONTROLS_V2.md`, `IMPLEMENTATION_AUDIT_V2.md`,
`QUARTZ_ABC_ABLATION_V2.md`.

## Round 4 update (2026-12-13)

Local relative-motion loss implemented and validated (PBC, λ=0, gradients).
D0/D1 20k matched training from B: D1 improves endpoint position and local
O–H bond error, but both D0/D1 lose the B transport/kinetic basin in the
0.5 ns VAL0/VAL600 screen. Neither passed; no 2.5 ns D0/D1 expansion was
launched. B remains the Water long-time reference. Quartz B VAL0/VAL900 15 ns
extension is running. Details: `ROUND4_REPORT.md`,
`RELATIVE_MOTION_LOSS_V2.md`, `WATER_D0_D1_RESULTS_V2.md`,
`WATER_LOCAL_TRANSITION_V2.md`, `PROTOCOL_AUDIT_V2.md`.
