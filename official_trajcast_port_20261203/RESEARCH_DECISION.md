# Research decision — official TrajCast Water port

Status: historical 4.5 Å decision; superseded by the Round 2 and 2026-12-08
updates below. Current status and the frozen 6 Å mass candidate are summarized
in `STATUS.md` and `ROUND2_RESULTS.md`. The original decision rule was fixed
before the TEST read; its result is recorded below.

## Pre-registered comparison

Primary baseline: published TrajCast Water 5 fs checkpoint on the official TEST
split (`disp RMSE 1.0033e-4 Å`, `vel RMSE 5.0445e-5 Å/fs`).

Primary candidate: Lightweight DSRT, 2,357,616 parameters, 4.5 Å graph,
official TRAIN/VAL, selected only on VAL endpoint loss, one frozen TEST read.

Decision criteria:

1. **Prediction:** DSRT TEST displacement/velocity RMSE relative to the
   published checkpoint. A result within ~2× would justify calling the
   lightweight architecture competitive at this scale; substantially worse
   means it is not.
2. **Physical NVT:** same official Forecast protocol (300 K, Tdamp 50 fs,
   6 DOF, same start). Compare temperature, kinetic partition, RDF, VDOS.
   Numerical completion alone is not success.
3. **NVE:** reported as a bounded screen, not a gate. The published checkpoint
   itself heats in 10 ps NVE, so NVE failure cannot by itself distinguish the
   architectures.
4. **Cost:** matched model-only forward and graph-rebuild timing, with the
   cutoff difference (6 Å published vs 4.5 Å DSRT) stated.
5. **Data:** only official-data numbers enter the primary comparison.
   Historical self-generated-data numbers remain evidence with the documented
   temperature/geometry confounds.

## Decision

**NO-GO for claiming the Lightweight DSRT as a competitive propagator on the
official TrajCast Water 5 fs environment.**

Evidence:

1. **Prediction:** frozen TEST position RMSE `7.035e-4 Å` and velocity RMSE
   `2.507e-4 Å/fs`, versus `1.003e-4 Å` and `5.045e-5 Å/fs` for the published
   checkpoint — 7.0× and 5.0× worse. H dominates the error (H position RMSE
   `8.57e-4 Å`, O `1.22e-4 Å`). The mass-weighted training objective is a
   plausible contributor to the H/O imbalance, but the run does not isolate it.
2. **NVT:** stable at 300 K in two matched seeds; RDF is closer to the official
   snapshot ensemble than the published checkpoint's NVT RDF in both seeds
   (two-seed O–O RMSE `0.030` vs `0.046`). Kinetic partition is slightly worse
   for rotation/internal; VDOS is indistinguishable.
3. **NVE:** DSRT cools to ~231 K by 10 ps and over-structures the RDF; the
   published checkpoint heats to ~353 K. Both are invalid, but DSRT's
   dissipation is a genuine physical failure, not just a missing thermostat.
4. **Cost:** model-only forward is 7.7× faster and uses 19× less peak memory,
   but full-step rollout is only ~1.1× faster because neighbor-list rebuilding
   dominates at 192 atoms.

The port itself is successful: the official environment reproduces the
published checkpoint exactly, the DSRT trainer runs unchanged on the official
AtomicGraph/cache, and the same official Forecast engine can drive both models.
The negative result is about the architecture's accuracy and energy behavior,
not about the environment or the port.

## Claim boundary

- Report the NVT structural result as a two-seed, 10 ps, 192-atom screen, not
  as converged physical superiority.
- Do not report DSRT as competitive on endpoint accuracy.
- Do not claim NVE success for either model.
- Historical self-generated-data numbers remain evidence only; they are not
  mixed into the official comparison.
- The published checkpoint is the external baseline; architecture, training
  cost, inference cost and physical accuracy are reported separately.

## Deferred work

- **Current-Only ablation:** not run. The prerequisite in the directive was a
  well-performing primary model; it is not met.
- **Genuine-midpoint dynamic DSRT:** deferred because the official release has
  no genuine 2.5 fs intermediate states. No midpoint labels were synthesized.
- **Bounded V2 / new stability modules / GLR/GLE / external energy
  corrections:** not introduced.
- A future attempt would need a materially different optimization or
  architecture justification and a new authorization; this run does not
  provide one.

## Update — 6.0 Å unweighted development run (2026-12-05)

### Decision

**Development GO for the 6 Å unweighted configuration as the best endpoint /
short-NVE DSRT variant; NO-GO for a 100 ps production/physical-accuracy claim
or for starting another architecture. The 4.5 Å mass-weighted model remains the
only DSRT variant that passes the 100 ps NVT structural/equipartition screen,
so it remains the physical-stability baseline despite its larger endpoint
gap.**

### Why

- The 6 Å unweighted candidate reduces endpoint RMSE by **38.5%/38.4%**
  relative to the 4.5 Å mass-weighted model: TEST `4.323e-4 Å` /
  `1.545e-4 Å/fs`. Training is stable, completes the full 250k schedule in
  **13.48 GPU hours**, and uses 7.11 GB peak memory.
- It fixes the 4.5 Å model's strong NVE cooling: 10 ps mean `309.5 K`
  (last 2 ps `~303.8 K`) vs the published checkpoint's `328.7 K` mean and
  `~361.5 K` last-2-ps.
- It is still **4.31×/3.06×** behind the published endpoint accuracy, and the
  relative O error has grown because the unweighted objective favors H.
- The decisive long-time screen fails: over 100 ps NVT (20 ps thermalization),
  total temperature stays near 303 K but internal kinetic energy rises from
  `~3.0` to `~3.5 eV`, translation falls below 2 eV, and O–O RDF RMSE reaches
  `0.159`. The published checkpoint is stable under the identical protocol
  (`2.503/2.464/2.397 eV`; O–O RDF RMSE `0.022`).
- The frozen 4.5 Å mass-weighted DSRT also passes the same 100 ps screen:
  `2.536/2.402/2.402 eV` and O–O RDF RMSE `0.0247`, temperature `298.8 K`.
  The 6 Å failure is therefore not a generic DSRT architecture failure; the
  development configuration traded long-time NVT equipartition for endpoint
  and 10 ps NVE gains.

### Claim boundary

- Report the 6 Å candidate as a substantial endpoint/NVE optimization
  improvement, not as the best overall DSRT or a competitive replacement for
  published TrajCast.
- Do not claim 100 ps NVT physical validity for the 6 Å candidate. The 10 ps
  NVT result looked reasonable but was not predictive of the 100 ps
  equipartition failure.
- The 4.5 Å mass-weighted model is the physical-stability baseline; its
  endpoint gap is not erased by that result.
- Do not claim a converged diffusion coefficient from 10 or 100 ps; the 100 ps
  fits are screens only.
- Prior TEST exposure: the 4.5 Å model and published checkpoint were evaluated
  on official TEST previously; the 6 Å model read TEST once after VAL
  selection. Any paper claim needs independent confirmation.

### What the evidence says about the remaining limitation

The 6 Å failure is not the official data, the AtomicGraph interface, the
Forecast engine, or the training loop. It is a configuration-dependent
velocity/energy partition problem over long autonomous rollouts: the 6 Å
unweighted model can fit 5 fs endpoints and short NVT structure while
progressively moving energy into internal modes; the 4.5 Å mass-weighted model
does not show that failure over the same 100 ps. The evidence does not isolate
cutoff from loss weighting, and that formal ablation was not launched.
The endpoint gap and the long-time equipartition behavior are separate
optimization/representation limitations. No new architecture, bounded V2,
auxiliary loss, GLR/GLE or external energy correction was introduced in
response.

## Update — Round 2: long-time 4.5 Å and 6 Å mass-weighted (2026-12-06)

### Decision

**Development GO for the 6 Å mass-weighted DSRT as the primary DSRT candidate;
NO-GO for a reference-accuracy or production claim. The 4.5 Å model is not a
long-time NVT baseline, and the 6 Å unweighted model is not a physical
candidate.**

### Long-time 4.5 Å result

Two independent official VAL initial states were run for 0.5 ns under the
mandated 50 fs CSVR protocol. Both are stable for ~200 ps and then fail:

- val0 onset 220–270 ps; val600 onset 270–320 ps;
- translation KE grows to 3.8–4.7 eV, rotation/internal collapse,
  O–O RDF RMSE grows to 0.2–0.34;
- total temperature stays ~299 K, so the failure is equipartition/COM motion,
  not temperature control;
- stable-window (20–200 ps) RDF/VDOS match official source data and corrected
  3D D is `0.212–0.261 Å²/ps`, comparable to or slightly above the official
  MD/TrajCast range `0.186–0.219 Å²/ps` (published checkpoint 0.5 ns
  `0.1896 Å²/ps`);
- a matched published 0.5 ns control remains stable
  (`2.484/2.475/2.401 eV`, O–O RDF RMSE `0.0222`).

The 2.5 ns extension was not launched for 4.5 Å because 0.5 ns already fails.

### 6 Å mass-weighted result

- Training: 14.49 GPU hours, peak 7.11 GB, selected epoch 400.
- TEST: pos RMSE `4.506e-4 Å`, vel `1.602e-4 Å/fs`; 4.51×/3.18× behind
  published, but 36% better than 4.5 Å.
- Best DSRT mass-weighted/COM/motion errors: COM d/v RMSE `7.092e-5 Å` /
  `2.679e-5 Å/fs` (corrected all-molecule COM; 2.65×/2.32× published);
  motion total KE RMSE `0.00789 eV`.
- Stable 0.5 ns on two independent initial states; stable 1.64 ns on val0
  (1.43 ns continuous + 0.21 ns continuation).
- 1.43 ns continuous: T `300.38 ± 17.83 K`, KE `2.314/2.372/2.644 eV`,
  O–O/O–H/H–H RDF RMSE `0.0381/0.0227/0.0228`, 100 ps blocks stable.
- Internal KE is ~0.23 eV above the reference (`2.64` vs `2.39`) and H–H RDF
  is slightly worse; the model is stable but not fully equilibrated.
- 2.5 ns target completed as 1.4318 ns continuous + 0.2127 ns + 0.8555 ns
  restart segments; 500,001 unique frames. The paper's 250 ps equilibration
  cut leaves 2.25 ns production; no failure.

### Interpretation

- 6 Å mass weighting fixes the catastrophic 100 ps NVT collapse of 6 Å
  unweighted and the 220–270 ps translation explosion of 4.5 Å.
- It does not eliminate the internal-energy offset or the endpoint gap.
- Accuracy–efficiency: native model-only forward ~16× faster than published;
  matched FP64 ~2.6× faster; peak memory ~10× lower (222 MB vs 2,288 MB).
  Full-trajectory throughput is system-size dependent and was limited by shared
  GPU contention; no universal scaling claim.
- No new architecture, auxiliary loss, bounded module, GLR/GLE or external
  energy correction was introduced.

### 2.5 ns completion and diffusion closure (2026-12-08)

- The 6 Å mass run is stable for the full 2.5 ns (`300.44 ± 17.84 K`, 3N−6;
  translation/rotation/internal `2.325/2.363/2.646 eV`; O–O RDF RMSE `0.040`
  vs official source MD; VDOS overlap `0.967 H / 0.981 O`).
- Corrected 3D oxygen D: `0.1327` (1–10 ps), `0.1357` (50–400 ps),
  `0.1549` (500–2000 ps), `0.1608` (1000–2250 ps); 100 ps block mean
  `0.1285 ± 0.0189`. COM D is identical within `0.001 Å²/ps`.
- The model is stable but under-diffusive relative to published 0.5 ns
  `0.1896`, source MD `0.1845` and source TC `0.2175 Å²/ps`. The paper-matched
  100 ps DSRT control gives `0.135–0.145`, so this is not a protocol artifact.
- The diffusion discrepancy is closed: the earlier ~3× was the per-component
  MSD divided by the 3D factor 6. With `msd_3d`, the official published
  checkpoint gives `0.203` (main protocol) and `0.235–0.251` (paper-matched
  A/B), bracketing the official MD/TC range. The paper's 50 fs CSVR, 3N−3,
  no-angular-removal and Gaussian-initialization protocol is matched by A/B;
  it changes D by ~20%, not 3×.
- Paper-protocol A/B on the published checkpoint: A `0.247`, B `0.240`
  (10 ps equilibration); with 20 ps equilibration A `0.249`, B `0.236`.
  The Gaussian-vs-stored initial velocity difference is ~5%.
- The frozen primary model's paper-matched 100 ps control (3N−3, no angular
  removal, stored velocities) gives `0.135–0.145 Å²/ps`, confirming its
  under-diffusion is a model property.
- The parameter-matched Current-Only control was launched from the identical
  config (only `relation_conditioning: current_only`), seed, budget and
  selection rule. Training/evaluation is in progress; its endpoint and physical
  screens will be reported separately.

### Analysis correction and next-phase status (2026-12-08)

- The single-frame COM routine returned only molecule 0. It now returns all
  molecular COMs, with a two-molecule regression test. Corrected TEST COM
  errors: published `2.681e-5 Å` / `1.154e-5 Å/fs`; DSRT 6 Å mass
  `7.092e-5 Å` / `2.679e-5 Å/fs` (2.65×/2.32×). The relative ordering and
  the DSRT/published ratios are unchanged; the absolute values are ~8× larger
  than previously reported.
- Proposal→final refinement removes ~77% of the proposal position and velocity
  error on the Full Water model. The matched Current-Only control will test
  how much of that gain depends on the predicted-future relation.
- The second independent 2.5 ns Full Water trajectory (VAL frame 600, seed 43)
  is running.
- The official Quartz 30 fs environment is established: official data and
  checkpoint, 4.5 Å cache, reference RDF, published endpoint baseline, and a
  Full DSRT training run (paused/resumed from checkpoint under shared-GPU
  contention).
- The Current-Only control was paused at epoch 40 and resumed from `last.pt`
  on a less contended GPU. Its endpoint and paired 0.5 ns evaluations are
  queued.

### Current-Only and Quartz results (2026-12-09)

- The parameter-matched Current-Only control finished at epoch 400. TEST:
  pos `4.7236e-4 Å`, vel `1.7678e-4 Å/fs` vs Full `4.5063e-4` / `1.6022e-4`
  (5–10% worse final endpoint).
- The control's proposal is slightly better than Full (`1.841e-3` vs
  `1.958e-3 Å`; `6.27e-4` vs `6.97e-4 Å/fs`), but its proposal→final gain is
  smaller (74.4/71.8% vs 77.0/77.0%).
- Long-time consequences are larger: at 100 ps and 0.5 ns on val0/val600,
  removing future conditioning worsens O–O RDF by ~55–66%, lowers D by
  ~30–41% (val0 `0.0924` vs `0.1567`; val600 `0.0944` vs `0.1481`), and
  increases the internal-mode/translation imbalance. Dynamic
  relation conditioning is therefore a refinement/long-time mechanism, not a
  proposal-accuracy trick.
- Second independent 2.5 ns (VAL 600 seed 43) is stable: T `300.22 ± 17.74 K`,
  O–O RDF RMSE `0.0402`, D 1–10 ps `0.1305`, 50–400 ps `0.1386`, block
  `0.1278 ± 0.0233 Å²/ps`. Short/intermediate D replicates val0; the longest
  window differs (0.099 vs 0.161), consistent with slow modes/finite sampling.
- Official Quartz 30 fs Full training finished: TEST pos `2.1224e-3 Å`, vel
  `1.4021e-4 Å/fs` vs published `1.7907e-3` / `1.4471e-4` (1.19× position,
  0.97× velocity). The Quartz gap is much smaller than Water's 4.5×/3.2×.
- The corrected 15 ns Quartz NVT rollout completed but failed structurally at
  ~8.7 ns: local MSD stays ~0.03 Å² through 8.5 ns, then jumps to 18/2577/6770
  Å² at 8.7/8.8/8.9 ns while T stays ~300 K. This is a propagator instability,
  not a thermostat failure. Endpoint accuracy does not imply long-time
  stability.
- The 15 ns Quartz control at 75 fs CSVR damping is stable for VAL frame 0:
  T `300.20 ± 19.55 K`, MSD plateau `~0.045 Å²`, tetrahedral rotation
  `7–13°`, structure factor `0.99–1.17`. However, the second official initial
  state (VAL frame 600, seed 43, 75 fs) fails within ~0.3 ns (MSD 425 Å²;
  tetrahedral rotation ~86° by 5 ns); VAL300 also fails at ~0.2 ns, while
  VAL900 is stable through 1 ns. Quartz stability is therefore **both
  damping- and initial-state-sensitive** (2/4 tested states fail early at
  75 fs). The 100 fs val0 failure at 8.7 ns is not the whole story, and no
  general Quartz stability claim is supported.

### Integrated assessment (2026-12-10)

- Water supports the central mechanism: predicted-future relation conditioning
  is not needed for the proposal but is needed for refinement and long-time
  physical fidelity. Removing it worsens final endpoint by 5–10%, long-time
  O–O RDF by 55–66%, and diffusion by 30–41%.
- The Water primary is stable on two independent 2.5 ns states and remains
  under-diffusive (~0.13 Å²/ps block mean vs reference 0.185–0.218).
- Quartz endpoint transfer is good (1.19× published position, 0.97× velocity)
  but the 15 ns NVT trajectory amorphizes at ~8.7 ns while T remains 300 K.
  Si–O bonds and 4-fold coordination survive; the tetrahedral network loses
  long-range order. This is a propagator stability failure, not a thermostat
  failure.
- Therefore the current method has a demonstrated Water mechanism result and a
  promising but not yet physically validated Quartz extension. Do not claim
  general crystalline long-time fidelity.
- The immediate technical question is why the Quartz propagator accumulates
  network-level error while endpoint and local bonding remain accurate.
  Candidate causes to test: 75 fs vs 100 fs damping, velocity/rotation
  readout, long-horizon error accumulation, and the relation-conditioned
  refinement under near-zero thermal displacement.

### DSRT-C v2 spectral collective context (2026-12-11)

- Water A/B 50k endpoint: A `4.4472e-4/1.5799e-4`, B
  `4.2592e-4/1.5147e-4`, frozen v1 `4.5063e-4/1.6022e-4`. B improves over A
  by 4.2%/4.1% and over v1 by 5.5%/5.5%.
- Water 100 ps VAL0: A degrades long-time physics (internal KE 2.933, O–O
  RDF 0.0872, D 0.0911); B restores near-reference partition (trans/rot/int
  `2.483/2.486/2.423`), RDF `0.0318/0.0187/0.0179`, and D
  `0.2056–0.2105` (block `0.2145`).
- Water 0.5 ns: B VAL0 block D `0.1816 ± 0.0210`, VAL600 `0.1911 ± 0.0310`;
  both inside the 0.17–0.20 target, RDF `0.014–0.015`, reference-like
  kinetic partition.
- Quartz A/B 50k endpoint: A `2.0755e-3/1.3675e-4`, B
  `2.0165e-3/1.3032e-4`; B improves over A by 2.8%/4.7%, over v1 by 5.0%/7.0%.
- Quartz 1 ns 75 fs robustness: B stable **8/8** VAL frames (tetrahedral
  rotation 9–19°, structure factor >0.96); A stable 4/8
  (150/300/600/1050 fail at 0.2–0.5 ns).
- Quartz B 15 ns: VAL300 T `301.12 ± 19.13 K`, VAL600 T `301.42 ± 19.14 K`,
  persistence/tetrahedra 1.00, structure factor never below 1.03/1.04,
  Si/O MSD plateaus at 5 ns `0.069/0.131` and `0.059/0.109 Å²`. B passes
  **2/2** long states where A fails.
- The spectral collective context is therefore a validated development
  candidate, not just an endpoint regularizer. It improves endpoint, water
  transport/partition, and quartz initial-state robustness at matched
  initialization and budget.
- Efficiency: +8,026 parameters (+0.34%), +0.3 MB batch-1 memory. The
  optimized batched/eval-cached implementation adds **4.4%** to a Water MD step
  and **8.2%** to a Quartz MD step in matched 1,000-step rollouts, inside the
  <10% target. Batched model forward is 0.99× Water / 1.11× Quartz; the
  isolated single-graph forward remains 1.33–1.36× and is reported separately.
- `spectral_current` C (Quartz, 50k) gives TEST `2.0268e-3/1.3111e-4`, better
  than A (`2.0755e-3/1.3675e-4`) but slightly worse than B
  (`2.0165e-3/1.3032e-4`). The gain therefore depends on predicted-future
  phases; C is a negative control, not the selected candidate.
- Water B 2.5 ns VAL0: D `0.1923/0.1911/0.1820/0.1815` on 1–10/50–400/
  100–1000/500–2000 ps, block `0.1883 ± 0.0368`, T `300.55 ± 17.75 K`,
  reference-like kinetic partition and RDF. This is a clean long-time state.
- Water B 2.5 ns VAL600: first 1.7 ns D `0.15–0.24 Å²/ps`, then the last
  seven 100 ps blocks jump to `0.40–0.93`; T rises from `298.75` to
  `307.33 K`, RDF `0.0449/0.0198/0.0408`, block mean `0.3181 ± 0.2134`.
  The independent-state replication therefore fails: B improves intermediate
  Water physics but does not remove the state-dependent late transition.
- Water C endpoint is 0.7% better than B (`4.2303e-4/1.5044e-4` vs
  `4.2592e-4/1.5147e-4`), and its 100 ps VAL0 physics is excellent, but the
  matched 0.5 ns C run transitions after ~250 ps into a super-diffusive state
  (1 ps-origin MSD `1.5–1.9 Å²` through 200 ps, then `16–25 Å²`; D
  `597–651 Å²/ps`, RDF `0.108/0.066/0.055`). C is rejected as a long-time
  Water candidate; its 100 ps result was a transient. Quartz C is 0.5% worse
  than Quartz B. B is the selected candidate for both systems.

### Round 3 water stability and Quartz mechanism ablation (2026-12-12)

- Water VAL600 late transition is a hydrogen identity-exchange/proton-transfer
  cascade at ~1.803 ns, followed by refinement/collective amplification. COM
  drift and thermostat feedback are not the trigger. This is a propagator-side
  distribution-shift failure.
- B0–B3 (Tdamp 50/100/250, linear removal off/on) did not reproduce the event
  in 800 ps branches; all normal-state physics (D, RDF, VDOS, kinetic
  partition) is preserved. Longer damping is not a fix; linear-momentum
  removal is safe hygiene but cannot address the H-transfer event.
- Quartz A/B/C: A strict stable 3/8 at 1 ns, B 8/8, C 8/8. C (current-state
  collective phases) also stabilizes Quartz; predicted-future conditioning is
  not uniquely responsible for stability and retains a small endpoint
  advantage. C 15 ns on VAL300/600 shows MSD creep to `~1.6 Å²` and
  tetrahedral rotation `47–57°`, versus B’s `0.13–0.33 Å²` creep and `24–28°`;
  C is stable at 1 ns but not at 15 ns.
- B is still the selected development checkpoint, but Water is **not ready**
  for a paper-level claim. The next round should target H-bond/identity
  consistency in training and require a multi-seed 2.5 ns Water screen.
- Quartz B is ready for formal multi-state long-time validation against a
  matched published-checkpoint protocol. Quartz C is rejected for long-time
  use; predicted-future conditioning is required for the 15 ns plateau.

### Round 4 relative-motion supervision (2026-12-13)

- Local relative-motion loss (λ=0.3578, 15% gradient share) is implemented and
  passes PBC, λ=0, gradient and empty-edge tests.
- D0/D1 20k matched continuations from B: D1 has the best VAL endpoint
  position (`4.1286e-4`) and local O–H bond error, but the 0.5 ns screen shows
  both D0 and D1 lose the B transport/kinetic basin (D `0.12–0.15`, internal
  KE `2.67–2.80 eV`, RDF 2–3× worse, VDOS `0.958–0.981`). No H exchange
  occurred in these screens.
- Neither candidate passed the 0.5 ns screen; no D0/D1 2.5 ns expansion was
  launched. B remains the long-time Water reference. The relative term is a
  valid local control, but not a long-time fix at this budget/LR.
- Quartz B VAL0/VAL900 15 ns complete; B now has **4/4 stable 15 ns states**
  (VAL0/300/600/900) with no collapse. Protocol audit confirms 30 fs timestep
  / 75 fs Tdamp. Round-3 C remains rejected at 15 ns.

### Claim boundary / next step

- v1: report 6 Å mass as the best balanced DSRT candidate and a genuine
  long-time-stable DSRT variant, not as a replacement for published TrajCast.
  Its remaining limitations are the 4.5×/3.2× endpoint gap, the ~0.25 eV
  internal-energy/equipartition offset, and ~30–40% under-diffusion.
- v2: `spectral_future` B is the selected development candidate. It improves
  endpoint, fixes the short/intermediate Water transport/equipartition
  degradation, preserves RDF/VDOS, and passes the Quartz 8/8 1 ns and 2/2
  15 ns screens. Water long-time stability is state-dependent: VAL0 is clean
  for 2.5 ns, VAL600 transitions after ~1.7 ns. v2 remains a development
  result, not a universal long-time Water claim.
- C is rejected: its endpoint gain is not robust, and its 0.5 ns Water run
  becomes super-diffusive after ~250 ps.
- No paper-level claim should be made from the current v2 evidence without
  resolving the VAL600 late transition and completing the full snapshot
  review.
- Further work stays within the existing architecture/optimization; no new
  method family is authorized or started.
- Prior TEST exposure: published and 4.5 Å were evaluated earlier; 6 Å
  unweighted earlier; 6 Å mass read TEST once after VAL selection. The
  Current-Only control will read TEST once after VAL selection. Independent
  confirmation is still required for a paper claim.

# Round 5 decision (2026-12-13): frozen DSRT-C v2

Scope: Water 5 fs / 6 Å and Quartz 30 fs / 4.5 Å, frozen v2 Spectrum-Future
(B). This supersedes the 4.5 Å development decision above for the v2
candidate; the earlier NO-GO remains the historical record for that model.

## Water

**Retain frozen B as the primary Water candidate.** Evidence:

- Endpoint TEST `4.2592e-4 Å / 1.5147e-4 Å/fs`, 5.5% better than v1 and
  4.2% better than the matched A continuation.
- Formal 8-trace / 20 ns matrix: 7 traces clean for 2.5 ns; one seed-dependent
  O–H topology event at 1803.48 ps (VAL600 seed43), event rate `0.050 ns⁻¹`.
- Clean traces have reference-like kinetic partition (`2.46/2.45/2.46 eV`),
  O–O RDF `0.013–0.014`, block D `0.176–0.203 Å²/ps` vs source MD `0.1845`
  and published TrajCast `0.2175`.
- Matched v1 under-diffuses (`0.132–0.134`) and has internal KE `2.64–2.67`;
  B fixes both.

Reliability boundary: the failure probability is not zero. The VAL600
seed43 event is a local H-transfer cascade inside one 5 fs step, not a
thermostat or COM artifact. Report it in every Water claim. No new Water
fine-tuning or loss search is justified by the current evidence.

## Quartz

**Retain B as the accuracy candidate, but retract the stability argument.**
Evidence:

- The independent base seed reproduces v1; B beats A by `3.1%/5.0%` and C by
  `0.1%/0.4%`, consistent with the original seed.
- Corrected audit: all original and independent A/B/C 1 ns screens are 8/8
  structurally stable. Original B and C are stable at 15 ns; the earlier
  “C collapses, B uniquely stable” claim was an analysis artifact.
- Independent B/C reproduce the endpoint but not the original COM-momentum
  behaviour (`~4e-3` vs `<1e-6 Å/fs`) or the 1 ns Si–O RDF
  (`0.28–0.44` vs `0.05–0.14`). This is a reproducibility limitation: the
  endpoint gain does not yet transfer to long-time structure on a new seed.

No Quartz method change follows from stability. B remains selected on
endpoint accuracy and RDF; C remains a mechanism control.

## Archived failures

- D0/D1: endpoint gains at 20k do not survive the 0.5 ns Water screen.
- Water C: runaway total linear momentum at ~250 ps.
- Historical 4.5 Å DSRT: NO-GO (see above).

## Claim boundary

- Water B: “stable in 7/8 pre-fixed 2.5 ns traces with one seed-dependent
  topology event; reference-like transport on clean traces.” Do not claim
  unconditional stability.
- Quartz B: “replicated endpoint advantage; structurally stable under the
  corrected audit; independent-seed COM drift unresolved.”
- Do not use the old Quartz rotation/structure-factor tables.
- Reference MD: official snapshots plus published source curves; not a new
  contiguous MD trajectory.

# Round 6 decision (2026-12-14): protocol correction

## Adopted protocol

All future simulations and paper comparisons use the unified COM protocol:
official `ZeroMomentum` linear removal every step, after the thermostat;
Water angular removal every 100 steps; Quartz no angular removal. This keeps
`K_COM=0`, `T_internal=T_total`, and the `3N−3` / `3N−6` DOF correct. It is a
simulation-protocol correction, not a network component.

## Water

- **B remains the Water candidate.** It is the only model stable and
  reference-like on both pre-fixed states: VAL0 block D `0.178`, VAL600
  `0.202`, O–O RDF `0.015–0.019`, internal KE `2.44–2.49`.
- **C VAL0 failure is retracted.** Corrected C VAL0 is stable and essentially
  tied with B (`D 0.2015`, O–O RDF `0.0144`). C VAL600 still fails at
  309.5 ps via an H-transfer cascade; this is the remaining genuine C
  failure.
- **A is stable but physically wrong** under the corrected protocol
  (`D≈0.07`, internal KE `≈2.95`, O–O RDF `≈0.09`).
- The old “C fails because Future conditioning is required” argument is
  withdrawn. B's advantage over C is state-specific (VAL600) and transport
  on VAL0, not a universal stability separation.

## Quartz

- B remains the accuracy candidate; A is structurally worse on both seeds
  (`Si–O RDF 0.21–0.23` vs B `0.07–0.10`). C is better than A on the
  original seed but not on the independent seed; the C > A gain does not
  reproduce.
- Independent B/C RDF degradation was mostly the COM artifact and largely
  disappears under the corrected protocol.
- B vs C is seed-dependent: C better on the original seed, B better on the
  independent seed. **No consistent B > C structural advantage is claimed.**
- B's Quartz endpoint advantage (replicated on the independent seed) remains
  the main B-specific evidence.

## Retractions

- “C fails at 250 ps on Water VAL0” is a COM–thermostat artifact.
- “Independent Quartz B/C RDF degradation is a model defect” is mostly
  protocol-induced.
- “B uniquely stabilizes Quartz” is not supported; all A/B/C corrected 1 ns
  runs are structurally stable.
- “The eight Water traces use Gaussian initial velocities / VAL0 frame 0” is
  corrected: stored velocities, and the reused VAL0/seed42 trace started at
  frame 269. A matched frame-0 2.5 ns replacement is running.

## Claim boundary

- B Water: stable and reference-like on the tested states, with a rare
  seed-dependent O–H event and a protocol-corrected matrix.
- B/C Quartz: structural accuracy over A, no robust B/C stability
  separation; endpoint B is slightly better.
- All long-time claims must state whether the original or corrected COM
  protocol was used. Mixing the two is not allowed.

# Round 7 decision (2026-12-14): formal protocol and claim boundary

- Adopt `round6-com-v1` as the formal simulation protocol for all future work.
- Water B remains the primary candidate on the completed 0.5 ns corrected
  comparison and the Round-5 2.5 ns matrix; C VAL0 is retracted as a COM
  artifact, but C VAL600 still fails at 309.5 ps. A is stable but physically
  wrong.
- Quartz B remains the accuracy candidate: B > A is consistent on both seeds;
  C > A is not. B vs C is seed-dependent and not a basis for a general claim.
- RQ1 is supported for B vs A. RQ2 is not established in its strong form.
  RQ3 is partially supported (Quartz endpoint and B > A), not for Water
  independent training or the full corrected Water matrix.
- NVE energy conservation is a real limitation; NVT distributions must not be
  presented as energy conservation.
- No new training or architecture work. The next step, if compute allows, is
  to finish the staged Water 2.5 ns matrix, Water independent seed, and
  Quartz 15 ns pairs before extending to larger systems.

# Round 7 continuation decision (2026-12-14)

- Adopt the unit-corrected Water Reference protocol (0.5 fs, 10 ps NVT +
  50 ps NVE, 3N−3 DOF). Old Water reference results are invalid and preserved
  only as `bad_units` records.
- Water B/C NVT potential-energy distributions match the corrected reference
  to `<0.12 eV`; A is `0.63 eV` low. This is a genuine B/C energetic success.
- NVE energy conservation remains a limitation for all models.
- Quartz original-seed B/C eight-state 1 ns matrix is complete. B is more
  robust across states; C has lower typical RDF error but a distorted VAL150.
  Keep B as the Quartz candidate and report C as state-dependent.
- RQ2 is downgraded from a general Future-vs-Current advantage to a
  state-dependent robustness difference: on the original seed C is often more
  accurate but B avoids the C VAL150/VAL750 distortions; on the independent
  seed both are stable and comparable. RQ1 B>A remains supported.
- Quartz eight-state 1 ns is complete for both training seeds. RQ3 is
  supported for Quartz. No new training or method changes. The Water 2.5 ns
  restart, independent Water seed and Quartz 15 ns remain staged, not reported
  as converged.

# Round 8 decision (2026-12-15)

- Independent Water seed 20261214 confirms B>A and B>C long-time advantages;
  endpoint and long-time ranking agree on this seed, but local endpoint
  accuracy alone is insufficient (RQ1 supported).
- RQ2 supported for spectral collective context B vs A on both systems and
  both seeds, bounded by candidate references, absolute-D magnitude caveat
  and unresolved NVE drift.
- RQ3 remains not established as general future-over-current advantage;
  B/C state/seed-dependent. B was more robust in the original-seed 1 ns
  eight-state matrix, but independent-seed 15 ns B/C are mixed; no general
  B robustness claim. Long-time realization sensitivity observed for C VAL
  runs.
- RQ4: frozen spectral module is not mathematically size-invariant (relative
  k cutoff halves, K fixed). Short 2×2×2 zero-shot tests stable; long-time
  size generalization unverified. Use size-matched Water reference
  (`D 0.225 Å²/ps` at 1536) rather than 192-atom diffusion.
- All reference-MD analysis bugs fixed; Water NVT reference corrected;
  Quartz truncated-Coulomb ambiguity remains.
- No new architecture/loss/hyperparameter search.

# Round 8 Water 2.5 ns decision

- Water B is the robust long-time model: full 2.5 ns stable on VAL0/VAL600,
  D consistent with corrected 192-atom Reference MD (`0.1895 ± 0.0291`).
- C has a genuine VAL0 long-time failure at 864.8 ps despite reference-like
  normal-state 20–800 ps behavior; its VAL600 stability is realization-
  sensitive (0.5 ns realization failed at 309.5 ps, 2.5 ns realization
  stable). RQ3 future-vs-current advantage remains state/state-realization
  dependent, not general; report normal-state vs full trajectory separately.

# Round 9 decision (2026-12-15)

- **Quartz 15 ns final:** the corrected-protocol 8/8 B/C matrix is complete.
  All runs remain structurally persistent (min neighbor persistence 1.000);
  original C is stable on VAL300/600 at 15 ns. **C has lower Si–O RDF error
  than B in all four 15 ns pairings**; B/C trade off rotation/internal-MSD
  and other metrics (independent B lower mean internal MSD than C, but not
  therefore closer to Reference MD), and all B/C preserve crystal
  neighboring structure. The prior general "C is not 15 ns stable" statement
  is not reused for these runs; it belongs to the old protocol/state and must
  be labeled as such.
- **Two-seed Water:** B>A/C relative physics reproduces on the independent
  seed, but absolute independent B diffusion (`0.115–0.116 Å²/ps`) is ~37%
  below official source MD `0.1845` and ~39% below corrected NVT
  `0.1895±0.0291`. Do not describe it as consistent; report relative
  replication plus absolute magnitude deficit.
- **Supercell evaluation:** verified labels are `displacements=q(t+h)-q(t)`
  and `update_velocities=absolute v(t+h)`; old velocity RMSEs are retracted.
  Matched original-size candidate controls show only ~5.6% Water / ~0.6%
  Quartz size effect, so the large gap vs in-distribution endpoints is mostly
  potential mismatch. Quartz MSD PBC and RDF reference provenance are fixed.
- **`spectral_fixed_physical`:** mathematically clean training-cell
  compatibility and exact tiling consistency are supported; Water 50 ps
  medium physics improves, Quartz 100 ps is mixed (collective wavevector
  correlation worse, Si MSD larger). Keep as scale-consistency
  candidate/mechanism result; do not replace frozen B/C or claim general
  long-time size transfer.
- **Independent Water 2.5 ns matched runs complete (B/C VAL0/VAL600, 4/4):**
  B>A/C relative gains persist at full 2.5 ns (B block D `0.102–0.113` vs C
  `0.012–0.021 Å²/ps`; B O–O RDF `0.061–0.071` vs C `0.193–0.242`; B internal
  KE `2.75–2.77` vs C `3.23–3.33 eV`; no H events). B remains absolutely
  below reference diffusion (`0.102–0.113` is ~39–45% below official `0.1845`
  and ~40–46% below corrected NVT `0.1895±0.0291`); only the relative ranking
  and reference-like RDF/partition trend replicate. Do not claim absolute
  agreement. C's failure is transport/kinetic-partition collapse without
  topology exchange.
- No new architecture/loss/hyperparameter search.

# Round 10 decision (2026-12-16/17)

- **Fixed physical operator confirmed in the 1536-atom Water supercell 500 ps
  matched test:** A and orig_B catastrophically collapse (A first event 43 ps;
  orig_B first event 408.8 ps), while fixed_B remains stable with no topology
  events, normal bond/angle/T, much better kinetic partition and collective
  density/velocity correlations; block D 0.284 vs Reference 0.226 and internal
  KE 18.43 vs 19.63 eV remain quantitative gaps. Recommend including the
  training-cell-fixed physical wavevector cutoff + K_train normalization as
  the final spectral operator definition. The 2.5 ns supercell extension and
  independent initial state are running and are not claimed complete.
- **Collective dynamics mechanism:** fixed_B is lowest in F, CL, CT, spectrum
  across shells/lags/windows; residual ~1.3× natural Reference-window
  fluctuation. Water small-system trajectories show corresponding slow
  dynamics for A/independent B/C; Quartz connected density/anisotropy reported
  without phonon over-interpretation.
- **Training-seed diagnosis:** original/independent B have nearly identical
  late one-step accuracy and VAL minima; original retains larger spectral
  residual/refinement gain; 50 ps NVT best directionally reproduces the 2.5 ns
  seed diffusion gap. One-step kinetic bias does not explain long-time
  internal-KE differences. No checkpoint was selected/changed.
- **Local relation ablation:** historical Full vs Current-Only is strictly
  matched and reused; final A/B/C isolate spectral context on the inherited
  predicted-future local design. No new architecture/loss/training branch.
- **Quartz:** corrected to C lower Si–O RDF in all four 15 ns pairings; B/C
  tradeoffs and MD-reference caveat; all runs retain neighbor structure;
  truncated-Coulomb limitation retained without fitting.
- **Formal controls:** B/C VAL300/VAL900 2.5 ns controls launched and running/
  partial; not mixed into completed VAL0/VAL600 stats. No linear-scaling
  claim from constant params or two-size timings.
