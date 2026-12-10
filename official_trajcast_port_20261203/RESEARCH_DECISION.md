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

### Claim boundary / next step

- Report 6 Å mass as the best balanced DSRT candidate and a genuine
  long-time-stable DSRT variant, not as a replacement for published TrajCast.
- The remaining limitations are the 4.5×/3.2× endpoint gap, the ~0.25 eV
  internal-energy/equipartition offset, and ~30–40% under-diffusion.
- The 2.5 ns validation is one initial state; val600 0.5 ns is the independent
  second state. A full 2.5 ns independent-state replication remains desirable
  for a paper claim.
- Any further work should target these limitations within the existing
  architecture/optimization; no new method family is authorized or started.
- Prior TEST exposure: published and 4.5 Å were evaluated earlier; 6 Å
  unweighted earlier; 6 Å mass read TEST once after VAL selection. The
  Current-Only control will read TEST once after VAL selection. Independent
  confirmation is still required for a paper claim.
