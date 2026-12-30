# Round-16B Attribution Addendum (registered before the analyst has seen any R16 500 ps result)

Written: 2026-12-30 (research lead, local analysis of GitHub snapshot `110f8bf`, server state as of 2026-12-29 02:38 +0800).
At writing time the GitHub snapshot contains **0 completed R16 500 ps trajectories**. This addendum only **adds** analyses and stricter attribution rules; it does not relax or replace any threshold in `configs/round16.json` or `ROUND16_PROTOCOL.md`.

## 1. Why the original 16B gate is not sufficient on its own

1. **Flat-manifold result implies large fine-tune-induced variance in D.** Post-Round-15 diagnostics showed that 0.13–0.16% parameter edits (T0, plain endpoint loss, 5,000 updates at lr 1e-5) change 500 ps diffusion by −20% to +241%.
2. **The plain control already "passes" part of the gate by chance.** Round-15 T0_seed3 reduced seed3 mean |D−D_ref| from 0.1120 to 0.0342 (−69%, beyond the ≥50% threshold) while T0_seed2 increased seed2 error from 0.0741 to 0.2033 (+174%). A single-arm, single-replicate comparison against B therefore cannot separate a cycle-consistency effect from random displacement along flat directions.
3. **Frozen probe does not yet support the mechanism premise.** Across the six checkpoints with Round-15 500 ps behaviour (B and T0, seeds 1–3), descriptive Spearman correlations (n=6, not independent, no significance claim) computed from `results/round16/reversibility_metrics/probe_eval.json`:

| probe feature | ρ(D_raw) | ρ(\|D−D_ref\|) | ρ(KE_int) |
|---|---|---|---|
| single-step position RMSE | +0.60 | +0.49 | −0.37 |
| K1 reversal position error | +0.89 | −0.20 | −0.71 |
| K2/K4/K8 reversal position error | +0.54 | **−0.60** | −0.43 |
| K1–K8 reversal velocity error | +0.26 | −0.66 | −0.14 |
| one-step internal-KE bias (pred − ref) | +0.03 | +0.77 | −0.09 |

   Larger reversal error is, if anything, associated with *smaller* transport error in this tiny set. Rev1 lowers K8 reversal position error by only ~8% (B 3.20–3.39e-3 Å → Rev1 3.06–3.13e-3 Å) and its training cycle loss (7.2–7.6e-5) stays at the level of the forward loss (~1.0e-4), i.e. the cycle term mainly acts as a second accuracy-type loss. The 500 ps outcome remains decisive, but a positive result would need mechanism evidence beyond "reversal error went down".

## 2. Added pre-registered analyses (Tier 1: no new training, uses the planned 18 R16 + existing 12 Round-15 trajectories)

A. **Original gate** — evaluated exactly as in `ROUND16_PROTOCOL.md` (unchanged).

B. **Attribution rule (required to attribute any improvement to cycle consistency).** One pre-declared Rev arm (Rev1 *or* Rev2, chosen as the arm that is complete for all three seeds; if both are complete, both are reported and **both** must be read; no per-seed mixing) must satisfy, on mean over VAL0/VAL600:
   - |D−D_ref| lower than **both** same-seed T0 and same-seed R16_Aug in **3/3** seeds; and
   - |KE_int − KE_int,ref| lower than both same-seed T0 and R16_Aug in **≥2/3** seeds, where KE_int,ref is the same-window Reference-MD value stored per trajectory in `KE_reference_same_window.internal_eV.mean` (clarification 2026-12-30, before any R16 result: the Round-11 constant 2.398 eV is not the Round-16 analysis reference); and
   - for each seed, the Rev-vs-best-control difference in |D−D_ref| exceeds the pooled block SD of D of the two trajectories (from `D_std` in trajectory metrics) — otherwise reported as "not distinguishable from control".

C. **Identifiability (cross-seed spread) criterion** — the NMI-relevant claim is that the method makes long-time dynamics *identifiable* across equally accurate seeds, not merely that one seed improves. Report, for B / T0 / Aug / Rev1 / Rev2: the cross-seed range and coefficient of variation of seed-mean D_raw and KE_int. Reference values: B D_raw range 0.077–0.190 (range 0.112); T0 0.152–0.393 (range 0.240). Supported only if a Rev arm has a smaller cross-seed range than B, T0 **and** Aug for both D_raw and KE_int.

D. **Mechanism consistency check.** Across all checkpoints with 500 ps results (B, T0, Aug, Rev1, Rev2 × 3 seeds; T1/T2 reported separately), report Spearman of ΔK8-reversal-error (vs same-seed B) with Δ|D−D_ref|. A Rev improvement whose mechanism is not reflected in this relation is labelled "empirical improvement, mechanism unresolved".

## 3. Tier 2 null calibration (recommended; needs compute authorization)

To estimate the fine-tune-induced null distribution of D: 2 additional T0 replicates per seed with different TRAIN data-order seeds (`seed + 1601`, `seed + 1602`), identical to Round-15 T0 otherwise (5,000 updates, lr 1e-5, fixed final step), plus VAL0/VAL600 500 ps rollouts under `round6-com-v1`. Cost ≈ 6 × ~0.5 GPU-h training + 12 × ~3–5 GPU-h rollouts. A Rev effect is claimed only if the Rev arm lies outside the range of the three T0 replicates (original + 2) in ≥2/3 seeds in the improving direction.

Implementation: `code/round16_attribution_analysis.py` (pure Python, no GPU) computes A–D and Tier 2 from the existing Round-16 outputs and writes `results/round16/attribution/`.

## 4. Decision outcomes (fixed now)

| outcome | decision |
|---|---|
| Gate A + B + C pass (Tier 2 consistent if run) | Lock T-Rev-BPTT as mainline candidate; next: from-scratch training with cycle loss on DSRT + Official architecture (generality), Quartz, then Water 2.5 ns / multi-seed. |
| Gate A passes but B or C fails | Record as "not attributable to cycle consistency"; no extension; report as negative/inconclusive result consistent with the flat-manifold finding. |
| Gate A fails | 16B negative under tested conditions (lr 1e-5, 5k fine-tune, K≤2). Do not tune λ/K post hoc on the same trajectories. Return to the identifiability analysis (Section 1.3: systematic one-step energy-partition bias rather than reversal-error magnitude) as the leading diagnostic for any future pre-registered intervention. |
