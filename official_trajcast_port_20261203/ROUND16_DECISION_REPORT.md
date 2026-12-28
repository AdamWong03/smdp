# Round-16 Decision Report (live report)

Generated: 2026-12-29 02:38:23 +0800  
This report is updated from actual artifacts; incomplete work is marked PENDING and must not be read as a positive claim.

## 1. Direct answers to the six required questions

1. **Did time-reversal constraints truly improve three seeds' long-time physical fidelity?** PENDING — no 500 ps R16 rollout has been completed yet; cannot answer yes/no.

2. **Is improvement independently attributable to cycle consistency?** PENDING — requires R16_Rev1/Rev2 vs R16_Aug and Round-15 T0 on matched 500 ps evaluation; not yet available.

3. **Was originally good seed1 protected?** PENDING for long-time; single-step VAL status in `ROUND16B_TREV_RESULTS.md` (gate requires ≤5% worsening; seed1 R16_Aug shows pos +2.0%, vel −0.03% vs B; other arms as table).

4. **Did DSRTv3 substantially narrow the single-step accuracy gap?** PENDING — no completed 60k 16A arm; smoke and audit only; current DSRTv3 is explicitly a backbone screening prototype (no prediction-endpoint local relation reconstruction, no S2 fixed physical operator).

5. **What model/method is currently worth keeping?** P0 v2 diagnostics: keep the frozen-weight diagnostics infrastructure and corrected 3-pattern probe; no symplectic training authorized. DSRT core assets remain: Proposal–Refinement, prediction-endpoint local conditioning (missing in current DSRTv3 screening implementation), predicted-state collective, fixed physical cutoff theory (not active in screening) — these remain the long-term method assets, but Round 16 does not yet justify a new final model.

6. **Ready for Water 2.5 ns, multi-seed Quartz and cross-size formal paper experiments?** **NO** — 16B training/evaluation is incomplete and the 500 ps physical gate has not been evaluated; 16A screening has not completed. Do not start those expansions.

## 2. Completed components

- **P0 v2 complete:** corrected 3-pattern basis; rank/singular/residual/S0 checks (<1e-15); 12-checkpoint TRAIN0 replication reproduces expected correlations (0.764/0.182; 0.518/0.155; 0.573/0.155); 8-frame replication confirms lack of robustness (median ρ(D_raw)=0.423; 2/8 |ρ|≥0.6); branch wording corrections verified. See `PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md`.
- **P1/P2 implementation audits complete** with real-data production smoke, sign/PBC/non-mutation/2K gradient tests, Round-15 T0 equivalence, microbatch numerical equality, efficiency/FLOPs smoke benchmark, and P2 design-difference documentation. See `ROUND16_IMPLEMENTATION_AUDIT.md`.

## 3. Incomplete items (explicit)

- 16B formal training: 32600 / 45,000 updates completed so far; remaining arms running/queued.
- 16B 500 ps round6-com-v1 evaluation: 18 trajectories pending; therefore all long-time success criteria and attribution requirements are pending.
- 16A 60k screening: `16A_dsrtv3_direct` running (formal launched 01:51; no completed 60k checkpoint); `16A_official_fp32` and optional `16A_dsrtv3_ballistic` pending.
- Final-gate inference benchmark on trained checkpoints pending (smoke audit gave ~5× vs Official FP64, but not final).
- Remaining deliverables/manifests can be regenerated with `code/round16_build_manifests.py`; snapshot GitHub sync done for P0/audits, subsequent results to be synced as they complete.

## 4. Constraints respected

- No TEST split used; no best-checkpoint selection for 16B (fixed step 5000); no modification of Round11–15 historical results/code; no new research direction/loss; no symplectic/statistical distribution loss; no thermostat/reference-MD changes; no deleting failed experiments; existing pre-decision 16B runs preserved.
- Zero optimizer updates in P0 diagnostics.

