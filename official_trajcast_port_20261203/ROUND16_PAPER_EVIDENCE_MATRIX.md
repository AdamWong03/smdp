# Round-16 Paper Evidence Matrix (live)

Generated: 2026-12-29 02:37:05 +0800

| claim | evidence | status | key_result |
|---|---|---|---|
| Corrected frozen-weight probe basis is numerically well-posed (3 independent patterns, S0 checks) | results/phase_space_diagnostics_v2/{regression_test_v2.json,finalize_v2.json,diagnostics_v2.json}; PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md | COMPLETE | Q orthonormality 4.44e-16; S0 err 2.22e-16; dependent input rejected |
| v1 symplectic correlation is reproduced after removing dependent 4th direction but not frame-robust | results/phase_space_diagnostics_v2/{replication_v2.json,finalize_v2.json} | COMPLETE | TRAIN0 k1 ρ(D)=0.764/ρ(abs)=0.182; per-frame median 0.423, 2/8 /ρ/≥0.6 |
| Old branch wording corrections (signed vs absolute NVE; collective small positive one-step contribution) | results/phase_space_diagnostics_v2/branch_v2.json; PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md §0.5/§4 | COMPLETE | signed lower 12/12, /ΔKE/ lower 8/12; loss ratio 1.0135-1.0329 |
| 16B reversal signs/PBC/cumulative displacement/2K gradients/checkpointing and production path are verified | results/round16/{preflight_16b_tests.json,preflight_16b_audit_tests.json,production_16b_smoke.json}; ROUND16_IMPLEMENTATION_AUDIT.md | COMPLETE | free-particle PBC cycle loss 0; ckpt grad diff 0; real batch 1536 atoms, peak 19.1 GB |
| R16B initial checkpoints / data order / optimizer match Round-15 T0 | results/round16/preflight_16b_audit_tests.json | COMPLETE | three init SHA match; first-step loss rel diff 1e-6/4.5e-7 |
| 16A official FP32 random init, normalization, independent RMSE, reversal augmentation consistency | results/round16/preflight_16a_audit_tests.json | COMPLETE | manual vs common RMSE diff 0.0; random init confirmed |
| 16A microbatch accumulation preserves effective batch 8 numerically | results/round16/efficiency/microbatch_audit_*.json | COMPLETE | DSRTv3 max weight rel 2.3e-7-6.7e-7; official weight diff 0.0 |
| 16A smoke efficiency vs Official FP64 | results/round16/efficiency/efficiency_16a_smoke_audit.json | SMOKE_ONLY | batch1 5.03× speedup; FLOPs 0.486×; final rerun pending |
| T-Rev-BPTT improves 500 ps transport/fidelity across seeds and protects seed1 | ROUND16B_TREV_RESULTS.md; ROUND16_PHYSICAL_FIDELITY_REPORT.md; results/round16/rollout_metrics/ | PENDING | 0/18 500 ps rollouts complete |
| DSRTv3 narrows single-step accuracy gap at 60k | ROUND16A_ARCHITECTURE_RESULTS.md; runs/round16_16A_* | PENDING | formal screening running; prototype caveats documented |
| DSRTv3 is complete DSRT method with S2 fixed-physical consistency | ROUND16_IMPLEMENTATION_AUDIT.md §4; test output | NOT SUPPORTED (prototype) | initial-only geometry; relative operator; S2 not enabled |
| Ready for Water 2.5 ns / multi-seed Quartz / cross-size paper experiments | ROUND16_DECISION_REPORT.md | NO (PENDING gates) | do not proceed until Round-16 gates/evals complete |

