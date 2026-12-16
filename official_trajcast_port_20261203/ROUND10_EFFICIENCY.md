# ROUND10_EFFICIENCY

Round-10 section 6 efficiency accounting for the fixed physical wavevector operator and matched protocol controls.

## Mode counts and explicit physical cutoff

| system | primitive cell modes (relative / fixed) | 2x2x2 supercell modes (relative / fixed) | fixed cutoff (Å⁻¹) | K_train (fixed normalization) |
|---|---:|---:|---:|---:|
| Water | 32 / 32 | 32 / 256 | 1.012013 | 32 |
| Quartz | 18 / 18 | 18 / 142 | 0.774956 | 18 |

Water supercell mode growth is exactly 8× (32→256); Quartz is 7.89× (18→142). The fixed cutoff is determined once from the training cell; target-cell reciprocal integer enumeration uses `|n_i| <= cutoff ||a_i||/(2π)` with no fixed max-index cap. Relative-cutoff B keeps K=32/18 while halving physical k_max on a 2×2×2 cell.

## Residual strength and forward-step benchmark

| system | variant | operator | modes | residual scalar RMS | relative scalar residual | GPU forward median (ms) | peak allocated (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| water | A | off | 0 | 0.00000 | 0.0000 | 61.44 | 1117.8 |
| water | orig_B | relative | 32 | 0.00976 | 0.0096 | 97.28 | 1119.4 |
| water | fixed_B | spectral_fixed_physical | 256 | 0.01895 | 0.0186 | 77.50 | 1119.4 |
| quartz | A | off | 0 | 0.00000 | 0.0000 | 15.53 | 341.0 |
| quartz | orig_B | relative | 18 | 0.01473 | 0.0146 | 16.76 | 342.8 |
| quartz | fixed_B | spectral_fixed_physical | 142 | 0.03362 | 0.0334 | 16.69 | 342.8 |

The candidate adds no learned parameters: B/C has 2,365,642 total (spectral module 8,026, 0.34%); A has 2,357,616. The spectral Fourier phase/aggregation cost grows with the number of selected modes K (and target atom count N): phase construction is O(NK), coefficient aggregation/reconstruction O(NKC) for channel dimension C. With a fixed physical cutoff, K grows with cell volume (∝ 8× for 2×2×2 in 3D in the continuum limit; actual counts above are 8× / 7.89×), so the asymptotic step cost is not linear in N. Keeping parameters constant or reporting only two sizes does not prove linear computational scaling.

## Full rollout timing (shared GPU, noisy)

| config | 500 ps complete | full-step seconds (from log) |
|---|---|---:|
| A | yes | 0.1414 |
| orig_B | yes | 0.1197 |
| fixed_B | yes | 0.1082 |

Full-step timings come from the 500 ps launch logs and include thermostat, graph construction, model and output I/O; they are affected by shared-GPU contention and must not be used as a clean scaling law. The forward benchmark above is the matched operator comparison.

## Formal Water VAL300/VAL900 matched controls

B/C VAL300 and VAL900 2.5 ns controls were launched under the same `round6-com-v1` protocol and pre-fixed initial states (seed 42). They are additional initial-state controls, not independent training seeds or independent thermostat seeds; within-trajectory time blocks are not independent replicates. If not complete at report time they are labeled running/partial and are not mixed into the completed VAL0/VAL600 statistics.

