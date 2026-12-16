# ROUND10_WATER_SUPER_500PS

Round-10 task 1: matched 500 ps zero-shot rollouts on the independently equilibrated 1536-atom Water supercell. Same initial state (`size_generalization/water_super_initial.extxyz`), round6-com-v1 Water protocol (5 fs, 50 fs CSVR, linear every step, angular every 100), seed 42. A/off, orig_B (relative cutoff), fixed_B (`spectral_fixed_physical`); frozen checkpoints, no retraining. Reference is the length-matched 1536-atom Reference MD (500 ps), not the 192-atom diffusion.

## Reference MD (1536 atoms, 500 ps)

- T = 300.20 ± 6.24 K; KE trans/rot/int = 19.91/19.88/19.63 eV.
- Oxygen block D (5 x 100 ps blocks, 10–90 ps fits) = 0.2259 ± 0.0164 Å²/ps; full fit 50–400 ps = 0.2345 Å²/ps.
- Molecular-COM VACF integral 0–1 ps = 0.0313 ps; first zero = 0.2 ps.

## Matched 500 ps rollouts

| config | T (K) | O–O/O–H/H–H RDF RMSE | KE trans/rot/int (eV) | block D ± std (Å²/ps) | fit D 50–400 ps | MSD 1/10/100/end ps (Å²) | VACF int 0–1 ps / zero (ps) | H events | step (s) |
|---|---:|---|---:|---|---:|---|---:|---|---:|
| reference | 300.20 ± 6.24 | 0.0109/0.0066/0.0065 | 19.910/19.878/19.633 | 0.2259 ± 0.0164 | 0.2345 | 2.059/14.532/137.16/677.32 | 0.0313/0.20 | none (max 0) | NA |
| A | 420.45 ± 61.87 | 0.5780/0.2659/0.7226 | 55.797/14.443/13.639 | 4.6662 ± 1.6199 | 4.6985 | 20.916/268.305/2903.02/13318.64 | 0.0928/4.30 | 43.0 (max 1019) | 0.1414 |
| orig_B | 316.18 ± 39.96 | 0.0910/0.0590/0.1059 | 26.280/20.103/16.073 | 1.0184 ± 1.3573 | 0.5689 | 5.922/58.976/402.95/2945.49 | 0.0605/0.30 | 408.8 (max 832) | 0.1197 |
| fixed_B | 300.12 ± 6.35 | 0.0327/0.0208/0.1073 | 20.774/20.127/18.428 | 0.2838 ± 0.0195 | 0.2701 | 2.358/17.897/167.50/837.60 | 0.0340/0.20 | none (max 0) | 0.1082 |

## Geometry / Maxwell check and topology

| config | bond (Å) | angle (deg) | O/H velocity std ratio | max assigned O–H (Å) |
|---|---:|---:|---|---:|
| reference | 1.0311 | 107.67 | 1.001/0.999 | 1.158 |
| A | 9.3696 | 91.74 | 1.472/0.644 | 21.426 |
| orig_B | 2.0391 | 106.67 | 1.121/0.933 | 21.302 |
| fixed_B | 1.0335 | 109.17 | 1.020/0.989 | 1.179 |

## Shared-k density/velocity collective dynamics

| dataset | F RMSE (0.1–2 ps) | CL RMSE | CT RMSE | spectrum RMSE |
|---|---:|---:|---:|---:|
| water_super_A_500ps | 0.104 | 0.046 | 0.102 | 0.009 |
| water_super_orig_B_500ps | 0.083 | 0.017 | 0.039 | 0.008 |
| water_super_fixed_B_500ps | 0.036 | 0.014 | 0.011 | 0.005 |

Details by shell, lag, direction, block and reference window variation are in `ROUND10_COLLECTIVE_DYNAMICS.md`.

## Spectral operator mode coverage and cost

| variant | operator | Water 2x2x2 modes | k cutoff (Å⁻¹) | residual scalar relative | forward ms median (GPU) | peak MB |
|---|---|---:|---:|---:|---:|---:|
| A | off | 0 | 0.0000 | 0.0000 | 61.44 | 1117.8 |
| orig_B | relative | 32 | 0.5060 | 0.0096 | 97.28 | 1119.4 |
| fixed_B | spectral_fixed_physical | 256 | 1.0120 | 0.0186 | 77.50 | 1119.4 |

Fixed physical cutoff/K_train values are explicit in `configs/spectral_fixed_physical.json` (Water cutoff 1.012013 Å⁻¹, K_train 32, 2x2x2 modes 256). Full step time from the 500 ps logs is reported when available; it is affected by shared-GPU contention. Parameter count is unchanged by the candidate; modes grow 32→256 and the theoretical Fourier cost scales with K and directions, so two-size timings are not a proof of linear complexity scaling.

