# Quartz Full vs Current-Only mechanism results

Date: 2026-12-02  
Experiment: `experiments/r3_quartz_mechanism_20261202`  
Frozen Full: `r3_opt_mass_20261127/quartz30/best.pt`

## 1. Matched training

Current-Only completed 250,000 updates / 400 epochs in 23,280 s on the
authorized run. Config is identical to Full except
`model.relation_conditioning="current_only"`; seed 20261102, cache and splits
identical, batch 8, FP32, AdamW AMSGrad, lr 3e-4/warmup-cosine, proposal weight
0.02, clip 10, mass-weighted endpoint supervision, endpoint + offline energy
validation selection. Parameters: 2,357,616 in both.

Test endpoint (1,000 samples):

| model | pos RMSE (Å) | vel RMSE (Å/fs) | pos MAE (Å) | vel MAE (Å/fs) |
|---|---:|---:|---:|---:|
| Full | **0.0017764** | **0.00012088** | **0.0014083** | **9.5735e-5** |
| Current-Only | 0.0018330 | 0.00012347 | 0.0014544 | 9.7811e-5 |

Full is 3.1% better in position RMSE and 2.1% better in velocity RMSE.
Per species (test):

| species | Full pos/vel RMSE | Current-Only pos/vel RMSE |
|---|---|---|
| O (8) | **0.0018646 / 0.00012854** | 0.0019195 / 0.00013131 |
| Si (14) | **0.0015824 / 0.00010382** | 0.0016419 / 0.00010600 |

## 2. Short autonomous prediction (999 test starts)

| horizon | Full pos RMSE | Current pos RMSE | Full vel RMSE | Current vel RMSE |
|---:|---:|---:|---:|---:|
| 30 fs | **0.0017763** | 0.0018329 | **0.00012088** | 0.00012347 |
| 60 fs | **0.0039324** | 0.0040909 | **0.00018793** | 0.00019283 |
| 120 fs | **0.0085923** | 0.0091130 | **0.00029747** | 0.00030611 |
| 240 fs | **0.0182051** | 0.0198940 | **0.00049394** | 0.00051240 |

Full's position advantage grows from 3.2% at 30 fs to 9.3% at 240 fs;
velocity advantage grows from 2.1% to 3.7%. This is a consistent short-horizon
prediction advantage, but it is small in absolute terms and based on one seed.

## 3. Physical screens

### 20 ps NVE

| start | model | T (K) | KE (eV) | Si–O RDF | O–O RDF | O/Si VDOS | ΔE (eV) |
|---|---|---:|---:|---:|---:|---:|---:|
| val07 | Full | 290.6 | 6.047 | 0.030 | 0.024 | 0.954/0.948 | +0.067 |
| val07 | Current-Only | 293.9 | 6.117 | 0.095 | 0.027 | 0.963/0.951 | +0.101 |
| val08 | Full | 291.5 | 6.067 | 0.183 | 0.016 | 0.966/0.963 | +1.423 |
| val08 | Current-Only | 286.2 | 5.956 | 0.154 | 0.014 | 0.937/0.946 | +0.785 |

### 100 ps NVE

| start | model | T (K) | KE (eV) | Si–O RDF | O–O RDF | O/Si VDOS | ΔE (eV) | drift (meV/atom/ps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val07 | Full | 309.4 | 6.438 | 0.256 | 0.021 | 0.956/0.959 | +1.319 | 0.019 |
| val07 | Current-Only | 314.8 | 6.551 | 0.298 | 0.023 | 0.950/0.959 | +0.401 | 0.036 |
| val08 | Full | 316.4 | 6.584 | 0.372 | 0.031 | 0.950/0.956 | +2.456 | 0.149 |
| val08 | Current-Only | 309.3 | 6.437 | 0.313 | 0.024 | 0.952/0.957 | +1.554 | 0.078 |

NVE energy drift is mixed: Full is better on val07; Current-Only is better on
val08. Both heat relative to the reference at 100 ps; neither establishes
long-time NVE credibility.

### 100 ps NVT (50 ps thermalization, CSVR τ=100 fs)

| start | model | T (K) | KE (eV) | Si–O RDF | O–O RDF | O/Si VDOS | O/Si VACF |
|---|---|---:|---:|---:|---:|---:|---:|
| val07 | Full | 299.9 | 6.240 | **0.115** | **0.024** | **0.961/0.962** | **0.0113/0.0139** |
| val07 | Current-Only | 299.7 | 6.237 | 0.133 | 0.035 | 0.951/0.951 | 0.0116/0.0150 |
| val08 | Full | 300.6 | 6.255 | **0.105** | **0.021** | 0.960/0.953 | 0.0119/0.0144 |
| val08 | Current-Only | 300.6 | 6.256 | 0.130 | 0.029 | **0.961/0.958** | **0.0107/0.0143** |

Both are stable and at 300 K. Full has better RDF on both starts and better
VDOS/VACF on val07; val08 VDOS is essentially tied, with Current-Only slightly
better in O and worse in Si. The physical differences are modest.

## 4. 15 ns NVT

Both models completed the established val07 protocol: 1.5 ns thermalization +
15 ns production, 30 fs, CSVR τ=100 fs. The Full result is the existing
validated trajectory; Current-Only was run with the identical protocol.

| metric | Full | Current-Only | Reference |
|---|---:|---:|---:|
| mean temperature (K) | 300.30 | 300.38 | 299.45 |
| total KE (eV) | 6.2496 | 6.2512 | 6.2318 |
| temperature block-mean std (K) | 1.06 | 1.16 | 0.70 |
| Si–O RDF RMSE | **0.1482** | 0.1633 | — |
| O–O RDF RMSE | **0.0242** | 0.0278 | — |
| O VDOS | **0.9627** | 0.9502 | — |
| Si VDOS | 0.9601 | **0.9611** | — |
| O VACF RMSE | **0.0047** | 0.0052 | — |
| Si VACF RMSE | 0.0066 | **0.0062** | — |

Full is better on Si–O/O–O RDF and O VDOS/VACF; Current-Only is marginally
better on Si VDOS/VACF. Both are stable at 300 K for 16.5 ns. The differences
are small and do not establish a large physical advantage.

Throughput: Current-Only 15 ns `117.9 ns/day` on the available shared L40S;
Full's historical 15 ns run was `267 ns/day` on a free L40S. Hardware/co-tenancy
differ, so this is not a speedup comparison.

## 5. Timing

Fresh same-code measurements:

| run | Full | Current-Only |
|---|---:|---:|
| 20 ps NVE val07 | 230.1 ns/day | 153.2 ns/day |
| 100 ps NVE val07 | 93.7 ns/day | 156.6 ns/day |
| 100 ps NVT val07 | 131.2 ns/day | 40.0 ns/day |
| paired 20 ps NVE, same GPU | 24.05 ns/day | 24.37 ns/day |

GPU co-tenancy differed substantially between the first three rows; they are
not formal architecture speedups. The paired same-GPU run is the useful
comparison and shows no material difference (`24.05` vs `24.37 ns/day`, within
run noise). No efficiency advantage is claimed.

### Potential-energy distribution, 100 ps NVE

| start/model | PE mean (eV) | PE std (eV) | reference mean (eV) |
|---|---:|---:|---:|
| val07 Full | -3135.448 | 0.398 | -3135.919 |
| val07 Current-Only | -3135.357 | 0.394 | -3135.919 |
| val08 Full | -3135.285 | 0.542 | -3136.130 |
| val08 Current-Only | -3135.434 | 0.420 | -3136.130 |

## 6. Interpretation

- Full has a small but consistent endpoint and short-horizon prediction
  advantage over Current-Only; position advantage grows from 3.2% at 30 fs to
  9.3% at 240 fs. This is the strongest evidence for the relation mechanism.
- Physical behavior is mixed. Full is better in 100 ps and 15 ns NVT RDF/VDOS
  on val07; Current-Only has lower NVE energy drift on val08 but worse
  structure on val07. Si VDOS/VACF slightly favors Current-Only at 15 ns.
- No consistent prediction-efficiency advantage is established; timing runs
  were affected by different GPU co-tenancy.
- Full shows a modest prediction advantage, but the physical evidence is not
  decisive and is single-seed. It is not enough to claim dynamic-relation
  conditioning as a validated methodological contribution.
