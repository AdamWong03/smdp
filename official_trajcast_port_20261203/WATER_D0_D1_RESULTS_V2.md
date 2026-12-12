# WATER_D0_D1_RESULTS_V2

## Training

D0 and D1 both initialize from the same frozen B checkpoint
(`runs/dsrt_c_v2_water_B_50k/best.pt`), same seed/data order, batch 8, FP32,
AdamW AMSGrad, weight decay 0, clip 10, peak LR 3e-5, 2,000 warmup, cosine to
1e-5, 20,000 optimizer steps.  D1 adds the local relative-motion term with
`λ = 0.3578028` (15% relative gradient share; see
`RELATIVE_MOTION_LOSS_V2.md`).

| run | selected | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | VAL pos RMSE | VAL vel RMSE |
|---|---:|---:|---:|---:|---:|
| B | 76 / 47,500 | 4.2592e-4 | 1.5147e-4 | 7.4337e-4 | 2.6328e-4 |
| D0 | 28 / 17,500 | 4.1865e-4 | 1.4733e-4 | 7.3113e-4 | 2.5615e-4 |
| D1 | 29 / 18,125 | **4.1286e-4** | 1.4772e-4 | **7.2165e-4** | 2.5723e-4 |

Local VAL metrics:

| model | local dq mean (Å) | local dv mean (Å/fs) | O–H bond MAE (Å) | angle MAE (deg) |
|---|---:|---:|---:|---:|
| B | 8.716e-4 | 3.096e-4 | 3.186e-4 | 0.03857 |
| D0 | 8.580e-4 | 3.013e-4 | 3.205e-4 | 0.03772 |
| D1 | **8.460e-4** | 3.016e-4 | **3.047e-4** | **0.03764** |

D1 improves endpoint position and O–H bond/local displacement over D0. It
does not improve local velocity error. The local gain is real but small.

## 0.5 ns matched screen

Protocol: 5 fs, NVT, Tdamp 50 fs, angular removal every 100, stored initial
velocities, VAL0/seed42 and VAL600/seed43, 100,000 steps.  B values use its
existing matched-state results: the seed-42 B VAL0 control is the first
100,001 frames of the 2.5 ns VAL0 run; VAL600 is seed43. The separate seed-0
VAL0 0.5 ns run is retained only as an extra realization.

| state | model | T (K) | trans/rot/int KE | O–O / O–H / H–H RDF | D fits 50–400 / 100–400 / 200–400 | block D |
|---|---|---:|---|---:|---:|---:|
| VAL0 | B (seed42 segment) | 300.45 | 2.481 / 2.459 / 2.447 | 0.0166 / 0.0096 / 0.0095 | 0.2224 / 0.2278 / 0.2597 | 0.2006 ± 0.0328 |
| VAL0 | D0 | 300.73 | 2.357 / 2.358 / 2.669 | 0.0364 / 0.0219 / 0.0212 | 0.1288 / 0.1297 / 0.1318 | 0.1323 ± 0.0331 |
| VAL0 | D1 | 306.08 | 2.302 / 2.419 / 2.797 | 0.0454 / 0.0243 / 0.0247 | 0.1459 / 0.1448 / 0.1400 | 0.1362 ± 0.0139 |
| VAL600 | B (seed43) | 300.19 | 2.460 / 2.467 / 2.444 | 0.0145 / 0.0089 / 0.0087 | 0.2367 | 0.1911 ± 0.0310 |
| VAL600 | D0 | 300.43 | 2.359 / 2.345 / 2.672 | 0.0316 / 0.0200 / 0.0185 | 0.1214 / 0.1195 / 0.1158 | 0.1392 ± 0.0341 |
| VAL600 | D1 | 305.89 | 2.315 / 2.418 / 2.779 | 0.0449 / 0.0251 / 0.0263 | 0.1537 / 0.1542 / 0.1483 | 0.1162 ± 0.0354 |

VDOS/VACF from 4 × 100 ps windows:

| state | model | VDOS H/O vs MD | VACF integral (fs) |
|---|---|---|---:|
| VAL0 | B (seed42 segment) | 0.9870 / 0.9907 | 1.353 |
| VAL0 | D0 | 0.9627 / 0.9808 | 0.944 |
| VAL0 | D1 | 0.9579 / 0.9746 | 0.914 |
| VAL600 | B | 0.9902 / 0.9920 | 1.338 |
| VAL600 | D0 | 0.9610 / 0.9807 | 0.983 |
| VAL600 | D1 | 0.9596 / 0.9754 | 0.920 |

No O–H identity exchange occurred in any of the four 0.5 ns D0/D1 screens
(`max assigned O–H < 1.18 Å`, zero exchange). The failure of the screen is
therefore **not** an H-transfer event; it is a loss of the target transport /
kinetic partition under the 20k continuation.

## Screening decision

Both D0 and D1 fail the 0.5 ns screen:

- D drops to `0.12–0.15 Å²/ps`, below the target `0.17–0.20` and far below B.
- Internal KE rises to `2.67–2.80 eV` (B `2.44–2.49`).
- RDF RMSE increases by 2–3×.
- VDOS overlap falls from `0.986–0.992` to `0.958–0.981`; VACF integral falls
  from `1.24–1.34` to `0.91–0.98 fs`.

D1 is not better than D0 on the physical screen; it is slightly worse on
temperature, internal KE, RDF and VDOS. Therefore **no D0/D1 2.5 ns expansion
was launched**: the pre-registered rule was to expand only candidates that
pass the 0.5 ns screen. The existing B 2.5 ns results remain the long-time
Water reference. Running six 2.5 ns trajectories for a candidate that already
fails at 0.5 ns would not answer the stability question and would consume
resources without a valid hypothesis.

## Interpretation

- The local relative-motion term does what it was designed to do at the
  endpoint: D1 has the best position, local displacement and O–H bond error.
- At the 20k / LR 3e-5 budget, the **continuation itself** damages the
  long-time kinetic partition and transport, as the earlier 50k A
  continuation did. The relative term does not prevent this.
- A smaller learning rate, parameter isolation (e.g., adapters/heads only), or
  a rehearsal/regularization term that preserves the B transport basin would
  be a different next-round experiment; this round did not authorize a
  hyperparameter search.
- D1 is not a frozen replacement for B. The Round-4 Water result is a
  **negative screening result with a positive local-control result**, not a
  stability improvement.
