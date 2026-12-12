# WATER_RESULTS_V2

## Frozen v1 reference

- 6 Å mass-weighted DSRT, two 2.5 ns NVT trajectories.
- VAL0 D 1–10 ps `0.1327`, 50–400 ps `0.1357`, block `0.1285 ± 0.0189 Å²/ps`.
- VAL600 D 1–10 ps `0.1305`, 50–400 ps `0.1386`, block `0.1278 ± 0.0233 Å²/ps`.
- Reference MD `0.1845`, TrajCast `0.2175 Å²/ps` under the matched 1–10 ps
  definition. The v1 under-diffusion is ~28–29% vs source MD.
- 22-window VDOS H/O vs MD: VAL0 `0.9637 ± 0.0053 / 0.9787 ± 0.0038`;
  VAL600 `0.9627 ± 0.0063 / 0.9781 ± 0.0047`.
- COM Green–Kubo VAL0: variance `39.27 Å²/ps²`, D `0.1493 / 0.1419 / 0.1398
  Å²/ps` for 0–0.5/1/2 ps. This agrees with the MSD D, so the deficit is a
  correlation-time/transport effect, not a Green–Kubo integration artifact.
- Kinetic partition: translation/rotation low, internal high by ~0.25 eV.

## Current-Only paired result

VAL0/seed42 and VAL600/seed43, 0.5 ns:

| state | model | O–O RDF | D 50–400 ps | block D |
|---|---|---:|---:|---:|
| VAL0 | Full | 0.0328 | 0.1567 | 0.1476 ± 0.0416 |
| VAL0 | Current-Only | 0.0508 | 0.0924 | 0.1032 ± 0.0170 |
| VAL600 | Full | 0.0326 | 0.1481 | 0.1454 |
| VAL600 | Current-Only | 0.0541 | 0.0944 | 0.1069 ± 0.0179 |

Final endpoint: Current-Only pos/vel `4.7236e-4 Å` / `1.7678e-4 Å/fs` vs
Full `4.5063e-4` / `1.6022e-4`. Proposal is slightly better in the control;
refinement gain is smaller. Predicted-future conditioning is a refinement and
long-time mechanism.

## DSRT-C v2 training

Six 50k-update runs (A/B/C on Water and Quartz) launched from frozen v1
checkpoints. Water:

- A: ordinary continuation, `collective_context=off`.
- B: `spectral_future`.
- C: `spectral_current` (trained after B showed gains; control).
- 80 epochs, batch 8, peak LR 1e-4, warmup 2000, cosine to 1e-5.
- Training logs: `logs/dsrt_c_v2_water_{A,B,C}_50k.log`.
- Endpoint TEST is reserved for the final selected candidates; VAL is used for
  development.

## V2 endpoint result

| model | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | selected | train time |
|---|---:|---:|---:|---:|
| frozen v1 | 4.5063e-4 | 1.6022e-4 | 400 | — |
| A (off, 50k) | 4.4472e-4 | 1.5799e-4 | 79 / 49,375 | 5.11 h |
| B (spectral_future, 50k) | **4.2592e-4** | **1.5147e-4** | 76 / 47,500 | 3.98 h |
| C (spectral_current, 50k) | 4.2303e-4 | 1.5044e-4 | 79 / 49,375 | 4.63 h |

A improves frozen v1 by 1.3%/1.4%; B improves by 5.5%/5.5%. Against the
matched A continuation, B improves 4.2% position and 4.1% velocity. The
spectral collective context therefore contributes beyond the extra 50k
updates. C is 0.7% better than B on the Water endpoint, so a matched 100 ps
C rollout was run. C passed 100 ps but failed at 0.5 ns (see below), so the
endpoint gain is not robust. Quartz C is 0.5% worse than Quartz B, so no
architecture conclusion is drawn from endpoint alone.

Proposal and center-of-mass errors:

| quantity | A (off) | B (future) |
|---|---:|---:|
| proposal pos RMSE (Å) | 1.9051e-3 | **1.8179e-3** |
| proposal vel RMSE (Å/fs) | 6.8657e-4 | **6.6335e-4** |
| COM displacement RMSE (Å) | 7.0014e-5 | **6.6001e-5** |
| COM velocity RMSE (Å/fs) | 2.6245e-5 | **2.4843e-5** |

## 100 ps NVT (VAL0/seed42, matched protocol)

| quantity | frozen v1 | A (off, 50k) | B (spectral_future, 50k) |
|---|---:|---:|---:|
| T (K) | 300.78 ± 17.78 | 302.12 ± 17.81 | 300.64 ± 17.8 |
| translation KE | 2.350 | 2.184 | 2.483 |
| rotation KE | 2.358 | 2.306 | 2.486 |
| internal KE | 2.670 | 2.933 | 2.423 |
| O–O RDF RMSE | 0.0444 | 0.0872 | **0.0318** |
| O–H RDF RMSE | 0.0300 | 0.0514 | **0.0187** |
| H–H RDF RMSE | 0.0276 | 0.0450 | **0.0179** |
| O D 1–10 ps | 0.1379 | 0.0911 | **0.2056** |
| O D 2–8 ps | 0.1371 | 0.0902 | **0.2105** |
| block D | 0.1512 ± 0.0641 | 0.0868 ± 0.0396 | **0.2145 ± 0.0671** |

This is the central v2 result. The ordinary 50k continuation (A) degrades the
long-time kinetic partition, RDF and diffusion despite improving endpoint
accuracy. B restores the reference-like partition (internal KE 2.42 vs
reference 2.40), improves all RDFs, and moves D from 0.138 to 0.206–0.214,
slightly above the target 0.17–0.20 but within the source MD/TC range
(0.185–0.218). The spectral collective context is doing real physical work.

### C (spectral_current) 100 ps check

C was trained because B was meaningful; its endpoint is 0.7% better than B.
The matched 100 ps VAL0 rollout gives:

| quantity | A (off) | B (future) | C (current) |
|---|---:|---:|---:|
| T (K) | 302.12 | 300.64 | 298.67 |
| translation/rotation/internal KE | 2.184/2.306/2.933 | 2.483/2.486/2.423 | 2.480/2.408/2.444 |
| O–O / O–H / H–H RDF | 0.0872/0.0514/0.0450 | 0.0318/0.0187/0.0179 | **0.0244/0.0144/0.0159** |
| O D 1–10 ps | 0.0911 | 0.2056 | 0.1733 |
| O D 2–8 ps | 0.0902 | 0.2105 | 0.1706 |
| block D | 0.0868 ± 0.0396 | 0.2145 ± 0.0671 | **0.1904 ± 0.0681** |

C preserves the reference-like kinetic partition and gives the best RDF and a
diffusion inside the target at 100 ps. However, the matched 0.5 ns C run
**fails after ~250 ps**: 1 ps-origin MSD stays normal (`1.5–1.9 Å²`) through
200 ps, then jumps to `16–25 Å²` for origins after 250 ps. The full-window
fit gives super-diffusive D `597/631/651 Å²/ps` on
50–400/100–400/200–400 ps (block estimate `95.2 ± 86.2`), with
T `299.22 ± 17.41 K`, trans/rot/int KE `2.920/2.169/2.261`, and RDF
`0.1081/0.0659/0.0546`. The mechanism is a **runaway total linear
momentum**: total COM momentum grows from `~1e-5` to `~5 amu Å/fs` by
250–500 ps, while every H remains ~`1.0 Å` from its assigned O (no H
exchange). C is rejected as a long-time Water candidate; its 100 ps result
was pre-transition. Quartz C is a separate case (stable at 1 ns).

## 0.5 ns NVT, two matched initial states

| state | model | T (K) | trans/rot/int KE | O–O / O–H / H–H RDF | O D 50–400 ps | block D |
|---|---|---:|---|---:|---:|---:|
| VAL0/42 | v1 | 300.19 | 2.343 / 2.368 / 2.629 | 0.0328 / 0.0185 / 0.0207 | 0.1567 | 0.1476 ± 0.0416 |
| VAL0/42 | B (2.5 ns segment) | 300.45 | 2.481 / 2.459 / 2.447 | **0.0166 / 0.0096 / 0.0095** | **0.2224** | **0.2006 ± 0.0328** |
| VAL0/0 | B (extra seed) | 300.58 | 2.446 / 2.444 / 2.487 | 0.0141 / 0.0079 / 0.0098 | 0.1802 | 0.1816 ± 0.0210 |
| VAL600/43 | v1 | 300.01 | 2.346 / 2.378 / 2.618 | 0.0326 / 0.0188 / 0.0192 | 0.1481 | 0.1454 |
| VAL600/43 | B | 300.19 | 2.460 / 2.467 / 2.444 | **0.0145 / 0.0089 / 0.0087** | **0.2367** | **0.1911 ± 0.0310** |

The matched VAL0/seed42 B control is the first 100,001 frames of the 2.5 ns
VAL0 run; the separate seed-0 VAL0 run is retained as an extra realization. B is stable on both states, with reference-like kinetic partition
and a large improvement in RDF. The VAL0 block D `0.1816` is inside the target
`0.17–0.20`; VAL600 block D `0.1911` is also inside, while its 50–400 ps fit
is higher (`0.2367`) due to a long transient.

## 2.5 ns NVT, VAL0/seed42

| quantity | B (spectral_future) |
|---|---:|
| T (K) | 300.55 ± 17.75 |
| translation/rotation/internal KE (eV) | 2.467 / 2.453 / 2.460 |
| O–O / O–H / H–H RDF RMSE | 0.0134 / 0.0080 / 0.0090 |
| O D 1–10 ps | 0.1923 |
| O D 2–8 ps | 0.1922 |
| O D 50–400 ps | 0.1911 |
| O D 100–1000 ps | 0.1820 |
| O D 500–2000 ps | 0.1815 |
| O D 1000–2250 ps | 0.1980 |
| 100 ps block D (24 blocks) | **0.1883 ± 0.0368** |

The long trajectory converges to D `0.181–0.191 Å²/ps` on the 0.5–2 ns
windows, comfortably inside the target `0.17–0.20` and close to the source
MD value `0.1845`. Kinetic partition remains reference-like and the RDF
improves slightly with length. This is a clean 2.5 ns trajectory.

### VAL600 2.5 ns independent-state replication

The matched VAL600/seed43 run does **not** remain in the same regime:

| quantity | B VAL600 2.5 ns |
|---|---:|
| T (K) | 302.85 ± 19.69 |
| translation/rotation/internal KE | 2.487 / 2.362 / 2.582 |
| O–O / O–H / H–H RDF | 0.0449 / 0.0198 / 0.0408 |
| O D 1–10 / 2–8 ps | 0.3248 / 0.3252 |
| O D 50–400 / 100–1000 ps | 0.2711 / 0.2289 |
| O D 500–2000 / 1000–2250 ps | 0.2804 / 0.3030 |
| 100 ps block D (24 blocks) | 0.3181 ± 0.2134 |

The first 17 blocks (0–1.7 ns) are `0.15–0.24 Å²/ps`, inside/just above the
target. The last 7 blocks (1.7–2.5 ns) jump to `0.40–0.93 Å²/ps`. The
temperature rises from `298.75 ± 17.69 K` before 1.5 ns to
`307.33 ± 21.87 K` after 1.8 ns. The 0.5 ns VAL600 result was entirely
pre-transition.

This means B substantially improves short- and intermediate-time Water
physics and gives one clean 2.5 ns state (VAL0), but it does **not** fully
eliminate the state-dependent long-time instability. VAL600 transitions after
~1.7 ns. The v2 Water claim must therefore be limited to a development
candidate with a demonstrated clean state, not universal 2.5 ns stability.

## Late-transition diagnosis and controlled branches (Round 3)

The VAL600 2.5 ns failure was analyzed in detail in
`WATER_STABILITY_DIAGNOSTICS_V2.md`. The first sustained anomaly is at
`1803.5 ps`: H atoms remain bound (~1.0 Å to the nearest O) but exchange
oxygens (2 at 1806 ps, 8 at 1820 ps, 10 at 1900 ps). This is a spurious
hydrogen identity/proton-transfer cascade, not free-H dissociation. COM
momentum is negligible; the thermostat is not the trigger. Refinement
correction and collective residual norms amplify after the H exchange.

B0–B3 controlled branches from 1.5 ns (Tdamp 50/100/250 fs; linear momentum
removal off/on; 800 ps each) all remained normal; the event was not
reproduced. They preserve D `0.183–0.197`, RDF `0.014–0.017`, VDOS
`0.986–0.991`, and kinetic partition. Longer damping reduces thermostat
noise but does not help; linear-momentum removal is safe but cannot address
the H-transfer cause. See `STABILITY_CONTROLS_V2.md`.

## VDOS / VACF (4 × 100 ps windows, 0.5 ns runs)

| state | H vs MD | O vs MD | H vs TC | O vs TC | VACF integral (fs) |
|---|---:|---:|---:|---:|---:|
| VAL0 B | 0.9868 ± 0.0023 | 0.9909 ± 0.0014 | 0.9812 ± 0.0042 | 0.9832 ± 0.0017 | 1.242 ± 0.078 |
| VAL600 B | 0.9902 ± 0.0007 | 0.9920 ± 0.0005 | 0.9868 ± 0.0002 | 0.9857 ± 0.0016 | 1.338 ± 0.052 |

Both states preserve the vibrational spectrum better than v1
(`0.9637/0.9787` H/O vs MD at VAL0 and `0.9627/0.9781` at VAL600). The VACF
integral is larger than v1 (`0.958/0.926 fs`) and consistent with the higher
short-time diffusion, so the transport improvement is not achieved by
distorting the spectrum.

## 10 ps NVE (VAL0, stored velocities)

The Forecast `nve` mode does not integrate conservative forces; it advances
positions/velocities from the learned propagator. It is therefore a
propagator-drift check, not an energy-conservation proof. B starts at
`289.12 K` and gives production T `323.38 ± 17.31 K`, kinetic-temperature
drift `+2.95 K/ps` (`+0.073 eV/ps` kinetic). The frozen v1 reference under its
own NVE protocol drifts `+3.14 K/ps`, so B is not worse; the NVT results above
remain the physical stability evidence.
