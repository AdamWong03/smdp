# PHYSICAL_DIAGNOSTICS_V2

## Water v1

- Two 2.5 ns trajectories: VAL0/seed42 and VAL600/seed43.
- Corrected 3D MSD D:
  - VAL0: 1–10 ps `0.1327`, 50–400 ps `0.1357`, block `0.1285 ± 0.0189 Å²/ps`.
  - VAL600: 1–10 ps `0.1305`, 50–400 ps `0.1386`, block `0.1278 ± 0.0233 Å²/ps`.
- Source reference: MD `0.1845`, TrajCast `0.2175 Å²/ps` (1–10 ps).
- 22 × 100 ps VDOS windows:
  - VAL0 H/O vs MD `0.9637 ± 0.0053 / 0.9787 ± 0.0038`.
  - VAL600 H/O vs MD `0.9627 ± 0.0063 / 0.9781 ± 0.0047`.
- VACF integral 0–1 ps: VAL0 `0.958 ± 0.082 fs`; VAL600 `0.926 ± 0.111 fs`.
- Kinetic partition: translation/rotation low, internal high by ~0.25 eV;
  total KE matches the reference.
- Current-Only paired controls: long-time O–O RDF +55–66%, D −30–41%,
  internal-mode error +13%. This is a model-to-model comparison under the
  same protocol.

Molecular-COM VACF/Green–Kubo (native 5 fs sampling, continuous part1,
50 ps thermalization):

| quantity | VAL0 |
|---|---:|
| COM velocity variance | 39.27 Å²/ps² |
| Green–Kubo D, 0–0.5 ps | 0.1493 Å²/ps |
| Green–Kubo D, 0–1 ps | 0.1419 Å²/ps |
| Green–Kubo D, 0–2 ps | 0.1398 Å²/ps |
| MSD D, 50–400 ps | 0.1357 Å²/ps |

The VACF estimate is consistent with the MSD estimate, so the under-diffusion
is not a Green–Kubo integration artifact. The velocity variance is close to
the equipartition value, but the correlation time is short; the missing
diffusion is in the integral/correlation, not a missing velocity variance.
VAL600 native-sampling COM Green–Kubo: variance `39.11 Å²/ps²`, D
`0.1464 / 0.1384 / 0.1333 Å²/ps` for 0–0.5/1/2 ps; MSD D `0.1386`. Both states
agree, so the under-diffusion is a correlation-time/transport deficit, not a
velocity-variance or integration artifact.

## Water v2 (spectral_future B)

Matched 100 ps VAL0/seed42, same protocol as v1/A:

| quantity | v1 | A (off) | B (future) |
|---|---:|---:|---:|
| translation KE (eV) | 2.350 | 2.184 | 2.483 |
| rotation KE (eV) | 2.358 | 2.306 | 2.486 |
| internal KE (eV) | 2.670 | 2.933 | 2.423 |
| O–O RDF RMSE | 0.0444 | 0.0872 | 0.0318 |
| O D 1–10 ps (Å²/ps) | 0.1379 | 0.0911 | 0.2056 |
| block D | 0.1512 ± 0.0641 | 0.0868 ± 0.0396 | 0.2145 ± 0.0671 |

At 0.5 ns B keeps reference-like partition and RDF on VAL0 and VAL600:
VAL0 trans/rot/int `2.446/2.444/2.487`, RDF `0.0141/0.0079/0.0098`,
block D `0.1816 ± 0.0210`; VAL600 `2.460/2.467/2.444`, RDF
`0.0145/0.0089/0.0087`, block D `0.1911 ± 0.0310`. The spectral module
therefore fixes the transport/equipartition degradation seen in the ordinary
continuation, not just the endpoint.

VDOS overlap against source MD is `0.9868/0.9909` (H/O) at VAL0 and
`0.9902/0.9920` at VAL600, better than v1 `0.9637/0.9787` and
`0.9627/0.9781`; the VACF integral rises to `1.24/1.34 fs`, consistent with
the higher diffusion rather than a spectral distortion.

The matched VAL600 2.5 ns run does not replicate the clean VAL0 behavior:
the first 1.7 ns has D `0.15–0.24 Å²/ps`, then the last seven 100 ps blocks
jump to `0.40–0.93 Å²/ps`; T rises from `298.75 ± 17.69 K` to
`307.33 ± 21.87 K`, full-window RDF is `0.0449/0.0198/0.0408`, and the
24-block mean is `0.3181 ± 0.2134`. The first sustained anomaly is at
`1803.5 ps`; H atoms remain ~1.0 Å from the nearest O but exchange oxygens
(2 at 1806 ps, 8 at 1820 ps, 10 at 1900 ps). This is a hydrogen
identity/proton-transfer cascade followed by refinement amplification, not
COM drift. See `WATER_STABILITY_DIAGNOSTICS_V2.md`.

The 2.5 ns VAL0 run gives T `300.55 ± 17.75 K`, trans/rot/int
`2.467/2.453/2.460`, RDF `0.0134/0.0080/0.0090`, and D
`0.1923/0.1911/0.1820/0.1815 Å²/ps` on 1–10/50–400/100–1000/500–2000 ps;
24 × 100 ps blocks give `0.1883 ± 0.0368`. The long-time plateau is stable
and close to the source MD `0.1845`, supporting a genuine transport fix.

C (`spectral_current`) is a cautionary control: 100 ps VAL0 looks excellent,
but the matched 0.5 ns run is normal through ~200 ps and then transitions to
a super-diffusive state (1 ps-origin MSD `16–25 Å²` for origins after 250 ps;
full-window D `597–651 Å²/ps`; RDF `0.108/0.066/0.055`). The total linear
momentum grows from `~1e-5` to `~5 amu Å/fs` while H bonds remain intact; this
is a COM-drift instability, unlike B's H-exchange event.

## Quartz v1

### 100 fs, VAL0

- Stable through 8.5 ns, amorphizes at ~8.7 ns.
- Neighbor persistence 1.00; Si–O coordination 4.0 and bond length 1.564 Å
  survive.
- Tetrahedral rotation 13° at 8.5 ns → 87° at 8.7 ns → ~100° at 9 ns.
- Structure factor ~1.1 → ~0.7.
- Max per-step MIC displacement 0.45 Å / 30 fs; no periodic aliasing.
- BKS energy changes only ~1.6 eV; force RMS 1.70–1.87 eV/Å.
- This is a collective orientational/network instability, not bond breaking.

### VAL0: 30 fs timestep, 75 fs Tdamp

- Stable 15 ns: T `300.20 ± 19.55 K`, MSD plateau `~0.045 Å²`,
  tetrahedral rotation 7–13°, structure factor 0.99–1.17, neighbor
  persistence 1.00.
- Si–O/O–O/Si–Si RDF RMSE `0.1687/0.0642/0.1084` against the official
  snapshot ensemble.
- VDOS species peaks remain at the stable Si (~10.2–10.5 THz) and O
  (~3.7–4.0 THz) positions; no released reference trajectory exists for a
  full overlap score.

### Initial-state robustness at 30 fs timestep, 75 fs Tdamp

| VAL | 0.1 ns | 0.2 ns | 0.5 ns | 1 ns | outcome |
|---:|---:|---:|---:|---:|---|
| 0 | 0.04 | 0.04 | 0.03 | 0.03 | stable 15 ns |
| 300 | 0.04 | 0.79 | 8,086 | ~6,700 | early failure |
| 600 | 0.03 | 0.87 | ~6,500 | — | early failure |
| 900 | 0.03 | 0.04 | 0.04 | 0.03 | stable 1 ns; 13.09 ns extension completed |

The VAL900 extension gives T `300.29 ± 19.63 K`, Si/O MSD at 5 ns
`0.043/0.064 Å²`, and no diffusive drift, confirming a genuine plateau rather
than a slow collapse.

VAL600 fails with Gaussian and stored velocities; its one-step endpoint error
(`2.28e-3 Å`, `1.47e-4 Å/fs`) and initial BKS state are normal. VAL300 also
fails at ~0.2 ns. The failure is a state-dependent collective propagator
instability, not a bad graph/label or Gaussian initialization artifact.

## Quartz v2 (spectral_future B)

- 1 ns screen (30 fs timestep, 75 fs Tdamp): 8/8 VAL frames stable; tetrahedral rotation 9–19°,
  structure factor minimum 0.96–1.14, local MSD plateau ~0.03–0.13 Å².
- Matched A: 4/8 stable; VAL150/300/600/1050 collapse at 0.2–0.5 ns.
- 15 ns extension VAL300: T `301.12 ± 19.13 K`, persistence 1.00, tetrahedra
  intact 1.00, structure factor `1.03–1.28`, Si/O MSD at 5 ns
  `0.069/0.131 Å²` with D ≈ 0. The tetrahedral rotation distribution broadens
  to 24–31° mean by 10–15 ns but does not collapse.
- 15 ns extension VAL600: T `301.42 ± 19.14 K`, persistence 1.00, tetrahedra
  intact 1.00, structure factor `1.04–1.42`, Si/O MSD at 5 ns
  `0.059/0.109 Å²` with D ≈ 0; rotation broadens to 27–28° mean but no
  collapse. Both 15 ns states pass.

## Interpretation

- Water v2 B: short/intermediate transport, kinetic partition, RDF and VDOS
  are restored; one 2.5 ns state is clean, but VAL600 transitions after
  ~1.7 ns to a faster-diffusing/heated state. Water long-time stability is
  therefore improved but still state-dependent, not universal.
- Quartz v1: endpoint accuracy and local bonding are good; long-time
  stability is damping- and initial-state-dependent. 2/4 tested states fail
  early at 75 fs.
- Quartz v2 B: the spectral collective context removes the early failures on
  all eight tested initial states at 1 ns, indicating that the missing
  ingredient was a nonlocal collective mode rather than a local bond or
  integration defect.
- The diagnostics support a collective/slow-mode explanation, but the
  100 fs failure alone is not sufficient evidence; the 75 fs val0 success and
  val300/600 failures together are.
