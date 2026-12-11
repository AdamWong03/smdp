# QUARTZ_RESULTS_V2

## Frozen v1 reference

- Official 30 fs Quartz, 4.5 Å, mass-weighted DSRT.
- TEST endpoint: pos `2.1224e-3 Å`, vel `1.4021e-4 Å/fs` vs published
  `1.7907e-3` / `1.4471e-4` (1.19× position, 0.97× velocity).
- 100 fs VAL0 NVT: stable through 8.5 ns, amorphizes at ~8.7 ns; tetrahedral
  rotation 13°→87°→~100°, structure factor ~1.1→0.7, neighbor persistence
  1.00, Si–O bonds/4-fold coordination intact, periodic continuity verified.
- 75 fs VAL0 NVT: stable 15 ns, T `300.20 ± 19.55 K`, MSD plateau
  `~0.045 Å²`, tetrahedral rotation 7–13°, structure factor 0.99–1.17,
  Si–O/O–O/Si–Si RDF RMSE `0.1687/0.0642/0.1084`.
- 75 fs initial-state screen:
  - VAL0 stable 15 ns;
  - VAL300 fails ~0.2 ns;
  - VAL600 fails ~0.2 ns (also with stored velocities);
  - VAL900 stable 1 ns; 15 ns extension completed.
  Two of four states fail early; the failure is not explained by initial
  energy, force RMS, one-step endpoint error, or Gaussian initialization.
- Historical Full checkpoint is stable 15 ns on a 7.8% larger cell
  (2192.5 vs 2034.1 Å³), tetrahedral rotation 5–8°; it is not a same-data
  control.

## DSRT-C v2 endpoint result

| model | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | selected | train time |
|---|---:|---:|---:|---:|
| frozen v1 | 2.1224e-3 | 1.4021e-4 | 399 | — |
| A (off, 50k) | 2.0755e-3 | 1.3675e-4 | 78 / 48,750 | 1.25 h |
| B (spectral_future, 50k) | **2.0165e-3** | **1.3032e-4** | 77 / 48,125 | 1.73 h |
| C (spectral_current, 50k) | 2.0268e-3 | 1.3111e-4 | 77 / 48,125 | 3.57 h |

B improves over A by 2.8% position and 4.7% velocity; against frozen v1 it
improves 5.0%/7.0%. C beats A but is slightly worse than B (0.5% position,
0.6% velocity), so the gain depends on predicted-future phases and C is a
negative control rather than the selected candidate. This is a genuine
endpoint gain from the spectral collective context at matched initialization
and budget. Physical robustness is being tested separately.

## DSRT-C v2 training

Quartz A/B: 50k updates from the frozen v1 checkpoint, 80 epochs, batch 8,
peak LR 1e-4, warmup 2000, cosine to 1e-5.

- A: `collective_context=off`.
- B: `spectral_future`.
- Logs: `logs/dsrt_c_v2_quartz_{A,B}_50k.log`.

## 1 ns robustness screen (75 fs, seed 42)

B (`spectral_future`) is stable on **8/8** VAL frames tested:

| VAL | 0.2 ns local MSD (Å²) | 0.9 ns | max tetrahedral rotation | min structure factor |
|---:|---:|---:|---:|---:|
| 0 | 0.041 | 0.031 | 18.6° | 1.01 |
| 150 | 0.063 | 0.032 | 16.2° | 1.04 |
| 300 | 0.051 | 0.064 | 12.7° | 1.08 |
| 450 | 0.030 | 0.058 | 9.4° | 1.09 |
| 600 | 0.043 | 0.108 | 18.9° | 1.14 |
| 750 | 0.032 | 0.049 | 14.1° | 1.11 |
| 900 | 0.132 | 0.085 | 11.8° | 0.96 |
| 1050 | 0.040 | 0.048 | 18.5° | 1.05 |

A (`off`, ordinary continuation) on the same 8 frames: **4/8 stable**
(VAL0, 450, 750, 900); VAL150, 300, 600 and 1050 fail at 0.2–0.5 ns.
Examples: VAL300 MSD 1.6 Å² at 0.2 ns then 7,361 Å² at 0.5 ns, tetrahedral
rotation 94°; VAL600 3.7 Å² → 6,651 Å², rotation 100°; VAL150 7,091 Å² at
0.5 ns; VAL1050 5,816 Å² at 0.5 ns.

B is therefore **8/8 vs A 4/8** on the same frames, seeds and 75 fs protocol.
This is the strongest v2 physical result so far.

This meets the 7/8 target for B and is the first evidence that the spectral
collective context addresses the initial-state-dependent Quartz instability,
not just endpoint accuracy.

## 15 ns extension

### VAL300, spectral_future B

500,000 steps at 30 fs (15.0 ns), seed 42, 75 fs thermostat protocol:

| quantity | B VAL300 |
|---|---:|
| T (K) | 301.12 ± 19.13 |
| neighbor persistence | 1.00 |
| tetrahedra intact | 1.00 |
| tetrahedral rotation at 1 / 5 / 10 / 15 ns | 10.9° / 13.7° / 24.6–27.4° / 24.2–30.7° |
| structure factor range | 1.03–1.28 |
| Si MSD at 0.1 / 1 / 2 / 5 ns (Å²) | 0.040 / 0.049 / 0.049 / 0.069 |
| O MSD at 0.1 / 1 / 2 / 5 ns (Å²) | 0.085 / 0.108 / 0.104 / 0.131 |

The run stays crystalline for the full 15 ns: no neighbor loss, no
tetrahedral collapse, structure factor never drops below 1.03, and the MSD is
a plateau (fitted D ≈ 0). The tetrahedral rotation distribution broadens at
10–15 ns (mean up to 31°, standard deviation up to 44°), indicating increased
collective orientational fluctuation, but not the amorphization seen in the
failing v1 states. This is a stable 15 ns result.

### VAL600, spectral_future B

| quantity | B VAL600 |
|---|---:|
| T (K) | 301.42 ± 19.14 |
| neighbor persistence | 1.00 |
| tetrahedra intact | 1.00 |
| tetrahedral rotation at 1 / 5 / 10 / 15 ns | 11.8–15.2° / 12.7–15.2° / 17.2–21.0° / 26.8–27.9° |
| structure factor range | 1.04–1.42 |
| Si MSD at 0.1 / 1 / 2 / 5 ns (Å²) | 0.040 / 0.044 / 0.045 / 0.059 |
| O MSD at 0.1 / 1 / 2 / 5 ns (Å²) | 0.081 / 0.093 / 0.094 / 0.109 |

VAL600 also remains crystalline for 15 ns: persistence and tetrahedra stay at
1.00, structure factor never drops below 1.04, and the MSD is a plateau with
D ≈ 0. Together with VAL300, B now has **2/2 stable 15 ns states** on the
frames where A fails, in addition to 8/8 stable 1 ns states.

This completes the multi-state 15 ns requirement for B on the two hardest
A-failing states. The 1 ns screen remains the matched A/B comparison; the
15 ns runs test persistence beyond the screen.

## Evaluation status

- endpoint TEST for the selected candidates: complete.
- matched A remaining states: complete (4/8 stable).
- 15 ns extension: complete on VAL300 and VAL600; both stable.
- local MSD, structure factor, tetrahedral rotation, temperature: complete.
- Si–O coordination and neighbor persistence: intact throughout.
- A full VDOS overlap score for Quartz is not available because no released
  reference trajectory exists; the species MSD and structure factor are the
  long-time spectral/structural proxies.
