# GO / NO-GO

Date: 2026-12-01

## Decision

**NO-GO for the first bounded DSRT version.**

Stop the bounded development round. Do not advance these checkpoints to
100 ps NVT, 100k training, Quartz, larger strides, or 2.5 ns production.

The bounded implementation is correct and exact on nominal TRAIN/VAL, but the
first conservative calibration does not meet the physical gate and degrades
endpoint accuracy under the expanded training protocol.

## Criteria

| criterion | status |
|---|---|
| no catastrophic dynamic-kernel amplification on archived replay states | **FAIL**: 50k NVT replay still reaches `7.99e6 Å` one-step displacement |
| preserve most existing endpoint accuracy | **FAIL**: Dynamic 5k `0.000308 Å` vs init `0.000248 Å`; Dynamic 25k `0.000497 Å` |
| meaningful reduction in numerical failure frequency | **FAIL**: Dynamic 5k NVE fails at 2.0–2.8 ps; 25k at 9.4–15.2 ps; the 50k unbounded completed 20 ps dissipatively |
| credible long-NVT physical fidelity | **FAIL at 20 ps**: 5k freezes internal motion; 25k overheats translation/rotation; O–H RDF and VDOS strongly wrong |
| no reliance on frequent saturation | pass: relation 0%, dynamic paths ~0.1% |
| separate NVE energy assessment | **FAIL**: partial NVE energy changes +8.7 to +12.8 eV; control 5k completes but loses ~12.7 eV |

## Key evidence

### Endpoint

| checkpoint | disp RMSE | vel RMSE |
|---|---:|---:|
| Dynamic init (50k bounded) | `0.0002478 Å` | `9.40e-5 Å/fs` |
| Dynamic 5k best endpoint | `0.0003080 Å` | `1.070e-4 Å/fs` |
| Dynamic 25k | `0.0004965 Å` | `1.143e-4 Å/fs` |
| Control init | `0.0003120 Å` | `1.116e-4 Å/fs` |
| Control 5k best endpoint | `0.0003100 Å` | `1.258e-4 Å/fs` |
| Control 25k | `0.0005486 Å` | `1.182e-4 Å/fs` |

### NVE

| checkpoint | f0 | f20000 |
|---|---|---|
| Dynamic 5k | fail 2.79 ps, pre-T 732 K | fail 2.015 ps, pre-T 8.2e5 K |
| Dynamic 25k | fail 15.15 ps, pre-T 4.4e26 K | fail 9.37 ps, pre-T 8.2e10 K |

### NVT 20 ps

- Dynamic 5k: translation/rotation/internal `0.212/0.502/7.042 eV` (f0);
  this is excessive internal kinetic energy, not frozen internal motion;
  VDOS H/O `0.322/0.363`.
- Dynamic 25k: `3.276/2.949/1.248 eV` (f0); O–H RDF RMSE `1.636`;
  VDOS `0.678/0.899`.
- Both complete numerically but are physically invalid. Numerical completion
  is not treated as success.

### Failure replay

- 25k NVE f0: unbounded `4.78e6 Å` → bounded `7.50 Å`.
- 25k NVE f20000: unbounded `29.8 Å` → bounded `0.319 Å`.
- 50k NVT f0: unbounded `2.78e16 Å` → bounded **`7.99e6 Å`**.

The first two bounding effects are real but do not establish physical
accuracy. The 50k NVT failure still has a catastrophic dynamic contribution;
the dynamic-disabled replay is also severely inaccurate (`16.3 Å`). The
calibrated B ranges are broad and the upstream midpoint state is already
extreme. Thresholds were not retuned against failure states.

## Attribution limit

The development comparison changes two things simultaneously:

1. the dynamic kernel parameterization (bounded residual paths and bounded
   relation inputs);
2. the training distribution (ordinary + tail mixture and reverse
   augmentation).

The matched control also becomes strongly dissipative in 20 ps NVE
(`−12.77 / −12.71 eV`) and worse at 25k endpoint. Therefore the NVE/physical
degradation cannot be attributed to the bounded kernel alone. No matched
ablation under the expanded training protocol was run because the candidate
did not show genuine improvement.

## What is preserved

- Historical 25k/50k checkpoints and all failure evidence.
- Bounded init, best, best-endpoint, 5k–25k milestones, final checkpoints.
- Training histories with separate forward/reverse validation and saturation.
- All NVE/NVT trajectories and analyses.
- TRAIN calibration, expanded data manifest, reverse/LAMMPS verification,
  nominal-equivalence/symmetry tests, source diff.
- `RESULTS.md`, `BOUNDED_DSRT_DESIGN.md`, `TRAIN_CALIBRATION.md`,
  `DATA_PROVENANCE.md`, `AUGMENTATION_VERIFICATION.md`.

## Next decision

Do not automatically propose another architecture family. The measured
failure is specific: the conservative max-based B calibration leaves broad
residual paths, and the expanded tail/reverse training degrades nominal
endpoint and does not improve NVE/NVT behavior. Any next bounded attempt
requires a separately justified threshold/parameterization change and a
matched training-distribution ablation; neither is implemented here.

No microcanonical or long-NVT viability is claimed.
