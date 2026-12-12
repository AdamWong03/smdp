# RELATIVE_MOTION_LOSS_V2

## Definition

The existing mass-weighted final endpoint loss and 0.02 proposal loss are
unchanged.  The new term is evaluated on local edges determined by the
**initial** geometry:

\[
L_{\rm relative} =
{1\over 2}\left[
{1\over |E|}\sum_{(i,j)\in E}
\left({\Delta q^{\rm pred}_{ij}-\Delta q^{\rm true}_{ij}\over
\sigma_q^{\rm rel}}\right)^2
+
{1\over |E|}\sum_{(i,j)\in E}
\left({\Delta v^{\rm pred}_{ij}-\Delta v^{\rm true}_{ij}\over
\sigma_v^{\rm rel}}\right)^2
\right],
\]

\[
\Delta q_{ij}=dq_i-dq_j,\qquad \Delta v_{ij}=v_i-v_j.
\]

No mass weighting is used on the relative term.  The total objective is

\[
L = L_{\rm old} + \lambda L_{\rm relative}.
\]

The final output is supervised; gradients flow through the existing
refinement, spectral collective, proposal and shared encoder.  No network
component, inference path or rollout protocol is changed.

## Local edges and periodic boundaries

- Water: intramolecular O–H pairs within 1.35 Å of the initial geometry
  (128 edges per 64-molecule graph).
- Quartz (implementation support): Si–O pairs within 2.2 Å.
- Edge discovery uses minimum-image distances with the cell inverse, so an
  O–H pair crossing a periodic boundary is retained.
- The relative displacement increment is `dq_i - dq_j`; this is independent of
  the periodic image because the same image shift cancels on both sides.
  The PBC regression test constructs one O–H pair across a boundary and
  verifies the label and loss.

## TRAIN-only normalization

Computed over the complete 5,000-graph TRAIN split:

| scalar | value |
|---|---:|
| relative O–H displacement RMS | 0.1221773903 Å |
| relative O–H velocity RMS | 0.0280976871 Å/fs |
| local edges per Water graph | 128 |

The values are stored in `results/relative_motion_rms.json` and embedded in
the D1 checkpoint config.

## Weight calibration

Three TRAIN mini-batches of 8 graphs, B checkpoint, FP32:

| quantity | value |
|---|---:|
| old-loss gradient norm | 0.0234128 |
| relative-loss gradient norm | 0.0098922 |
| old / relative | 2.38535 |
| target relative share | 15% |
| selected λ | 0.3578028 |

At this λ the relative gradient is approximately 15% of the old-objective
gradient.  The weight was fixed before training and was not tuned on VAL.

## Correctness tests

`code/h1h2/test_relative_motion.py` passes:

- PBC O–H edge discovery and relative-displacement label consistency;
- TRAIN RMS computation;
- `λ=0` objective and gradient equivalence to the old loss;
- finite gradients through relative displacement and velocity;
- empty-edge fallback (zero loss).

Real cached Water/Quartz graphs produce 128 O–H / expected Si–O local edges;
the relative loss backward is finite on the full model. A full-model
λ=0 test on one TRAIN batch gives a maximum old-vs-(old+0·relative) gradient
difference of `5.2e-10`; the λ-weighted relative gradient is `3.23e-3` vs
old `2.34e-2` (13.8% share on that batch).

## Training setup

Both arms start from the same frozen B checkpoint and use the same data order,
seed, batch size, FP32 precision, AdamW AMSGrad, weight decay 0, gradient clip
10, and endpoint VAL selection.

| run | loss | steps | selected | wall clock |
|---|---|---:|---:|---:|
| D0 | old only | 20,000 | 28 / 17,500 | 1.15 h |
| D1 | old + 0.3578 relative | 20,000 | 29 / 18,125 | 1.65 h |

## Endpoint and local VAL metrics

| model | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | VAL pos RMSE | VAL vel RMSE | local dq mean (Å) | local dv mean (Å/fs) | O–H bond MAE (Å) | angle MAE (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 4.2592e-4 | 1.5147e-4 | 7.4337e-4 | 2.6328e-4 | 8.716e-4 | 3.096e-4 | 3.186e-4 | 0.03857 |
| D0 | 4.1865e-4 | 1.4733e-4 | 7.3113e-4 | 2.5615e-4 | 8.580e-4 | 3.013e-4 | 3.205e-4 | 0.03772 |
| D1 | **4.1286e-4** | 1.4772e-4 | **7.2165e-4** | 2.5723e-4 | **8.460e-4** | 3.016e-4 | **3.047e-4** | **0.03764** |

D1 gives the best endpoint position, local relative displacement and O–H bond
length; D0 is marginally better on velocity/local velocity.  The relative
term therefore does what it was designed to do locally, but the long-time
stability result is the deciding test.  D1 is the Round-4 candidate; D0 is the
matched extra-training control.

## Caveats

- The relative term improves local bond geometry by ~5% over D0 and ~4% over
  B; velocity local error is essentially unchanged.
- The loss is material-specific only through the configured species pair and
  cutoff; the implementation itself is material-agnostic.
- No bond projection, hydrogen-transfer rejection or thermostat correction is
  used.
- Despite the local gains, D1 failed the 0.5 ns transport/kinetic screen
  (D `0.12–0.15`, internal KE `2.67–2.80 eV`, VDOS `0.958–0.981`). It is not a
  frozen replacement for B; see `WATER_D0_D1_RESULTS_V2.md`.
