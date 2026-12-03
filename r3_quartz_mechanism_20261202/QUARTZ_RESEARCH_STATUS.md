# Quartz DSRT research status

Date: 2026-12-02

## Objective

Determine whether predicted future atomic relations provide a meaningful
advantage over Current-Only conditioning for direct Quartz 30 fs propagation,
using the frozen mass-weighted endpoint-selected Full checkpoint and one
matched Current-Only control.

## Frozen Full candidate

- `experiments/r3_opt_mass_20261127/quartz30/best.pt`
- 2,357,616 parameters.
- Endpoint test: pos RMSE `0.0017764 Å`, vel RMSE `0.00012088 Å/fs`.
- 20 ps NVE: complete; total-energy change `+1.101 eV`; Si–O RDF RMSE
  `0.067`; O VDOS `0.959`; Si VDOS `0.957`.
- 100 ps NVE: temperature `311.8 K`; total-energy change `+1.794 eV`;
  drift `0.087 meV/atom/ps`.
- 100 ps NVT: stable; temperature `301.37 K`; total KE `6.272 eV`;
  Si–O RDF `0.140`; O–O `0.029`; O/Si VDOS `0.963/0.957`.
- 15 ns NVT: stable; mean temperature `300.30 K`; total KE `6.250 eV`;
  Si–O RDF `0.148`; O–O `0.024`; O/Si VDOS `0.963/0.960`;
  O/Si VACF RMSE `0.0047/0.0066`.

Full is the primary frozen candidate; its historical 15 ns behavior is already
validated.

## Current-Only training

- Run: `experiments/r3_quartz_mechanism_20261202/current_only`
- Exact Full config, seed `20261102`, cache, batch 8, FP32, AdamW AMSGrad,
  lr `3e-4`, warmup-cosine 5,000 steps to `1e-5`, proposal weight `0.02`,
  gradient clip `10`, 250,000 updates/400 epochs, mass-weighted endpoint
  supervision, endpoint + offline energy validation selection.
- Only change: `model.relation_conditioning="current_only"`.
- Completed: 250,000 updates / 400 epochs in 23,280 s.
- Test endpoint: pos RMSE `0.0018330 Å`, vel RMSE `0.00012347 Å/fs`,
  pos MAE `0.0014544 Å`, vel MAE `9.7811e-5 Å/fs`.
- Best validation epoch 399; validation pos/vel RMSE `0.0018141` /
  `0.00012172`.
- This is the one authorized matched control training run.

## Data verification

See `QUARTZ_DATA_VERIFICATION.md`. The Quartz cache is endpoint-only, 30 fs,
and independently reconstructed from raw source frames; no Water midpoint
cache is used.

## Evaluation plan

Matched Full/Current-Only:

- independent test endpoint and 30/60/120/240 fs autonomous prediction;
- 20 ps NVE on two validation starts;
- 100 ps NVE on the same starts;
- 100 ps standard-CSVR NVT (50 ps thermalization);
- 15 ns NVT if both remain viable, reusing the exact Full protocol where
  compatible;
- RDF, VACF, VDOS, potential energy, kinetic/temperature statistics,
  stability, and fresh same-hardware throughput.

The final mechanism decision is in `QUARTZ_MECHANISM_RESULTS.md` and
`QUARTZ_GO_NO_GO.md`: modest prediction advantage for Full, mixed physical
evidence, no validated methodological claim.

Evaluation completed: independent test endpoint, 30/60/120/240 fs autonomous
prediction, two-start 20 ps and 100 ps NVE, two-start 100 ps NVT, and 15 ns NVT
on val07. Current-Only 15 ns used the GPU2 run (the GPU3 partial was terminated
and is not used).
