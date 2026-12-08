# Parameter-matched Current-Only control

## Design

The control is trained from the frozen 6 Å mass-weighted DSRT recipe. The only
functional change is the refinement condition:

| field | primary | control |
|---|---|---|
| `model.relation_conditioning` | `predicted_future` (default) | `current_only` |
| cutoff | 6.0 Å | 6.0 Å |
| scalar/vector/edge channels | 192 / 48 / 96 | same |
| proposal/refinement layers | 2 / 2 | same |
| block type | `geometry_gated` | same |
| horizon | 5 fs | same |
| loss | mass-weighted endpoint (+0.02 proposal) | same |
| seed | 20261204 | same |
| batch size / precision | 8 / FP32 | same |
| optimizer | AdamW AMSGrad, wd 0, clip 10 | same |
| LR schedule | 3e-4, 5k warmup, cosine to 1e-5 | same |
| training budget | 250,000 updates / 400 epochs | same |
| selection | official VAL endpoint, no test selection | same |
| data | official Water 5 fs, 5,000/1,250/1,000 | same |

Config: `configs/dsrt_official_water_5fs_6A_mass_current_only.json`
SHA-256 `5b995743c29cae99c16c50877c6b19570b6c5a485ec7acf087dd80cfe087efbd`.
Run directory: `runs/dsrt_official_water_5fs_6A_mass_current_only/`.

The control keeps both the proposal and refinement heads and all blocks; only
the geometric condition of refinement changes from the proposed future
displacement/velocity relation to the current relation. Parameter count is
unchanged (2,357,616 trainable).

## Training

Launched 2026-12-08 16:13 CST on an L40S, after the primary 2.5 ns rollout
completed. At 19:34 CST it was paused at epoch 40 / 25,625 updates and resumed
from `last.pt` on a less contended RTX GPU with `--resume`; the checkpoint
restores model, optimizer, scheduler, RNG and loader state. Training logs:
`logs/dsrt_official_water_5fs_6A_mass_current_only.log` and
`logs/dsrt_official_water_5fs_6A_mass_current_only_resume.log`.

The training script performs the single frozen TEST read after VAL selection
and writes `test_metrics.json`. Prior TEST exposures remain recorded in
`DEVELOPMENT_6A.md` and `RESEARCH_DECISION.md`; the control's read is a new,
separate exposure and must be counted in any paper claim.

## Planned matched evaluation

A detached pipeline (`code/run_current_only_eval.sh`) waits for
`status.json: training_and_test_completed`, then runs the same physical
protocols as the primary:

- 10 ps NVT and 10 ps NVE, seed 42, official TEST frame 0;
- 100 ps NVT, 20 ps thermalization;
- 0.5 ns NVT at VAL frame 0/seed 42 and VAL frame 600/seed 43, 20 ps
  thermalization;
- corrected v2 RDF/COM-MSD/D/VDOS analysis and official-source comparison;
- full endpoint metrics including corrected all-molecule COM and proposal
  errors.

The Full model's proposal-to-final refinement removes ~77% of the proposal
position/velocity error (`MECHANISM_ANALYSIS.md`); the control will show how
much of that gain depends on the future relation. The endpoint and physical
results will be appended here when the pipeline completes. No architecture,
auxiliary loss, energy correction or post-processing change is introduced.
