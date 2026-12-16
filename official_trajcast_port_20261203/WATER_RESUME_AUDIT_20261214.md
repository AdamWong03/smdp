# WATER RESUME AUDIT — seed 20261214

- Date: 2026-12-14 22:35 CST
- Branch: `research/official-trajcast-port-20261203`
- Commit: `f4a70e86afe00e5562a8fc1d45443be23376887c` (snapshot repo, clean)
- Run: `experiments/official_trajcast_port_20261203/runs/dsrt_independent_water_v1_seed20261214`

## Actual state (from assets, not reports)

| Item | Value |
|---|---|
| `last.pt` epoch | 255 (0-based) → **epoch 256/400 completed** |
| `last.pt` optimizer_steps | **160,000 / 250,000** |
| `last.pt` best | `1.1691861224826425e-4` (selection loss) |
| `best.pt` epoch | 255 → **selected epoch 256** |
| `stale` | 0 |
| scheduler | warmup_cosine, `last_epoch=160000`, `last_lr=9.6306e-5` |
| optimizer | AdamW state present (param_groups + state) |
| RNG | `rng`, `cuda_rng`, `loader_rng`, `numpy_rng`, `python_rng` all present |
| data order | DataLoader shuffle=True with generator seed 20261214; `loader_rng` restored on resume |
| history | 256 lines, last record epoch 256 |
| status.json | `state: training` (unclean stop; no pause marker) |
| process | no active `train_official_dsrt` process at audit time |

**Discrepancy resolved:** `FORMAL_EXPERIMENTS.md` says “stopped at epoch 218/400”; another report says 107/400. Both are stale. The actual checkpoint was **256/400, 160k/250k steps** at the time of the audit.

## Post-audit completion (2026-12-15 02:02)

The canonical run continued and completed **400/400 epochs, 250,000 steps**.
- `best.pt`: epoch 397 (0-based) → selected **epoch 398**, step 248,750.
- TEST: position RMSE `4.539e-4 Å`, velocity RMSE `1.606e-4 Å/fs`,
  selection loss `1.0687e-4`.
- `status.json`: `training_and_test_completed`; `history.jsonl` has 400 lines.
- A duplicate `--resume` attempt at 22:34 was bound to an L40S (44.39 GiB)
  already occupied by another process and hit OOM; it was a second writer
  attempt and did **not** alter the canonical run. Do not launch a second
  writer on the same run directory.
- Remaining: A/B/C 50k matched continuations, then VAL0/VAL600 0.5 ns matrix.


## Checkpoint integrity

```
a27904fe7ffbc96dd8e3b9499ddd9c2951e769f2e3be49789a20c63b8402b8aa  last.pt
e6918107de1d97b5efa2637adfe0b1077f82f6f31dfdfb8882fef0848953ce74  best.pt
a27904fe...  checkpoints/epoch_0256_pre_resume.pt (copy of last.pt)
```

## Resume command

```bash
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  /data1/wyd/envs/mlip/bin/python code/train_official_dsrt.py \
  --run runs/dsrt_independent_water_v1_seed20261214 --resume
```

- Remaining: 144 epochs (256→400), 90,000 optimizer steps.
- Config is frozen: batch 8, FP32, AdamW AMSGrad, LR 3e-4 warmup-cosine, 250k total, mass-weighted loss, proposal 0.02, 6 Å cutoff.
- Selection: endpoint on official VAL; no test selection.
- GPU: 0 (RTX PRO 6000, ~64 GiB free at launch; shared utilization may reduce throughput).
- Do not change hyperparameters for the independent seed.
