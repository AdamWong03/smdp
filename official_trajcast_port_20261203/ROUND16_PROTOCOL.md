# Round 16 Pre-Registered Method-Breakthrough Protocol (NMI Track)

Generated: 2026-12-28  
Base commit: `c6c42b1` (`research/official-trajcast-port-20261203`)  
Config: [`configs/round16.json`](configs/round16.json)  
Strict preservation: zero edits to historical Round 11–15 code, configs, checkpoints, or reports; all outputs isolated under `runs/round16_*` and `results/round16/`. No TEST split is used during screening or selection.

---

## 1. Scientific Motivation (Why Round 16 Is Structurally Different from Rounds 12–15)

1. **Closing the 4× single-step accuracy gap (Workstream 16A):**
   Rounds 12–14 eliminated cutoff (6 Å), loss weighting (unweighted 6 Å still `4.32e-4 Å`), forward precision (`1e-7`), ballistic linear baseline (`P3` vanishes by 100k), FP64 training (only `+9.7%`), and node-local `l=2` block replacement (`R14-L2` degraded `-7.2%`). Direct code audit against Official `EfficientTrajCastModel` leaves exactly three untested architectural factors plus the unknown official training budget:
   - **Edge-level $l \le 2$ equivariant tensor coupling** (Official runs `dtp_edge` on every edge; DSRT & R14-L2 did not);
   - **Per-layer receiver-velocity conditioning** (Official runs `dtp_vel` on pooled messages at every layer; DSRT injects velocity only at layer 0);
   - **Fixed-constant neighbor normalization** (`avg_weighted_degree` preserves local coordination density, whereas DSRT's per-node `degree` division erases it).
2. **Breaking the flat parameter-to-dynamics manifold (Workstream 16B):**
   Post-Round-15 diagnostics established that across all 11 non-collapsed Water models, 500 ps diffusion and internal kinetic energy are nearly perfectly rank-correlated ($\rho = -0.991$). Cross-seed failure is a slow secular vibrational-to-translational (V–T) energy pump invisible to 1-step MSE and amplified by the global CSVR thermostat. Round 15 T2 failed because it ran 8 steps under `no_grad()` (no BPTT), aged replicas 1000 steps without thermostat (OOD drift), and rescaled a noisy batch-8 statistical gradient.
   **Key physical principle:** Any systematic one-way V–T energy pumping violates **time-reversal symmetry** ($\mathcal{R}(q,v)=(q,-v)$). Differentiating through a $2K$-step time-reversal cycle ($K$ forward steps $\to$ flip $v$ $\to$ $K$ backward steps $\to$ match $(q_0,v_0)$) requires **zero extra trajectory labels**, has **zero finite-sample batch noise floor**, stays near equilibrium ($10\text{–}20\text{ fs}$), and directly curves the flat 1-step manifold along every irreversible V–T drift direction.

---

## 2. Workstream 16A — Architecture Screening (60k steps, Water 5 fs, seed1, FP32)

- **Arms:**
  - `16A_official_fp32`: Official `EfficientTrajCastModel` trained from scratch in FP32 on the exact same 5,000 TRAIN graphs and optimizer schedule (establishes the true equal-budget, equal-precision ceiling).
  - `16A_dsrtv3_direct`: New `DSRTv3` backbone (4 layers of `CartesianTensorRelationalBlock` with $0e+1o+2e$ Cartesian symmetric-traceless tensors, edge-level outer/contraction/cross-product messages, per-layer receiver-velocity conditioning, fixed `avg_weighted_degree=17.01`, `SpectralCollective` after layer 2, direct absolute output head).
  - `16A_dsrtv3_ballistic` (optional control): Identical to `16A_dsrtv3_direct` with ballistic output baseline.
- **Pre-registered gate at 60k VAL1250:**
  - `DSRTv3` VAL pos RMSE `< 2.5e-4 Å` (≥65% reduction vs `P0_seed1` 60k `7.11e-4 Å`);
  - Inference speed ≥2× faster than Official FP64; parameter count `≤ 2.65M`.

---

## 3. Workstream 16B — Differentiable Time-Reversal BPTT (`T-Rev-BPTT`, 3 seeds × 5,000 updates)

- **Initialization:** Exact frozen Round-11 Water B `best.pt` for `seed1`, `seed2`, `seed3` (apple-to-apple with Round-15 T0/T1/T2).
- **Arms:**
  - `R16_Aug`: 1-step supervised + 1-step time-reversal data augmentation $(q_1,-v_1)\to(q_0,-v_0)$.
  - `R16_Rev1`: `R16_Aug` + differentiable $K=1$ (2-step) cycle-reversibility loss ($\lambda=0.5$, every update).
  - `R16_Rev2`: `R16_Aug` + differentiable $K=2$ (4-step) cycle-reversibility loss ($\lambda=0.5$, every 2nd update, activation-checkpointed).
- **Pre-registered gate (fixed final step 5,000, no VAL selection, no TEST):**
  - On matched 500 ps NVT (`round6-com-v1`, VAL0 & VAL600): `seed2` and `seed3` mean `|D - D_ref|` reduced by **≥50%** vs original B; `seed1` mean `|D - D_ref|` increase **≤ 0.015 Å²/ps**; zero sustained O–H exchange; VAL1250 pos/vel RMSE worsening **≤ 5%** vs same-seed B.

---

## 4. Server Execution Order (Preflight First — No Training Until Tests Pass)

```bash
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203

# 1. Preflight unit tests (MUST pass 100% before any training)
/data1/wyd/envs/mlip/bin/python code/test_round16_trev.py
/data1/wyd/envs/mlip/bin/python code/test_round16_arch.py

# 2. Launch 16B (fastest decisive test on frozen B seeds, ~1-2h per arm)
bash code/round16_run_16b.sh seed2 R16_Rev1 0
bash code/round16_run_16b.sh seed3 R16_Rev1 1
bash code/round16_run_16b.sh seed1 R16_Rev1 2

# 3. Launch 16A (60k architecture screening in parallel on free GPUs)
bash code/round16_run_16a.sh 16A_dsrtv3_direct 3
bash code/round16_run_16a.sh 16A_official_fp32 4
```
