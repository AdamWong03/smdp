# ROUND11_EFFICIENCY_AND_SCALING

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization; benchmark values unchanged, all Round-11 training/rollout jobs completed afterward). Original benchmark snapshot: 2026-12-18 ~18:02 CST. Scope: frozen DSRT-C v2 Spectrum-Future and official TrajCast Water/Quartz; model-only, 20-step end-to-end propagation, and CPU neighbor-list benchmarks all completed under shared cluster load (results in `results/round11/efficiency/`, `results/round11/plot_data/efficiency_*.csv`/`neighbor_list_timing.csv`).

## 1. Measurement environment and caveat

- Device: **NVIDIA L40S** (46,068 MiB), PyTorch `2.13.0+cu130`, shared cluster node. `nvidia-smi` at benchmark time recorded other users' processes occupying most GPU memory and 90–100% utilization; GPU2 used for model-only timing had concurrent VLLM/other processes and the third-seed base training was subsequently placed there after the model-only benchmark. Timings are therefore **shared-load latency measurements**, not clean exclusive-hardware peaks or linear-scaling proofs.
- Model-only benchmark: `code/round11_efficiency_benchmark.py` → `results/round11/efficiency/efficiency_benchmark.json`; started `2026-12-18T16:20:28+0800`, device L40S, GPU2. Each entry warms 3 iterations, then measures `repeats=20` independent single-graph forward passes with CUDA synchronization (`torch.cuda.Event`/synchronize); reports median, mean, population std, min, max, peak allocated/reserved memory (`torch.cuda.max_memory_allocated/reserved`). **Network-only forward** includes model forward + collective branch; it excludes neighbor-list rebuild, thermostat, momentum treatment, output writing, and disk I/O. Official TrajCast runs native FP64; DSRT variants native FP32. Collective branch timing is separately accumulated inside `SpectralCollective.forward` with synchronized events (single-repeat collective timing is noisier than overall median).
- Peak allocated/reserved memory is measured over the benchmark process for each graph/model; reserved memory may include allocator caches from earlier loads in the same process, so treat as observed GPU-memory usage on shared hardware.

## 2. Parameters and reciprocal mode counts

| Model | Total params | Spectral/collective params | Added vs A | Training cell modes (relative/fixed) | 2×2×2 supercell modes (relative/fixed) | Operator / normalization |
|---|---:|---:|---:|---:|---:|---|
| DSRT A | 2,357,616 | 0 | 0 | 0 | 0 | off |
| DSRT B / C | 2,365,642 | 8,026 | +8,026 (+0.34%) | Water 32 / 32; Quartz 18 / 18 | Water 32 / 256; Quartz 18 / 142 | relative (original) vs `spectral_fixed_physical` (S2 training-cell K_train; S3 current-cell K_current) |
| Official TrajCast Water | 2,258,856 | — | — | n/a (architectural comparison only) | n/a | official e3nn/TrajCast, FP64 native |

Counts verified in code (`configs/spectral_fixed_physical.json`, `code/spectral_collective.py`, `results/round11/supercell/spectral_replication_audit.json`): Water fixed physical cutoff `1.012013 Å⁻¹`, `K_train=32`, 2×2×2 fixed modes 256 (shared 32, new 224); Quartz fixed cutoff `0.774956 Å⁻¹`, `K_train=18`, 2×2×2 fixed modes 142 (shared 18, new 124). Relative-cutoff B/C keeps K=32 Water / 18 Quartz while halving physical `k_max` on a 2×2×2 cell.

## 3. Model-only single-forward latency and memory

All rows are single graph, batch=1, 20 repeats; shared NVIDIA L40S (see caveat). `collective_ms` is branch time inside the same forward (only B/C).

| System / benchmark key | Model | Precision | Atoms | Edges | Modes (train / super expected) | Params | Forward median (ms) | Forward mean ± std (ms) | Collective median (ms) | Peak allocated (MB) | Peak reserved (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Water 192 | Official TrajCast | FP64 native | 192 | 17138 | — | 2,258,856 | 310.02 | see `efficiency_models.csv` | — | 2260.1 | 3917.5 |
| Water 192 | DSRT A | FP32 | 192 | 17138 | 0 | 2,357,616 | 28.80 | see CSV | — | 159.6 | 190.8 |
| Water 192 | DSRT orig B | FP32 | 192 | 17138 | 32 / 32 | 2,365,642 | 50.07 | see CSV | 14.66 | 159.9 | 192.9 |
| Water 192 | DSRT orig C | FP32 | 192 | 17138 | 32 / 32 | 2,365,642 | 88.03 | see CSV | 25.92 | 159.9 | 192.9 |
| Water 1536 | DSRT A | FP32 | 1536 | 137984 | 0 | 2,357,616 | 255.70 | see CSV | — | 1119.3 | 1375.7 |
| Water 1536 | DSRT orig B | FP32 | 1536 | 137984 | 32 / 32 | 2,365,642 | 280.50 | see CSV | 25.72 | 1121.8 | 1377.8 |
| Water 1536 | DSRT fixed_B (S2) | FP32 | 1536 | 137984 | 32 / 256 | 2,365,642 | 276.46 | see CSV | 25.77 | 1121.8 | 1377.8 |
| Water 1536 | DSRT fixed_B_S3 | FP32 | 1536 | 137984 | 32 / 256 | 2,365,642 | 158.88 | see CSV | 15.67 | 1121.8 | 1377.8 |
| Water 1536 | DSRT fixed_C | FP32 | 1536 | 137984 | 32 / 256 | 2,365,642 | 157.91 | see CSV | 14.17 | 1121.8 | 1377.8 |
| Quartz 162 | DSRT A | FP32 | 162 | 5068 | 0 | 2,357,616 | 22.13 | see CSV | — | 65.2 | 88.1 |
| Quartz 162 | DSRT orig B | FP32 | 162 | 5068 | 18 / 18 | 2,365,642 | 38.21 | see CSV | 12.19 | 65.4 | 88.1 |
| Quartz 162 | DSRT orig C | FP32 | 162 | 5068 | 18 / 18 | 2,365,642 | 75.99 | see CSV | 25.60 | 65.4 | 88.1 |
| Quartz 1296 | DSRT A | FP32 | 1296 | 40354 | 0 | 2,357,616 | 87.98 | see CSV | — | 345.6 | 442.5 |
| Quartz 1296 | DSRT orig B | FP32 | 1296 | 40354 | 18 / 18 | 2,365,642 | 110.32 | see CSV | 23.59 | 347.4 | 444.6 |
| Quartz 1296 | DSRT fixed_B (S2) | FP32 | 1296 | 40354 | 18 / 142 | 2,365,642 | 110.25 | see CSV | 25.73 | 347.4 | 444.6 |
| Quartz 1296 | DSRT fixed_B_S3 | FP32 | 1296 | 40354 | 18 / 142 | 2,365,642 | 107.86 | see CSV | 25.76 | 347.4 | 444.6 |
| Quartz 1296 | DSRT fixed_C | FP32 | 1296 | 40354 | 18 / 142 | 2,365,642 | 110.52 | see CSV | 24.44 | 347.4 | 444.6 |

Observations (with shared-load noise caveat):
- The collective branch adds 0.34% parameters but a material per-step cost at fixed batch=1: Water192 orig_B median 50.1 ms vs A 28.8 ms (~1.7× forward), orig_C 88.0 ms (~3.1× A) on this shared measurement; Quartz162 orig_B 38.2 ms vs A 22.1 ms (~1.7×), orig_C 76.0 ms (~3.4×). B is faster than C consistently in this benchmark because B's mode/input path appears to avoid C's current-state phase/aggregation synchronization/caching? (Observed latency only; do not over-interpret under shared load.)
- Water1536 fixed_B/S2 forward is 276 ms vs A 256 ms (~1.08× at high N), while orig_B 280 ms; fixed_B_S3/fixed_C measured 159/158 ms under shared load (lower than S2 despite same K=256; this likely reflects GPU contention/allocator state rather than a genuine S3 speedup, and must not be reported as S3 being faster without a clean dedicated-GPU repeat).
- Official TrajCast Water192 FP64 native forward median 310 ms and 2.26 GB peak allocated vs DSRT A/B/C 29–88 ms and ~160 MB FP32 on shared GPU. Precision and shared-load differences prevent claiming an exact equal-precision speedup; it is an observed-cost comparison only. The 192-atom edge counts are identical (`17,138`) between Official and DSRT graphs.
- Model-only latency is not end-to-end MD throughput: exposure includes neighbor-list rebuild, thermostat, momentum treatment, and output writing. Completed end-to-end benchmark results are in §4.

## 4. End-to-end propagation and neighbor-list benchmark

Completed Round-11 20-step propagation benchmark (`code/round11_propagation_benchmark.py --steps 20`; started `2026-12-18T17:01:03+0800`, finished `17:05:02`; output `results/round11/efficiency/efficiency_propagation.json`; a 5-step coarse pilot is retained as `efficiency_propagation_5step_coarse_shared.json`). GPU5 was shared at start (87% utilization, 25.8 GB used by mixed processes; `nvidia-smi` snapshots recorded in JSON) and the benchmark ran alongside 3 short rollouts; propagation numbers are shared-load end-to-end observations with **integer-second tqdm resolution = 50 ms/step for 20 steps**, so small differences must not be over-interpreted. Benchmark steps include model forward + graph rebuild + CSVR thermostat + momentum treatment + extxyz write to `/dev/shm`; they exclude Python import/model load (wall times including import/load are also recorded, 5.4–18.3 s).

CPU neighbor-list graph construction timing (10 repeats per configuration, `torch`/TrajCast `AtomicGraph.from_atoms_dict`, median/min/max; CPU isolated from GPU workload but concurrent host load):

| System | Atoms | Edges | Cutoff (Å) | Median (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Water 192 | 192 | 17,138 | 6.0 | 34.75 | 32.97 | 41.00 |
| Water 1536 | 1536 | 137,984 | 6.0 | 262.10 | 224.09 | 382.34 |
| Quartz 162 | 162 | 5,068 | 4.5 | 27.74 | 26.95 | 31.18 |
| Quartz 1296 | 1296 | 40,354 | 4.5 | 92.43 | 91.19 | 96.20 |

End-to-end 20-step propagation (shared GPU5; tqdm elapsed seconds; includes model forward + graph rebuild + thermostat + momentum + `/dev/shm` extxyz writing; **not** disk I/O; 50 ms/step quantization):

| System / model | Steps | tqdm elapsed (s) | ms/step (quantized) | steps/s | Simulated ns/day (timestep) | Model-only forward median (ms) for context |
|---|---:|---:|---:|---:|---:|---:|
| Water192 Official TrajCast FP64 | 20 | 9 | 450 | 2.22 | 0.96 (5 fs) | 310.0 |
| Water192 A | 20 | 3 | 150 | 6.67 | 2.88 (5 fs) | 28.8 |
| Water192 orig_B | 20 | 2 | 100 | 10.0 | 4.32 (5 fs) | 50.1 |
| Water192 orig_C | 20 | 3 | 150 | 6.67 | 2.88 (5 fs) | 88.0 |
| Water192 fixed_B (S2) | 20 | 1 | 50 | 20.0 | 8.64 (5 fs) | n/a in model-only 192 rows |
| Water192 fixed_B_S3 | 20 | 1 | 50 | 20.0 | 8.64 (5 fs) | n/a |
| Water192 fixed_C | 20 | 3 | 150 | 6.67 | 2.88 (5 fs) | n/a |
| Water1536 A | 20 | 8 | 400 | 2.50 | 1.08 (5 fs) | 255.7 |
| Water1536 orig_B | 20 | 8 | 400 | 2.50 | 1.08 (5 fs) | 280.5 |
| Water1536 fixed_B (S2) | 20 | 11 | 550 | 1.82 | 0.79 (5 fs) | 276.5 |
| Water1536 fixed_B_S3 | 20 | 11 | 550 | 1.82 | 0.79 (5 fs) | 158.9 |
| Water1536 fixed_C | 20 | 9 | 450 | 2.22 | 0.96 (5 fs) | 157.9 |
| Quartz162 A | 20 | 4 | 200 | 5.0 | 12.96 (30 fs) | 22.1 |
| Quartz162 orig_B | 20 | 3 | 150 | 6.67 | 17.28 (30 fs) | 38.2 |
| Quartz162 orig_C | 20 | 4 | 200 | 5.0 | 12.96 (30 fs) | 76.0 |
| Quartz1296 A | 20 | 8 | 400 | 2.50 | 6.48 (30 fs) | 88.0 |
| Quartz1296 orig_B | 20 | 11 | 550 | 1.82 | 4.71 (30 fs) | 110.3 |
| Quartz1296 fixed_B (S2) | 20 | 7 | 350 | 2.86 | 7.41 (30 fs) | 110.3 |
| Quartz1296 fixed_C | 20 | 5 | 250 | 4.0 | 10.37 (30 fs) | 110.5 |

Important interpretation:
- The 20-step end-to-end timing is dominated by host/GPU contention and quantized to 50 ms/step; e.g., Water192 orig_B at 100 ms/step vs model-only 50 ms implies ≈50 ms graph rebuild/overhead, while Water1536 neighbor list alone is 262 ms median and end-to-end steps are 400–550 ms (fixed_B 550 ms ≈ 276 ms forward + 262 ms rebuild + overhead). Thus **neighbor-list rebuild is a major fraction of actual step latency at 1536 atoms** in this un-cached benchmark; do not present model-only forward ratios as end-to-end MD speedups. The propagation harness rebuilds the graph each step and writes every frame; production code may differ if neighbor lists are reused or write cadence changes, and this is explicitly not tested here.
- Simulated ns/day values above are computed from the measured short-run tqdm rates under shared load and quantized timing; they are order-of-magnitude observations only (e.g., Water192 A 2.88 ns/day at ~0.15 s/step; Water1536 fixed_B 0.79 ns/day at ~0.55 s/step). Do not compare directly against long production logs on different shared-GPU load windows as if hardware-controlled.
- Official Water192 FP64 end-to-end here is ~450 ms/step vs DSRT A ~150/ orig_B ~100/ orig_C ~150 ms/step (all with graph rebuild and extxyz write); precision (FP64 vs FP32) and shared load differ, so this is an observed-cost comparison, not an equal-precision speedup proof. Official matched full 500 ps runs later completed on shared GPUs (VAL0 15:53→22:13 CST, VAL600 15:45→23:45 CST; ~6–8 h wall time per 100k steps) consistent with shared-GPU contention; no clean exclusive-hardware timing was possible.
- S3/fixed_C lower latencies than S2 in some rows (e.g., Water1536 fixed_B_S3 550 ms same as S2; model-only 158.9 vs 276.5 ms) reflect shared-load/quantization/allocator noise across sequential runs, not evidence of intrinsic S3 speedup (S3 has same K=256 as S2, only normalization scalar differs); do not claim S3 faster without a clean dedicated repeat.

## 5. Complexity discussion (explicit reciprocal operator)

- Phase construction: `θ = q @ k^T` is O(N K); computing cos/sin/basis is O(N K).
- Coefficient aggregation: `basis * weight @ feature` is O(N K (C_s + 3 C_v)); reconstruction `basis^T coefficients` is O(N K (C_s + 3 C_v)). Thus the explicit Fourier operator has **O(N K C)** cost (Q–K density correlation itself if computed externally is O(N K) per lag, whereas the model uses K modes × N atoms × channel width C).
- For a **relative cutoff** operator, K is held fixed (Water 32, Quartz 18) as cell size grows; the Fourier part grows linearly in N at fixed K, but physical `k_max` shrinks inversely with cell length, so the operator's spatial resolution/representation changes with cell size.
- For a **fixed physical cutoff** operator, K grows with cell volume in the continuum limit: 2×2×2 supercell goes from 32→256 modes for Water (exact 8×) and 18→142 for Quartz (7.89× in this lattice enumeration). Therefore asymptotic Fourier cost scales as O(N K(N) C) ≈ O(N² C) per graph in the large-cell continuum limit for a fixed physical cutoff, not linear in N. Parameter count is unchanged (8,026 spectral params) because neural filters are applied per mode by `|k|`, but runtime grows with K and atoms. The benchmark mode counts confirm K_train=32/18 vs supercell 256/142; two-size timings alone are insufficient to fit an asymptotic scaling law, and no claim of linear scaling is made.
- Memory: peak allocated grows from ~160 MB at Water192 to ~1.12 GB at Water1536 for DSRT FP32 (batch=1), and official FP64 Water192 uses ~2.26 GB; batch=1 marker is single-graph forward, not training batch memory.
- Wall-clock from completed formal runs can be compared only cautiously because shared-GPU load varied by hours; see Round-10 efficiency report (`ROUND10_EFFICIENCY.md`) for historical full-step seconds and `efficiency_propagation.csv` for the controlled short benchmark. Do not derive speedup multipliers solely from parameter counts or larger propagation interval.

## 6. Files

- Scripts: `code/round11_efficiency_benchmark.py`, `code/round11_propagation_benchmark.py`.
- Raw/structured: `results/round11/efficiency/efficiency_benchmark.json`, `results/round11/efficiency/efficiency_propagation.json`, `results/round11/efficiency/efficiency_propagation_5step_coarse_shared.json`, `results/round11/plot_data/efficiency_models.csv`, `efficiency_benchmark_metadata.json`, `efficiency_propagation.csv`, `neighbor_list_timing.csv`.
- Modes/parameters provenance: `configs/spectral_fixed_physical.json`, `results/round11/supercell/spectral_replication_audit.json`, checkpoint hashes `results/round11/lineage_audit.json`.
