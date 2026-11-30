# Engineering fixes for the continuation

Date: 2026-11-30

## 1. Throughput units

The archived `rollout_dsrt.py` computed

```text
ns_day_end_to_end = completed * dt / 1000 / (elapsed / 86400)
```

`completed * dt` is in femtoseconds. Dividing by 1000 gives picoseconds, not
nanoseconds, so every archived DSRT throughput was reported 1000× too high.
The corrected conversion is `fs / 1e6 -> ns`.

Corrected records (original summary files remain unchanged; this table is the
authoritative correction):

| run | simulated | production | wall | old reported | corrected total | corrected production-only |
|---|---:|---:|---:|---:|---:|---:|
| Control NVE f0 | 20 ps | 20 ps | 1,316 s | 1,313 ns/day | **1.313** | **1.313** |
| Control NVE f20000 | 20 ps | 20 ps | 1,316 s | 1,313 ns/day | **1.313** | **1.313** |
| Control NVT f0 | 150 ps | 100 ps | 9,795 s | 1,323 ns/day | **1.323** | **0.882** |
| Control NVT f20000 | 150 ps | 100 ps | 9,791 s | 1,324 ns/day | **1.324** | **0.882** |
| Dynamic NVE f0 (failed) | 5.48 ps | 5.48 ps | 322 s | 1,469 ns/day | **1.469** | **1.469** |
| Dynamic NVE f20000 (failed) | 4.73 ps | 4.73 ps | 371 s | 1,103 ns/day | **1.103** | **1.103** |
| Dynamic 25k NVT 20 ps f0 | 20 ps | 20 ps | 903 s | n/a (new run) | **1.914** | **1.914** |
| Dynamic 25k NVT 20 ps f20000 | 20 ps | 20 ps | 932 s | n/a (new run) | **1.854** | **1.854** |
| Dynamic 25k NVT 100 ps f0 | 150 ps | 100 ps | 6,779 s | — | **1.912** | **1.274** |
| Dynamic 25k NVT 100 ps f20000 | 150 ps | 100 ps | 6,935 s | — | **1.869** | **1.246** |
| Dynamic 50k NVE 20 ps f0 | 20 ps | 20 ps | 681 s | n/a (new run) | **2.539** | **2.539** |
| Dynamic 50k NVE 20 ps f20000 | 20 ps | 20 ps | 671 s | n/a (new run) | **2.574** | **2.574** |
| Dynamic 50k NVT 20 ps f0 | 20 ps | 20 ps | 685 s | n/a (new run) | **2.522** | **2.522** |
| Dynamic 50k NVT 20 ps f20000 | 20 ps | 20 ps | 742 s | n/a (new run) | **2.329** | **2.329** |
| Dynamic 50k NVT 100 ps f0 (failed) | 100.385 ps | 50.385 ps | 2,946 s | n/a (new run) | **2.944** | **1.477** |
| Dynamic 50k NVT 100 ps f20000 | 150 ps | 100 ps | 5,586 s | n/a (new run) | **2.320** | **1.547** |
| Control 50k NVE 20 ps f0 | 20 ps | 20 ps | 792 s | n/a (new run) | **2.181** | **2.181** |
| Control 50k NVE 20 ps f20000 | 20 ps | 20 ps | 1,732 s | n/a (new run) | **0.998** | **0.998** |
| Control 50k NVT 20 ps f0 | 20 ps | 20 ps | 655 s | n/a (new run) | **2.640** | **2.640** |
| Control 50k NVT 20 ps f20000 | 20 ps | 20 ps | 943 s | n/a (new run) | **1.833** | **1.833** |
| Control 50k NVT 100 ps f0 | 150 ps | 100 ps | 9,197 s | n/a (new run) | **1.409** | **0.939** |
| Control 50k NVT 100 ps f20000 | 150 ps | 100 ps | 13,073 s | n/a (new run) | **0.991** | **0.661** |


The published TrajCast measured reference was 1.80 ns/day. Corrected DSRT
values span roughly 1.0–2.9 ns/day depending on run length and GPU load, so
they are in the same order. No controlled speedup is claimed.

## 2. Periodic safety distance

The archived check built the neighbor list and shifts from wrapped positions
but evaluated the minimum distance with unwrapped coordinates. The corrected
check uses wrapped coordinates consistently:

```python
qw = wrap_positions(q, cell)
edges, shifts = builder.one(qw, cell)
minimum = norm(qw[edges[0]] + shifts - qw[edges[1]]).min()
```

Independent check: brute-force minimum image over all atom pairs at two
states, compared with the corrected builder/shift check:

| state | builder/shift | independent | difference |
|---|---:|---:|---:|
| start | 0.9811693979 Å | 0.9811693979 Å | 0.0 |
| late | 0.9840425393 Å | 0.9840425393 Å | 0.0 |

Physical safety thresholds (0.65 Å, 1 K, 3000 K) are unchanged.

## 3. Resume state

The archived 25k checkpoints contain model, optimizer, scheduler, update,
configuration, output scales, relation statistics, and validation metrics.
They do **not** contain RNG or DataLoader sampler state. Therefore the
continuation cannot be bitwise identical to an uninterrupted run.

Continuation procedure:

- Original 25k files preserved as `*_25k.pt` and `history_25k.jsonl`.
- Model/optimizer/scheduler restored from `last_25k.pt`.
- Historical best validation score loaded from the preserved history; a worse
  resumed checkpoint cannot overwrite it. The historical best is also copied
  to `best_25k.pt`.
- The archived best is `best.pt.pt`; the continuation writes `best.pt`, so the
  two names cannot collide. `best_25k.pt` is an additional immutable copy.
- New checkpoints save Torch/CUDA/NumPy/Python RNG state and the DataLoader
  generator state. The resumed run reports `exact_rng_restored: false`.
- Combined-loss selection remains unchanged for comparability.

## 4. Checkpoint metrics

From the continuation onward, validation records contain:

- `loss` (combined, unchanged selection rule),
- `final_loss` (5 fs endpoint),
- `midpoint_loss` (2.5 fs),
- position/velocity MAE.

Milestones every 5,000 updates are saved separately for independent
evaluation.

## 5. Reference-potential provenance correction

The primary TrajCast paper says **flexible SPC** (Wu–Tepper–Voth SPC/Fw), not
SPC/E. FlashMD Appendix I labels its TrajCast comparison SPC/E; the secondary
sources conflict. The project `in.lammps` matches SPC/Fw exactly (bond
529.581/1.012, angle 37.95/113.24, qO −0.82/qH 0.41, O–O ε 0.1554253/σ
3.165492, 5.9 Å real-space, PPPM 1e-5, 0.5 fs, no constraints). The official
LAMMPS input is unavailable, so exact checkpoint identity cannot be verified.

The 7.5×10⁻³ Å project-val error is a dataset/protocol/domain shift, not a
proven SPC/E-vs-SPC/Fw mismatch. Project data are unchanged; training is not
restarted from the published checkpoint. Full details:
`REFERENCE_POTENTIAL_PROVENANCE.md`.
