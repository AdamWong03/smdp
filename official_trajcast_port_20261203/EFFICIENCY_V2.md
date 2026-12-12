# EFFICIENCY_V2

## Parameters and reciprocal modes

| model | trainable parameters | reciprocal modes |
|---|---:|---:|
| v1 / collective off | 2,357,616 | — |
| spectral_future / spectral_current | 2,365,642 (+8,026, +0.34%) | Water 32 |
| spectral_future / spectral_current | 2,365,642 (+8,026, +0.34%) | Quartz 18 |

The mode cutoff is exactly twice the smallest nonzero reciprocal magnitude.
Water uses the 12.4172 Å cubic cell; Quartz uses the official nonorthogonal
cell. Both are complete ± sets.

## Measurement protocol

All timings are FP32 on a shared NVIDIA L40S with CUDA synchronization.
Rollout comparisons use the same checkpoint backbone, derived only by
switching `collective_context` from `spectral_future` to `off`, so
architecture is the only difference. Off/future runs were interleaved in
three 1,000-step blocks on the same GPU; rates below are means of the three
blocks. Absolute throughput is lower than a dedicated GPU because the server
is shared, so the relative overhead is the robust quantity.

## Model-forward microbenchmark

One graph, 5 warmup + 15 timed forwards, medians:

| system | off | spectral_future | ratio | overhead |
|---|---:|---:|---:|---:|
| Water 192 atoms, 6 Å | 9.76 ms | 12.96 ms | 1.33× | +32.8% |
| Quartz 162 atoms, 4.5 Å | 7.66 ms | 10.39 ms | 1.36× | +35.5% |

Batch of 8 (the training shape), 12 timed forwards, medians:

| system | off | spectral_future | ratio |
|---|---:|---:|---:|
| Water | 71.70 ms | 70.80 ms | 0.99× (within noise) |
| Quartz | 18.64 ms | 20.77 ms | 1.11× |

The batched fast path reduced the original per-graph overhead substantially
(Water 1.58× → 1.33× single graph; batch 8 is now at parity for Water). The
isolated single-graph forward remains above 10% because the 162–192 atom
backbone is only 8–10 ms; this microbenchmark is **not** the end-to-end MD
cost.

## Full MD step (matched rollout)

Trajectory throughput with the official Forecast engine, 1,000 steps per
block, same initial frame, timestep, thermostat and seed:

| system | off steps/s | future steps/s | throughput ratio | step-time overhead |
|---|---:|---:|---:|---:|
| Water, 5 fs | 82.09 | 77.87 | 94.9% | **+5.4%** |
| Quartz, 30 fs | 86.70 | 79.62 | 91.8% | **+8.9%** |

This is the lightweight-relevant result: the spectral collective context adds
5.4% to a Water MD step and 8.9% to a Quartz MD step, both inside the <10%
target. The difference from the isolated-forward numbers is the graph rebuild,
thermostat and I/O in every MD step. These are the Round-3 remeasurements on
the same L40S with three interleaved 1,000-step blocks; the earlier run gave
4.4%/8.2% under different shared-GPU contention, so the true overhead is in
the 4–9% range.

## Peak allocated memory

Model-forward peak, batch 1:

| system | off | spectral_future | delta |
|---|---:|---:|---:|
| Water | 154.30 MB | 154.60 MB | +0.30 MB |
| Quartz | 59.20 MB | 59.45 MB | +0.25 MB |

Batch 8:

| system | off | spectral_future | delta |
|---|---:|---:|---:|
| Water | 1,116.95 MB | 1,118.94 MB | +1.99 MB |
| Quartz | 340.71 MB | 342.50 MB | +1.79 MB |

The parameter increase is 8,026 weights; activation memory is dominated by
the unchanged backbone and graph.

## Physical-time throughput conversion

At 5 fs per step (Water):

- future 77.87 steps/s = 389.3 fs/s = 0.389 ps/s = **1.40 ns/hour**.
- off 82.09 steps/s = 410.5 fs/s = 0.411 ps/s = **1.48 ns/hour**.

At 30 fs per step (Quartz):

- future 79.62 steps/s = 2,388.7 fs/s = 2.389 ps/s = **8.60 ns/hour**.
- off 86.70 steps/s = 2,601.0 fs/s = 2.601 ps/s = **9.36 ns/hour**.

The earlier `COMPUTATIONAL_EFFICIENCY.md` value of 0.345 ns/hour for the first
case was a ps/hour vs ns/hour unit error; the corrected value is 1.24 ns/hour
at 69 steps/s and 5 fs. The 48 steps/s rate above is from the shared server
and is lower in absolute terms, but the conversion is the same.

## Training cost

| run | selected step | wall clock | hardware |
|---|---:|---:|---|
| Water A (off) | 49,375 | 5.11 h | shared L40S / RTX 6000 |
| Water B (future) | 47,500 | 3.98 h | shared RTX 6000 |
| Quartz A (off) | 48,750 | 1.25 h | shared L40S |
| Quartz B (future) | 48,125 | 1.73 h | shared L40S |
| Water C (current) | 49,375 | 4.63 h | shared L40S |
| Quartz C (current) | 48,125 | 3.57 h | shared L40S |
| Water D0 (off, 20k) | 17,500 | 1.15 h | shared RTX 6000 |
| Water D1 (relative, 20k) | 18,125 | 1.65 h | shared L40S |

Wall-clock times are not a clean architecture comparison because the shared
cluster moved jobs between GPUs; they are reported as actual cost. B trains
more slowly per update in the matched Quartz pair, consistent with the extra
forward work. C was trained as a control after B showed physical gains; its
wall-clock is not an A/B efficiency comparison. D1’s relative-edge
computation adds ~40% to training time but no inference cost; the model
parameter count is unchanged.

## Conclusion

The optimized implementation removes the per-graph Python loop for equal-size
batches, vectorizes mode generation, and caches modes/filters in eval. The
graph-major guard is opt-in, so the production MD loop does not pay a GPU
synchronization for it. The end-to-end MD overhead is **5.4% Water / 8.9%
Quartz** in the Round-3 remeasurement, meeting the <10% lightweight target. The isolated single-graph forward is still 1.33–1.36×;
that number should not be used as the simulation-cost claim. No retraining was
required for the optimization: the batched path matches the per-graph path to
float64 round-off and all A/B/C checkpoints load strictly.
