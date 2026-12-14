# EFFICIENCY_ROUND7

Final unified protocol efficiency. Model code, checkpoint and graph rebuild
are unchanged from Round 3; the protocol adds only the per-step linear
momentum subtraction (O(N), no model forward) and keeps Water angular removal
every 100 steps.

## Parameters

| model | trainable parameters | collective modes |
|---|---:|---:|
| v1 / off | 2,357,616 | — |
| spectral_future (B) | 2,365,642 (+8,026, +0.34%) | Water 32, Quartz 18 |
| spectral_current (C) | 2,365,642 (+8,026, +0.34%) | Water 32, Quartz 18 |

## Model forward (L40S, FP32, shared server)

| system | off | B (future) | ratio |
|---|---:|---:|---:|
| Water 192 atoms, 6 Å, batch 1 | 9.76 ms | 12.96 ms | 1.33× |
| Quartz 162 atoms, 4.5 Å, batch 1 | 7.66 ms | 10.39 ms | 1.36× |
| Water batch 8 | 71.70 ms | 70.80 ms | 0.99× |
| Quartz batch 8 | 18.64 ms | 20.77 ms | 1.11× |

## Full MD step

Matched Forecast rollouts, 1,000-step interleaved blocks, same state and
thermostat. The zero-linear-momentum step is an O(N) subtraction after the
thermostat and does not change the model forward.

| system | off steps/s | B steps/s | throughput ratio | step overhead |
|---|---:|---:|---:|---:|
| Water 5 fs | 82.09 | 77.87 | 94.9% | +5.4% |
| Quartz 30 fs | 86.70 | 79.62 | 91.8% | +8.9% |

Physical throughput:

- Water: `77.87 × 5 fs = 0.389 ps/s ≈ 1.40 ns/h`.
- Quartz: `79.62 × 30 fs = 2.389 ps/s ≈ 8.60 ns/h`.

A 2.5 ns Water production run is ~1.8 h of pure step time; a 15 ns Quartz run
is ~1.7 h. The shared-server wall-clock in Round 7 was much longer because of
external GPU contention and file I/O, not model cost.

## Memory and overhead

| system | off peak | B peak | delta |
|---|---:|---:|---:|
| Water forward batch 1 | 154.30 MB | 154.60 MB | +0.30 MB |
| Quartz forward batch 1 | 59.20 MB | 59.45 MB | +0.25 MB |
| Water forward batch 8 | 1,116.95 MB | 1,118.94 MB | +1.99 MB |
| Quartz forward batch 8 | 340.71 MB | 342.50 MB | +1.79 MB |

The protocol correction does not add parameters or measurable memory.
Absolute timings are from the shared L40S and vary with contention; the
relative off/future overhead is the robust quantity.
