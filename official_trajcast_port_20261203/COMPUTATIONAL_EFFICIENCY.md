# Computational efficiency

All numbers are measured on the same hardware with warmup and synchronization;
they are not paper-quoted values. Shared-GPU contention is recorded where it
affected the run.

## Model and training

| quantity | published TrajCast | DSRT 6 Å mass |
|---|---:|---:|
| trainable parameters | ~2.33M | 2,357,616 |
| training budget | — | 250,000 updates / 400 epochs |
| training cost | — | Water 14.53 GPU h; Current-Only 14.16 h; Quartz 10.17 h |
| peak training memory | — | ~7.1 GB |

## Model-only forward (192 atoms, 6 Å graph, 17,236 edges)

Interleaved 20-round measurement, warmup excluded:

| quantity | published | DSRT |
|---|---:|---:|
| native precision | FP64 | FP32 |
| mean forward | 0.0934 s | 0.00598 s |
| steps/s | 10.7 | 167.3 |
| matched FP64 mean | 0.1029 s | 0.0387 s |
| matched FP64 steps/s | 9.7 | 25.8 |
| peak CUDA memory | 2,288 MB | 222 MB |

Native model-only DSRT is ~16× faster; matched FP64 is ~2.7× faster with
~10× lower peak memory. Graph rebuild is ~3 ms for the 6 Å water graph in this
clean measurement.

## Full propagation

Actual 0.5 ns NVT runs under shared-GPU contention:

| model | wall time | throughput |
|---|---:|---:|
| published | ~4.3 h | ~6.1 steps/s |
| DSRT 6 Å mass | ~24 min | ~69 steps/s |

The full-step advantage is smaller than the model-only advantage because graph
construction, thermostat, trajectory I/O and contention are included. The
number is system-size and occupancy dependent; no universal scaling claim is
made from 192 atoms.

## Physical time per wall-clock time

At 5 fs per step:

- DSRT ~69 steps/s → 345 fs/s = 0.345 ps/s = **1.24 ns simulated per
  wall-clock hour** (192 atoms, favorable contention).
- Published ~6.1 steps/s → 30.5 fs/s = 0.0305 ps/s = **0.110 ns per
  wall-clock hour** under the same comparison.
- Quartz 47 steps/s at 30 fs → 1.41 ps/s = **5.08 ns per wall-clock hour**.

These are measured propagation rates, not a claim about larger systems.

## Scaling and horizons

- A 3×3×3 quartz supercell scaling measurement is planned; it will be labeled
  a computational scaling measurement unless a validated physical trajectory
  is generated.
- Quartz uses a 30 fs horizon, so each neural step covers 30 fs; the
  accuracy–cost trade-off must be evaluated at fixed simulated time, not only
  per step.
- Larger-system memory and graph-construction costs will be reported
  separately from model-forward latency.

## Caveats

- All timings are for the current pinned implementation and shared cluster.
- FP32 is not a numerically valid published-model configuration; matched FP64
  is the fair cross-model comparison.
- Training cost is dominated by data loading/validation on the shared CPU, not
  only GPU arithmetic.
