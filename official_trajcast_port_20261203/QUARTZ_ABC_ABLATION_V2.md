> **Round-5 correction (2026-12-13):** the Quartz rotation and
> structure-factor numbers in this document were produced by an
> analysis with a non-reciprocal reciprocal-vector construction and
> raw (non-MIC) tetrahedral vectors. They are superseded by
> `QUARTZ_ANALYSIS_CORRECTION_V2.md` and `QUARTZ_STABILITY_V2.md`.
> The endpoint and RDF results are unaffected. Under the corrected
> audit, all original A/B/C and independent A/B/C 1 ns screens are
> structurally stable (8/8 each); the earlier A/B/C stability
> separation is retracted.

> **Round-6 note (2026-12-14):** the CSVR–COM feedback was identified and
> removed. Corrected-protocol A/B/C comparisons are in
> `ROUND6_QUARTZ_TABLE.md`; all corrected 1 ns runs are structurally
> stable, and B/C differ only by seed-dependent RDF/endpoint accuracy.
> Do not use the old A/B/C stability separation.

# QUARTZ_ABC_ABLATION_V2

## Protocol

Matched A/B/C checkpoints from the frozen v1 Quartz initialization, same 50k
schedule, same eight VAL initial frames, 30 fs propagation timestep, 75 fs CSVR Tdamp, seed 42,
1 ns (33,333 steps), `init_velocities` Gaussian 300 K, no angular removal.
All three use identical evaluation code and the same reference RDF.

Endpoint TEST was read once per checkpoint after VAL selection. The 1 ns
screens are VAL-only and are not used for checkpoint selection.

## Endpoint

| model | collective | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | selected |
|---|---|---:|---:|---:|
| frozen v1 | off | 2.1224e-3 | 1.4021e-4 | 399 |
| A | off | 2.0755e-3 | 1.3675e-4 | 78 / 48,750 |
| B | spectral_future | **2.0165e-3** | **1.3032e-4** | 77 / 48,125 |
| C | spectral_current | 2.0268e-3 | 1.3111e-4 | 77 / 48,125 |

B is 0.5% / 0.6% better than C and 2.8% / 4.7% better than A. C beats A but
does not match B on endpoint.

## 1 ns / eight VAL states

Strict stability requires: tetrahedral rotation < 30°, structure factor
> 0.9, neighbor persistence 1.00, and no diffusive MSD runaway.

| model | strict stable | T range (K) | rotation range | S range |
|---|---:|---|---:|---:|
| A | 3/8 | 299.4–300.0 | 8.0–117.0° | 0.52–1.10 |
| B | **8/8** | 300.7–301.0 | 9.4–18.9° | 0.96–1.14 |
| C | **8/8** | 300.2–300.7 | 10.6–18.7° | 1.00–1.11 |

A collapses on VAL150/300/600/1050 and shows a late 62.7° rotation with O MSD
runaway on VAL750. A is stable only on VAL0/450/900. B and C show no collapse
on any state.

Per-state detail (MSD is Si/O at 0.2/0.9 ns, Å²; RDF is Si–O/O–O RMSE):

| model | VAL | T (K) | rot max | S min | RDF | Si MSD | O MSD | stable |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 0 | 299.73 | 8.0 | 1.01 | 0.146/0.066 | 0.023 / 0.018 | 0.043 / 0.034 | yes |
| A | 150 | 299.49 | 115.2 | 0.78 | 0.122/0.067 | collapse | collapse | no |
| A | 300 | 299.41 | 94.1 | 0.74 | 0.131/0.071 | collapse | collapse | no |
| A | 450 | 299.96 | 8.4 | 1.10 | 0.134/0.068 | 0.026 / 0.065 | 0.047 / 0.079 | yes |
| A | 600 | 299.51 | 117.0 | 0.52 | 0.117/0.073 | collapse | collapse | no |
| A | 750 | 299.93 | 62.7 | 0.97 | 0.138/0.063 | 2.67 / 27.08 | 2.70 / 27.11 | no |
| A | 900 | 299.95 | 8.4 | 1.05 | 0.131/0.064 | 0.021 / 0.016 | 0.039 / 0.028 | yes |
| A | 1050 | 299.72 | 77.9 | 0.59 | 0.081/0.098 | collapse | collapse | no |
| B | 0 | 300.77 | 18.6 | 1.01 | 0.104/0.039 | 0.050 / 0.041 | 0.113 / 0.107 | yes |
| B | 150 | 300.90 | 16.2 | 1.04 | 0.072/0.023 | 0.044 / 0.058 | 0.092 / 0.127 | yes |
| B | 300 | 300.78 | 12.7 | 1.08 | 0.089/0.028 | 0.045 / 0.052 | 0.100 / 0.116 | yes |
| B | 450 | 300.95 | 9.4 | 1.09 | 0.081/0.018 | 0.040 / 0.058 | 0.080 / 0.125 | yes |
| B | 600 | 300.84 | 18.9 | 1.14 | 0.080/0.023 | 0.040 / 0.037 | 0.083 / 0.097 | yes |
| B | 750 | 300.92 | 14.1 | 1.11 | 0.081/0.019 | 0.040 / 0.040 | 0.081 / 0.114 | yes |
| B | 900 | 300.92 | 11.8 | 0.96 | 0.074/0.018 | 0.044 / 0.023 | 0.091 / 0.042 | yes |
| B | 1050 | 300.74 | 18.5 | 1.05 | 0.095/0.037 | 0.063 / 0.060 | 0.141 / 0.124 | yes |
| C | 0 | 300.63 | 18.7 | 1.01 | 0.038/0.013 | 0.035 / 0.059 | 0.071 / 0.125 | yes |
| C | 150 | 300.46 | 16.5 | 1.03 | 0.026/0.015 | 0.039 / 0.061 | 0.080 / 0.144 | yes |
| C | 300 | 300.60 | 10.6 | 1.11 | 0.028/0.013 | 0.033 / 0.039 | 0.064 / 0.097 | yes |
| C | 450 | 300.34 | 12.3 | 1.04 | 0.060/0.026 | 0.042 / 0.060 | 0.089 / 0.094 | yes |
| C | 600 | 300.49 | 12.4 | 1.08 | 0.037/0.018 | 0.045 / 0.031 | 0.098 / 0.052 | yes |
| C | 750 | 300.39 | 16.4 | 1.00 | 0.050/0.019 | 0.038 / 0.051 | 0.077 / 0.105 | yes |
| C | 900 | 300.18 | 11.5 | 1.05 | 0.086/0.032 | 0.043 / 0.057 | 0.099 / 0.129 | yes |
| C | 1050 | 300.68 | 16.4 | 1.06 | 0.047/0.017 | 0.030 / 0.024 | 0.056 / 0.044 | yes |

C has lower RDF RMSE than B on most 1 ns states, especially VAL0/150/300/600.
B has slightly lower O MSD on several states and better endpoint.

## Long-time C (15 ns)

C was extended on the same two states used for B’s 15 ns validation. VAL300
and VAL600 were run 15 ns (500,000 steps), 30 fs timestep, 75 fs Tdamp, seed 42, same thermostat.

| state | model | T (K) | rotation at 1 / 5 / 10 / 15 ns | S range | Si MSD at 1 / 5 / 15 ns (Å²) | O MSD at 1 / 5 / 15 ns (Å²) | RDF Si–O/O–O |
|---|---:|---:|---|---:|---:|---:|---:|
| VAL300 | B | 301.12 ± 19.13 | 10.9 / 13.7 / 24.6 / 24.2–30.7° | 1.03–1.28 | 0.049 / 0.069 / 0.193 | 0.108 / 0.131 / 0.326 | 0.0723 / 0.0228 |
| VAL600 | B | 301.42 ± 19.14 | 11.8–15.2 / 12.7–15.2 / 17.2–21.0 / 26.8–27.9° | 1.04–1.42 | 0.044 / 0.059 / 0.131 | 0.093 / 0.109 / 0.179 | 0.0621 / 0.0195 |
| VAL300 | C | 300.91 ± 19.52 | 10.1–15.2 / 22.8–23.2 / 34.5–41.3 / 48.5–56.7° | 0.77–1.48 | 0.052 / 0.237 / 1.575 | 0.096 / 0.282 / 1.617 | 0.0547 / 0.0126 |
| VAL600 | C | 300.82 ± 19.13 | 11.5–15.4 / 19.5–25.0 / 46.3–46.9 / 46.5–46.7° | 1.03–1.25 | 0.060 / 0.310 / 1.636 | 0.114 / 0.360 / 1.680 | 0.0439 / 0.0145 |

B was also extended to VAL0 and VAL900 at 15 ns (T `300.96/300.93 K`,
rotation `22–24°` / `20–22°`, structure factor `1.02–1.30` / `1.01–1.20`,
Si/O MSD at 15 ns `0.132/0.204` and `0.148/0.193 Å²`). B therefore has
**4/4 stable 15 ns states** (VAL0/300/600/900), while C was tested on the two
A-failing states and failed both long-time plateaus. B’s MSD grows only
slowly (subdiffusive creep) to `0.13–0.33 Å²` at 15 ns; C’s MSD creeps to
`1.6 Å²` on both states. C VAL300 also has a transient
structure-factor dip to `0.77` at 5 ns, and both C states reach `47–57°`
tetrahedral rotation. Persistence and local RDF remain acceptable, but C is
far from B’s long-time structural state. **C is stable at 1 ns but not at
15 ns** under the same criterion.

The 1 ns evidence still establishes that future conditioning is not required
for short-time Quartz stability; the 15 ns evidence shows it **is** required
for long-time stability. B is therefore uniquely validated among A/B/C at
both 1 ns (8/8) and 15 ns (2/2).

## Efficiency

A, B and C share the same parameter count and module shape:
`2,365,642` parameters for B/C, `2,357,616` for A. The Round-3 matched
B end-to-end Quartz overhead is 8.9% (`EFFICIENCY_V2.md`); C uses the same
spectral module with current-state phases, so its per-step cost is the same
within noise. The screens ran on shared GPUs and are not a clean throughput
benchmark.

## Conclusion

- Ordinary 50k continuation (A) is not a stable Quartz propagator.
- Both spectral collective variants (B future, C current) remove the 1 ns
  initial-state instability.
- Predicted-future conditioning gives a small but consistent endpoint gain
  and is the selected candidate. It is not uniquely responsible for **1 ns**
  stability, but is required for the **15 ns** plateau.
- C’s lower 1 ns RDF error makes it a useful mechanism control. Its 15 ns
  MSD creep and high tetrahedral rotation reject it as a long-time
  alternative.
- Predicted-future conditioning is necessary for the Quartz 15 ns plateau,
  even though current-state phases suffice at 1 ns.
