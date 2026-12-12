# WATER_LOCAL_TRANSITION_V2

Local frame analysis of the first VAL600 H identity exchange. Raw output:
`results/dsrt_c_v2_water_B/nvt_2p5ns_val600/local_transition.json`.

Protocol: B checkpoint, frames 1800/1803/1806/1820 ps, 5 fs, 6 Å graph,
initial-atom O–H assignment fixed by atom order. “True” labels are the
trajectory’s stored endpoint labels; the origin of those labels is the
rollout itself, so this section diagnoses model self-consistency, not an
independent ground truth.

## First exchanging hydrogens

| time (ps) | H | original O | assigned O–H (Å) | nearest O | nearest O–H (Å) | proposal O–H (Å) | final O–H (Å) | true O–H (Å) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1800 | 64 | 63 | 1.042 | 63 | 1.042 | 1.041 | 1.043 | 0.963 |
| 1803 | 64 | 63 | 1.001 | 63 | 1.001 | 1.085 | 1.084 | 0.909 |
| 1806 | 64 | 63 | 4.318 | 141 | 1.073 | 4.261 | 4.357 | 4.310 |
| 1800 | 181 | 180 | 1.007 | 180 | 1.007 | 1.037 | 1.034 | 1.079 |
| 1803 | 181 | 180 | 1.072 | 180 | 1.072 | 1.008 | 1.008 | 1.152 |
| 1806 | 181 | 180 | 4.194 | 63 | 1.046 | 4.132 | 4.123 | 4.209 |

At 1803 both bonds are still assigned correctly. The proposal already
stretches/compresses the H64/H181 bonds in the direction of the next label,
but the global proposal norm is not anomalous. At 1806 the input geometry
already carries the exchanged H; proposal and final both preserve it.

## Refinement and relation

At 1806:

| atom | correction dq norm (Å) | correction dv norm (Å/fs) | new-edge future relation norm | cosine(initial, future) |
|---|---:|---:|---:|---:|
| H64 | **0.099** | 0.011 | **18.40** | **0.373** |
| H181 | 0.003 | 0.002 | 7.99 | 0.998 |

H64’s new O141–H64 edge has a large future-relation change and a large
refinement correction; H181’s new O63–H181 edge is much less amplified. The
1803 H64 correction is only `0.003 Å`, so the key sequence is a local
proposal crossing between 1803 and 1806 followed by H64-specific refinement
amplification.

## Normal and TRAIN local motion

Normal VAL0 frame at 0.4 ns (model prediction vs stored label):

| quantity | mean | p95 | p99 | max |
|---|---:|---:|---:|---:|
| local relative dq error (Å) | 0.1624 | 0.2724 | 0.3396 | 0.3638 |
| local relative dv error (Å/fs) | 0.0361 | 0.0632 | 0.0808 | 0.0830 |

TRAIN local relative labels (200 graphs):

| quantity | mean | p95 | p99 | max |
|---|---:|---:|---:|---:|
| relative dq norm (Å) | 0.1107 | 0.1989 | 0.2418 | 0.3518 |
| relative dv norm (Å/fs) | 0.0256 | 0.0449 | 0.0540 | 0.0711 |

The 1803 proposal/final local errors are within the normal tail. The event is
not exposed by a simple global or local magnitude threshold before 1806; it is
a rare local barrier crossing, then a large relation/refinement response for
the newly created O–H edge.

## Evidence boundary

The trajectory stores every 5 fs frame, so the first H exchange is bounded to
`1803–1806 ps` but not resolved to a single 5 fs step here. A future run
should save per-step RNG state and local edge diagnostics at 5 fs resolution.
