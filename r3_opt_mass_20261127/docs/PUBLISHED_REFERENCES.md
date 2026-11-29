# Published performance references

These are external reference points, not retrained baselines and not part of
R3 checkpoint selection. They are reported with the same post-processing
pipeline where a trajectory exists.

## TrajCast, official published water checkpoint

Run: `experiments/published_trajcast_2p5ns_20261126`

- Official IBM published TrajCast water checkpoint
  (`reference/trajcast_published_water/published_checkpoint.pt`).
- 5 fs, 50 ps thermalization + 2.5 ns production, CSVR.
- The run uses our audited rollout/CSVR interface, not the authors' native
  code; `native_protocol_completed = false` in the run summary.
- 2,550 ps in 122,428 s wall time = **1.80 ns/day** on the RTX PRO 6000
  (GPU 3), including I/O; peak CUDA memory 2.33 GB.
- 2.5 ns production, first 2,500 ps common window with the reference.

| metric | TrajCast | Reference MD |
|---|---:|---:|
| temperature (K) | 300.64 | 300.17 |
| translation KE (eV) | 2.534 | 2.463 |
| rotation KE (eV) | 2.483 | 2.501 |
| internal KE (eV) | 2.405 | 2.447 |
| total KE (eV) | 7.422 | 7.411 |
| O–O RDF RMSE | 0.0255 | — |
| O–H RDF RMSE | 0.1789 | — |
| H–H RDF RMSE | 0.0998 | — |
| H VDOS overlap | 0.642 | — |
| O VDOS overlap | 0.946 | — |
| diffusion (m²/s) | 2.245×10⁻⁹ | 1.883×10⁻⁹ |

The published TrajCast checkpoint reproduces the reference kinetic partition
and transport within its reported range on this protocol. Its measured cost is
about 1.8 ns/day on this GPU.

## R3-Opt historical cost for comparison

| run | length | wall time | throughput |
|---|---:|---:|---:|
| Water NVT, R3 `best.pt` | 2.75 ns | 6,330 s | **37.5 ns/day** |
| Quartz NVT, R3 `best.pt` | 16.5 ns | 13,442 s | **106.1 ns/day** |
| Water NVE, R3 `best.pt` | 100 ps | 214 s | 40.3 ns/day |

The R3 propagator is roughly 20× faster than the measured TrajCast run on
water, but the historical Water R3 checkpoint fails the physical screen
(translation 0.152 vs 2.459 eV, internal 7.330 vs 2.450 eV, O–O RDF 0.919,
VDOS 0.215/0.233, diffusion 2.89×10⁻¹³ m²/s). Speed alone is not a result.

## Literature values, not measured here

- TrajCast paper: water 5 fs, 2.5 ns, diffusion 2.18 vs 1.84×10⁻⁹ m²/s,
  VDOS ≈0.99 against their reference; quartz 30 fs, 15 ns, VDOS >0.95;
  throughput ≈1 ns/day water and ≈15 ns/day quartz.
- FlashMD and Hamiltonian Flow Maps are cited as published performance
  references only. No external model was retrained for this comparison.
