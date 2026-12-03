# Quartz data verification

## Dataset

- Cache: `/data1/.../experiments/trajcast_smdp/quartz30_20261028/cache`
- Source: `quartz/transitions/30fs/{train,val,test}.h5`
- Raw sources: `quartz/raw_nve/{train_01..06,val_07..08,test_09..10}`
- Splits: 5,000 / 1,250 / 1,000.
- Horizon: 30 fs, source cadence 1 fs, `lag_steps=30`.
- Graph `timestep=30 fs`.
- No midpoint field is present; this is endpoint-only supervision.

`adaptation.json` reports `all_samples_verified=true` with max errors:

```text
raw_q 0.0, raw_v 0.0, cell 0.0, dt 0.0,
stored_displacement 1.49e-8 Å,
graph_q1_unwrapped 8.88e-16 Å,
graph_v1 0.0, graph_mass 0.0
```

## Independent subset check

30 randomly selected TRAIN and 30 VAL transitions were reconstructed directly
from `source_frame` and raw trajectories and compared to the cache:

| field | max over sampled transitions (TRAIN / VAL) |
|---|---:|
| position, minimum image | `5.19e-5 / 5.39e-5 Å` |
| displacement | `7.45e-9 / 7.45e-9 Å` |
| initial velocity | `0.0 / 0.0 Å/fs` |
| final velocity | `0.0 / 0.0 Å/fs` |
| timestep | `30 / 30 fs` |

The raw absolute coordinate difference is one periodic image (`16.626 Å`);
minimum-image comparison is the correct periodic metric. The cache stores no
interpolated midpoint labels. Quartz endpoint-only R3-Opt training does not
consume the defective Water midpoint cache.
