# NEXT_METHOD_V2 — superseded by the spectral DSRT-C design

The earlier hierarchical-virtual-node / collective-moment draft was replaced by
the periodic spectral collective-context design specified for this stage.
The authoritative formulation is `METHOD_V2.md`; implementation is in
`IMPLEMENTATION_V2.md` and `code/h1h2/spectral_collective.py`.

Key points:

- Preserve the frozen local backbone, proposal head, predicted-future local
  relation and refinement/correction heads.
- Add one periodic reciprocal-space collective module between proposal and
  refinement.
- Aggregate proposal scalar/vector states and the mass-centered predicted
  endpoint velocity with real sine/cosine Fourier phases.
- Use all reciprocal modes up to twice the minimum nonzero reciprocal
  magnitude, complete ± pairs, learned radial filters, and a normalized
  reconstruction.
- Zero-initialize the final residual projections for exact v1 recovery.
- Configurations: `off`, `spectral_future`, `spectral_current`.

No virtual-node or collective-moment loss from the earlier draft is part of
DSRT-C v2. Those ideas were not implemented or trained.
