# Quartz Full vs Current-Only architecture diff

## Frozen Full

- Checkpoint: `experiments/r3_opt_mass_20261127/quartz30/best.pt`
- SHA-256: `58b7e7b544b4149e9fdd43a7793442bbb8b6bb9946d468b2ca618d1166615166`
- Parameters: 2,357,616
- Config: 192 scalar / 48 vector / 96 edge / 16 radial, cutoff 4.5 Å,
  horizon 30 fs, 2 proposal + 2 refinement blocks, `geometry_gated`.
- Checkpoint config has no `relation_conditioning` key; the model default is
  `predicted_future`.

## Matched Current-Only

- Run: `experiments/r3_quartz_mechanism_20261202/current_only`
- Config: exact copy of the Full `config.json` except
  `model.relation_conditioning = "current_only"`.
- Parameter count: 2,357,616 (identical).
- State-dict keys: identical.
- The only forward-path change:

```python
# Full
future = self.relations(d0, u0, d1, u1)

# Current-Only
future = self.relations(d0, u0, d0, u0)
```

All four blocks, both heads, proposal residual, edge-state processing,
aggregation, cutoff, dimensions, optimizer, data, seed, and budget are
unchanged.

Architecture unit tests: `46 passed` for
`code/h1h2/tests/test_relational_transition.py`.
