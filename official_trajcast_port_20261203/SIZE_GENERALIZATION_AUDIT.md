# SIZE_GENERALIZATION_AUDIT

Frozen DSRT-C v2 Spectrum-Future audit for primitive vs 2x2x2 periodic cells. No architecture changes were made.

## water

- Atoms: 192 -> 1536; cutoff `6.0 Å`.
- Reciprocal modes: 32 -> 32. `k_min`: 0.5060 -> 0.2530 Å⁻¹; `k_max`: 1.0120 -> 0.5060 Å⁻¹ (ratio 0.500).
- Covered minimum wavelength: 6.21 -> 12.42 Å; maximum wavelength: 12.42 -> 24.83 Å.
- `max_index=4` exact? primitive True (needs 2), supercell True (needs 2).
- Tiling test: relative scalar/vector residual change 0.8753 / 0.9309.
- Neighbor graph tiling-consistent: True (edge ratio 8.000, max count diff 0, max distance diff 8.88e-15 Å).
- Batch isolation: unequal-size fallback max diff 2.22e-16 (scalar), 5.42e-19 (vector); graph1 unchanged: True.
- Parameters: total 2365642, spectral module 8026 (0.34%).

## quartz

- Atoms: 162 -> 1296; cutoff `4.5 Å`.
- Reciprocal modes: 18 -> 18. `k_min`: 0.3875 -> 0.1937 Å⁻¹; `k_max`: 0.7750 -> 0.3875 Å⁻¹ (ratio 0.500).
- Covered minimum wavelength: 8.11 -> 16.22 Å; maximum wavelength: 16.22 -> 32.43 Å.
- `max_index=4` exact? primitive True (needs 2), supercell True (needs 2).
- Tiling test: relative scalar/vector residual change 0.9365 / 0.9614.
- Neighbor graph tiling-consistent: True (edge ratio 8.000, max count diff 0, max distance diff 7.11e-15 Å).
- Batch isolation: unequal-size fallback max diff 8.88e-16 (scalar), 3.47e-18 (vector); graph1 unchanged: True.
- Parameters: total 2365642, spectral module 8026 (0.34%).

## Mathematical audit conclusions

- **Cutoff is relative, not physical.** The module selects `|k| <= 2*k_min`, where `k_min` is the shortest nonzero reciprocal vector of the current cell. Doubling every lattice vector halves both `k_min` and the physical `k_max`; the model therefore covers only half the reciprocal-space radius and longer minimum wavelengths in the 2x2x2 supercell. This is a mathematical change of basis cutoff, not a size-invariant physical filter.
- **Mode count does not grow with volume.** For the cubic Water cell the selected shell has a fixed 32 vectors (16 ± pairs) at both sizes; Fourier resolution per volume therefore drops by 8x. The aggregation divides reconstruction by the number of modes `K` (not by N or by Fourier-space cell volume), and normalizes atom weights by total mass per graph.
- **Periodic tiling consistency is only partial.** For an exactly tiled 2x2x2 copy, primitive integer reciprocal modes map to even supercell indices. The supercell shell `|n|<=2` keeps only the primitive `|n|=1` shell (mapped to supercell `|n|=2`) and drops primitive `|n|=2` (would need supercell `|n|=4`); odd supercell indices vanish by tiling symmetry. Thus even a perfectly duplicated supercell does not reproduce the primitive spectral residual; the relative residual changes measured above quantify this.
- **`max_index=4` is sufficient for the current primitive and supercell geometries** (the exact mode count is reached before or at 4), but it is a fixed index cap rather than a physical cutoff and should be stated as an implementation limit for strongly skewed or much larger cells.
- **Batch isolation and local graph are sound at this scale.** Unequal-size batches fall back to per-graph evaluation and preserve isolation; equal-size batches mass-normalize weights per graph and use per-graph cells. Periodic neighbor lists within the model cutoff (6 Å Water, 4.5 Å Quartz) reproduce the same per-atom neighbor distances under 2x2x2 tiling; no local-graph cutoff inconsistency was found.
- **Distinction:** periodic tiling invariance of the local neighbor graph is not system-size generalization. The spectral collective module changes its physical cutoff and mode coverage with cell size, so zero-shot supercell tests are a genuine distribution shift that must be reported, not assumed invariant.
