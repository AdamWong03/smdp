# Engineering test report

Raw results: `tests/results.json`. All checks were run in FP64 on a real
6.0 Å periodic water graph from the project TRAIN split.

| test | result |
|---|---|
| Static `mode='reference'` vs official checkpoint | 1.78×10⁻¹⁵ max abs |
| Static control `mode='control'` vs official | 1.78×10⁻¹⁵ |
| Dynamic mode with zero correction heads vs official | 2.22×10⁻¹⁵ |
| Zero-initialized `ΔW`/gate final layers | exactly 0 |
| O(3) equivariance, displacement | 1.00×10⁻⁷ RMS |
| O(3) equivariance, velocity | 1.19×10⁻⁸ RMS |
| Translation by (0.13, −0.07, 0.11) Å | 2.69×10⁻⁶ max abs |
| PBC reimage by one cell vector | 8.13×10⁻¹⁴ max abs |
| Gradient flow to midpoint readout | finite, nonzero |
| Gradient flow to relation encoder | finite, nonzero |
| Gradient flow to both dynamic kernels | finite, nonzero |
| Near-zero velocity | finite output |
| Cutoff at 6.0 / 6.1 Å | 0 / 0 |
| Total parameters | 2,807,054 |
| New parameters | 548,198 |

The translation residual is consistent with rebuilding the wrapped periodic
graph after a finite shift; the PBC reimage check is exact to 8×10⁻¹⁴. The
model enforces the official zero net linear momentum target; the input state
carried ~2×10⁻⁷ total momentum, which the conservation layer removes.

No force, potential, Jacobian, energy, or rollout term is used by the model
forward. No graph rebuild occurs inside the model forward; the midpoint
relation uses the existing initial edge set and periodic shifts.
