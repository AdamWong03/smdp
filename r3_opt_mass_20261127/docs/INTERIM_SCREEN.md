# Interim physical screen of energy-selected checkpoints

Status: **interim and superseded by `RESULTS.md`**. These are mid-training
checkpoints, not the final 400-epoch selections. Validation starts only; no
test data. The file is retained as evidence of the selection behavior observed
before training finished.

## Matched mid-training checkpoints

The two checkpoints below come from the same run and nearly the same point in
training, so this is a direct endpoint-selection vs energy-selection comparison
at mid-training.

| checkpoint | epoch | optimizer steps | SHA-256 (prefix) |
|---|---:|---:|---|
| Water `best_energy.pt` | 250 | 156,250 | `cb739b4581622301` |
| Water `best.pt` | 252 | 157,500 | `b66501c20bb270b4` |
| Quartz `best_energy.pt` | 300 | 187,500 | `9dfbb90618dd424c` |
| Quartz `best.pt` | 327 | 204,375 | `c89956d2c62c98f4` |

## Water, 20 ps NVE on `val_04` frame 0

| metric | energy-selected e250 | endpoint-selected e252 | original R3 | reference |
|---|---:|---:|---:|---:|
| translation KE (eV) | 1.797 | 5.442 | 1.301 | 2.216 |
| rotation KE (eV) | 1.542 | 5.488 | 1.025 | 2.234 |
| internal KE (eV) | 5.552 | 2.185 | 6.001 | 2.339 |
| total KE (eV) | 8.890 | 13.115 | 8.326 | 6.790 |
| O–O RDF RMSE | 0.147 | 0.326 | 0.273 | — |
| O–H RDF RMSE | 1.027 | 1.528 | 1.141 | — |
| H–H RDF RMSE | 0.073 | 0.173 | 0.104 | — |
| H VDOS overlap | 0.647 | 0.664 | 0.557 | — |
| O VDOS overlap | 0.888 | 0.830 | 0.827 | — |
| total-energy change (eV) | +7.394 | +17.856 | +2.866 | — |
| PE change (eV) | +4.412 | +10.730 | −0.396 | — |

At this stage the mass-weighted loss has redistributed water kinetic energy but
not produced a balanced state:

- energy-selected: translation/rotation are still low and internal is still
  high; total energy heats by +7.4 eV.
- endpoint-selected: internal is close to reference, but translation and
  rotation are grossly over-energized (5.44/5.49 eV); total energy heats by
  +17.9 eV and the RDF degrades.
- neither checkpoint is viable. Energy selection is far less bad than endpoint
  selection at this epoch, but both are worse than the original endpoint-
  selected R3 checkpoint in total-energy stability.

## Quartz, 20 ps NVE on `val_07` frame 0

| metric | energy-selected e300 | endpoint-selected e327 | original R3 | reference |
|---|---:|---:|---:|---:|
| temperature (K) | 311.76 | 304.19 | 289.75 | 290.71 |
| total KE (eV) | 6.488 | 6.331 | 6.030 | 6.050 |
| Si–O RDF RMSE | 0.150 | 0.350 | 0.112 | — |
| O–O RDF RMSE | 0.034 | 0.019 | 0.020 | — |
| O VDOS overlap | 0.954 | 0.888 | 0.951 | — |
| Si VDOS overlap | 0.951 | 0.928 | 0.947 | — |
| total-energy drift (meV/atom/ps) | 0.863 | 1.247 | 0.417 | ~0 |
| 20 ps energy change (eV) | +2.201 | +1.894 | −0.039 | −0.003 |

Energy selection is again better than endpoint selection on structural and
spectral metrics, but both are hotter and less energy-stable than the original
Quartz R3 checkpoint. The original is `best.pt` at epoch 364 under a different
loss, so this is not a clean causal comparison; it is a matched within-run
selection comparison plus the historical reference.

## Caveat

These checkpoints are mid-training and will be replaced by later selections.
The result is recorded to avoid post-hoc reinterpretation: at epochs 250–327,
lower offline validation energy did not imply viable autonomous NVE physics,
although it did rank better than endpoint selection on the same run. Final
conclusions require the completed 400-epoch checkpoints and the full 100 ps NVT
/ long-run screen.
