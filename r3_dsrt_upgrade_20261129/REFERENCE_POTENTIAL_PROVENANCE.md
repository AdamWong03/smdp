# Reference-potential provenance

## Sources

- TrajCast paper, arXiv:2503.23794v1, Liquid Water methods section:
  "Intramolecular and intermolecular interactions of water is described by the
  **flexible version of the simple point charge (SPC)** interaction potential."
  References: Wu, Tepper, Voth, J. Chem. Phys. 124, 024503 (2006); Smirnov.
- FlashMD paper, arXiv:2505.19350v3, Appendix I: labels its TrajCast comparison
  as **SPC/E**. This conflicts with the primary TrajCast paper.
- Project reference MD input: `/data1/.../water/equilibration/in.lammps` and
  `water_64_spcfw.data`.

The published checkpoint's own LAMMPS input file is not included in the
available checkpoint package, so the exact official parameters cannot be
verified locally. The TrajCast paper and the project input are both consistent
with flexible SPC/SPC-Fw; the FlashMD label is a secondary-source conflict.

## Project LAMMPS parameters (verified from `in.lammps`)

| item | value |
|---|---|
| units / atom style | `real` / `full` |
| molecules / atoms | 64 / 192 |
| cell | cubic, 12.4172 Å |
| timestep | 0.5 fs |
| constraints | none (flexible bonds/angles; no SHAKE) |
| bond style | harmonic, K = 529.581 kcal/mol/Å², r0 = 1.012 Å |
| angle style | harmonic, K = 37.95 kcal/mol/rad², θ0 = 113.24° |
| charges | O −0.82 e, H +0.41 e |
| O–O LJ | ε = 0.1554253 kcal/mol, σ = 3.165492 Å |
| short-range cutoff | 5.9 Å |
| electrostatics | PPPM, 1e-5 |
| thermostat (equilibration) | Nosé–Hoover, 300 K, τ = 500 fs, tchain 3 |
| masses | H 1.008 u, O 15.9994 u |

These are the Wu–Tepper–Voth flexible SPC/Fw parameters.

## What can and cannot be claimed

- **Can claim:** the project data are SPC/Fw; the TrajCast paper says flexible
  SPC; the FlashMD appendix says SPC/E. The two secondary descriptions are in
  conflict.
- **Cannot claim:** that the published checkpoint is definitely SPC/E, or that
  the project/checkpoint mismatch is proven to be a potential mismatch.
- The measured project-validation error of the published checkpoint
  (≈7.5×10⁻³ Å displacement RMSE) versus its own test set (≈10⁻⁴ Å) is a
  dataset/protocol/domain shift. No exact official LAMMPS input is available
  to attribute it further.
- The published checkpoint remains an engineering reference, not a matched
  SPC/Fw baseline. The current project data are unchanged. Random initialization
  is retained because exact compatibility cannot be established and the
  domain shift is large.

## Dataset provenance

Project TRAIN/VAL/TEST are trajectory-separated:
train_01–03 / val_04 / test_05, with 5,000 / 1,250 / 1,000 samples and genuine
2.5 fs midpoint labels. The official SPC/Fw/SPC test extxyz is not used for
training or selection. Project TEST is not used for checkpoint selection.
