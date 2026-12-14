# REFERENCE_MD_POTENTIAL

Status: Round 6 verification of the official TrajCast reference-MD provenance.

## Sources

- Paper: F. L. Thiemann et al., “Force-Free Molecular Dynamics Through
  Autoregressive Equivariant Networks”, arXiv:2503.23794 (2025); Nature
  Machine Intelligence (2026), DOI `10.1038/s42256-026-01227-7`.
- Data: `ibm-research/trajcast.datasets-arxiv2025`, revision `71cdd22`.
- Models: `ibm-research/trajcast.models-arxiv2025`, revision `621f593`.
- Code: `https://github.com/IBM/trajcast`; Zenodo `10.5281/zenodo.19055062`.

The paper's Methods section and dataset card specify the reference
simulations; the snapshots alone do not carry the potential name.

## Quartz

- System: bulk α-quartz, 162 atoms (54 Si + 108 O), hexagonal cell
  `a=(14.7402,0,0)`, `b=(-4.9134,8.510258,0)`, `c=(0,0,16.2156) Å`.
- Potential: **van Beest–Kramer–Santen (BKS)** potential with truncated
  Coulomb interactions.
- MD engine: LAMMPS, `real` units, 1 fs integration timestep.
- Equilibration: NpT at ambient pressure with the Berendsen barostat for
  10 ps (relaxation 0.1 ps), then NVT for 50 ps with a Nosé–Hoover chain
  thermostat (3 chains, relaxation 0.1 ps), target 300 K.
- Production: 100 ps NVE runs from five configurations sampled from the
  equilibrated NVT trajectory within ±10 K of 300 K, with at least 0.1 ps
  separation.
- TrajCast labels: 30 fs displacement/velocity pairs derived from the NVE
  trajectories.

## Water

- System: 64 H2O molecules, cubic cell 12.4172 Å, 192 atoms, 300 K,
  ambient pressure.
- Potential: **flexible simple point charge (SPC/Fw-family)** interaction;
  the paper cites the flexible SPC parameterisation and its water-model
  references.
- MD engine: LAMMPS, NVE production; TrajCast labels use 5 fs pairs.

## What can and cannot be claimed

- The potential and simulation protocol **are documented**, so a matched
  long-time classical reference MD is in principle reproducible with LAMMPS
  (BKS for Quartz, flexible SPC for Water).
- This round did **not** run a new long reference MD. The paper comparison
  uses the official snapshot ensemble for RDF/kinetic/velocity distributions
  and the published source-data curves for Water MSD/diffusion and VDOS.
- The historical self-generated SPC/Fw Water set is the same potential family
  but is **not** a matched reference: its VAL/TEST replicas are ~277–278 K and
  its H–O–H angle is ~107.6–107.8° versus ~109.1° official.
- No claim of “matched Reference MD” is made for a new trajectory in this
  round; the official source data remain the primary physical reference.
