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

## Round-7 unit correction and validation

The first Water inputs used `units real` with `timestep 0.0005`, i.e.
0.0005 fs, not 0.5 fs; those files are preserved in
`reference_md/bad_units/` and are invalid. Corrected Water protocol uses
`timestep 0.5` fs, 10 ps NVT equilibration (20,000 steps), 50 ps NVE
production (100,000 steps), DOF `3N−3`.

Corrected Water validation (50 ps NVE):

- O–O first peak `2.729 Å`, g `3.17`; source MD `2.728 Å`, g `3.18`;
  O–O RDF RMSE `0.028`.
- O–H `1.031 ± 0.024 Å`; H–O–H `107.7 ± 5.3°` vs official `109.9°`.
- T `297.6 K`; PE `-28.176 eV`, KE `7.331 eV`.

The O–O structure and energy now match the source; the angle difference is
an unresolved force-field/definition issue. The Water reference is usable
with the angle caveat.

Quartz `buck/coul/long + PPPM` is a candidate approximation, not the exact
official truncated-Coulomb implementation; `buck/coul/cut` is worse
(Si–O peak `1.625 Å`, RMSE `2.48`). No exact Quartz long reference claim.


## Round-8 long NVT Water reference (2026-12-15)

The corrected `in.water_nvt_2p5ns` (CSVR retained through production) completed
5,000,000 production steps at 0.5 fs (2.5 ns, dump every 5 fs, 500,001 frames)
on CPU with 4 MPI ranks in 28 min. Analysis (`analyze_reference_md.py`
streaming, `reference_md/analysis.water.nvt_2p5ns.json`):

- T = 299.9 K (mean of instantaneous 5 fs frames; thermo production mean
  299.86 K); O–O first peak `2.729 Å`, g `3.16`; RDF RMSE vs official source
  `0.030`; O–H `1.031 ± 0.025 Å`; H–O–H `107.7 ± 5.3°` (angle caveat
  unchanged).
- Thermo production means (kcal/mol -> eV): PE `-28.149 eV`,
  KE `7.403 eV`, Etot `-20.746 eV`.
- Diffusion from unwrapped oxygen and molecular COM MSD
  (`analysis.water.nvt_2p5ns_msd.json`): oxygen `D = 0.1895 ± 0.0291 Å²/ps`
  (25 × 100 ps blocks; fit ranges `0.184–0.197`), molecular COM identical
  `0.1895`. This is an NVT reference (CSVR), not NVE; it provides the
  192-atom diffusion baseline for finite-size comparison with the 1536-atom
  supercell reference (`D = 0.2249 ± 0.0163 Å²/ps`).

## Round-7 analysis implementation fix (2026-12-15)

- `in.water_nvt_2p5ns` no longer executes `unfix 2` before production; CSVR
  (300 K, 50 fs damping) remains active across equilibration and production.
  The earlier partial trajectory generated with the unfixed thermostat is
  preserved as `traj.water.nvt_2p5ns_badunfix` and is not used.
- A separate `in.water_nve_2p5ns` defines 10 ps NVT equilibration followed by
  NVE production.
- `code/analyze_reference_md.py` now:
  - uses the passed `--extra-dof` (`dof = 3N - extra_dof`);
  - inverts restricted-triclinic dump bounds to the true cell;
  - derives the time axis and VDOS sampling from dump step indices and the
    integration timestep;
  - keeps equilibration and production thermo blocks separate;
  - streams long dumps instead of loading all frames, with 100 ps chunked
    VDOS averaging and a bounded reservoir for RDF/geometry.
- Roundtrip regression tests for orthogonal and nonorthogonal cells were added
  (`code/test_physics_regressions.py`, 17/17 pass).
