# NVE_ENERGY_DRIFT

LAMMPS reruns of 10 ps neural NVE trajectories with the reference potentials.
Water is converted from kcal/mol to eV; Quartz is already eV. Drift is a
linear fit of `Etot` versus physical time; the time axis uses the actual
neural trajectory frame step (5 fs Water, 30 fs Quartz).

LAMMPS reruns of 10 ps neural NVE trajectories with the reference potentials. Drift is a linear fit of `Etot` versus physical time.

| run | system | frames | T mean | Etot mean | Etot std | drift (eV/ps) | drift/atom (eV/ps) | total drift (eV) | total/atom (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| quartz_ind_B_val300_10ps | quartz | 334 | 241.83 | -3134.7154 | 1.3718 | -0.46472 | -0.002869 | -4.35190 | -0.026864 |
| quartz_ind_C_val300_10ps | quartz | 334 | 243.97 | -3134.6636 | 1.3861 | -0.46969 | -0.002899 | -4.84460 | -0.029905 |
| quartz_orig_B_val300_10ps | quartz | 334 | 319.21 | -3131.3716 | 0.5804 | +0.17630 | +0.001088 | +1.40500 | +0.008673 |
| quartz_orig_C_val300_10ps | quartz | 334 | 300.81 | -3131.9852 | 0.4118 | +0.10984 | +0.000678 | +0.13400 | +0.000827 |
| water_B_val0_10ps | water | 2001 | 322.07 | -19.0760 | 0.7233 | +0.21164 | +0.001102 | +2.07379 | +0.010801 |
| water_B_val600_10ps | water | 2001 | 321.65 | -19.2894 | 0.5525 | +0.11625 | +0.000605 | +1.68194 | +0.008760 |
| water_C_val0_10ps | water | 2001 | 265.08 | -22.8793 | 1.0483 | -0.35391 | -0.001843 | -3.82439 | -0.019919 |
| water_C_val600_10ps | water | 2001 | 265.59 | -22.8393 | 1.2234 | -0.41781 | -0.002176 | -3.53768 | -0.018425 |

## Interpretation

- Original Quartz B/C drift `+0.18/+0.11 eV/ps` (`+0.0087/+0.0008 eV/atom`
  over 10 ps); independent Quartz B/C drift `-0.46/-0.47 eV/ps`
  (`-0.027/-0.030 eV/atom`). Independent Quartz also runs cold (`~242 K`).
- Water B drifts `+0.21/+0.12 eV/ps` (`+0.011/+0.009 eV/atom` over 10 ps);
  Water C drifts `-0.35/-0.42 eV/ps` (`-0.020/-0.018 eV/atom`). Relative to
  the `~7.3 eV` kinetic energy, this is a 20–50% energy error over 10 ps.
- NVE conservation remains an unresolved limitation. NVT distributions can
  match the reference while NVE drift is large; the two are reported
  separately. These NVE diagnostics use the candidate reference potentials,
  not a fully matched Quartz truncation.
