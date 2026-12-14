# NVE_ENERGY_DRIFT

LAMMPS reruns of 10 ps neural NVE trajectories with the reference potentials. Drift is a linear fit of `Etot` versus physical time.

| run | system | frames | T mean | Etot mean | Etot std | drift (eV/ps) | total drift (eV) |
|---|---|---:|---:|---:|---:|---:|---:|
| quartz_ind_B_val300_10ps | quartz | 334 | 241.83 | -3134.7154 | 1.3718 | -0.46472 | -4.35190 |
| quartz_ind_C_val300_10ps | quartz | 334 | 243.97 | -3134.6636 | 1.3861 | -0.46969 | -4.84460 |
| quartz_orig_B_val300_10ps | quartz | 334 | 319.21 | -3131.3716 | 0.5804 | +0.17630 | +1.40500 |
| quartz_orig_C_val300_10ps | quartz | 334 | 300.81 | -3131.9852 | 0.4118 | +0.10984 | +0.13400 |
| water_B_val0_10ps | water | 2001 | 322.07 | -439.9040 | 16.6803 | +4.88056 | +47.82276 |
| water_B_val600_10ps | water | 2001 | 321.65 | -444.8236 | 12.7405 | +2.68068 | +38.78644 |
| water_C_val0_10ps | water | 2001 | 265.08 | -527.6091 | 24.1745 | -8.16132 | -88.19262 |
| water_C_val600_10ps | water | 2001 | 265.59 | -526.6857 | 28.2131 | -9.63494 | -81.58075 |

The NVE drift is large relative to the `6–7 eV` kinetic energy: Water loses
or gains tens of eV in 10 ps, and independent Quartz loses ~4.5 eV. NVE
conservation is therefore an unresolved limitation, especially for the
independent Quartz seed. NVT production is unaffected by this drift because
the thermostat compensates it, but NVT accuracy must not be presented as
energy conservation.
