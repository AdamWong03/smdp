# Round-15 P0 corrected trajectory consistency

The historical Round-12 script divided the 3D-averaged VACF by 3 again in the running Green-Kubo integral, under-reporting D_GK by 3x. The corrected script keeps the single /3 in `autocorr_vec` and removes only the two integration factors; the independent COM-MSD path is unchanged.

| system | old D_GK step | corrected D_GK step | ratio | D_MSD old | D_MSD corrected |
|---|---:|---:|---:|---:|---:|
| seed1_B | 0.059334 | 0.178001 | 3.000000 | 0.177484 | 0.177484 |
| seed2_B | 0.036284 | 0.108851 | 3.000000 | 0.105313 | 0.105313 |
| seed3_B | 0.026738 | 0.080214 | 3.000000 | 0.083485 | 0.083485 |
| official | 0.064119 | 0.192356 | 3.000000 | 0.186571 | 0.186571 |
| reference_MD_192 | 0.065734 | 0.197203 | 3.000000 | 0.203342 | 0.203342 |

## Sampling-interval control

The stored-velocity 0.1 ps GK integral is aliased; on the same 20-500 ps window the 5 fs raw-frame stored-velocity estimate is much closer to the corrected step-velocity and MSD diffusivities:

| system | D_GK stored 5 fs | D_GK stored 0.1 ps | ratio 5fs/0.1ps | D_MSD 10-90 ps |
|---|---:|---:|---:|---:|
| seed1_B | 0.177950 | 0.381778 | 0.4661 | 0.177484 |
| seed2_B | 0.108863 | 0.290974 | 0.3741 | 0.105313 |
| seed3_B | 0.080269 | 0.269958 | 0.2973 | 0.083485 |
| official | 0.192289 | 0.377274 | 0.5097 | 0.186571 |

Both velocity estimates are derived from the same trajectory and are not independent evidence. The corrected step-velocity Green-Kubo plateau and the independent COM-MSD fit agree to within sampling uncertainty, while 0.1 ps stored velocities overestimate D due to fast-force/velocity aliasing. Corrected figures: `p0_corrected_diffusivity_bars.png`, `p0_sampling_interval_control.png`. Old Round-12 artifacts remain unchanged.
