# COM_COUPLING_SUMMARY

Existing original-protocol trajectories. `T_total` uses the official total-KE definition; `T_internal` subtracts K_COM. RDF peak is the first Si–O peak for Quartz and O–O peak for Water; `vdos_last` is the internal-velocity VDOS overlap with the first 100 ps window.

| run | ps | T total | T internal | K_COM mean | K_COM max | K_COM frac max | V_COM max | RDF peak first→last | RDF RMSE | VDOS H/O |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| origA300 | 759 | 298.7 | 266.9 | 0.662 | 1.844 | 0.30 | 0.0033 | 25.9→26.9 | 0.216 | — |
| origA600 | 795 | 297.4 | 263.6 | 0.704 | 1.869 | 0.28 | 0.0033 | 25.5→26.5 | 0.161 | — |
| quartz_independent_A_val0_1ns | 999 | 299.1 | 229.2 | 1.456 | 3.203 | 0.47 | 0.0044 | 25.4→28.8 | 0.435 | 0.937/0.940 |
| quartz_independent_B_val0_1ns | 999 | 298.7 | 217.4 | 1.693 | 3.450 | 0.49 | 0.0045 | 26.1→28.1 | 0.260 | 0.905/0.926 |
| quartz_independent_B_val300_15ns | 15000 | 300.3 | 174.3 | 2.622 | 3.842 | 0.56 | 0.0048 | 26.9→30.5 | 0.478 | — |
| quartz_independent_C_val0_1ns | 999 | 298.7 | 218.9 | 1.660 | 3.608 | 0.53 | 0.0046 | 25.7→30.1 | 0.565 | 0.912/0.927 |
| quartz_v2_A_val0_1ns | 636 | 298.0 | 298.0 | 0.000 | 0.000 | 0.00 | 0.0000 | 25.3→25.6 | 0.085 | 0.977/0.983 |
| quartz_v2_B_val0_15ns | 15000 | 301.0 | 301.0 | 0.000 | 0.000 | 0.00 | 0.0000 | 25.3→25.9 | 0.135 | — |
| quartz_v2_B_val0_1ns | 999 | 300.9 | 300.9 | 0.000 | 0.000 | 0.00 | 0.0000 | 26.7→25.1 | 0.230 | 0.947/0.948 |
| quartz_v2_C_val0_1ns | 999 | 299.7 | 299.7 | 0.000 | 0.000 | 0.00 | 0.0000 | 25.7→26.3 | 0.113 | 0.978/0.982 |
| quartz_v2_C_val300_15ns | 15000 | 300.9 | 300.9 | 0.000 | 0.000 | 0.00 | 0.0000 | 25.5→26.2 | 0.221 | — |
| water_B_500ps_val0 | 500 | 298.4 | 298.4 | 0.000 | 0.000 | 0.00 | 0.0000 | 3.2→3.1 | 0.078 | 0.989/0.990 |
| water_C_500ps_val0 | 500 | 298.3 | 270.0 | 0.695 | 1.936 | 0.24 | 0.0057 | 3.1→4.3 | 0.260 | 0.878/0.912 |
