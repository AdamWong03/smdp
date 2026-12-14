# COM_PROTOCOL_V2

Round-6 unified center-of-mass (COM) and temperature protocol.

## Decomposition and units

For masses `m_i`, velocities `v_i` and total mass `M = Σ m_i`:

```text
P        = Σ m_i v_i
V_COM    = P / M
K_total  = 0.5 * 103.6427 * Σ m_i |v_i|^2        [eV]
K_COM    = 0.5 * 103.6427 * M |V_COM|^2          [eV]
K_int    = K_total - K_COM
T_total  = 2 K_total / ((3N - N_extra) k_B)      [K]
T_int    = 2 K_int   / ((3N - N_extra) k_B)      [K]
```

`103.6427` converts amu·Å²/fs² to eV; `k_B = 8.617333262e-5 eV/K`.
The official TrajCast `Temperature` uses exactly `3N - N_extra` with
`N_extra=3` for Quartz and `6` for Water, and computes T from the **total**
kinetic energy.

## Why the original protocol couples COM motion to temperature

The official `CSVRThermostat.forward` computes `e_kin` from all velocities and
rescales **all** velocities by one scalar `alpha`. The `ZeroMomentum` module is
applied after the thermostat. If the state has nonzero `P`:

1. `K_total = K_int + K_COM` includes the COM kinetic energy.
2. The thermostat targets `K_target = 0.5 (3N-N_extra) k_B T`.
3. At stationarity it drives `K_int ≈ K_target - K_COM`, i.e. it **cools the
   internal modes by K_COM**.
4. The same scalar rescaling multiplies `P` by `alpha` every step. If the
   model's internal kinetic level is below target, `alpha > 1` on average and
   `P` is amplified; if above target, `P` is damped.

This is a feedback between a tiny COM residual and the thermostat, not a
failure of the DSRT interface. The DSRT model itself conserves the input `P`
to float32 precision (see `MOMENTUM_AUDIT_V2.md`).

## Standard protocol

For closed periodic systems with zero total linear momentum:

- apply the official `ZeroMomentum` linear removal **every step**, after the
  thermostat;
- keep the official thermostat, but it now sees `K_total = K_int` because the
  previous step ended with `P = 0`;
- use `3N - N_extra` DOF consistently;
- for Water, retain angular removal every 100 steps through a mixed module;
  for Quartz, no angular removal (matching the original system protocol);
- do not rescale or remove a deliberately nonzero initial COM velocity; if a
  nonzero COM is desired, preserve it and compute `T_int` separately.

This is a simulation-protocol correction, not a new network component.

## Equivalent internal-velocity thermostat

An internal-only thermostat that (i) subtracts `V_COM`, (ii) computes `e_kin`
from the internal velocities, (iii) rescales only the internal velocities, and
(iv) re-adds the original COM velocity is mathematically equivalent to
linear-momentum removal every step when the initial `P=0`. We use the official
`ZeroMomentum` implementation as the reference and verify the equivalence on
short controlled runs.

## Controlled comparison

1. **Original**: thermostat on total KE, no linear removal.
2. **Linear-only**: official linear removal every step, angular schedule
   unchanged.
3. **Internal thermostat**: subtract COM before the CSVR rescale, rescale
   internal velocities, restore the (zero) COM.

All three use the same initial state, velocities, thermostat seed, timestep,
damping and DOF. No parameter search is performed.

## Round-7 clarification: Water DOF

The official TrajCast Water reference uses `3N−3` DOF and no angular
momentum constraint. The neural Water protocol retains angular removal every
100 steps for historical comparability and therefore uses `3N−6` in the
thermostat. This `~1%` DOF difference is a protocol variant, not a
temperature-unit error. The Reference-MD comparison reports its own
`3N−3` temperature; neural tables state `3N−6`. Quartz uses `3N−3` in both.
