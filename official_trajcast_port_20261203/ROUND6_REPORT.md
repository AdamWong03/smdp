# DSRT-C v2 Round 6 report

Date: 2026-12-14. Start: `70da1bd334053e26d4fb2bc99f09cf8bb5e0a752`.
No architecture, loss, checkpoint or training changes.

## 1. Executive summary

- The apparent long-time failures of independent Quartz B/C and Water C
  VAL0 are caused by a **CSVR–COM feedback**, not by the network's local
  propagation. A tiny total linear momentum is rescaled by the thermostat
  every step; the thermostat computes temperature from the **total** kinetic
  energy, so a growing `K_COM` cools the internal modes. The resulting
  internal temperature drop over-structures the RDF.
- Stage-by-stage audit: the DSRT model conserves the input total linear
  momentum to `~1e-7` through proposal, refinement, normalized target,
  adapter decode and Forecast write. NVE preserves an injected COM exactly;
  NVT amplifies or damps it depending on the internal kinetic level.
- Unified protocol: remove linear momentum **every step** with the official
  `ZeroMomentum` module, after the thermostat. Angular removal stays at the
  original Water cadence (every 100 steps); Quartz has none. With this
  protocol `K_COM=0`, `T_internal=T_total`, and the internal temperature is
  the thermostat target.
- **Quartz correction:** under the unified protocol, independent B/C RDF
  degradation largely disappears (independent B VAL300 Si–O RMSE
  `0.379→0.100`; VAL600 `0.374→0.077`). All 12 original/independent A/B/C
  runs are structurally stable. B is consistently better than A on both
  seeds (Si–O RMSE `0.068–0.100` vs `0.122–0.228`). C is much better than A
  on the original seed (`0.041–0.046` vs `0.21–0.23`) but not on the
  independent seed (`0.127–0.131` vs `0.122–0.128`). There is **no consistent
  B > C or C > A structural advantage across seeds**.
- **Water correction:** the old C VAL0 failure is retracted. With COM removed,
  C VAL0 is stable and reference-like (`T_int 297.4 K`, O–O RDF `0.0144`,
  block D `0.2015 Å²/ps`), essentially tied with B. However, C VAL600 still
  fails: the first H exchange is at **309.5 ps** (10 H reassigned), followed
  by a T spike to `451 K` and O–O peak collapse around 400 ps, with block D
  `0.345 Å²/ps`. B VAL600 is stable (`T 299.6 K`, O–O RDF `0.0187`, block D
  `0.2015 Å²/ps`, no H exchange). B retains a real state-dependent advantage
  on VAL600, but not the previously claimed universal stability advantage.
- Protocol audit: all eight formal Water B traces used **stored** initial
  velocities, not Gaussian draws; the reused VAL0/seed42 trace actually
  started from **frame 269**, not frame 0. The Round-5 “Gaussian, VAL0/42”
  description is corrected. The matrix is therefore not fully matched; the
  mismatch is reported and a matched 0.5 ns check is used.

## 2. COM / temperature decomposition

```text
P = Σ m_i v_i,  V_COM = P/M
K_total = 0.5 · 103.6427 · Σ m_i |v_i|²
K_COM   = 0.5 · 103.6427 · M |V_COM|²
K_int   = K_total − K_COM
T_total = 2 K_total / ((3N − N_extra) k_B)
T_int   = 2 K_int   / ((3N − N_extra) k_B)
```

The official TrajCast `Temperature` uses the total kinetic energy and
`3N − N_extra` DOF, and the CSVR thermostat rescales **all** velocities by one
scalar. With nonzero `P`, `K_int = K_target − K_COM`, so the internal modes are
cooled by the COM kinetic energy. The same scalar multiplies `P` each step.
This is the feedback identified by the audit.

### Water C VAL0: time order

| time (ps) | K_COM (eV) | T_total (K) | T_int (K) | O–O peak g | VDOS H overlap |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 | 298.8 | 298.8 | 3.12 | 1.000 |
| 100 | 0.003 | 296.2 | 296.1 | 3.15 | 0.988 |
| 200 | 0.938 | 298.7 | 260.6 | 3.94 | 0.933 |
| 300 | 1.175 | 299.6 | 251.8 | 4.26 | 0.889 |
| 400 | 1.354 | 298.4 | 243.3 | 4.26 | 0.878 |

COM growth precedes the internal cooling and RDF/VDOS distortion. The old
“C fails at ~250 ps” observation is a consequence of this chain. The
independent B 15 ns trajectory under the original protocol reaches
`T_int = 174.3 K` with `K_COM = 2.62 eV` (56% of total KE), the strongest
example of the same mechanism.

### Quartz: independent vs original B

| run | T_total (K) | T_int (K) | K_COM mean (eV) | Si–O peak first→last |
|---|---:|---:|---:|---:|
| original B VAL0 | 300.9 | 300.9 | 0.000 | 26.7→25.1 |
| independent B VAL0 | 298.7 | 217.4 | 1.693 | 26.1→28.1 |
| independent A VAL0 | 299.1 | 229.2 | 1.456 | 25.4→28.8 |
| independent C VAL0 | 298.7 | 218.9 | 1.660 | 25.7→30.1 |
| independent B VAL300 15 ns | 300.3 | 174.3 | 2.622 | 26.9→30.5 |

Window-resolved synchronization for independent B VAL0:

| window (ps) | T_int (K) | K_COM (eV) | Si–O peak g | VDOS O overlap |
|---:|---:|---:|---:|---:|
| 0–100 | 301.5 | 0.000 | 26.1 | 0.998 |
| 100–200 | 297.2 | 0.000 | 26.2 | 0.983 |
| 200–300 | 296.6 | 0.018 | 26.5 | 0.971 |
| 300–400 | 209.0 | 1.799 | 27.7 | 0.961 |
| 400–500 | 167.6 | 2.787 | 29.6 | 0.925 |
| 500–600 | 168.2 | 2.673 | 30.7 | 0.936 |

## 3. Full-chain momentum audit

`MOMENTUM_AUDIT_V2.md` records, for all six Quartz checkpoints,
`P` at input, proposal, final, decoded target, after CSVR, after momentum
handling and written state. Representative values:

| stage | original B | independent B |
|---|---:|---:|
| input | 3.245e-2 | 3.245e-2 |
| proposal | 3.245e-2 | 3.245e-2 |
| final | 3.245e-2 | 3.245e-2 |
| decoded | 3.245e-2 | 3.245e-2 |
| after CSVR | 3.289e-2 | 3.289e-2 |
| written | 3.289e-2 | 3.289e-2 |

(with an injected COM speed of `1e-5 Å/fs`). The model and adapter conserve
`P` to float32 precision; only the CSVR scalar changes it. Centering
residuals are `~1e-7` (float32) and `~8e-8` (float64); the float32/float64
center difference is `~6e-11 Å/fs`.

Short NVE/NVT drift (200 steps, 30 fs):

| checkpoint | NVE final P | NVT final P (inject 1e-5) | NVT final P (inject 0) |
|---|---:|---:|---:|
| original B | 3.245e-2 | 2.889e-2 | 2.7e-5 |
| independent B | 3.245e-2 | 4.471e-2 | 3.9e-5 |
| original C | 3.245e-2 | 3.300e-2 | 2.3e-5 |
| independent C | 3.245e-2 | 4.359e-2 | 1.8e-5 |

NVE preserves the injected momentum exactly; NVT amplifies it for the
independent models and damps it for original B. This is the multi-step
thermostat feedback, not a single-step numerical leak.

## 4. Unified protocol and controlled runs

Protocol: official `ZeroMomentum` linear removal every step, after the
thermostat; Water angular removal every 100 steps through a mixed module;
Quartz no angular removal. No parameter search. `COM_PROTOCOL_V2.md` gives
the mathematical equivalence with an internal-velocity thermostat.

### Quartz 1 ns, matched

`ROUND6_QUARTZ_TABLE.md` contains the full table. All runs have
`K_COM=0`, `T_int=T_total` and structural metrics within the stable range.

| model | VAL | T (K) | RDF Si–O / O–O / Si–Si | rotation | S_Si | internal MSD (Å²) |
|---|---:|---:|---|---:|---:|---:|
| orig A | 300 | 297.5 | 0.228/0.032/0.153 | 6.5° | 0.267 | 0.030 |
| orig A | 600 | 297.9 | 0.210/0.032/0.151 | 5.9° | 0.268 | 0.033 |
| orig B | 300 | 300.4 | 0.070/0.016/0.033 | 12.2° | 0.267 | 0.088 |
| orig B | 600 | 301.8 | 0.068/0.019/0.031 | 8.6° | 0.273 | 0.082 |
| orig C | 300 | 301.4 | 0.041/0.023/0.010 | 11.2° | 0.267 | 0.066 |
| orig C | 600 | 300.4 | 0.046/0.016/0.046 | 9.6° | 0.273 | 0.105 |
| ind A | 300 | 298.8 | 0.128/0.020/0.027 | 11.3° | 0.267 | 0.120 |
| ind A | 600 | 298.0 | 0.122/0.019/0.069 | 8.7° | 0.273 | 0.087 |
| ind B | 300 | 297.1 | 0.100/0.052/0.134 | 12.9° | 0.267 | 0.158 |
| ind B | 600 | 297.0 | 0.077/0.031/0.046 | 11.0° | 0.270 | 0.186 |
| ind C | 300 | 298.6 | 0.127/0.068/0.195 | 13.9° | 0.267 | 0.162 |
| ind C | 600 | 298.3 | 0.131/0.064/0.205 | 11.7° | 0.266 | 0.182 |

Conclusions:

- The independent B/C RDF degradation is **largely protocol-induced**:
  independent B Si–O RMSE falls from `0.379/0.374` to `0.100/0.077`.
- A is genuinely structurally worse than B on both seeds
  (`0.122–0.228` vs `0.068–0.100` Si–O). C is better than A on the original
  seed (`0.041–0.046`) but not on the independent seed (`0.127–0.131` vs
  A `0.122–0.128`).
- B vs C is **not consistent**: C is better on the original seed
  (`0.041–0.046` vs `0.068–0.070`), B is better on the independent seed
  (`0.077–0.100` vs `0.127–0.131`). No stable B > C structural advantage.
- All 12 runs are structurally stable (rotation `<15°`, S_Si `≥0.266`,
  persistence 1.0).

### Water 0.5 ns, matched

`ROUND6_WATER_TABLE.md` contains the full table.

| model | VAL | T_int (K) | RDF O–O / O–H / H–H | D 50–400 (Å²/ps) | block D | internal KE (eV) |
|---|---:|---:|---|---:|---:|---:|
| A | 0 | 301.0 | 0.0933/0.0539/0.0491 | 0.071 | 0.072 ± 0.008 | 2.960 |
| B | 0 | 299.3 | 0.0151/0.0095/0.0101 | 0.200 | 0.178 ± 0.016 | 2.490 |
| C | 0 | 297.4 | 0.0144/0.0094/0.0086 | 0.184 | 0.202 ± 0.031 | 2.437 |
| A | 600 | 301.2 | 0.0890/0.0523/0.0453 | 0.081 | 0.078 ± 0.020 | 2.931 |
| B | 600 | 299.6 | 0.0187/0.0117/0.0124 | 0.197 | 0.202 ± 0.012 | 2.443 |
| C | 600 | 305.7 | 0.0690/0.0429/0.0559 | 0.593 | 0.345 ± 0.225 | 2.342 |

- The old C VAL0 runaway is **retracted**: with COM removed, C VAL0 is
  stable and essentially tied with B (slightly better RDF, slightly higher
  D).
- C VAL600 still fails: first H exchange at **309.5 ps** (10 H, max assigned
  O–H `10.57 Å`), followed by a T spike to `451 K` and O–O peak collapse
  around 400 ps, with `K_COM=0`. This is a genuine state-dependent C
  failure, not a COM artifact.
- A is stable on both states but physically wrong: block D `0.072–0.078`,
  internal KE `2.93–2.96 eV`, RDF `0.089–0.093`. The COM fix does not repair
  A's transport/partition error.
- B is the only model stable and reference-like on both states. Its VAL600
  RDF is slightly worse than VAL0 but still acceptable.
- Full-trajectory VDOS overlap with source MD: B `0.988–0.990 / 0.991–0.993`
  (H/O), C VAL0 `0.991/0.993`, C VAL600 `0.959/0.936`, A `0.922–0.926 /
  0.955`. B is the most consistently reference-like spectrum.
- Therefore B retains a real VAL600 advantage and the best overall Water
  transport/spectrum; the previous universal “C fails / B stable” claim is
  replaced by a state-specific one.

## 5. Formal Water protocol audit

`WATER_PROTOCOL_AUDIT_V3.md` reads the eight protocol JSONs directly.

- All eight B traces used `init_velocities=false`, i.e. **stored** velocities
  from the official VAL frame, not Gaussian draws. Initial temperatures are
  `289.1–318.3 K` depending on the frame.
- The reused VAL0/seed42 trace records `initial_frame=269`, but its first
  stored configuration matches neither official VAL frame 269 (MIC RMSD
  `4.10 Å`) nor frame 0 (`1.75 Å`); 269 is a **partial/resume index**, not an
  official VAL index. Its duration is `2498.7 ps` (partial+resume). The new
  frame-0 trace is the unambiguous replacement.
- The reused VAL600/seed43 trace is stored-velocity, not Gaussian.
- The Round-5 text claiming “seed-dependent Gaussian initial velocities” and
  “VAL0/seed42 frame 0” is corrected. The matrix is **not fully matched** at
  VAL0: `B_val0_s42` is actually a VAL269 trajectory.
- A matched 2.5 ns B VAL0/seed42 frame-0 run now exists. Its clean-state
  metrics are essentially identical to the old VAL269 trace:
  block D `0.1846` vs `0.1883 Å²/ps`, O–O RDF `0.0133` vs `0.0134`,
  T `300.58` vs `300.55 K`, no H event. The old trace is retained as an
  extra VAL269 realization; the matched matrix uses the new frame-0 trace.
- Failure statistics: 1/8 traces, 20.0 ns exposure, first event at
  1803.48 ps, event rate `0.050 ns⁻¹`. The Wilson 95% interval for 1/8 is
  `0.022–0.471` per trace; the exact Poisson 95% interval for 1 event in
  20 ns is `0.0013–0.18 ns⁻¹`. Normal-state and full-trajectory Water
  statistics are reported separately in `WATER_FORMAL_MATRIX.md`.

## 6. Reference MD

`REFERENCE_MD_POTENTIAL.md` documents the official potentials:

- Quartz: BKS with truncated Coulomb, 162 atoms, 1 fs LAMMPS MD, NpT
  Berendsen 10 ps + NVT Nosé–Hoover 50 ps, NVE production 100 ps, 300 K.
- Water: flexible SPC (SPC/Fw family), 64 molecules, 12.4172 Å, 300 K,
  LAMMPS NVE production, 5 fs labels.

The potentials and conditions are documented, so a matched long reference MD
is possible; this round did not run a new one. The official snapshots and
published source curves remain the primary reference. Historical
self-generated SPC/Fw data is not a matched reference (temperature and angle
confounds).

## 7. Regression tests

`PHYSICS_REGRESSION_TESTS.md`: 9 known-answer tests, all pass, covering rigid
translation invariance of RDF/S/internal MSD, PBC wrapping invariance of
tetrahedral rotation, global-velocity invariance of internal temperature,
known crystal distortion detection, diffusion units, and orthogonal/
non-orthogonal cells.

## 8. What stands and what does not

Supported:

- DSRT-C v2 B/C improve endpoint accuracy over v1 and the A continuation,
  replicated on an independent Quartz seed.
- B improves long-time structural accuracy over A on Quartz under the
  unified protocol (Si–O RMSE `0.068–0.100` vs `0.122–0.228`). C improves
  over A on the original seed but not on the independent seed; the C > A
  gain is not robust.
- B Water is stable on 7/8 formal 2.5 ns traces, with reference-like
  transport/VDOS/RDF on clean traces, and one seed-dependent O–H event.
- The COM-thermostat feedback is a protocol artifact, not a network
  component; the official `ZeroMomentum` every step fixes it.

Retracted or not supported:

- “Independent B/C RDF degradation is a model defect.” It is mostly the COM
  feedback; corrected RDF is much closer to the original seed.
- “Water C fails at 250 ps because of Future vs Current conditioning.” The
  VAL0 failure is a COM artifact; corrected C VAL0 is stable. The remaining
  C VAL600 failure is state-specific and occurs at ~400 ps.
- “B is uniquely long-time stable on Quartz.” All A/B/C corrected 1 ns runs
  are stable; A's problem is structural accuracy, not stability.
- “B > C stable advantage.” No consistent advantage across seeds/states.
- “The eight Water traces use Gaussian initial velocities / VAL0 frame 0.”
  They use stored velocities; the reused VAL0 trace starts at frame 269.
- “The old Quartz rotation/structure-factor tables.” Superseded by
  `QUARTZ_ANALYSIS_CORRECTION_V2.md`.

## 9. Decision

- Keep B as the Water candidate on the strength of the 2.5 ns matrix and
  VAL600 robustness, but report the VAL600/seed43 event and the protocol
  mismatch.
- Keep B/C as the accuracy candidates on Quartz; do not claim a stability
  separation. The choice between B and C is endpoint/seed-dependent, not a
  robust structural advantage. B's Quartz endpoint is marginally better
  (`2.0165e-3/1.3032e-4` vs `2.0268e-3/1.3111e-4` original; independent
  `2.0081e-3/1.3038e-4` vs `2.0101e-3/1.3094e-4`), while C's Water endpoint
  is slightly better. B is selected as the combined candidate because it is
  stable and reference-like on both Water states, not because it dominates C
  on every metric.
- Adopt the unified COM protocol for all future simulations and for paper
  comparisons; do not mix original-protocol and corrected-protocol numbers.
- No new training, loss or architecture changes this round.
