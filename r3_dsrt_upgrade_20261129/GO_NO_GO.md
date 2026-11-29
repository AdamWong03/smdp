# GO / NO-GO

## Decision

**NO-GO for the dynamic relation-conditioned DSRT candidate as a physically
viable water propagator.** Stop at the 25,000-update development stage.

The static control also fails the physical screen. Both checkpoints are
preserved; neither advances to 50k, 2.5 ns, or Quartz.

## Why

1. **Endpoint benefit is real.** Dynamic final val position/velocity MAE
   0.000225 Å / 8.17×10⁻⁵ Å/fs versus control 0.000304 / 1.06×10⁻⁴ and
   original R3 ~0.000454 / 1.65×10⁻⁴. The dynamic model is the best one-step
   predictor in this comparison.
2. **Control physical screen fails.** 20 ps NVE: translation ~1.0 eV,
   rotation ~0.9 eV, internal ~7.3 eV vs reference 2.2/2.2/2.3; total energy
   +2.7/+3.2 eV; RDF/VDOS collapse. 100 ps NVT: translation/rotation ~0.04/
   0.15 eV, internal ~7.4 eV; RDF/VDOS collapse.
3. **Dynamic NVE fails numerically.** Both starts explode before 20 ps:
   f0 at 5.48 ps with pre-thermostat T ≈1.23×10¹⁷ K; f20000 at 4.73 ps with
   T ≈1.29×10⁶ K. Before the blow-up the partition is closer to reference
   (translation ~3.2, rotation ~2.9, internal ~3.8) and RDF/VDOS improve, but
   the total-energy change reaches +15 eV in ~5 ps. A model that cannot
   complete raw NVE cannot pass the physical gate.
4. **No valid Dynamic NVT/long run exists.** Running a thermostat on a model
   that already explodes in NVE would not establish a credible propagator.

## Operational criteria

| criterion | status |
|---|---|
| ≥50% reduction in aggregate relative kinetic-partition error | not established; partial-window dynamic improvement is ~44–47% but the run explodes |
| recovery of translation/rotation without internal overheating | partial in the first ~5 ps, then catastrophic |
| no worse absolute NVE energy drift | **failed** (+15 eV in ~5 ps) |
| no substantial RDF/VDOS deterioration | pre-failure improved, but the run is invalid |
| no numerical failure | **failed** |

The thresholds were screening decisions, not publication-quality claims.

## What is preserved

- Original R3-Opt water checkpoint and all historical evidence.
- Mass-weighted Quartz `best.pt` as the strongest current Quartz candidate.
- Static control and dynamic 25k checkpoints, histories, logs, benchmark,
  NVE/NVT screens, and failed dynamic trajectories.
- Exact static-equivalence tests and source/data manifests.

## Next decision

The evidence points to **NVE stability/energy behavior** as the limiting
property, not the endpoint readout or the local relation kernel alone. Do not
start another architecture family in this round. A future round should test
whether the dynamic relation correction can be constrained to preserve the
reference energy/partition during autonomous rollout before any larger
training or Quartz work.

No new method is claimed. The dynamic relation module has a measured endpoint
benefit but no demonstrated physical benefit.
