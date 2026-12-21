# ROUND11_THERMOSTAT_SENSITIVITY

Status: **NOT EXECUTED / budget-deferred** (confirmed at post-completion sync 2026-12-21 ~21:45 CST).

Round-11 P2 thermostat sensitivity was explicitly lower priority than P0 (third independent training seed, matched Official TrajCast comparison, frozen mechanism diagnostics/short rollouts, supercell cutoff/normalization controls, matched D/E training) and optional if GPU/time permitted. During Round-11 execution all available GPU capacity and background slots were committed to those higher-priority long-running jobs and shared-GPU contention (third-seed base training, D/E 50k trainings, matched Official 500 ps VAL0/VAL600, frozen short rollouts, and remaining supercell/analysis work); after those jobs completed, all shared GPUs remained occupied by other users' processes (free memory 1.6–47.6 GiB, utilization 35–100% at 2026-12-21 21:42 CST). No tdamp=50 fs vs 100 fs matched short run or two-seed thermostat sensitivity simulation was launched. **No thermostat-sensitivity conclusion is claimed, and this file must not be cited as completed evidence.**

## What would be needed to complete P2 (not started)

- Existing frozen Water B/C checkpoints for two training seeds (`runs/dsrt_c_v2_water_{B,C}_50k/best.pt`, `runs/dsrt_independent_water_{B,C}_50k/best.pt`).
- One pre-fixed initial state (e.g., official VAL frame 0 with stored velocities), formal protocol otherwise unchanged: 5 fs, CSVR target 300 K, linear momentum every step, angular every 100 steps, `extra_dof=6`.
- Compare formal coupling `tdamp = 50 fs` with one matched alternate coupling (e.g., `tdamp = 100 fs`), 100–200 ps, same checkpoint/initial state; retain all runs, no tuning/selection.
- Metrics: temperature, KE partitioning (translation/rotation/internal/total), velocity correlations, diffusion estimates only where sufficiently sampled (short windows cannot be treated as formal 100 ps block-D equivalents), and topology stability. No thermostat type change, no NVE production scale-up.
- The existing `ROUND6`/`ROUND9` formal `tdamp=50 fs` runs already exist; a matched 100 fs short set would be new minimal work, but it was not launched within Round-11 budget/time.

## Review of existing NVE energy-drift diagnostics (carried audit, not re-run in Round 11)

Existing `NVE_ENERGY_DRIFT.md` / `NVE_ENERGY_DRIFT.json` report 10 ps neural NVE reruns evaluated with LAMMPS candidate reference potentials (Water corrected flexible SPC with PPPM/cutoff; Quartz candidate BKS buck/coul/long+PPPM). Important caveats from the existing audit remain in force:
- These potentials are **candidate reference potentials**, not an exact matched official truncated-Coulomb/training potential for Quartz; therefore the energy drift is not strictly the energy error relative to the true training potential, especially for Quartz.
- Existing Water/Quartz NVE drift is large and model/seed dependent: e.g., Water B drift `+0.212/+0.116 eV/ps` and Water C `−0.354/−0.418 eV/ps` over 10 ps (~20–50% of ~7.3 eV kinetic energy in total drift terms); Quartz original B/C `+0.176/+0.110 eV/ps` vs independent B/C `−0.465/−0.470 eV/ps`, with independent Quartz running cold (~242 K vs official B ~319 K / C ~301 K).
- NVT distributions can look reference-like while NVE energy conservation remains poor; these two statements are separate. The Round-11 thermostat sensitivity question is therefore about NVT coupling sensitivity, not a claim that NVE conservation is solved.
- No new NVE training/production was run in Round 11 (prohibited large NVE production; not needed for P0).

## Deliverable status

`results/round11/thermostat/` contains this status marker/README; no simulated thermostat arm is present. This item is classified as **budget-deferred** in `ROUND11_FINAL_REPORT.md` and `ROUND11_PAPER_EVIDENCE_MATRIX.md`.
