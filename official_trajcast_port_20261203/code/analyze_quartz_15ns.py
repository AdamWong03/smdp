"""Temperature and species-MSD summary for long Quartz trajectories."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2 import msd_3d, unwrap_trajectory  # noqa: E402

KB_EV_PER_K = 8.617333262e-5
AMU_A2_PER_FS2_TO_EV = 103.642696


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=100)
    p.add_argument("--dt-fs", type=float, default=30.0)
    p.add_argument("--extra-dof", type=int, default=3)
    p.add_argument("--thermalization-ps", type=float, default=100.0)
    p.add_argument("--fit-intervals", default="100-1000,500-2000,1000-5000")
    args = p.parse_args()

    positions, temperatures, numbers = [], [], None
    for atoms in ase.io.iread(str(args.trajectory), index=f"::{args.stride}",
                              format="extxyz"):
        if numbers is None:
            numbers = atoms.get_atomic_numbers()
        positions.append(atoms.positions.copy())
        dof = 3 * len(atoms) - args.extra_dof
        # ASE extxyz keeps velocities in Å/fs; Atoms.get_kinetic_energy() only
        # reads momenta, so convert the velocity array explicitly.
        vel = atoms.arrays.get("velocities")
        if vel is None:
            raise ValueError("trajectory has no velocities array")
        ke_ev = 0.5 * np.sum(atoms.get_masses()[:, None] * vel ** 2) * \
            AMU_A2_PER_FS2_TO_EV
        temperatures.append(2.0 * ke_ev / (dof * KB_EV_PER_K))
    q = np.array(positions)
    cell = np.asarray(ase.io.read(str(args.trajectory), index=0, format="extxyz").cell)
    dt_ps = args.stride * args.dt_fs / 1000.0
    time_ps = np.arange(len(q)) * dt_ps
    production = time_ps >= args.thermalization_ps
    temp = np.asarray(temperatures)[production]

    result = {
        "trajectory": str(args.trajectory),
        "stride": args.stride,
        "dt_ps": dt_ps,
        "frames": int(len(q)),
        "duration_ps": float(time_ps[-1] if len(time_ps) else 0.0),
        "temperature_K": {
            "production_mean": float(temp.mean()),
            "production_std": float(temp.std()),
            "production_min": float(temp.min()),
            "production_max": float(temp.max()),
            "n": int(temp.size),
        },
        "msd": {},
    }
    for label, mask in [("Si", numbers == 14), ("O", numbers == 8),
                        ("all", np.ones(len(numbers), bool))]:
        msd = msd_3d(unwrap_trajectory(q[:, mask, :], cell))
        fits = []
        for spec in args.fit_intervals.split(","):
            start, stop = (float(x) for x in spec.split("-"))
            use = (time_ps >= start) & (time_ps <= stop)
            if use.sum() < 4:
                continue
            slope, intercept = np.polyfit(time_ps[use], msd[use], 1)
            fits.append({"start_ps": start, "stop_ps": stop,
                         "slope_A2_per_ps": float(slope),
                         "D_A2_per_ps": float(slope / 6.0),
                         "msd_end_A2": float(msd[use][-1])})
        lags = [100.0, 500.0, 1000.0, 2000.0, 5000.0]
        plateau = {}
        for lag in lags:
            idx = int(round(lag / dt_ps))
            if 0 <= idx < len(msd):
                plateau[f"{lag:g}_ps"] = float(msd[idx])
        result["msd"][label] = {"fits": fits, "msd_at": plateau}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
