"""RDF/VACF/VDOS and geometry on a stable window of a long rollout."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from physics.metrics import reference_vdos, rdf, velocity_autocorrelation_fft  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--stop-frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rdf-stride", type=int, default=50)
    args = parser.parse_args()
    q, v = [], []
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index=f"{args.start_frame}:{args.stop_frame}", format="extxyz")):
        q.append(atoms.positions.astype(np.float64))
        v.append(atoms.arrays["velocities"].astype(np.float64))
    q, v = np.asarray(q), np.asarray(v)
    cell = np.asarray(atoms.cell, dtype=np.float64)
    z = np.asarray(atoms.get_atomic_numbers())
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(len(z) // 3), 3)
    result = {
        "trajectory": str(args.trajectory),
        "window_frames": [args.start_frame, args.stop_frame],
        "window_ps": [args.start_frame * 5 / 1000, args.stop_frame * 5 / 1000],
        "n_frames": len(q),
        "rdf": {"rmax_A": 6.2, "pairs": {}},
        "vdos": {},
        "vacf": {},
    }
    for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
        r, g = rdf(q[::args.rdf_stride], cell, z == first, z == second,
                   r_max=6.2, bins=155)
        result["rdf"]["pairs"][name] = {"r_A": r.tolist(), "g": g.tolist()}
    for name, mask in [("H", z == 1), ("O", z == 8)]:
        f, intensity = reference_vdos(v[:, mask], 5.0)
        result["vdos"][name] = {"frequency_thz": f.tolist(), "intensity": intensity.tolist()}
    vacf = velocity_autocorrelation_fft(v)
    result["vacf"] = {"lag_fs": (np.arange(len(vacf)) * 5).tolist(),
                      "value": vacf.tolist()}
    motion = motion_partition(q, v, cell, z, masses, mol)
    result["kinetic_partition_eV"] = {k: float(np.mean(val)) for k, val in motion.items()
                                      if k.endswith("_eV")}
    result["geometry"] = {
        "bond_length_A": {"mean": float(np.mean(motion["bond_lengths_A"])),
                          "std": float(np.std(motion["bond_lengths_A"]))},
        "angle_deg": {"mean": float(np.mean(motion["angles_deg"])),
                      "std": float(np.std(motion["angles_deg"]))},
    }
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["window_ps", "n_frames", "kinetic_partition_eV", "geometry"]}, indent=2))


if __name__ == "__main__":
    main()
