"""Export sampled neural trajectory frames as a LAMMPS custom dump for rerun."""

import argparse
from pathlib import Path

import ase.io
import numpy as np

TYPE_WATER = {8: 1, 1: 2}
TYPE_QUARTZ = {14: 1, 8: 2}


def write_lammps_frame(out, step, cell, types, q, v=None):
    """Write one restricted-triclinic LAMMPS custom-dump frame."""
    cell = np.asarray(cell, dtype=float)
    a, b, c = cell[0], cell[1], cell[2]
    lx, xy, ly, xz, yz, lz = a[0], b[0], b[1], c[0], c[1], c[2]
    types = np.asarray(types, dtype=int)
    q = np.asarray(q, dtype=float)
    if v is None:
        v = np.zeros_like(q)
    v = np.asarray(v, dtype=float)
    out.write("ITEM: TIMESTEP\n")
    out.write(f"{int(step)}\n")
    out.write("ITEM: NUMBER OF ATOMS\n")
    out.write(f"{len(types)}\n")
    xlo_b = min(0.0, xy, xz, xy + xz)
    xhi_b = lx + max(0.0, xy, xz, xy + xz)
    ylo_b = min(0.0, yz)
    yhi_b = ly + max(0.0, yz)
    out.write("ITEM: BOX BOUNDS xy xz yz pp pp pp\n")
    out.write(f"{xlo_b:.10f} {xhi_b:.10f} {xy:.10f}\n")
    out.write(f"{ylo_b:.10f} {yhi_b:.10f} {xz:.10f}\n")
    out.write(f"0.0 {lz:.10f} {yz:.10f}\n")
    out.write("ITEM: ATOMS id type x y z vx vy vz\n")
    for j in range(len(types)):
        vv = v[j]
        out.write(f"{j+1} {types[j]} {q[j,0]:.10f} {q[j,1]:.10f} "
                  f"{q[j,2]:.10f} {vv[0]:.10f} {vv[1]:.10f} {vv[2]:.10f}\n")


def export_trajectory(trajectory, output, system, stride=100, max_frames=0):
    type_map = TYPE_WATER if system == "water" else TYPE_QUARTZ
    count = 0
    with open(output, "w") as out:
        for i, atoms in enumerate(ase.io.iread(
                str(trajectory), index=f"::{stride}", format="extxyz")):
            z = atoms.get_atomic_numbers()
            types = np.array([type_map[int(x)] for x in z])
            q = atoms.positions
            v = atoms.arrays.get("velocities")
            if v is not None and system == "quartz":
                v = v * 1000.0  # A/fs -> A/ps for LAMMPS metal units
            write_lammps_frame(out, i * stride, atoms.cell, types, q, v)
            count += 1
            if max_frames and count >= max_frames:
                break
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    count = export_trajectory(args.trajectory, args.output, args.system,
                              stride=args.stride, max_frames=args.max_frames)
    print(args.output, count)


if __name__ == "__main__":
    main()
