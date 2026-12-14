"""Export sampled neural trajectory frames as a LAMMPS custom dump for rerun."""

import argparse
from pathlib import Path

import ase.io
import numpy as np

TYPE_WATER = {8: 1, 1: 2}
TYPE_QUARTZ = {14: 1, 8: 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    type_map = TYPE_WATER if args.system == "water" else TYPE_QUARTZ
    out = open(args.output, "w")
    count = 0
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index=f"::{args.stride}",
                                           format="extxyz")):
        cell = np.asarray(atoms.cell)
        a, b, c = cell[0], cell[1], cell[2]
        lx, xy, ly, xz, yz, lz = a[0], b[0], b[1], c[0], c[1], c[2]
        z = atoms.get_atomic_numbers()
        q = atoms.positions
        v = atoms.arrays.get("velocities")
        if v is not None and args.system == "quartz":
            v = v * 1000.0  # A/fs -> A/ps for LAMMPS metal units
        types = np.array([type_map[int(x)] for x in z])
        out.write("ITEM: TIMESTEP\n")
        out.write(f"{i}\n")
        out.write("ITEM: NUMBER OF ATOMS\n")
        out.write(f"{len(z)}\n")
        xlo_b = min(0.0, xy, xz, xy + xz)
        xhi_b = lx + max(0.0, xy, xz, xy + xz)
        ylo_b = min(0.0, yz)
        yhi_b = ly + max(0.0, yz)
        out.write("ITEM: BOX BOUNDS xy xz yz pp pp pp\n")
        out.write(f"{xlo_b:.10f} {xhi_b:.10f} {xy:.10f}\n")
        out.write(f"{ylo_b:.10f} {yhi_b:.10f} {xz:.10f}\n")
        out.write(f"0.0 {lz:.10f} {yz:.10f}\n")
        out.write("ITEM: ATOMS id type x y z vx vy vz\n")
        for j in range(len(z)):
            vv = v[j] if v is not None else np.zeros(3)
            out.write(f"{j+1} {types[j]} {q[j,0]:.10f} {q[j,1]:.10f} "
                      f"{q[j,2]:.10f} {vv[0]:.10f} {vv[1]:.10f} {vv[2]:.10f}\n")
        count += 1
        if args.max_frames and count >= args.max_frames:
            break
    out.close()
    print(args.output, count)


if __name__ == "__main__":
    main()
