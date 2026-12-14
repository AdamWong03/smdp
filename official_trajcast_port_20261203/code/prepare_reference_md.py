"""Write LAMMPS data files for matched Water (SPC/Fw) and Quartz (BKS) MD."""

import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = Path("/data2/wyd/research/foundation_mlip_adaptation/reference")
OUT = ROOT / "reference_md"
OUT.mkdir(parents=True, exist_ok=True)

MASS = {1: 1.008, 8: 15.9994, 14: 28.0855}


def write_data(path, atoms, charges, masses, molecule_ids, bonds=(), angles=()):
    cell = np.asarray(atoms.cell)
    # LAMMPS triclinic: a along x, b in xy plane.
    a, b, c = cell[0], cell[1], cell[2]
    lx = a[0]
    xy = b[0]
    ly = b[1]
    xz = c[0]
    yz = c[1]
    lz = c[2]
    z = atoms.get_atomic_numbers()
    pos = atoms.positions
    vel = atoms.arrays.get("velocities")
    lines = ["LAMMPS data file", "",
             f"{len(atoms)} atoms", f"{len(set(z.tolist()))} atom types"]
    if bonds:
        lines += [f"{len(bonds)} bonds", "1 bond types"]
    if angles:
        lines += [f"{len(angles)} angles", "1 angle types"]
    lines += ["",
              f"0.0 {lx:.10f} xlo xhi",
              f"0.0 {ly:.10f} ylo yhi",
              f"0.0 {lz:.10f} zlo zhi",
              f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz",
              "", "Masses", ""]
    for type_id in sorted(set(int(v) for v in z)):
        lines.append(f"{type_id} {masses[type_id]:.6f}")
    lines += ["", "Atoms # full", ""]
    for i, (zi, qi, p, mi) in enumerate(zip(z, charges, pos, molecule_ids), start=1):
        lines.append(f"{i} {int(mi)} {int(zi)} {qi:.6f} "
                     f"{p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    if bonds:
        lines += ["", "Bonds", ""]
        for i, (a1, b1) in enumerate(bonds, start=1):
            lines.append(f"{i} 1 {a1} {b1}")
    if angles:
        lines += ["", "Angles", ""]
        for i, (a1, b1, c1) in enumerate(angles, start=1):
            lines.append(f"{i} 1 {a1} {b1} {c1}")
    if vel is not None:
        lines += ["", "Velocities", ""]
        for i, v in enumerate(vel, start=1):
            lines.append(f"{i} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    path.write_text("\n".join(lines) + "\n")


def water():
    val = REF / "trajcast_published_water/dataset/water/val.extxyz"
    atoms = ase.io.read(str(val), index=0, format="extxyz")
    z = atoms.get_atomic_numbers()
    # Official order is O,H,H per molecule. LAMMPS types: O=1, H=2.
    type_map = {8: 1, 1: 2}
    charges = np.where(z == 8, -0.82, 0.41)
    bonds, angles = [], []
    for m in range(len(z) // 3):
        o = 3 * m + 1
        h1, h2 = o + 1, o + 2
        bonds += [(o, h1), (o, h2)]
        angles.append((h1, o, h2))
    # Remap numbers so the element->type mapping is used by write_data.
    atoms.set_atomic_numbers(np.array([type_map[int(x)] for x in z]))
    mol = np.repeat(np.arange(1, len(z) // 3 + 1), 3)
    write_data(OUT / "data.water", atoms, charges, {1: 15.9994, 2: 1.008},
               mol, bonds, angles)


def quartz():
    val = REF / "trajcast_published_quartz/dataset/quartz/val.extxyz"
    atoms = ase.io.read(str(val), index=300, format="extxyz")
    z = atoms.get_atomic_numbers()
    type_map = {14: 1, 8: 2}
    charges = np.where(z == 14, 2.4, -1.2)
    atoms.set_atomic_numbers(np.array([type_map[int(x)] for x in z]))
    write_data(OUT / "data.quartz", atoms, charges,
               {1: 28.0855, 2: 15.9994}, np.ones(len(z), dtype=int))


if __name__ == "__main__":
    water()
    quartz()
    print("wrote", OUT)
