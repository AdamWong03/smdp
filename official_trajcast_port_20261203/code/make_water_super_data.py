"""Build an unwrapped-molecule 2x2x2 Water supercell LAMMPS data file.

LAMMPS ``replicate`` copies wrapped coordinates, which breaks molecules that
straddle the primitive periodic boundary once the box is doubled.  Here each
molecule is first made whole with primitive MIC, then tiled, positions wrapped
individually into the supercell (MIC then remains valid), and bonds/angles are
replicated with matching atom and molecule IDs.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "reference_md/data.water"
DST = ROOT / "size_generalization/data.water_super"


def parse_section(lines, name, nxt_names):
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().split("#")[0].strip() == name:
            start = i + 1
            break
    if start is None:
        return []
    out = []
    for ln in lines[start:]:
        key = ln.strip().split("#")[0].strip()
        if not key:
            continue
        if any(key == n or key.startswith(n + " ") for n in nxt_names):
            break
        out.append(ln.rstrip())
    return out


def main():
    lines = SRC.read_text().splitlines()
    L = 12.4172
    atoms = []
    for ln in parse_section(lines, "Atoms", ["Velocities", "Bonds", "Angles"]):
        parts = ln.split("#")[0].split()
        # atom-ID mol-ID atom-type q x y z
        mol, typ, q, x, y, z = (int(parts[1]), int(parts[2]),
                                float(parts[3]), *map(float, parts[4:7]))
        atoms.append([mol, typ, q, x, y, z])
    bonds = []
    for ln in parse_section(lines, "Bonds", ["Angles", "Velocities"]):
        parts = ln.split("#")[0].split()
        bonds.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
    angles = []
    for ln in parse_section(lines, "Angles", ["Velocities"]):
        parts = ln.split("#")[0].split()
        angles.append(tuple(map(int, parts)))
    n0 = len(atoms)
    assert n0 == 192 and len(bonds) == 128 and len(angles) == 64
    # Make each molecule whole with primitive MIC using the O atom as anchor.
    whole = np.array([a[3:6] for a in atoms], dtype=float)
    for m in range(64):
        o = 3 * m
        for h in (o + 1, o + 2):
            d = whole[h] - whole[o]
            d -= L * np.round(d / L)
            whole[h] = whole[o] + d
    # Verify bonds in primitive cell after making whole.
    for _, _, i, j in bonds:
        d = whole[j - 1] - whole[i - 1]
        assert np.linalg.norm(d) < 1.3, (i, j, np.linalg.norm(d))
    Ls = 2.0 * L
    out_atoms = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                copy = ix + 2 * iy + 4 * iz
                shift = np.array([ix * L, iy * L, iz * L])
                for ai, a in enumerate(atoms):
                    mol, typ, q = a[0], a[1], a[2]
                    p = whole[ai] + shift
                    p = np.mod(p, Ls)
                    out_atoms.append(
                        [copy * n0 + ai + 1, copy * 64 + mol, typ, q,
                         p[0], p[1], p[2]])
    out_bonds = []
    out_angles = []
    for copy in range(8):
        off = copy * n0
        for b in bonds:
            out_bonds.append((copy * 128 + b[0], b[1], b[2] + off, b[3] + off))
        for a in angles:
            out_angles.append((copy * 64 + a[0], a[1], a[2] + off,
                               a[3] + off, a[4] + off))
    with open(DST, "w") as f:
        f.write("LAMMPS data file: unwrapped 2x2x2 flexible-SPC Water supercell\n\n")
        f.write(f"{len(out_atoms)} atoms\n")
        f.write("2 atom types\n")
        f.write(f"{len(out_bonds)} bonds\n1 bond types\n")
        f.write(f"{len(out_angles)} angles\n1 angle types\n\n")
        f.write(f"0.0 {Ls:.10f} xlo xhi\n0.0 {Ls:.10f} ylo yhi\n0.0 {Ls:.10f} zlo zhi\n")
        f.write("0.0 0.0 0.0 xy xz yz\n\n")
        f.write("Masses\n\n1 15.9994\n2 1.008\n\n")
        f.write("Atoms # full\n\n")
        for a in out_atoms:
            f.write(f"{a[0]} {a[1]} {a[2]} {a[3]:.6f} {a[4]:.10f} "
                    f"{a[5]:.10f} {a[6]:.10f}\n")
        f.write("\nBonds\n\n")
        for b in out_bonds:
            f.write(f"{b[0]} {b[1]} {b[2]} {b[3]}\n")
        f.write("\nAngles\n\n")
        for a in out_angles:
            f.write(f"{a[0]} {a[1]} {a[2]} {a[3]} {a[4]}\n")
    print("wrote", DST, len(out_atoms), len(out_bonds), len(out_angles))


if __name__ == "__main__":
    main()
