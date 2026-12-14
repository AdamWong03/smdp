"""Analyze LAMMPS reference-MD custom dumps (positions + velocities)."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_com_coupling import pair_rdf  # noqa: E402
from analysis_v2 import minimum_image  # noqa: E402
from physics.metrics import reference_vdos  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
MASS = {1: 15.9994, 2: 1.008, 3: 28.0855}  # water types; quartz remapped below


def read_dump(path):
    frames = []
    with open(path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue
        step = int(lines[i + 1])
        n = int(lines[i + 3])
        box = lines[i + 5:i + 8]
        bounds = [list(map(float, ln.split())) for ln in box]
        start = i + 9
        rows = []
        for ln in lines[start:start + n]:
            rows.append(ln.split())
        arr = np.array(rows, dtype=float)
        frames.append({
            "step": step, "id": arr[:, 0].astype(int),
            "type": arr[:, 1].astype(int),
            "pos": arr[:, 2:5], "vel": arr[:, 5:8],
            "bounds": bounds,
        })
        i = start + n
    return frames


def cell_from_bounds(bounds):
    xlo, xhi, xy = bounds[0]
    ylo, yhi, xz = bounds[1]
    zlo, zhi, yz = bounds[2]
    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    return np.array([[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]])


def parse_thermo(log):
    rows = []
    header = None
    for ln in open(log):
        if ln.startswith("Step "):
            header = ln.split()
            continue
        if header and re.match(r"^\s*\d+\s", ln):
            vals = ln.split()
            if len(vals) == len(header):
                rows.append({k: float(v) for k, v in zip(header, vals)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dt-fs", type=float, required=True)
    ap.add_argument("--extra-dof", type=int, required=True)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    frames = read_dump(args.dump)[::args.stride]
    z = frames[0]["type"]
    if args.system == "water":
        masses = np.where(z == 1, 15.9994, 1.008)
        pairs = [("O-O", z == 1, z == 1, True),
                 ("O-H", z == 1, z == 2, False),
                 ("H-H", z == 2, z == 2, True)]
        dof = 3 * len(z) - 6
    else:
        # quartz dump types: 1 Si, 2 O
        masses = np.where(z == 1, 28.0855, 15.9994)
        pairs = [("Si-O", z == 1, z == 2, False),
                 ("O-O", z == 2, z == 2, True),
                 ("Si-Si", z == 1, z == 1, True)]
        dof = 3 * len(z) - 3

    cell = cell_from_bounds(frames[0]["bounds"])
    q = np.array([f["pos"] for f in frames])
    v = np.array([f["vel"] for f in frames])
    if args.system == "quartz":
        v = v * 1.0e-3  # LAMMPS metal velocities are A/ps, analysis uses A/fs
    P = np.einsum("i,tij->tj", masses, v)
    vcom = P / masses.sum()
    ktot = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    kcom = 0.5 * KINETIC_TO_EV * masses.sum() * np.sum(vcom ** 2, axis=1)
    kint = ktot - kcom
    tint = 2 * kint / (dof * KB)
    trep = 2 * ktot / (dof * KB)

    rdf = {}
    for name, i1, i2, same in pairs:
        r, g = pair_rdf(q[::max(1, len(q) // 200)], cell, np.where(i1)[0],
                        np.where(i2)[0], 6.0 if args.system == "water" else 4.2,
                        155 if args.system == "water" else 84, same)
        rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}

    # Bond/angle geometry.
    geom = {}
    sample_q = q[::max(1, len(q) // 200)]
    if args.system == "water":
        o = np.where(z == 1)[0]; h = np.where(z == 2)[0]
        bonds, angles = [], []
        for frame in sample_q:
            d = frame[h][:, None, :] - frame[o][None, :, :]
            d = minimum_image(d.reshape(-1, 3), cell).reshape(d.shape)
            dist = np.linalg.norm(d, axis=-1)
            nearest = dist.argmin(1)
            bonds.extend(dist[np.arange(len(h)), nearest].tolist())
            for k, oi in enumerate(o):
                hs = h[nearest == k]
                if len(hs) == 2:
                    a = minimum_image(frame[hs[0]] - frame[oi], cell)
                    b = minimum_image(frame[hs[1]] - frame[oi], cell)
                    angles.append(np.degrees(np.arccos(
                        np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))))
        geom = {"bond_A": [float(np.mean(bonds)), float(np.std(bonds))],
                "angle_deg": [float(np.mean(angles)), float(np.std(angles))]}
    else:
        si = np.where(z == 1)[0]; ox = np.where(z == 2)[0]
        near = []
        for frame in sample_q:
            d = frame[si][:, None, :] - frame[ox][None, :, :]
            d = minimum_image(d.reshape(-1, 3), cell).reshape(d.shape)
            dist = np.linalg.norm(d, axis=-1)
            near.extend(dist.min(1).tolist())
        geom = {"Si_O_nearest_A": [float(np.mean(near)), float(np.std(near))]}

    # VDOS from internal velocities, 20 ps window.
    v_int = v - vcom[:, None, :]
    vdos = {}
    for name, mask in (("O", z == 1), ("H", z == 2)) if args.system == "water" \
            else (("Si", z == 1), ("O", z == 2)):
        freq, inten = reference_vdos(
            v_int[:, mask], args.dt_fs, correlation_window_fs=2000.0,
            padding_window_fs=2000.0)
        vdos[name] = {"frequency_thz": freq.tolist(), "intensity": inten.tolist()}

    thermo = parse_thermo(args.log)
    thermo_summary = {}
    if thermo:
        for key in thermo[0]:
            vals = np.array([row[key] for row in thermo if key in row])
            thermo_summary[key] = {"mean": float(vals.mean()),
                                   "std": float(vals.std()),
                                   "min": float(vals.min()),
                                   "max": float(vals.max())}

    result = {
        "system": args.system,
        "n_frames": len(frames),
        "dt_fs": args.dt_fs,
        "duration_ps": len(frames) * args.dt_fs / 1000.0,
        "T_total_mean": float(trep.mean()),
        "T_internal_mean": float(tint.mean()),
        "K_total_mean": float(ktot.mean()),
        "K_com_mean": float(kcom.mean()),
        "com_speed_max": float(np.linalg.norm(vcom, axis=1).max()),
        "rdf": rdf,
        "geometry": geom,
        "vdos": vdos,
        "thermo": thermo_summary,
    }
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["system", "duration_ps", "T_total_mean",
                       "T_internal_mean", "K_com_mean", "geometry"]}, indent=2))


if __name__ == "__main__":
    main()
