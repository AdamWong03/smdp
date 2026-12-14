"""Analyze LAMMPS reference-MD custom dumps (positions + velocities).

Streaming implementation for long trajectories:
- restricted-triclinic dump bounds are inverted to the true cell;
- the time axis comes from dump step indices and the integration timestep;
- ``--extra-dof`` sets the temperature denominator (``3N-extra_dof``);
- VDOS uses the true frame interval and is averaged over 100 ps chunks;
- thermo blocks are split into equilibration and production runs.
"""

import argparse
import json
import math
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


def cell_from_bounds(bounds, triclinic=False):
    """Recover the true cell matrix from LAMMPS dump bounds.

    For restricted-triclinic dumps LAMMPS writes
    ``xlo_bound xhi_bound xy``, ``ylo_bound yhi_bound xz``,
    ``zlo_bound zhi_bound yz``.  The true box edges are shifted back by the
    tilt-dependent terms.  Orthogonal dumps have zero tilts and reduce to the
    plain diagonal box.
    """
    xlo_b, xhi_b, xy = bounds[0]
    ylo_b, yhi_b, xz = bounds[1]
    zlo_b, zhi_b, yz = bounds[2]
    if triclinic or xy or xz or yz:
        xlo = xlo_b - min(0.0, xy, xz, xy + xz)
        xhi = xhi_b - max(0.0, xy, xz, xy + xz)
        ylo = ylo_b - min(0.0, yz)
        yhi = yhi_b - max(0.0, yz)
        zlo, zhi = zlo_b, zhi_b
    else:
        xlo, xhi, ylo, yhi, zlo, zhi = xlo_b, xhi_b, ylo_b, yhi_b, zlo_b, zhi_b
    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])


def read_dump_stream(path):
    """Yield LAMMPS custom dump frames without loading the whole file."""
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step_line = f.readline()
            if not step_line:
                break
            step = int(step_line.strip())
            n_line = f.readline()
            if not n_line.startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"malformed dump near step {step}")
            n = int(f.readline().strip())
            box_header = f.readline().strip()
            triclinic = "xy" in box_header.split()[3:]
            bounds = [list(map(float, f.readline().split())) for _ in range(3)]
            atom_header = f.readline().strip()
            columns = atom_header.split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            if {"x", "y", "z"}.issubset(col):
                pos_cols = [col["x"], col["y"], col["z"]]
            elif {"xu", "yu", "zu"}.issubset(col):
                pos_cols = [col["xu"], col["yu"], col["zu"]]
            else:
                raise ValueError(f"unsupported dump columns: {columns}")
            if not {"id", "type"}.issubset(col):
                raise ValueError(f"unsupported dump columns: {columns}")
            arr = np.empty((n, len(columns)), dtype=float)
            for i in range(n):
                arr[i] = np.fromstring(f.readline(), sep=" ")
            frame = {
                "step": step,
                "id": arr[:, col["id"]].astype(int),
                "type": arr[:, col["type"]].astype(int),
                "pos": arr[:, pos_cols],
                "pos_unwrapped": (arr[:, pos_cols]
                                  if "xu" in col else None),
                "vel": (arr[:, [col["vx"], col["vy"], col["vz"]]]
                        if "vx" in col else None),
                "bounds": bounds,
                "triclinic": triclinic,
                "cell": cell_from_bounds(bounds, triclinic),
            }
            yield frame


def read_dump(path):
    """Read a whole dump (kept for small files and regression tests)."""
    return list(read_dump_stream(path))


def parse_thermo_blocks(log):
    """Return a list of thermo blocks; each block has header and rows."""
    blocks = []
    header = None
    rows = []
    with open(log) as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("Step ") and "Temp" in s:
                if header is not None and rows:
                    blocks.append({"header": header, "rows": rows})
                header = s.split()
                rows = []
                continue
            if header and re.match(r"^-?\d+\s", s):
                vals = s.split()
                if len(vals) == len(header):
                    try:
                        rows.append({k: float(v) for k, v in zip(header, vals)})
                    except ValueError:
                        pass
    if header is not None and rows:
        blocks.append({"header": header, "rows": rows})
    return blocks


def summarize_rows(rows):
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        vals = np.array([row[key] for row in rows], dtype=float)
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


def parse_thermo(log):
    blocks = parse_thermo_blocks(log)
    rows = [row for block in blocks for row in block["rows"]]
    return rows


class StreamingVdos:
    """Chunked velocity VDOS accumulator using the true frame dt."""

    def __init__(self, system, dt_fs, chunk_ps=100.0,
                 correlation_window_fs=2000.0, padding_window_fs=2000.0):
        self.system = system
        self.dt_fs = float(dt_fs)
        self.chunk_ps = chunk_ps
        self.chunk_frames = max(64, int(round(chunk_ps * 1000.0 / self.dt_fs)))
        self.corr = correlation_window_fs
        self.pad = padding_window_fs
        self.buffers = {}
        self.weighted = {}
        self.freq = None
        self.total_weight = 0.0

    def add(self, frame, vcom):
        z = frame["type"]
        v_int = frame["vel"] - vcom[None, :]
        groups = (("O", z == 1), ("H", z == 2)) if self.system == "water" \
            else (("Si", z == 1), ("O", z == 2))
        for name, mask in groups:
            self.buffers.setdefault(name, []).append(
                v_int[mask].astype(np.float32))
        self._count = getattr(self, "_count", 0) + 1
        if self._count >= self.chunk_frames:
            self._flush()

    def _flush(self):
        n = getattr(self, "_count", 0)
        n_window = int(self.corr / self.dt_fs / 2.0)
        if n == 0 or n < n_window + 1:
            return
        for name, frames in self.buffers.items():
            arr = np.stack(frames, axis=0)
            freq, intensity = reference_vdos(
                arr, self.dt_fs, correlation_window_fs=self.corr,
                padding_window_fs=self.pad)
            if self.freq is None:
                self.freq = freq
            self.weighted[name] = self.weighted.get(name, 0.0) + \
                intensity * n
        self.total_weight += n
        self.buffers = {}
        self._count = 0

    def finish(self):
        self._flush()
        if self.freq is None:
            return {}
        out = {}
        for name, val in self.weighted.items():
            out[name] = {
                "frequency_thz": self.freq.tolist(),
                "intensity": (val / self.total_weight).tolist(),
            }
        return out


def _sample_frame(frame, kind):
    return {
        "step": frame["step"],
        "type": frame["type"],
        "pos": frame["pos"].copy(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--timestep-fs", type=float, default=None,
                    help="LAMMPS integration timestep in fs (water 0.5, "
                         "quartz 1.0). If omitted, --dt-fs is used as the "
                         "integration timestep.")
    ap.add_argument("--dt-fs", type=float, default=None,
                    help="Legacy alias for --timestep-fs (integration step).")
    ap.add_argument("--dump-stride", type=int, default=0,
                    help="Dump every N integration steps; 0 infers from the "
                         "first two dump step indices.")
    ap.add_argument("--extra-dof", type=int, required=True)
    ap.add_argument("--stride", type=int, default=1,
                    help="Additional analysis decimation of dump frames.")
    ap.add_argument("--max-sample-frames", type=int, default=200)
    ap.add_argument("--vdos-chunk-ps", type=float, default=100.0)
    args = ap.parse_args()

    timestep_fs = args.timestep_fs if args.timestep_fs is not None else args.dt_fs
    if timestep_fs is None:
        timestep_fs = 0.5 if args.system == "water" else 1.0

    # First pass: determine stride, step range and cell type.
    first_prefix = []
    stream = read_dump_stream(args.dump)
    first = next(stream)
    try:
        second = next(stream)
    except StopIteration:
        second = None
    if args.dump_stride > 0:
        dump_step = args.dump_stride
    elif second is not None and second["step"] != first["step"]:
        dump_step = int(round(second["step"] - first["step"]))
    else:
        dump_step = 1
    if dump_step <= 0:
        raise ValueError("dump step indices are not increasing")
    # Analysis decimates dump frames by args.stride.
    effective_dt_fs = timestep_fs * dump_step * args.stride

    z = first["type"]
    cell = first["cell"]
    if args.system == "water":
        masses = np.where(z == 1, 15.9994, 1.008)
        pairs = [("O-O", z == 1, z == 1, True),
                 ("O-H", z == 1, z == 2, False),
                 ("H-H", z == 2, z == 2, True)]
    else:
        masses = np.where(z == 1, 28.0855, 15.9994)
        pairs = [("Si-O", z == 1, z == 2, False),
                 ("O-O", z == 2, z == 2, True),
                 ("Si-Si", z == 1, z == 1, True)]
    dof = 3 * len(z) - args.extra_dof
    if dof <= 0:
        raise ValueError("extra_dof leaves no kinetic degrees of freedom")

    max_samples = max(1, args.max_sample_frames)
    rng = np.random.default_rng(12345)
    sample = []
    n_frames = 0
    first_step = None
    last_step = None
    stats = {k: [] for k in
             ["T_total", "T_internal", "K_total", "K_internal", "K_com",
              "com_speed"]}
    vdos = StreamingVdos(args.system, effective_dt_fs,
                         chunk_ps=args.vdos_chunk_ps)
    # Process all frames from a fresh generator (first/second were only used
    # to infer the dump stride).
    for fi, frame in enumerate(read_dump_stream(args.dump)):
        if fi % args.stride != 0:
            continue
        if first_step is None:
            first_step = frame["step"]
        last_step = frame["step"]
        v = frame["vel"]
        if args.system == "quartz":
            v = v * 1.0e-3  # A/ps -> A/fs
            frame = dict(frame, vel=v)
        P = masses @ v if v.ndim == 2 else np.zeros(3)
        vcom = P / masses.sum()
        ktot = 0.5 * KINETIC_TO_EV * np.sum(masses[:, None] * v ** 2)
        kcom = 0.5 * KINETIC_TO_EV * masses.sum() * np.sum(vcom ** 2)
        kint = ktot - kcom
        stats["T_total"].append(2.0 * ktot / (dof * KB))
        stats["T_internal"].append(2.0 * kint / (dof * KB))
        stats["K_total"].append(ktot)
        stats["K_internal"].append(kint)
        stats["K_com"].append(kcom)
        stats["com_speed"].append(float(np.linalg.norm(vcom)))
        vdos.add(frame, vcom)
        n_frames += 1
        if len(sample) < max_samples:
            sample.append((frame["step"], frame["pos"].copy(),
                           frame["type"].copy()))
        else:
            j = int(rng.integers(0, n_frames))
            if j < max_samples:
                sample[j] = (frame["step"], frame["pos"].copy(),
                             frame["type"].copy())

    if n_frames == 0:
        raise ValueError("no frames read")

    sample_q = [s[1] for s in sample]

    rdf = {}
    for name, i1, i2, same in pairs:
        r, g = pair_rdf(sample_q, cell, np.where(i1)[0], np.where(i2)[0],
                        6.0 if args.system == "water" else 4.2,
                        155 if args.system == "water" else 84, same)
        rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}

    geom = {}
    if args.system == "water":
        o = np.where(z == 1)[0]
        h = np.where(z == 2)[0]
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
                    angles.append(np.degrees(np.arccos(np.clip(
                        np.dot(a, b) / np.linalg.norm(a) /
                        np.linalg.norm(b), -1.0, 1.0))))
        geom = {
            "bond_A": [float(np.mean(bonds)), float(np.std(bonds))],
            "angle_deg": [float(np.mean(angles)), float(np.std(angles))],
        }
    else:
        si = np.where(z == 1)[0]
        ox = np.where(z == 2)[0]
        near = []
        for frame in sample_q:
            d = frame[si][:, None, :] - frame[ox][None, :, :]
            d = minimum_image(d.reshape(-1, 3), cell).reshape(d.shape)
            dist = np.linalg.norm(d, axis=-1)
            near.extend(dist.min(1).tolist())
        geom = {"Si_O_nearest_A": [float(np.mean(near)),
                                   float(np.std(near))]}

    duration_ps = (last_step - first_step) * timestep_fs / 1000.0 + \
        effective_dt_fs / 1000.0

    # Sanity: dump step spacing should equal dump_step*stride on average.
    expected_span = (n_frames - 1) * effective_dt_fs
    actual_span = (last_step - first_step) * timestep_fs
    step_spacing_ok = abs(actual_span - expected_span) <= \
        max(1e-9, 1e-6 * max(1.0, actual_span))

    thermo_blocks = parse_thermo_blocks(args.log)
    block_summaries = []
    for bi, block in enumerate(thermo_blocks):
        rows = block["rows"]
        steps = [r.get("Step", 0.0) for r in rows]
        block_summaries.append({
            "index": bi,
            "n_rows": len(rows),
            "step_start": steps[0] if steps else None,
            "step_end": steps[-1] if steps else None,
            "summary": summarize_rows(rows),
        })
    if thermo_blocks:
        # Production is the last thermo block (the final LAMMPS run).
        production_rows = thermo_blocks[-1]["rows"]
        equilibration_rows = [r for b in thermo_blocks[:-1] for r in b["rows"]]
    else:
        production_rows, equilibration_rows = [], []

    result = {
        "system": args.system,
        "n_frames": n_frames,
        "integration_timestep_fs": timestep_fs,
        "dump_stride_steps": int(round(dump_step)),
        "analysis_stride": args.stride,
        "step_spacing_ok": bool(step_spacing_ok),
        "dt_fs": effective_dt_fs,
        "duration_ps": float(duration_ps),
        "first_step": int(first_step),
        "last_step": int(last_step),
        "extra_dof": args.extra_dof,
        "dof": int(dof),
        "cell_A": cell.tolist(),
        "triclinic": bool(first["triclinic"]),
        "T_total_mean": float(np.mean(stats["T_total"])),
        "T_total_std": float(np.std(stats["T_total"])),
        "T_internal_mean": float(np.mean(stats["T_internal"])),
        "K_total_mean": float(np.mean(stats["K_total"])),
        "K_internal_mean": float(np.mean(stats["K_internal"])),
        "K_com_mean": float(np.mean(stats["K_com"])),
        "com_speed_max": float(np.max(stats["com_speed"])),
        "rdf": rdf,
        "geometry": geom,
        "vdos": vdos.finish(),
        "thermo": summarize_rows(production_rows),
        "thermo_production": summarize_rows(production_rows),
        "thermo_equilibration": summarize_rows(equilibration_rows),
        "thermo_blocks": block_summaries,
    }
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["system", "duration_ps", "dt_fs", "first_step",
                       "last_step", "T_total_mean", "T_internal_mean",
                       "K_com_mean", "geometry"]}, indent=2))


if __name__ == "__main__":
    main()
