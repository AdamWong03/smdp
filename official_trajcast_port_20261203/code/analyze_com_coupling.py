"""Time-resolved COM / internal-temperature coupling analysis.

Decomposes K_total = K_COM + K_internal with exact mass weighting, reports
the official (total-KE) temperature and the internal temperature, and tracks
RDF/VDOS/velocity distributions in windows.  Works for Water and Quartz.
"""

import argparse
import csv
import json
from pathlib import Path

import ase.io
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.metrics import reference_vdos  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
MASS = {1: 1.008, 8: 15.999, 14: 28.0855}


def mic(vec, cell):
    frac = vec @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def pair_rdf(frames, cell, i1, i2, rmax=4.2, bins=84, same=False):
    edges = np.linspace(0.0, rmax, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    hist = np.zeros(bins)
    n = len(frames)
    for q in frames:
        d = q[i1][:, None, :] - q[i2][None, :, :]
        dist = np.linalg.norm(mic(d.reshape(-1, 3), cell).reshape(d.shape), axis=-1)
        if same:
            dist = dist[np.triu_indices(dist.shape[0], k=1)]
            factor = 2.0
        else:
            dist = dist.ravel()
            factor = 1.0
        hist += np.histogram(dist, bins=edges)[0] * factor
    volume = abs(np.linalg.det(cell))
    density = (len(i2) - (1 if same else 0)) / volume
    shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    norm = n * len(i1) * density * shell
    return centers, hist / np.maximum(norm, 1e-300)


def vdos_overlap(freq_a, int_a, freq_b, int_b):
    grid = np.linspace(max(freq_a.min(), freq_b.min()),
                       min(freq_a.max(), freq_b.max()), 400)
    a = np.interp(grid, freq_a, int_a)
    b = np.interp(grid, freq_b, int_b)
    a = np.maximum(a, 0); b = np.maximum(b, 0)
    return float(np.trapezoid(np.minimum(a / np.trapezoid(a, grid),
                                         b / np.trapezoid(b, grid)), grid))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--system", choices=["water", "quartz"], required=True)
    p.add_argument("--dt-fs", type=float, required=True)
    p.add_argument("--extra-dof", type=int, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--window-ps", type=float, default=100.0)
    p.add_argument("--rdf-max", type=float, default=4.2)
    p.add_argument("--rdf-bins", type=int, default=84)
    p.add_argument("--rdf-stride", type=int, default=5)
    p.add_argument("--vdos-stride", type=int, default=2,
                   help="separate frame stride for velocity VDOS")
    p.add_argument("--skip-vdos", action="store_true")
    p.add_argument("--diagnostics", type=Path, default=None)
    args = p.parse_args()

    q, v = [], []
    for fi, path in enumerate(args.trajectory):
        for i, atoms in enumerate(ase.io.iread(str(path), index=f"::{args.stride}",
                                               format="extxyz")):
            if fi > 0 and i == 0:
                continue
            q.append(atoms.positions.astype(np.float64))
            v.append(atoms.arrays["velocities"].astype(np.float64))
    q = np.asarray(q); v = np.asarray(v)
    z = atoms.get_atomic_numbers()
    cell = np.asarray(atoms.cell, dtype=np.float64)
    masses = np.array([MASS[int(x)] for x in z])
    mtot = masses.sum()
    dof = 3 * len(z) - args.extra_dof
    dt_ps = args.stride * args.dt_fs / 1000.0
    t = np.arange(len(q)) * dt_ps

    P = np.einsum("i,tij->tj", masses, v)
    vcom = P / mtot
    ktotal = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    kcom = 0.5 * KINETIC_TO_EV * mtot * np.sum(vcom ** 2, axis=1)
    kint = ktotal - kcom
    t_report = 2 * ktotal / (dof * KB)
    t_internal = 2 * kint / (dof * KB)

    alpha = None
    if args.diagnostics is not None and args.diagnostics.exists():
        rows = list(csv.DictReader(open(args.diagnostics)))
        if rows and rows[0].get("thermostat_alpha"):
            alpha_t = np.array([float(r["time_ps"]) for r in rows])
            alpha = (alpha_t, np.array([float(r["thermostat_alpha"]) for r in rows]))

    if args.system == "quartz":
        si = np.where(z == 14)[0]; ox = np.where(z == 8)[0]
        pairs = [("Si-O", si, ox, False), ("O-O", ox, ox, True)]
        species = [("Si", si), ("O", ox)]
        corr_fs = 3000.0
    else:
        h = np.where(z == 1)[0]; ox = np.where(z == 8)[0]
        pairs = [("O-O", ox, ox, True), ("O-H", ox, h, False)]
        species = [("H", h), ("O", ox)]
        corr_fs = 2000.0

    v_vdos = v
    dt_vdos_ps = dt_ps
    if not args.skip_vdos:
        v_vdos = []
        for fi, path in enumerate(args.trajectory):
            for i, atoms in enumerate(ase.io.iread(
                    str(path), index=f"::{args.vdos_stride}", format="extxyz")):
                if fi > 0 and i == 0:
                    continue
                v_vdos.append(atoms.arrays["velocities"].astype(np.float64))
        v_vdos = np.asarray(v_vdos)
        dt_vdos_ps = args.vdos_stride * args.dt_fs / 1000.0

    # Reference RDF/VDOS from the first window.
    wframes = max(2, int(round(args.window_ps / dt_ps)))
    first = q[:min(wframes, len(q))][::args.rdf_stride]
    ref_rdf = {name: pair_rdf(first, cell, i1, i2, args.rdf_max,
                              args.rdf_bins, same)
               for name, i1, i2, same in pairs}

    def internal_vel(frame_v):
        p = np.einsum("i,tij->tj", masses, frame_v)
        return frame_v - (p / mtot)[:, None, :]

    if not args.skip_vdos:
        wv_frames = max(2, int(round(args.window_ps / dt_vdos_ps)))
        first_v = internal_vel(v_vdos[:min(wv_frames, len(v_vdos))])
        ref_vdos = {}
        for name, idx in species:
            freq, inten = reference_vdos(
                first_v[:, idx], args.dt_fs,
                correlation_window_fs=corr_fs, padding_window_fs=corr_fs)
            ref_vdos[name] = (freq, inten)

    windows = []
    for begin in range(0, len(q), wframes):
        end = min(begin + wframes, len(q))
        if end - begin < max(2, wframes // 2):
            continue
        wq = q[begin:end][::args.rdf_stride]
        wv = v[begin:end][::max(1, args.rdf_stride)]
        entry = {
            "start_ps": float(t[begin]),
            "stop_ps": float(t[end - 1]),
            "T_total_mean": float(t_report[begin:end].mean()),
            "T_internal_mean": float(t_internal[begin:end].mean()),
            "K_total_mean": float(ktotal[begin:end].mean()),
            "K_com_mean": float(kcom[begin:end].mean()),
            "K_internal_mean": float(kint[begin:end].mean()),
            "com_speed_mean": float(np.linalg.norm(vcom[begin:end], axis=1).mean()),
            "com_speed_max": float(np.linalg.norm(vcom[begin:end], axis=1).max()),
        }
        entry["rdf"] = {}
        for name, i1, i2, same in pairs:
            r, g = pair_rdf(wq, cell, i1, i2, args.rdf_max, args.rdf_bins, same)
            rr, rg = ref_rdf[name]
            peak = int(np.argmax(g))
            entry["rdf"][name] = {
                "peak_r_A": float(r[peak]),
                "peak_g": float(g[peak]),
                "rmse_vs_first_window": float(np.sqrt(np.mean((g - rg) ** 2))),
            }
        iv = internal_vel(wv)
        entry["velocity_std"] = {
            name: float(iv[:, idx].std()) for name, idx in species}
        if not args.skip_vdos:
            b_v = int(round(t[begin] / dt_vdos_ps))
            e_v = int(round(t[end - 1] / dt_vdos_ps)) + 1
            iv_v = internal_vel(v_vdos[b_v:e_v])
            entry["vdos_overlap_vs_first"] = {}
            for name, idx in species:
                freq, inten = reference_vdos(
                    iv_v[:, idx], args.dt_fs,
                    correlation_window_fs=corr_fs, padding_window_fs=corr_fs)
                entry["vdos_overlap_vs_first"][name] = vdos_overlap(
                    freq, inten, *ref_vdos[name])
        windows.append(entry)

    result = {
        "trajectory": [str(x) for x in args.trajectory],
        "system": args.system,
        "stride": args.stride,
        "dt_ps": dt_ps,
        "n_frames": int(len(q)),
        "duration_ps": float(t[-1]) if len(t) else 0.0,
        "extra_dof": args.extra_dof,
        "dof": int(dof),
        "summary": {
            "T_total_mean": float(t_report.mean()),
            "T_internal_mean": float(t_internal.mean()),
            "T_internal_min": float(t_internal.min()),
            "T_internal_max": float(t_internal.max()),
            "K_com_mean": float(kcom.mean()),
            "K_com_max": float(kcom.max()),
            "K_com_fraction_max": float((kcom / np.maximum(ktotal, 1e-30)).max()),
            "com_speed_mean": float(np.linalg.norm(vcom, axis=1).mean()),
            "com_speed_max": float(np.linalg.norm(vcom, axis=1).max()),
            "P_norm_max": float(np.linalg.norm(P, axis=1).max()),
        },
        "time_series": {
            "time_ps": t.tolist(),
            "P_norm": np.linalg.norm(P, axis=1).tolist(),
            "com_speed": np.linalg.norm(vcom, axis=1).tolist(),
            "K_total_eV": ktotal.tolist(),
            "K_com_eV": kcom.tolist(),
            "K_internal_eV": kint.tolist(),
            "T_total_K": t_report.tolist(),
            "T_internal_K": t_internal.tolist(),
        },
        "thermostat_alpha": None if alpha is None else {
            "time_ps": alpha[0].tolist(), "value": alpha[1].tolist(),
            "mean": float(alpha[1].mean()), "std": float(alpha[1].std()),
        },
        "windows": windows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({"system": args.system, "duration_ps": result["duration_ps"],
                      **result["summary"], "n_windows": len(windows)}, indent=2))


if __name__ == "__main__":
    main()
