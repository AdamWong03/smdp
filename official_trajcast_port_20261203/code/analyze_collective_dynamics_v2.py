"""Round 10 task 2: collective density/velocity dynamics across directions,
shells, windows, blocks and independent trajectories.

Definitions:
- species density rho_k(t) = sum_j exp(i k.r_j(t)) (Water O, Quartz Si).
- F_conn(k,tau) = Re <drho_k(t+tau) drho_k*(t)> / <|drho_k|^2>,
  drho = rho - <rho>.  Full/static/background terms are also saved.
- Velocity current J_k(t) = sum_j v_j(t) exp(i k.r_j(t)).
  Longitudinal C_L and transverse C_T are normalized current correlations.
- Shell averages include all symmetry-related k directions within one
  reciprocal shell (not one representative vector).
- Dynamic structure factor S(k,omega) from Hann-windowed FFT of drho_k(t);
  reported as peak/width and coarse spectra; not interpreted as phonons.
"""

import argparse
import json
import math
import re
import sys
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream, cell_from_bounds  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
LAG_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0])


def training_shells(cell, cutoff, tol=1e-6):
    cell = np.asarray(cell, dtype=float)
    rec = 2 * math.pi * np.linalg.inv(cell).T
    bounds = [int(math.ceil(cutoff * np.linalg.norm(cell[i]) /
                             (2 * math.pi) + 1e-9)) for i in range(3)]
    shells = []
    for nx in range(-bounds[0], bounds[0] + 1):
        for ny in range(-bounds[1], bounds[1] + 1):
            for nz in range(-bounds[2], bounds[2] + 1):
                if (nx, ny, nz) == (0, 0, 0):
                    continue
                n = np.array([nx, ny, nz], dtype=int)
                k = n @ rec
                mag = float(np.linalg.norm(k))
                if mag > cutoff + 1e-6:
                    continue
                placed = False
                for sh in shells:
                    if abs(sh["k_norm"] - mag) < 1e-6:
                        sh["kvecs"].append(k)
                        sh["ns"].append(n.tolist())
                        placed = True
                        break
                if not placed:
                    shells.append({"k_norm": mag, "kvecs": [k],
                                   "ns": [n.tolist()]})
    shells.sort(key=lambda x: round(x["k_norm"], 8))
    return shells


def parse_lattice_header(line):
    m = re.search(r'Lattice="([^"]+)"', line)
    return np.array(list(map(float, m.group(1).split()))).reshape(3, 3)


def parse_properties(line):
    m = re.search(r'Properties=([^ ]+)', line)
    groups = m.group(1).split(":")
    names = []
    for i in range(0, len(groups), 3):
        names.append((groups[i], groups[i + 1], int(groups[i + 2])))
    offset = 1  # species token first
    cols = {}
    for name, typ, count in names:
        if name == "species":
            cols[name] = (0, 1)
        else:
            cols[name] = (offset, offset + count)
            offset += count
    return cols


def sample_extxyz(path, stride, dt_ps, species_Z, max_frames=0, verbose=False):
    """Sample every `stride`-th frame from an extxyz trajectory."""
    path = Path(path)
    if stride > 1 and path.exists() and path.stat().st_size > 200_000_000:
        with open(path) as fh:
            n_lines = int(fh.readline()) + 2
        tmpdir = ROOT / "results/round10_collective_cache"
        tmpdir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".extxyz", dir=str(tmpdir))
        import os
        os.close(fd)
        awk_prog = ("BEGIN{f=-1; kept=0} { fr=int((NR-1)/n); "
                    "if (fr!=f) { f=fr; keep=(f%st==0); "
                    "if (keep) kept++; if (maxf>0 && kept>maxf) exit } "
                    "if (keep) print }")
        with open(tmp, "w") as out:
            subprocess.run(["awk", "-v", f"n={n_lines}",
                            "-v", f"st={stride}",
                            "-v", f"maxf={max_frames}", awk_prog, str(path)],
                           stdout=out, check=True)
        try:
            q, v, cell, mask, dt_sample = sample_extxyz(
                Path(tmp), 1, dt_ps * stride, species_Z, max_frames=0)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return q, v, cell, mask, dt_sample
    q, v = [], []
    cell = None
    species = None
    frame_idx = 0
    selected = 0
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line)
            header = f.readline()
            if cell is None:
                cell = parse_lattice_header(header)
                cols = parse_properties(header)
                po, pn = cols["pos"]
                vo, vn = cols["velocities"]
            keep = (frame_idx % stride == 0)
            if keep:
                if cell is None:
                    raise ValueError("missing header")
                if "pos" not in cols or "velocities" not in cols:
                    cols = parse_properties(header)
                    po, pn = cols["pos"]
                    vo, vn = cols["velocities"]
                qf = np.empty((n, 3), dtype=np.float64)
                vf = np.empty((n, 3), dtype=np.float64)
                if species is None:
                    species = np.empty(n, dtype=np.int64)
                for i in range(n):
                    parts = f.readline().split()
                    if species is None or keep and selected == 0:
                        pass
                    qf[i] = [float(parts[po]), float(parts[po + 1]),
                             float(parts[po + 2])]
                    vf[i] = [float(parts[vo]), float(parts[vo + 1]),
                             float(parts[vo + 2])]
                    if selected == 0:
                        sym = parts[0]
                        species[i] = 8 if sym == "O" else (1 if sym == "H" else 14)
                q.append(qf)
                v.append(vf)
                selected += 1
                if max_frames and selected >= max_frames:
                    break
            else:
                for _ in range(n):
                    f.readline()
            frame_idx += 1
    q = np.asarray(q)
    v = np.asarray(v)
    if species_Z is not None:
        mask = species == species_Z
    else:
        mask = np.ones(len(species), dtype=bool)
    return q, v, np.asarray(cell), mask, dt_ps * stride


def sample_lammps(path, stride, dt_ps, species_type, max_frames=0,
                  vscale=1.0, verbose=False):
    q, v = [], []
    cell = None
    species = None
    frame_idx = 0
    selected = 0
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline().strip())
            f.readline()
            n = int(f.readline().strip())
            box_header = f.readline().strip()
            triclinic = "xy" in box_header.split()[3:]
            bounds = [list(map(float, f.readline().split())) for _ in range(3)]
            atom_header = f.readline().strip()
            columns = atom_header.split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            keep = (frame_idx % stride == 0)
            if keep:
                if species is None:
                    species = np.empty(n, dtype=np.int64)
                qf = np.empty((n, 3), dtype=np.float64)
                vf = np.empty((n, 3), dtype=np.float64)
                if {"xu", "yu", "zu"}.issubset(col):
                    pcols = [col["xu"], col["yu"], col["zu"]]
                else:
                    pcols = [col["x"], col["y"], col["z"]]
                for i in range(n):
                    parts = f.readline().split()
                    qf[i] = [float(parts[pcols[0]]), float(parts[pcols[1]]),
                             float(parts[pcols[2]])]
                    vf[i] = np.array([float(parts[col["vx"]]),
                                      float(parts[col["vy"]]),
                                      float(parts[col["vz"]])]) * vscale
                    if selected == 0:
                        species[i] = int(float(parts[col["type"]]))
                cell = cell_from_bounds(bounds, triclinic)
                q.append(qf)
                v.append(vf)
                selected += 1
                if max_frames and selected >= max_frames:
                    break
            else:
                for _ in range(n):
                    f.readline()
            frame_idx += 1
    q = np.asarray(q)
    v = np.asarray(v)
    mask = species == species_type
    return q, v, np.asarray(cell), mask, dt_ps * stride


def wrap_positions(q, cell):
    frac = q @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def correlate_complex(x, max_lag):
    """Normalized time correlation of complex series [T,...]."""
    T = x.shape[0]
    max_lag = min(max_lag, T - 1)
    out = np.empty((max_lag + 1,) + x.shape[1:], dtype=np.float64)
    denom = np.mean(np.abs(x) ** 2, axis=0)
    for lag in range(max_lag + 1):
        if lag == 0:
            val = denom
        else:
            val = np.mean(np.conj(x[:-lag]) * x[lag:], axis=0)
        if x.ndim == 1:
            out[lag] = np.real(val) / max(float(denom), 1e-30)
        else:
            out[lag] = np.real(val) / np.maximum(denom, 1e-30)
    return out


def spectrum_fft(x, dt_ps):
    T = x.shape[0]
    w = np.hanning(T)
    if T % 2 == 0:
        w = np.hanning(T + 1)[:-1]
    win = w[:, None] if x.ndim == 2 else w
    spec = np.abs(np.fft.fft(x * win, axis=0)) ** 2
    freq = np.fft.fftfreq(T, d=dt_ps)  # cycles/ps
    order = np.argsort(freq)
    freq = freq[order]
    spec = spec[order]
    mask = freq >= 0
    omega = 2 * np.pi * freq[mask]
    return omega, spec[mask]


def shell_metrics(q, v, cell, mask, shells, dt_ps, max_lag_ps=5.0,
                  want_spectrum=True):
    qsel = wrap_positions(q[:, mask, :], cell)
    vsel = v[:, mask, :]
    M = qsel.shape[1]
    T = qsel.shape[0]
    max_lag = min(int(round(max_lag_ps / dt_ps)), T - 1)
    result = []
    for si, sh in enumerate(shells):
        kvecs = sh["kvecs"]
        F_lags, CL_lags, CT_lags = [], [], []
        dir_F_selected = {str(l): [] for l in LAG_GRID}
        dir_CL_selected = {str(l): [] for l in LAG_GRID}
        dir_CT_selected = {str(l): [] for l in LAG_GRID}
        S_conn_list, S_full_list, bg_list = [], [], []
        spectra = []
        omega = None
        for k in kvecs:
            phase = np.exp(1j * (qsel @ k))
            rho = phase.sum(axis=1)
            mean_rho = rho.mean()
            drho = rho - mean_rho
            denom = max(float(np.mean(np.abs(drho) ** 2)), 1e-30)
            S_conn_list.append(denom / M)
            S_full_list.append(float(np.mean(np.abs(rho) ** 2)) / M)
            bg_list.append(float(abs(mean_rho) ** 2) / M)
            # density correlation
            lags = np.arange(max_lag + 1)
            F = np.empty(max_lag + 1)
            for lag in lags:
                if lag == 0:
                    F[lag] = 1.0
                else:
                    F[lag] = float(np.real(np.mean(
                        np.conj(drho[:-lag]) * drho[lag:])) / denom)
            F_lags.append(F)
            for l in LAG_GRID:
                idx = int(round(l / dt_ps))
                if idx <= max_lag:
                    dir_F_selected[str(l)].append(F[idx])
            # velocity current
            J = (vsel * phase[:, :, None]).sum(axis=1)
            J = J - J.mean(axis=0)
            khat = k / np.linalg.norm(k)
            JL = (J @ khat)[:, None] * khat[None, :]
            JT = J - JL
            denL = max(float(np.mean(np.sum(np.abs(JL) ** 2, axis=1))), 1e-30)
            denT = max(float(np.mean(np.sum(np.abs(JT) ** 2, axis=1))), 1e-30)
            CL = np.empty(max_lag + 1)
            CT = np.empty(max_lag + 1)
            for lag in lags:
                if lag == 0:
                    CL[lag] = 1.0
                    CT[lag] = 1.0
                else:
                    pL = np.sum(np.conj(JL[:-lag]) * JL[lag:], axis=1)
                    pT = np.sum(np.conj(JT[:-lag]) * JT[lag:], axis=1)
                    CL[lag] = float(np.real(pL.mean()) / denL)
                    CT[lag] = float(np.real(pT.mean()) / denT)
            CL_lags.append(CL)
            CT_lags.append(CT)
            for l in LAG_GRID:
                idx = int(round(l / dt_ps))
                if idx <= max_lag:
                    dir_CL_selected[str(l)].append(CL[idx])
                    dir_CT_selected[str(l)].append(CT[idx])
            if want_spectrum:
                omega, sp = spectrum_fft(drho, dt_ps)
                spectra.append(sp)
        F_lags = np.asarray(F_lags)
        CL_lags = np.asarray(CL_lags)
        CT_lags = np.asarray(CT_lags)
        entry = {
            "shell": si, "k_norm_Ainv": sh["k_norm"],
            "multiplicity": len(kvecs),
            "lags_ps": (np.arange(max_lag + 1) * dt_ps).tolist(),
            "F_conn_mean": F_lags.mean(axis=0).tolist(),
            "F_conn_dir_std": F_lags.std(axis=0).tolist(),
            "CL_mean": CL_lags.mean(axis=0).tolist(),
            "CT_mean": CT_lags.mean(axis=0).tolist(),
            "CL_dir_std": CL_lags.std(axis=0).tolist(),
            "CT_dir_std": CT_lags.std(axis=0).tolist(),
            "directional_selected_lags": {
                "F": {k: {"mean": float(np.mean(v)),
                          "std": float(np.std(v)),
                          "min": float(np.min(v)),
                          "max": float(np.max(v))}
                      for k, v in dir_F_selected.items() if v},
                "CL": {k: {"mean": float(np.mean(v)),
                           "std": float(np.std(v))}
                       for k, v in dir_CL_selected.items() if v},
                "CT": {k: {"mean": float(np.mean(v)),
                           "std": float(np.std(v))}
                       for k, v in dir_CT_selected.items() if v},
            },
            "static_S_connected": float(np.mean(S_conn_list)),
            "static_S_full": float(np.mean(S_full_list)),
            "static_background": float(np.mean(bg_list)),
            "static_background_fraction": float(
                np.mean(bg_list) / max(np.mean(S_full_list), 1e-30)),
            "F_selected_lags": {
                str(l): {"mean": float(np.mean(dir_F_selected[str(l)])),
                         "dir_std": float(np.std(dir_F_selected[str(l)]))}
                for l in LAG_GRID if dir_F_selected[str(l)]},
            "CL_selected_lags": {
                str(l): {"mean": float(np.mean(dir_CL_selected[str(l)])),
                         "dir_std": float(np.std(dir_CL_selected[str(l)]))}
                for l in LAG_GRID if dir_CL_selected[str(l)]},
            "CT_selected_lags": {
                str(l): {"mean": float(np.mean(dir_CT_selected[str(l)])),
                         "dir_std": float(np.std(dir_CT_selected[str(l)]))}
                for l in LAG_GRID if dir_CT_selected[str(l)]},
        }
        if want_spectrum and spectra:
            sp = np.mean(spectra, axis=0)
            # smooth / coarse spectrum on fixed grid for compact output
            # report moments and peak frequency
            omega = np.asarray(omega)
            mask_om = omega <= 10.0  # ps^-1
            om = omega[mask_om]
            spm = sp[mask_om]
            # ignore zero-frequency peak (static/background) by locating in >0.05
            mask_nz = om > 0.05
            if mask_nz.any():
                peak_idx = int(np.argmax(spm[mask_nz]))
                peak_om = float(om[mask_nz][peak_idx])
                centroid = float(np.sum(om[mask_nz] * spm[mask_nz]) /
                                 max(np.sum(spm[mask_nz]), 1e-30))
            else:
                peak_om = 0.0
                centroid = 0.0
            # coarse bins to 60 points
            edges = np.linspace(0.0, 10.0, 61)
            centers = 0.5 * (edges[1:] + edges[:-1])
            coarse = []
            for a, b in zip(edges[:-1], edges[1:]):
                mm = (omega >= a) & (omega < b)
                coarse.append(float(sp[mm].mean()) if mm.any() else 0.0)
            total = max(sum(coarse), 1e-30)
            entry["spectrum"] = {
                "omega_grid_ps_inv": centers.tolist(),
                "S_normalized_coarse": [x / total for x in coarse],
                "peak_omega_ps_inv": peak_om,
                "centroid_omega_ps_inv": centroid,
                "freq_cut_ps_inv": 10.0,
            }
        result.append(entry)
    return result


def summarize_windows(q, v, cell, mask, shells, dt_ps, window_ps, block_ps):
    n_frames = q.shape[0]
    w_frames = int(round(window_ps / dt_ps))
    b_frames = int(round(block_ps / dt_ps))
    max_lag_window = min(5.0, max(1.0, 0.4 * window_ps))
    n_win = n_frames // w_frames
    windows = []
    for k in range(n_win):
        qq = q[k * w_frames:(k + 1) * w_frames]
        vv = v[k * w_frames:(k + 1) * w_frames]
        windows.append(shell_metrics(qq, vv, cell, mask, shells, dt_ps,
                                     max_lag_ps=max_lag_window))
    # block variability within each window
    block_results = []
    for k in range(n_win):
        qq = q[k * w_frames:(k + 1) * w_frames]
        vv = v[k * w_frames:(k + 1) * w_frames]
        n_blk = w_frames // b_frames
        for j in range(n_blk):
            qb = qq[j * b_frames:(j + 1) * b_frames]
            vb = vv[j * b_frames:(j + 1) * b_frames]
            if qb.shape[0] < 3:
                continue
            block_results.append(shell_metrics(
                qb, vb, cell, mask, shells, dt_ps,
                max_lag_ps=min(2.0, max(0.5, 0.4 * block_ps)),
                want_spectrum=False))
    return windows, block_results, {
        "n_windows": n_win, "window_ps": window_ps, "block_ps": block_ps,
        "n_blocks_total": len(block_results)}


def aggregate_windows(windows, block_results, shells):
    """Return per-shell window mean/std and block mean/std at selected lags."""
    out = []
    for si in range(len(shells)):
        entry = {"shell": si,
                 "k_norm_Ainv": windows[0][si]["k_norm_Ainv"],
                 "multiplicity": windows[0][si]["multiplicity"]}
        # selected lags present
        lags = sorted(set(windows[0][si]["F_selected_lags"].keys()),
                      key=float)
        for key in ("F_selected_lags", "CL_selected_lags", "CT_selected_lags"):
            mean = {}
            wstd = {}
            bstd = {}
            for l in lags:
                vals = [w[si][key][l]["mean"] for w in windows if l in w[si][key]]
                c = np.array([x for x in vals])
                if len(c):
                    mean[l] = float(c.mean())
                    wstd[l] = float(c.std(ddof=0)) if len(c) > 1 else 0.0
                bvals = [b[si][key][l]["mean"] for b in block_results
                         if l in b[si][key]]
                if bvals:
                    bstd[l] = float(np.std(bvals, ddof=0))
            entry[key] = {"mean": mean, "window_std": wstd,
                          "block_std": bstd}
        # static and spectrum
        for field in ("static_S_connected", "static_S_full",
                      "static_background", "static_background_fraction"):
            vals = [w[si][field] for w in windows]
            entry[field] = {"mean": float(np.mean(vals)),
                            "window_std": float(np.std(vals)) if len(vals) > 1 else 0.0}
            bvals = [b[si][field] for b in block_results]
            entry[field]["block_std"] = float(np.std(bvals)) if bvals else 0.0
        peaks = [w[si].get("spectrum", {}).get("peak_omega_ps_inv")
                 for w in windows if "spectrum" in w[si]]
        cents = [w[si].get("spectrum", {}).get("centroid_omega_ps_inv")
                 for w in windows if "spectrum" in w[si]]
        entry["spectrum_peak"] = {
            "mean": float(np.mean(peaks)) if peaks else None,
            "window_std": float(np.std(peaks)) if len(peaks) > 1 else 0.0}
        entry["spectrum_centroid"] = {
            "mean": float(np.mean(cents)) if cents else None,
            "window_std": float(np.std(cents)) if len(cents) > 1 else 0.0}
        # directional anisotropy at selected lags
        entry["directional_spread_F"] = {
            l: float(np.mean([w[si]["F_selected_lags"][l]["dir_std"]
                              for w in windows if l in w[si]["F_selected_lags"]]))
            for l in lags}
        # coarse spectrum mean over windows
        spec = [w[si]["spectrum"]["S_normalized_coarse"] for w in windows
                if "spectrum" in w[si]]
        if spec:
            arr = np.asarray(spec)
            entry["spectrum_coarse_mean"] = arr.mean(axis=0).tolist()
            entry["spectrum_coarse_window_std"] = (arr.std(axis=0).tolist()
                                                   if len(arr) > 1 else
                                                   [0.0] * arr.shape[1])
        out.append(entry)
    return out


WATER_CELL = np.array([[12.4172, 0.0, 0.0], [0.0, 12.4172, 0.0],
                       [0.0, 0.0, 12.4172]])
QUARTZ_CELL = np.array([[14.740200000000002, 0.0, 0.0],
                        [-4.9134, 8.510258, 0.0],
                        [0.0, 0.0, 16.2156]])
WATER_CUTOFF = 1.0120132247494744
QUARTZ_CUTOFF = 0.7749556361996579


def dataset_specs():
    sg = ROOT / "size_generalization"
    specs = [
        # Water supercell
        dict(name="water_super_reference_500ps", system="water",
             role="reference", path=sg / "traj.super.water.long.dump",
             fmt="lammps", stride=1, raw_dt_ps=0.1, species=1,
             vscale=1.0, species_Z=8, window_ps=50.0, block_ps=10.0),
        dict(name="water_super_A_50ps", system="water", role="model",
             path=sg / "medium_rollout_water_A/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=50.0, block_ps=10.0),
        dict(name="water_super_orig_B_50ps", system="water", role="model",
             path=sg / "medium_rollout_water_orig_B/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=50.0, block_ps=10.0),
        dict(name="water_super_fixed_B_50ps", system="water", role="model",
             path=sg / "medium_rollout_water_fixed_B/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=50.0, block_ps=10.0),
        # Water primitive small-system trajectories (500 ps screens + reference)
        dict(name="water_prim_reference_2p5ns", system="water",
             role="reference", path=ROOT / "reference_md/traj.water.nvt_2p5ns",
             fmt="lammps", stride=20, raw_dt_ps=0.005, species=1,
             vscale=1.0, species_Z=8, window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_orig_A_val0_500ps", system="water",
             role="model", path=ROOT / "results/round6_water_linear/A_val0_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_orig_B_val0_500ps", system="water",
             role="model", path=ROOT / "results/round6_water_linear/B_val0_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_orig_C_val0_500ps", system="water",
             role="model", path=ROOT / "results/round6_water_linear/C_val0_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_orig_B_val600_500ps", system="water",
             role="model", path=ROOT / "results/round6_water_linear/B_val600_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_ind_B_val0_500ps", system="water",
             role="model", path=ROOT / "results/round7_water_ind05/B_val0_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_ind_B_val600_500ps", system="water",
             role="model", path=ROOT / "results/round7_water_ind05/B_val600_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        dict(name="water_prim_ind_C_val0_500ps", system="water",
             role="model", path=ROOT / "results/round7_water_ind05/C_val0_500ps/trajectory.extxyz",
             fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
             window_ps=500.0, block_ps=100.0),
        # Quartz supercell
        dict(name="quartz_super_reference_200ps", system="quartz",
             role="reference", path=sg / "traj.super.quartz.long.dump",
             fmt="lammps", stride=1, raw_dt_ps=0.1, species=1,
             vscale=1.0e-3, species_Z=14, window_ps=50.0, block_ps=10.0),
        dict(name="quartz_super_A_100ps", system="quartz", role="model",
             path=sg / "medium_rollout_quartz_A/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             window_ps=50.0, block_ps=10.0),
        dict(name="quartz_super_orig_B_100ps", system="quartz", role="model",
             path=sg / "medium_rollout_quartz_orig_B/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             window_ps=50.0, block_ps=10.0),
        dict(name="quartz_super_fixed_B_100ps", system="quartz", role="model",
             path=sg / "medium_rollout_quartz_fixed_B/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             window_ps=50.0, block_ps=10.0),
        # Quartz small-system long trajectory excerpts (first 500 ps)
        dict(name="quartz_prim_orig_B_val300_500ps", system="quartz",
             role="model", path=ROOT / "results/round7_quartz_15ns/orig_B_val300_seed42_15ns/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             max_selected=5556, window_ps=500.0, block_ps=100.0),
        dict(name="quartz_prim_orig_C_val300_500ps", system="quartz",
             role="model", path=ROOT / "results/round7_quartz_15ns/orig_C_val300_seed42_15ns/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             max_selected=5556, window_ps=500.0, block_ps=100.0),
        dict(name="quartz_prim_ind_B_val300_500ps", system="quartz",
             role="model", path=ROOT / "results/round7_quartz_15ns/ind_B_val300_seed42_15ns/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             max_selected=5556, window_ps=500.0, block_ps=100.0),
        dict(name="quartz_prim_ind_C_val300_500ps", system="quartz",
             role="model", path=ROOT / "results/round7_quartz_15ns/ind_C_val300_seed42_15ns/trajectory.extxyz",
             fmt="extxyz", stride=3, raw_dt_ps=0.03, species_Z=14,
             max_selected=5556, window_ps=500.0, block_ps=100.0),
    ]
    # Add new 500 ps Water supercell trajectories only when complete.
    for variant, label in (("A", "A"), ("orig_B", "orig_B"),
                           ("fixed_B", "fixed_B")):
        out = ROOT / f"results/round10_water_super_500ps/{variant}"
        if (out / "COMPLETED").exists() and (out / "trajectory.extxyz").exists():
            specs.append(dict(
                name=f"water_super_{label}_500ps", system="water",
                role="model", path=out / "trajectory.extxyz",
                fmt="extxyz", stride=20, raw_dt_ps=0.005, species_Z=8,
                window_ps=50.0, block_ps=10.0))
    return specs


def get_arrays(spec):
    cache = ROOT / "results/round10_collective_cache"
    cache.mkdir(parents=True, exist_ok=True)
    key = spec["name"].replace("/", "_")
    npz = cache / f"{key}.npz"
    if npz.exists():
        d = np.load(npz)
        return d["q"], d["v"], d["cell"], d["mask"], float(d["dt_ps"])
    if spec["fmt"] == "extxyz":
        q, v, cell, mask, dt_ps = sample_extxyz(
            spec["path"], spec["stride"], spec["raw_dt_ps"],
            spec["species_Z"], max_frames=spec.get("max_selected", 0))
    else:
        q, v, cell, mask, dt_ps = sample_lammps(
            spec["path"], spec["stride"], spec["raw_dt_ps"],
            spec["species"], max_frames=spec.get("max_selected", 0),
            vscale=spec.get("vscale", 1.0))
    np.savez(npz, q=q.astype(np.float32), v=v.astype(np.float32),
             cell=cell, mask=mask, dt_ps=dt_ps)
    return q, v, cell, mask, dt_ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="water,quartz")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "ROUND10_COLLECTIVE_DYNAMICS.json")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    systems = args.systems.split(",")
    only = set(args.only.split(",")) if args.only else None
    if args.output.exists():
        results = json.load(open(args.output))
    else:
        results = {"datasets": {}, "shells": {}}
    # Preserve shell configs
    shells_by_system = {}
    for system, cell, cutoff in (("water", WATER_CELL, WATER_CUTOFF),
                                 ("quartz", QUARTZ_CELL, QUARTZ_CUTOFF)):
        shells_by_system[system] = training_shells(cell, cutoff)
        results["shells"][system] = [
            {"shell": i, "k_norm_Ainv": sh["k_norm"],
             "multiplicity": len(sh["kvecs"]),
             "ns": sh["ns"], "kvecs": [k.tolist() for k in sh["kvecs"]]}
            for i, sh in enumerate(shells_by_system[system])]
    for spec in dataset_specs():
        if spec["system"] not in systems:
            continue
        if only and spec["name"] not in only:
            continue
        if not Path(spec["path"]).exists():
            print("skip missing", spec["name"], flush=True)
            continue
        print("processing", spec["name"], flush=True)
        q, v, cell, mask, dt_ps = get_arrays(spec)
        shells = shells_by_system[spec["system"]]
        windows, blocks, meta = summarize_windows(
            q, v, cell, mask, shells, dt_ps,
            spec["window_ps"], spec["block_ps"])
        agg = aggregate_windows(windows, blocks, shells)
        results["datasets"][spec["name"]] = {
            "system": spec["system"], "role": spec["role"],
            "path": str(spec["path"]), "device": spec.get("device", ""),
            "n_frames_sampled": int(q.shape[0]), "n_species_atoms": int(mask.sum()),
            "dt_ps": dt_ps, "duration_ps": float((q.shape[0] - 1) * dt_ps),
            "window_ps": spec["window_ps"], "block_ps": spec["block_ps"],
            "n_windows": meta["n_windows"],
            "shells": agg,
        }
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print("done", spec["name"], q.shape, flush=True)


if __name__ == "__main__":
    main()
