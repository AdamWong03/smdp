"""Round-12 Task F3 / Round-15 P0 corrected trajectory consistency analysis.

Offline only.  Common 20-500 ps production window (0.1 ps sampling, 4801
frames) for Seed1/2/3 B and Official matched VAL0 trajectories, plus the
matched 0.1 ps-sampled reference MD cache.  Compares molecular COM VACF /
Green-Kubo running integrals, COM MSD diffusion, stored vs displacement-derived
velocities, and rotational correlation.  Does NOT alter trajectories.

ROUND-15 P0 CORRECTION: autocorr_vec() already returns the 3D average
C(t) = <v(0).v(t)>/3 (A^2/ps^2).  The Green-Kubo diffusivity is therefore
D = integral_0^tau C(t) dt (NO additional 1/3).  The historical Round-12
script multiplied the running integral by an extra 1/3 at lines 284 and 291,
under-reporting all D_GK values and running integral curves by a factor of 3.
Those two integration factors are removed here; autocorr_vec() retains its
single /3.  Historical Round-12 outputs stay archived read-only under
results/round12/trajectory_consistency; corrected outputs are written to the
new --out-dir directory.  The independent COM-MSD path (msd_from_positions /
fit_msd_diffusion) is untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
OUT = ROOT / "results/round12/trajectory_consistency"
OUT.mkdir(parents=True, exist_ok=True)
STRIDE = 20
DT_PS = 0.1
THERM_PS = 20.0
MAX_FRAMES_PS = 500.0
KB = 8.617333262e-5
KTOEV = 103.6427


def parse_properties(comment: str):
    m = re.search(r"Properties=([^ ]+)", comment)
    if not m:
        return None
    parts = m.group(1).split(":")
    fields = []
    i = 0
    while i + 2 < len(parts):
        name, typ, n = parts[i], parts[i + 1], int(parts[i + 2])
        fields.append((name, typ, n))
        i += 3
    return fields


def _file_fixed_width(path: Path, frames=8):
    with open(path, "rb") as f:
        for fr in range(frames):
            cl = f.readline()
            if not cl:
                break
            n = int(cl)
            f.readline()
            lens = set()
            for _ in range(n):
                line = f.readline()
                if not line:
                    return False
                lens.add(len(line))
            if len(lens) > 1:
                return False
    return True


def _read_sampled_extxyz_slow(path: Path, stride=20, max_frames=100001):
    pos_list, vel_list = [], []
    species_re = re.compile(rb"(?m)^[A-Za-z]+")
    with open(path, "rb") as f:
        frame = 0
        ncols = None; pos_cols = vel_cols = None; cell = None
        while frame < max_frames:
            cl = f.readline()
            if not cl:
                break
            n = int(cl)
            comment = f.readline().decode("ascii", errors="ignore")
            if frame == 0:
                fields = parse_properties(comment)
                col = 0
                for name, typ, num in fields:
                    if name == "species":
                        continue
                    if name == "pos":
                        pos_cols = (col, col + num)
                    elif name in ("velocities", "velocity"):
                        vel_cols = (col, col + num)
                    col += num
                ncols = col
                m = re.search(r'Lattice="([^"]+)"', comment)
                cell = np.array([float(x) for x in m.group(1).split()], dtype=np.float64).reshape(3, 3)
            if frame % stride == 0:
                block = b"".join(f.readline() for _ in range(n))
                clean = species_re.sub(b"", block)
                vals = np.fromstring(clean, sep=" ", dtype=np.float64)
                if vals.size != n * ncols:
                    raise ValueError(f"expected {n*ncols} values got {vals.size} at frame {frame}")
                arr = vals.reshape(n, ncols)
                pos_list.append(arr[:, pos_cols[0]:pos_cols[1]].copy())
                vel_list.append(arr[:, vel_cols[0]:vel_cols[1]].copy())
            else:
                for _ in range(n):
                    f.readline()
            frame += 1
    return np.stack(pos_list), np.stack(vel_list), cell, frame


def read_sampled_extxyz(path: Path, stride=20, max_frames=100001):
    """Reader for trajectory.extxyz; fast fixed-width path or robust line path."""
    if not _file_fixed_width(path, 8):
        return _read_sampled_extxyz_slow(path, stride, max_frames)
    pos_list, vel_list = [], []
    species_re = re.compile(rb"(?m)^[A-Za-z]+")
    with open(path, "rb") as f:
        frame = 0
        ncols = None
        pos_cols = vel_cols = None
        cell = None
        while frame < max_frames:
            count_line = f.readline()
            if not count_line:
                break
            n = int(count_line)
            comment = f.readline().decode("ascii", errors="ignore")
            if frame == 0:
                fields = parse_properties(comment)
                if fields is None:
                    raise ValueError("no Properties header")
                col = 0
                pos_cols = vel_cols = None
                for name, typ, num in fields:
                    if name == "species":
                        continue
                    if name == "pos":
                        pos_cols = (col, col + num)
                    elif name in ("velocities", "velocity"):
                        vel_cols = (col, col + num)
                    col += num
                ncols = col
                m = re.search(r'Lattice="([^"]+)"', comment)
                cell = np.array([float(x) for x in m.group(1).split()], dtype=np.float64).reshape(3, 3)
            first = f.readline()
            if not first:
                raise ValueError("truncated atom block")
            width_frame = len(first)
            if frame % stride == 0:
                block = first + f.read((n - 1) * width_frame)
                if len(block) != n * width_frame:
                    raise ValueError(f"truncated sampled frame {frame}")
                clean = species_re.sub(b"", block)
                vals = np.fromstring(clean, sep=" ", dtype=np.float64)
                if vals.size != n * ncols:
                    raise ValueError(f"expected {n*ncols} values got {vals.size} at frame {frame}")
                arr = vals.reshape(n, ncols)
                pos_list.append(arr[:, pos_cols[0]:pos_cols[1]].copy())
                vel_list.append(arr[:, vel_cols[0]:vel_cols[1]].copy())
            else:
                f.seek((n - 1) * width_frame, 1)
            frame += 1
    return np.stack(pos_list), np.stack(vel_list), cell, frame

def sample_reference_npz(path: Path, max_ps=500.0, therm_ps=20.0):
    d = np.load(path)
    q = d["q"].astype(np.float64); v = d["v"].astype(np.float64); cell = d["cell"].astype(np.float64)
    dt = float(d["dt_ps"])
    # npz starts at t=0 with 0.1 ps sampling (25001 frames = 2500 ps)
    start = int(round(therm_ps / dt)); n = int(round((max_ps - therm_ps) / dt)) + 1
    return q[start:start + n], v[start:start + n], cell


def unwrap_positions(q, cell):
    """q [T,N,3] -> unwrapped atom positions (minimum image increments)."""
    q = q.astype(np.float64)
    inv = np.linalg.inv(cell)
    d = np.diff(q, axis=0)
    frac = d @ inv
    frac -= np.round(frac)
    d_un = frac @ cell
    return np.concatenate([q[:1], q[:1] + np.cumsum(d_un, axis=0)], axis=0)


def molecule_com_positions(q, masses, cell):
    # q unwrapped already; first unwrap atoms; compute mass-weighted COM
    qu = unwrap_positions(q, cell)
    nm = len(masses) // 3
    qm = qu.reshape(len(q), nm, 3, 3).transpose(1, 0, 2, 3)  # [M,T,3,3]
    mm = masses.reshape(nm, 3)
    com = np.einsum("mi,mtia->ma", mm, qm) if False else np.einsum("mi,mtia->mta", mm, qm) / mm.sum(1)[:, None, None]
    return com  # [M,T,3]


def molecule_com_velocities(v, masses):
    nm = len(masses) // 3
    vm = v.reshape(len(v), nm, 3, 3).transpose(1, 0, 2, 3)
    mm = masses.reshape(nm, 3)
    return np.einsum("mi,mtia->mta", mm, vm) / mm.sum(1)[:, None, None]


def autocorr_vec(x):
    """x [M,C,T] -> C3[tau]=mean_{m,t} sum_c x[m,c,t] x[m,c,t+tau]."""
    M, Cc, T = x.shape
    nfft = 1
    while nfft < 2 * T:
        nfft *= 2
    F = np.fft.rfft(x, n=nfft, axis=-1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=-1)[..., :T]
    # ac[t] = sum_{s=0}^{T-1-t} x[s] x[s+t]
    counts = (T - np.arange(T)).astype(np.float64)
    # mean over molecules, and sum over components divided by 3? return sum-corr/3 as <v(0).v(t)>/3? We'll define 3D dot/3.
    out = ac.sum(axis=1).mean(axis=0) / counts / 3.0
    return out


def green_kubo_running_integral(acf, dt_ps, max_lag):
    """Trapezoidal running integral of 3D-averaged VACF C(t) in A^2/ps.

    acf[0]..acf[max_lag] are already C(t)=<v(0).v(t)>/3 (A^2/ps^2), so the
    3D Green-Kubo diffusivity is the plain integral D(tau)=int_0^tau C(t) dt.
    The prefactor 1/3 must NOT be applied again here.
    """
    n = min(int(max_lag), len(acf) - 1)
    return np.concatenate([[0.0], np.cumsum(
        0.5 * (acf[1:n + 1] + acf[:n]) * dt_ps)])


def msd_from_positions(r):
    """r [M,T,3] unwrapped -> mean over molecules of <|dr(tau)|^2>."""
    M, T, D = r.shape
    nfft = 1
    while nfft < 2 * T:
        nfft *= 2
    F = np.fft.rfft(r, n=nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, :T, :]  # sum_t r[t] r[t+tau]
    sq = r ** 2
    cs = np.cumsum(sq, axis=1)
    total = cs[:, -1, :]
    sum_base = np.empty((M, T, D)); sum_shift = np.empty((M, T, D))
    for k in range(T):
        sum_base[:, k, :] = cs[:, T - 1 - k, :]
        sum_shift[:, k, :] = total - (cs[:, k - 1, :] if k > 0 else 0)
    counts = (T - np.arange(T)).astype(np.float64)
    msd = (sum_base + sum_shift - 2 * ac) / counts[None, :, None]
    return msd.sum(axis=2).mean(axis=0)  # [T]


def rotational_correlation(q, cell, max_lag_ps=20.0):
    """Body-frame rotation matrix autocorrelation averaged over molecules."""
    T = len(q)
    nm = len(q[0]) // 3
    qm = q.reshape(T, nm, 3, 3)
    o = qm[:, :, 0, :]; h1 = qm[:, :, 1, :]; h2 = qm[:, :, 2, :]
    r1 = C.minimum_image_vec(h1 - o, cell); r2 = C.minimum_image_vec(h2 - o, cell)
    e1 = r1 / np.maximum(np.linalg.norm(r1, axis=-1, keepdims=True), 1e-12)
    r2p = r2 - np.sum(r2 * e1, axis=-1, keepdims=True) * e1
    e2 = r2p / np.maximum(np.linalg.norm(r2p, axis=-1, keepdims=True), 1e-12)
    e3 = np.cross(e1, e2)
    R = np.stack([e1, e2, e3], axis=-1)  # [T,M,3,3] rows? columns e1,e2,e3; dot sum over both indices invariant
    # rot matrix elements autocorr via FFT over time for each molecule and component 9
    R = R.transpose(1, 0, 2, 3).reshape(nm, T, 9)
    nfft = 1
    while nfft < 2 * T:
        nfft *= 2
    F = np.fft.rfft(R, n=nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, :T, :]
    counts = (T - np.arange(T)).astype(np.float64)
    c = ac.sum(axis=0).sum(axis=1) / nm / counts / 3.0
    c = c / c[0]
    max_lag = min(T - 1, int(round(max_lag_ps / DT_PS)))
    return c[:max_lag + 1]


def fit_msd_diffusion(msd, dt_ps, fit_lo=10.0, fit_hi=90.0):
    lags = np.arange(len(msd)) * dt_ps
    mask = (lags >= fit_lo) & (lags <= fit_hi)
    if mask.sum() < 3:
        return None
    slope = np.polyfit(lags[mask], msd[mask], 1)[0]
    return float(slope / 6.0)


def analyze_series(name, q, v, cell, masses, out_prefix):
    """q/v [T,192,3] production window 20-500 ps at 0.1 ps; q may be wrapped."""
    T = len(q)
    cell = np.asarray(cell, dtype=np.float64)
    com_pos = molecule_com_positions(q, masses, cell)  # [M,T,3]
    com_vel = molecule_com_velocities(v, masses)  # [M,T,3] A/fs
    com_vel_ps = com_vel * 1000.0  # A/ps
    # stored COM VACF / GK
    C_stored = autocorr_vec(com_vel_ps.transpose(0, 2, 1))  # [tau]
    C0_stored = C_stored[0]
    lags_ps = np.arange(T) * DT_PS
    # integrate to max 50 ps
    max_lag = min(T - 1, int(round(50.0 / DT_PS)))
    # autocorr_vec already divides the 3D dot product by 3; do NOT divide again.
    running_stored = green_kubo_running_integral(C_stored, DT_PS, max_lag)
    # MSD and D_MSD
    msd = msd_from_positions(com_pos)
    D_msd = fit_msd_diffusion(msd, DT_PS)
    # step-derived velocity v_step(t)=(R(t+h)-R(t))/h  in A/ps
    v_step = np.diff(com_pos, axis=1) / DT_PS  # [M,T-1,3] A/ps
    C_step = autocorr_vec(v_step.transpose(0, 2, 1))
    # autocorr_vec already divides the 3D dot product by 3; do NOT divide again.
    running_step = green_kubo_running_integral(C_step, DT_PS, max_lag)
    # consistency between stored and step velocity
    v_s = com_vel_ps[:, :-1, :]
    v_mid = 0.5 * (com_vel_ps[:, :-1, :] + com_vel_ps[:, 1:, :])
    def flat(x): return x.reshape(-1, 3)
    vs_f, vmid_f, step_f = flat(v_s), flat(v_mid), flat(v_step)
    def corr(a, b):
        a = a.ravel(); b = b.ravel()
        return float(np.corrcoef(a, b)[0, 1])
    cos_s = float(np.sum(vs_f * step_f) / np.sqrt(np.sum(vs_f ** 2) * np.sum(step_f ** 2)))
    cos_mid = float(np.sum(vmid_f * step_f) / np.sqrt(np.sum(vmid_f ** 2) * np.sum(step_f ** 2)))
    slope, intercept = np.polyfit(vs_f.ravel(), step_f.ravel(), 1)
    slope_mid, intercept_mid = np.polyfit(vmid_f.ravel(), step_f.ravel(), 1)
    rmse_step_vs_stored = float(np.sqrt(np.mean((step_f - vs_f) ** 2)))
    rmse_step_vs_mid = float(np.sqrt(np.mean((step_f - vmid_f) ** 2)))
    var_stored = float(np.mean(vs_f ** 2))
    var_step = float(np.mean(step_f ** 2))
    var_mid = float(np.mean(vmid_f ** 2))
    # rotational correlation
    C_rot = rotational_correlation(q, cell, 20.0)
    lags_rot = np.arange(len(C_rot)) * DT_PS
    # summary values at fixed lags
    def at(arr, t):
        i = int(round(t / DT_PS))
        return float(arr[i]) if i < len(arr) else None
    def running_at(r, t):
        i = int(round(t / DT_PS))
        return float(r[i]) if i < len(r) else None
    # plateau GK average 10-50ps
    plateau_mask = (lags_ps[:max_lag + 1] >= 10.0) & (lags_ps[:max_lag + 1] <= 50.0)
    D_gk_stored = float(np.mean(running_stored[1:][plateau_mask[1:]]) if plateau_mask[1:].any() else running_stored[-1])
    D_gk_step = float(np.mean(running_step[1:][plateau_mask[1:]]) if plateau_mask[1:].any() else running_step[-1])
    # rotation correlation integral and time to 0 or 1/e
    rot_int = float(np.trapz(C_rot, lags_rot)) if len(C_rot) > 1 else None
    def crossing(arr, lags, level=0.0):
        idx = np.where(arr <= level)[0]
        return float(lags[idx[0]]) if len(idx) else None
    out = {
        "name": name, "n_frames": int(T), "duration_ps": float((T - 1) * DT_PS),
        "dt_sampling_ps": DT_PS,
        "COM_variance_stored_A2_ps2": var_stored,
        "COM_variance_step_A2_ps2": var_step,
        "COM_variance_midpoint_A2_ps2": var_mid,
        "variance_ratio_step_over_stored": var_step / max(var_stored, 1e-30),
        "VACF_stored_C0_A2_ps2": float(C0_stored),
        "VACF_stored_norm_0p1ps": at(C_stored / C0_stored, 0.1),
        "VACF_stored_norm_0p5ps": at(C_stored / C0_stored, 0.5),
        "VACF_stored_norm_1ps": at(C_stored / C0_stored, 1.0),
        "VACF_stored_norm_2ps": at(C_stored / C0_stored, 2.0),
        "VACF_stored_norm_5ps": at(C_stored / C0_stored, 5.0),
        "VACF_step_C0_A2_ps2": float(C_step[0]),
        "VACF_step_norm_0p1ps": at(C_step / C_step[0], 0.1),
        "VACF_step_norm_0p5ps": at(C_step / C_step[0], 0.5),
        "VACF_step_norm_1ps": at(C_step / C_step[0], 1.0),
        "VACF_step_norm_2ps": at(C_step / C_step[0], 2.0),
        "D_GK_stored_A2_ps": D_gk_stored,
        "D_GK_step_A2_ps": D_gk_step,
        "D_GK_stored_plateau_10_50ps": D_gk_stored,
        "D_GK_step_plateau_10_50ps": D_gk_step,
        "D_MSD_fit_10_90ps_A2_ps": D_msd,
        "MSD_1ps_A2": at(msd, 1.0), "MSD_5ps_A2": at(msd, 5.0),
        "MSD_10ps_A2": at(msd, 10.0), "MSD_50ps_A2": at(msd, 50.0),
        "MSD_100ps_A2": at(msd, 100.0),
        "D_GK_stored_0p5ps": running_at(running_stored, 0.5),
        "D_GK_stored_1ps": running_at(running_stored, 1.0),
        "D_GK_stored_2ps": running_at(running_stored, 2.0),
        "D_GK_stored_5ps": running_at(running_stored, 5.0),
        "D_GK_step_0p5ps": running_at(running_step, 0.5),
        "D_GK_step_1ps": running_at(running_step, 1.0),
        "D_GK_step_2ps": running_at(running_step, 2.0),
        "D_GK_step_5ps": running_at(running_step, 5.0),
        "position_velocity_corr_stored__step": corr(vs_f, step_f),
        "position_velocity_corr_midpoint__step": corr(vmid_f, step_f),
        "position_velocity_cos_stored__step": cos_s,
        "position_velocity_cos_midpoint__step": cos_mid,
        "position_velocity_slope_step_vs_stored": float(slope),
        "position_velocity_slope_step_vs_midpoint": float(slope_mid),
        "position_velocity_RMSE_step_minus_stored_A_ps": rmse_step_vs_stored,
        "position_velocity_RMSE_step_minus_midpoint_A_ps": rmse_step_vs_mid,
        "rot_corr_0p1ps": at(C_rot, 0.1), "rot_corr_0p5ps": at(C_rot, 0.5),
        "rot_corr_1ps": at(C_rot, 1.0), "rot_corr_2ps": at(C_rot, 2.0),
        "rot_corr_5ps": at(C_rot, 5.0),
        "rot_corr_integral_0_20ps_ps": rot_int,
        "rot_corr_zero_crossing_ps": crossing(C_rot, lags_rot, 0.0),
        "D_GK_stored_units_note": "COM velocity converted A/fs -> A/ps (x1000); C(t)=<v(0).v(t)>/3 in A^2/ps^2 already includes the 3D 1/3; D=integral C(t) dt in A^2/ps (corrected Round-15 P0; no second 1/3); plateau mean 10-50 ps",
    }
    arrays = {
        "lag_ps": lags_ps[:max_lag + 1],
        "vacf_stored": C_stored[:max_lag + 1],
        "vacf_stored_norm": (C_stored / C0_stored)[:max_lag + 1],
        "running_D_GK_stored": running_stored,
        "vacf_step": C_step[:max_lag + 1],
        "vacf_step_norm": (C_step / C_step[0])[:max_lag + 1],
        "running_D_GK_step": running_step,
        "msd_A2": msd[:max_lag + 1],
        "rot_lag_ps": lags_rot, "rot_corr": C_rot,
    }
    return out, arrays


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="corrected output directory (default preserves legacy Round-12 path only when omitted)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="0.1 ps cache directory (default runs/round12_traj_cache)")
    ap.add_argument("--skip-trajectory-read", action="store_true",
                    help="require existing caches rather than reading raw trajectories")
    args = ap.parse_args()
    if args.out_dir is not None:
        OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir is not None else ROOT / "runs/round12_traj_cache"
    trajectories = {
        "seed1_B": ROOT / "results/round6_water_linear/B_val0_500ps/trajectory.extxyz",
        "seed2_B": ROOT / "results/round7_water_ind05/B_val0_500ps/trajectory.extxyz",
        "seed3_B": ROOT / "results/round11/water_three_seed/rollouts/B_val0_2p5ns/trajectory.extxyz",
        "official": ROOT / "results/round11/official_trajcast/traj_published_matched_val0_500ps/trajectory.extxyz",
    }
    masses = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
    rows = []
    all_arrays = {}
    for name, path in trajectories.items():
        t0 = time.time()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{name}_0p1ps_wrapped.npz"
        if cache.exists():
            cd = np.load(cache); q = cd["q"]; v = cd["v"]; cell = cd["cell"]
            print(f"[traj] cached {name} frames={len(q)}", flush=True)
        else:
            if args.skip_trajectory_read:
                raise FileNotFoundError(cache)
            print(f"[traj] reading {name} {path}", flush=True)
            q, v, cell, frames_read = read_sampled_extxyz(path, stride=STRIDE,
                                                         max_frames=int(MAX_FRAMES_PS * 1000 / 5.0) + 1)
            np.savez_compressed(cache, q=q.astype(np.float32), v=v.astype(np.float32), cell=cell)
        start = int(round(THERM_PS / DT_PS))
        q = q[start:]; v = v[start:]
        print(f"[traj] {name} sampled frames={len(q)} cell_diag={np.diag(cell).tolist()} read_s={time.time()-t0:.1f}", flush=True)
        row, arrays = analyze_series(name, q, v, cell, masses, name)
        row["source"] = str(path)
        row["sampling_stride_frames"] = STRIDE
        row["thermalization_ps"] = THERM_PS
        rows.append(row)
        for k, a in arrays.items():
            all_arrays[f"{name}__{k}"] = a
        print(f"[traj] {name} done in {time.time()-t0:.1f}s D_GK_stored={row['D_GK_stored_A2_ps']:.4f} D_GK_step={row['D_GK_step_A2_ps']:.4f} D_MSD={row['D_MSD_fit_10_90ps_A2_ps']} corr_step_stored={row['position_velocity_corr_stored__step']:.3f}", flush=True)
    # reference MD matched 0.1 ps cache
    ref_path = ROOT / "results/round10_collective_cache/water_prim_reference_2p5ns.npz"
    if ref_path.exists():
        print(f"[traj] reference cache {ref_path}", flush=True)
        qr, vr, cellr = sample_reference_npz(ref_path, MAX_FRAMES_PS, THERM_PS)
        row, arrays = analyze_series("reference_MD_192", qr, vr, cellr, masses, "reference_MD_192")
        row["source"] = str(ref_path)
        row["sampling_stride_frames"] = "cache_0.1ps"
        row["thermalization_ps"] = THERM_PS
        rows.append(row)
        for k, a in arrays.items():
            all_arrays[f"reference_MD_192__{k}"] = a
        print(f"[traj] reference done D_GK_stored={row['D_GK_stored_A2_ps']:.4f} D_MSD={row['D_MSD_fit_10_90ps_A2_ps']}", flush=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT / "trajectory_consistency_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT / "trajectory_running_integrals.npz", **all_arrays)
    C.write_json(OUT / "trajectory_consistency_summary.json", {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "window": "20-500 ps production, 0.1 ps sampling, 4801 frames",
        "notes": [
            "COM velocity is mass-weighted molecular COM velocity from stored velocities; units converted A/fs -> A/ps.",
            "v_step(t)=[R_COM(t+0.1ps)-R_COM(t)]/0.1ps from unwrapped molecular COM positions.",
            "CORRECTED Round-15 P0: C(t)=<v(0).v(t)>/3 (A^2/ps^2, already 3D-averaged); D_GK = integral_0^tau C(t) dt (no extra 1/3); plateau mean over 10-50 ps lags; D_MSD linear fit of COM MSD 10-90 ps /6 (independent path unchanged).",
            "Rotation correlation uses body frame from initial O-H geometry per frame with minimum-image bonds; averaged over molecules.",
            "Reference MD uses existing 0.1ps-sampled cache of the formal 192-atom 2.5ns NVT CSVR reference trajectory (20-500 ps matching window).",
            "Sampling at 0.1 ps aliases fast velocity autocorrelation; direct comparison of stored vs interval-derived velocity is quantified, not assumed error-free.",
        ],
        "rows": rows,
    })
    print("TRAJECTORY ANALYSIS DONE", flush=True)


if __name__ == "__main__":
    main()
