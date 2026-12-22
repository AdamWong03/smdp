"""Supplementary 100 ps trajectory metrics: COM/O MSD D, rotational correlation,
topology/max O-H and nearest-O changes, using 0.1 ps sampling (stride=20 at 5 fs).

Works for Stage-2/Official trajectories (extxyz) and Reference MD npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_trajectory_consistency as T12
import round13_common as R13

DT_PS = 0.1
T12.DT_PS = DT_PS


def mic(vec, cell):
    frac = vec @ np.linalg.inv(cell)
    frac = frac - np.rint(frac)
    return frac @ cell


def fit_at(msd, lo, hi):
    return T12.fit_msd_diffusion(msd, DT_PS, lo, hi)


def first_crossing(arr, lags, level):
    idx = np.where(np.asarray(arr) <= level)[0]
    return float(lags[idx[0]]) if len(idx) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extxyz", type=Path, default=None)
    ap.add_argument("--reference-npz", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--thermalization-ps", type=float, default=20.0)
    ap.add_argument("--duration-ps", type=float, default=100.0)
    ap.add_argument("--fit-lo", type=float, default=10.0)
    ap.add_argument("--fit-hi", type=float, default=60.0)
    ap.add_argument("--max-lag-rot-ps", type=float, default=20.0)
    args = ap.parse_args()
    if bool(args.extxyz) == bool(args.reference_npz):
        raise ValueError("provide exactly one of --extxyz or --reference-npz")
    if args.extxyz:
        max_frames = int(round(args.duration_ps / 0.005)) + 1  # 20001 for 5 fs
        q_all, v_all, cell, frames_read = T12.read_sampled_extxyz(
            Path(args.extxyz), stride=20, max_frames=max_frames)
        source = str(args.extxyz)
        source_kind = "extxyz"
        n_frames_total = frames_read
    else:
        d = np.load(args.reference_npz)
        n = int(round(args.duration_ps / DT_PS)) + 1
        q_all = d["q"][:n].astype(np.float64)
        v_all = d["v"][:n].astype(np.float64)
        cell = d["cell"].astype(np.float64)
        source = str(args.reference_npz)
        source_kind = "reference_npz"
        n_frames_total = int(d["q"].shape[0])
    q_all = np.asarray(q_all, dtype=np.float64)
    n = len(q_all)
    if n < 10:
        raise ValueError(f"too few frames: {n}")
    start = int(round(args.thermalization_ps / DT_PS))
    q = q_all[start:]
    T = len(q)
    z = np.where(np.arange(q.shape[1]) % 3 == 0, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999)
    lags_ps = np.arange(T) * DT_PS
    # COM and oxygen MSD
    com = T12.molecule_com_positions(q, masses, cell)  # [M,T,3] unwrapped
    msd_com = T12.msd_from_positions(com)
    oxygen = T12.unwrap_positions(q[:, ::3, :], cell).transpose(1, 0, 2)
    msd_o = T12.msd_from_positions(oxygen)
    D_com = fit_at(msd_com, args.fit_lo, args.fit_hi)
    D_o = fit_at(msd_o, args.fit_lo, args.fit_hi)
    D_com_10_40 = fit_at(msd_com, 10.0, 40.0)
    # rotational correlation
    c_rot = T12.rotational_correlation(q, cell, args.max_lag_rot_ps)
    rot_lags = np.arange(len(c_rot)) * DT_PS
    def at(arr, t):
        i = int(round(t / DT_PS))
        return float(arr[i]) if 0 <= i < len(arr) else None
    rot_int = float(np.trapz(c_rot, rot_lags)) if len(c_rot) > 1 else None
    rot_e = first_crossing(c_rot, rot_lags, math.exp(-1.0))
    rot_zero = first_crossing(c_rot, rot_lags, 0.0)
    # topology / OH
    qprod = q  # production [T,192,3]
    o = qprod[:, 0::3, :]
    h1 = qprod[:, 1::3, :]
    h2 = qprod[:, 2::3, :]
    d1 = np.linalg.norm(mic(h1 - o, cell), axis=-1)
    d2 = np.linalg.norm(mic(h2 - o, cell), axis=-1)
    oh = np.stack([d1, d2], axis=-1)  # [T,M,2]
    max_oh = float(oh.max())
    gt = oh > 1.3
    n_frames_gt = int(np.any(gt, axis=(1, 2)).sum())
    total_bond_frames_gt = int(gt.sum())
    first_gt = None
    idx_gt = np.where(np.any(gt, axis=(1, 2)))[0]
    if len(idx_gt):
        first_gt = float(args.thermalization_ps + idx_gt[0] * DT_PS)
    # nearest-O identity changes for all H
    h = qprod[:, 1::3, :]  # placeholder shape [T,M,3]
    h = np.concatenate([h, qprod[:, 2::3, :]], axis=1)  # [T,2M,3]
    # compute in frames to limit memory
    changed_counts = []
    max_nearest = 0.0
    for t in range(T):
        vec = mic(h[t, :, None, :] - o[t, None, :, :], cell)  # [2M,M,3]
        dist = np.linalg.norm(vec, axis=-1)
        nearest = np.argmin(dist, axis=1)
        orig = np.concatenate([np.arange(64), np.arange(64)])
        changed_counts.append(int(np.sum(nearest != orig)))
        max_nearest = max(max_nearest, float(dist[np.arange(128), orig].max()))
    changed_counts = np.asarray(changed_counts)
    result = {
        "source": source, "source_kind": source_kind, "n_total_frames": int(n_frames_total),
        "dt_sampling_ps": DT_PS, "duration_ps": float((n - 1) * DT_PS),
        "thermalization_ps": float(args.thermalization_ps),
        "production_frames": int(T), "production_duration_ps": float((T - 1) * DT_PS),
        "D_COM_fit_A2_ps": D_com, "D_COM_fit_10_40_A2_ps": D_com_10_40,
        "D_oxygen_fit_A2_ps": D_o,
        "fit_interval_ps": [float(args.fit_lo), float(args.fit_hi)],
        "msd_com_10ps_A2": float(msd_com[min(len(msd_com)-1, 100)]),
        "msd_com_40ps_A2": float(msd_com[min(len(msd_com)-1, 400)]),
        "msd_com_60ps_A2": float(msd_com[min(len(msd_com)-1, 600)]),
        "max_original_OH_A": max_oh,
        "n_frames_with_original_OH_gt1p3": n_frames_gt,
        "total_bond_frames_original_OH_gt1p3": total_bond_frames_gt,
        "first_original_OH_gt1p3_ps": first_gt,
        "max_nearest_OH_A": float(max_nearest),
        "total_nearest_O_changed_events": int(changed_counts.sum()),
        "n_frames_with_nearest_O_changed": int(np.sum(changed_counts > 0)),
        "max_nearest_O_changed_any_frame": int(changed_counts.max()),
        "rot_corr_0p5ps": at(c_rot, 0.5), "rot_corr_1ps": at(c_rot, 1.0),
        "rot_corr_2ps": at(c_rot, 2.0), "rot_corr_5ps": at(c_rot, 5.0),
        "rot_corr_integral_0_20ps_ps": rot_int,
        "rot_corr_e_fold_ps": rot_e, "rot_corr_zero_crossing_ps": rot_zero,
        "rot_lag_ps": rot_lags.tolist(), "rot_corr": np.asarray(c_rot).tolist(),
    }
    R13.write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("rot_lag_ps", "rot_corr")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
