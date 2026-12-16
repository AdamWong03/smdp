"""Round 10 task 1: analysis of 500 ps 2x2x2 Water supercell rollouts.

Reference: 1536-atom Water supercell Reference MD (same length, 500 ps).
Model trajectories: A, orig_B (relative cutoff), fixed_B (fixed physical).
Metrics: RDF, molecular kinetic partition, oxygen MSD / block diffusion,
molecular-COM VACF, topology exchange events, temperature/Maxwell ratios.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_com_coupling import pair_rdf  # noqa: E402
from analysis_v2 import (minimum_image, unwrap_trajectory, msd_3d,
                         fit_diffusion, block_diffusion)  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402
from analyze_collective_dynamics_v2 import sample_extxyz, sample_lammps  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
BASE = ROOT / "results/round10_water_super_500ps"
REF_DUMP = ROOT / "size_generalization/traj.super.water.long.dump"
CACHE = ROOT / "results/round10_super500_cache"
REF_D = 0.2249
REF_D_STD = 0.0163


def get_model_arrays(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = BASE / name / "trajectory.extxyz"
    npz = CACHE / f"{name}.npz"
    if npz.exists():
        d = np.load(npz)
        return d["q"], d["v"], d["cell"], d["mask"], float(d["dt_ps"])
    q, v, cell, mask, dt_ps = sample_extxyz(
        out, stride=20, dt_ps=0.005, species_Z=8)
    np.savez(npz, q=q.astype(np.float32), v=v.astype(np.float32),
             cell=cell, mask=mask, dt_ps=dt_ps)
    return q, v, cell, mask, dt_ps


def get_ref_arrays():
    CACHE.mkdir(parents=True, exist_ok=True)
    npz = CACHE / "reference_500ps.npz"
    if npz.exists():
        d = np.load(npz)
        return d["q"], d["v"], d["cell"], d["mask"], float(d["dt_ps"])
    q, v, cell, mask, dt_ps = sample_lammps(
        REF_DUMP, stride=1, dt_ps=0.1, species_type=1, vscale=1.0)
    np.savez(npz, q=q.astype(np.float32), v=v.astype(np.float32),
             cell=cell, mask=mask, dt_ps=dt_ps)
    return q, v, cell, mask, dt_ps


def rdf_rmse(a, b):
    out = {}
    for pair in a:
        r = np.asarray(a[pair]["r_A"])
        g = np.asarray(a[pair]["g"])
        rr = np.asarray(b[pair]["r_A"])
        rg = np.asarray(b[pair]["g"])
        mask = (r > 1.2) & (r <= r[-1])
        out[pair] = float(np.sqrt(np.mean(
            (g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return out


def molecular_com_velocity(v, z, masses):
    # Water atom ordering is O,H,H repeating.
    T, N, _ = v.shape
    n_mol = N // 3
    v = v.reshape(T, n_mol, 3, 3).astype(np.float64)
    m = masses.reshape(n_mol, 3)
    return (v * m[None, :, :, None]).sum(axis=2) / m.sum(axis=1)[None, :, None]


def vacf_fft(vc, dt_ps):
    # vc [T, M, 3] centered; average normalized ACF over molecules/components
    x = vc - vc.mean(axis=0, keepdims=True)
    T = x.shape[0]
    nfft = 1 << (2 * T - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft, axis=0)
    acf = np.fft.irfft(fx * np.conj(fx), n=nfft, axis=0)[:T]
    counts = np.arange(T, 0, -1)[:, None, None]
    acf = acf / counts
    mean = acf.mean(axis=(1, 2))
    return mean / mean[0], np.arange(T) * dt_ps


def analyze(name, q, v, cell, mask, dt_ps, ref_rdf, timings):
    z = np.empty(q.shape[1], dtype=np.int64)
    z[:] = 1
    z[mask] = 8
    masses = np.where(z == 1, 1.008, 15.999)
    T = q.shape[0]
    M = int(mask.sum())
    dur_ps = (T - 1) * dt_ps
    # temperature & Maxwell velocity ratios
    dof = 3 * len(z) - 6
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2,
                                      axis=(1, 2))
    temp = 2 * ke / (dof * KB)
    vel = {}
    for label, m in (("O", z == 8), ("H", z == 1)):
        comps = v[:, m, :].reshape(-1)
        expected = float(np.sqrt(KB * temp.mean() /
                                 (float(np.mean(masses[m])) * KINETIC_TO_EV)))
        vel[label] = {"std_A_fs": float(comps.std()),
                      "expected_maxwell_std_A_fs": expected,
                      "ratio": float(comps.std() / expected)}
    # kinetic partition (sample 250 frames)
    ms = max(1, T // 250)
    mol = np.repeat(np.arange(len(z) // 3), 3)
    motions = {k: [] for k in ("translation_eV", "rotation_eV",
                               "internal_eV", "total_KE_eV")}
    bonds, angles = [], []
    for i in range(0, T, ms):
        out = motion_partition(q[i][None].astype(np.float64),
                               v[i][None].astype(np.float64),
                               cell, z, masses, mol)
        for k in motions:
            motions[k].append(float(out[k][0]))
        bonds.append(float(np.mean(out["bond_lengths_A"])))
        angles.append(float(np.mean(out["angles_deg"])))
    kin = {k: float(np.mean(x)) for k, x in motions.items()}
    kin_std = {k: float(np.std(x)) for k, x in motions.items()}
    # RDF on 250 frames
    rs = max(1, T // 250)
    sample = q[::rs].astype(np.float64)
    rmax, bins = 6.2, 155
    rdf = {}
    for pname, m1, m2, same in (
            ("O-O", z == 8, z == 8, True),
            ("O-H", z == 8, z == 1, False),
            ("H-H", z == 1, z == 1, True)):
        r, g = pair_rdf(sample, cell, np.where(m1)[0], np.where(m2)[0],
                        rmax, bins, same)
        rdf[pname] = {"r_A": r.tolist(), "g": g.tolist()}
    rmse = rdf_rmse(rdf, ref_rdf)
    peaks = {}
    for pname in rdf:
        rr = np.asarray(rdf[pname]["r_A"])
        gg = np.asarray(rdf[pname]["g"])
        peaks[pname] = {"r_peak_A": float(rr[int(gg.argmax())]),
                        "g_peak": float(gg.max())}
    # MSD of oxygen, sampled 0.1 ps (full T frames)
    o = z == 8
    unwrapped = unwrap_trajectory(q[:, o, :].astype(np.float64), cell)
    msd = msd_3d(unwrapped)
    time_ps = np.arange(len(msd)) * dt_ps
    fits = fit_diffusion(msd, dt_ps * 1000.0,
                         [(10.0, 100.0), (50.0, 400.0),
                          (100.0, 400.0), (100.0, 500.0)])
    blocks = block_diffusion(unwrapped, cell, dt_ps * 1000.0,
                             100.0, 10.0, 90.0)
    # VACF molecular COM (all molecules)
    val = np.asarray(v, dtype=np.float64)
    vc = molecular_com_velocity(val, z, masses)
    acf, lags = vacf_fft(vc, dt_ps)
    mask_lag = lags <= 5.0
    # integral to 1 ps and first zero
    mask1 = lags <= 1.0
    integ1 = float(np.trapezoid(acf[mask1], lags[mask1]))
    neg = np.where(acf[1:] < 0)[0]
    zero = float(lags[neg[0] + 1]) if len(neg) else None
    # topology exchange events (same rule as detect_water_events, 0.1 ps sampling)
    h = np.where(z == 1)[0]
    assigned_o = 3 * (h // 3)
    qf = q.astype(np.float64)
    counts = np.zeros(T, dtype=int)
    max_assigned = 0.0
    for i in range(T):
        d = minimum_image((qf[i, h] - qf[i, assigned_o]).reshape(-1, 3), cell)
        assigned = np.linalg.norm(d, axis=1)
        max_assigned = max(max_assigned, float(assigned.max()))
        bad = np.where(assigned > 1.3)[0]
        if len(bad):
            dist = np.linalg.norm(minimum_image(
                (qf[i, o][None, :, :] - qf[i, h[bad]][:, None, :]).reshape(-1, 3),
                cell).reshape(len(bad), int(o.sum()), 3), axis=-1)
            nearest = dist.min(axis=1)
            counts[i] = int((nearest < 1.3).sum())
    first = None
    for i in range(1, T):
        if counts[i] > 0 and counts[i - 1] > 0:
            first = float((i - 1) * dt_ps)
            break
    # coarse VACF values
    crude = {}
    for l in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        idx = min(int(round(l / dt_ps)), len(acf) - 1)
        crude[str(l)] = float(acf[idx])
    return {
        "name": name, "frames_sampled": int(T), "dt_ps": dt_ps,
        "duration_ps": float(dur_ps), "atoms": int(len(z)),
        "T_K": {"mean": float(temp.mean()), "std": float(temp.std()),
                "min": float(temp.min()), "max": float(temp.max())},
        "velocity_distribution": vel,
        "kinetic_partition_eV": kin, "kinetic_partition_std_eV": kin_std,
        "bond_length_A": float(np.mean(bonds)),
        "angle_deg": float(np.mean(angles)),
        "RDF_RMSE_vs_reference": rmse, "RDF_peaks": peaks,
        "RMSD_end_A": None,
        "oxygen_msd": {
            "msd_1ps_A2": float(np.interp(1.0, time_ps, msd)),
            "msd_10ps_A2": float(np.interp(10.0, time_ps, msd)),
            "msd_100ps_A2": float(np.interp(100.0, time_ps, msd)),
            "msd_end_A2": float(msd[-1]),
            "fits": fits, "blocks": blocks,
        },
        "molecular_com_VACF": {
            "integral_0_1ps_ps": integ1,
            "first_zero_ps": zero,
            "values": crude,
        },
        "topology_events": {
            "first_sustained_exchange_ps": first,
            "max_exchange_count": int(counts.max()),
            "final_exchange_count": int(counts[-1]),
            "max_assigned_OH_A": max_assigned,
        },
        "timing": timings.get(name),
    }


def parse_timing(name):
    log = ROOT / f"logs/round10_water_super_{name}_500ps.log"
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore").replace("\r", "\n")
    # last completed progress line / elapsed seconds if present
    m = re.findall(r"100000/100000 \[([0-9:]+)<", txt)
    seconds = None
    if m:
        parts = [int(x) for x in m[-1].split(":")]
        seconds = 0
        for p in parts:
            seconds = seconds * 60 + p
    return {"log": str(log), "progress_elapsed_seconds": seconds,
            "seconds_per_step": (seconds / 100000.0) if seconds else None}


def main():
    ref = json.load(open(ROOT / "size_generalization/water_super_reference.json"))
    ref_rdf = ref["rdf"]
    results = {"reference": {}, "models": {}}
    print("loading reference", flush=True)
    q, v, cell, mask, dt_ps = get_ref_arrays()
    results["reference"] = analyze("reference", q, v, cell, mask, dt_ps,
                                   ref_rdf, {})
    results["reference"]["reference_D_A2_per_ps"] = REF_D
    results["reference"]["reference_D_std_A2_per_ps"] = REF_D_STD
    for name in ("A", "orig_B", "fixed_B"):
        d = BASE / name
        if not (d / "COMPLETED").exists() or not (d / "trajectory.extxyz").exists():
            print("skip incomplete", name, flush=True)
            continue
        print("processing", name, flush=True)
        q, v, cell, mask, dt_ps = get_model_arrays(name)
        results["models"][name] = analyze(
            name, q, v, cell, mask, dt_ps, ref_rdf,
            {name: parse_timing(name)})
        (ROOT / "ROUND10_WATER_SUPER_500PS_ANALYSIS.json").write_text(
            json.dumps(results, indent=2) + "\n")
    (ROOT / "ROUND10_WATER_SUPER_500PS_ANALYSIS.json").write_text(
        json.dumps(results, indent=2) + "\n")
    print(json.dumps({
        "reference_D": results["reference"]["oxygen_msd"]["blocks"],
        "models": {k: {
            "RDF_RMSE": v["RDF_RMSE_vs_reference"],
            "block_D": v["oxygen_msd"]["blocks"],
            "KE": v["kinetic_partition_eV"],
            "events": v["topology_events"],
        } for k, v in results["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
