"""Unified P2 trajectory analysis for Round-15 arms and frozen original B.

Reads pre-extracted float32 positions/velocities arrays (5 fs, 100001 frames,
0..500 ps) and computes pre-registered metrics:
  * oxygen 3D MSD: 20 ps thermalization, complete 100 ps blocks (4 blocks),
    10-90 ps linear fit, slope/6; per-trajectory mean D and abs error vs
    fixed reference D=0.189463 A^2/ps;
  * temperature and translation/rotation/internal/total kinetic energy mean/std;
  * O-O RDF RMSE vs same-window 20-500 ps Reference MD (0.5 ps frame stride);
  * orientation correlation integral 0-20 ps vs same-window Reference MD;
  * topology events (official exchange criterion) and max assigned O-H;
  * production-period COM MSD(1 ps)/[10*COM MSD(0.1 ps)] auxiliary;
  * per-trajectory summary JSON + arrays (RDF, MSD blocks).

No model selection uses the auxiliary COM ratio; no VAL/TEST data are read here.
"""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
sys.path.insert(0, str(R.REPO / "code/h1h2"))
import round12_trajectory_consistency as T12
from analysis_v2 import unwrap_trajectory, msd_3d, fit_diffusion, molecule_com, minimum_image
from physics.units import KINETIC_TO_EV, KB_EV_PER_K
from physics.water_motion import motion_partition

D_REF = 0.189463
D_REF_STD = 0.029100
AN_DIR = R.OUT / "p2_rollouts" / "analysis"
REF_NPZ = R.OUT / "p2_reference_same_window.npz"


def rdf_oo_fast(q, cell, rmax=6.2, bins=155, chunk=128):
    q = np.asarray(q, dtype=np.float64)
    o = q[:, ::3, :]  # O,H,H atom order verified
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    inv = np.linalg.inv(cell)
    edges = np.linspace(0.0, rmax, bins + 1)
    hist = np.zeros(bins, dtype=np.float64)
    iu, ju = np.triu_indices(o.shape[1], k=1)
    for start in range(0, len(o), chunk):
        oc = o[start:start + chunk]
        delta = oc[:, iu, :] - oc[:, ju, :]
        frac = delta @ inv
        frac -= np.rint(frac)
        d = np.linalg.norm(frac @ cell, axis=-1)
        h, _ = np.histogram(d, bins=edges)
        hist += h * 2.0
    centers = 0.5 * (edges[1:] + edges[:-1])
    shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    vol = abs(np.linalg.det(cell))
    density = (o.shape[1] - 1) / vol
    norm = len(o) * o.shape[1] * density * shell
    return centers, hist / np.maximum(norm, np.finfo(float).tiny)


def exchange_events_chunked(q, cell, stride=20, chunk=256, threshold=1.3):
    """Full-trajectory official water exchange detector (strided to 0.1 ps)."""
    qs = np.asarray(q[::stride], dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    inv = np.linalg.inv(cell)
    T = len(qs)
    counts = np.zeros(T, dtype=np.int64)
    max_assigned = 0.0
    def mic(v):
        f = v @ inv
        f -= np.rint(f)
        return f @ cell
    for start in range(0, T, chunk):
        qc = qs[start:start + chunk]
        o = qc[:, 0::3, :]
        h1 = qc[:, 1::3, :]; h2 = qc[:, 2::3, :]
        h = np.concatenate([h1, h2], axis=1)
        nm = o.shape[1]
        da = np.linalg.norm(mic(np.concatenate([h[:, :nm] - o, h[:, nm:] - o], axis=1)), axis=-1)
        dists = np.linalg.norm(mic(h[:, :, None, :] - o[:, None, :, :]), axis=-1)
        nearest = dists.min(axis=-1)
        ex_h = (da > threshold) & (nearest < threshold)
        counts[start:start + len(qc)] = (ex_h[:, :nm] | ex_h[:, nm:]).sum(axis=1)
        max_assigned = max(max_assigned, float(da.max()))
    first = None
    for i in range(1, T):
        if counts[i] > 0 and counts[i - 1] > 0:
            first = float((i - 1) * 0.1)
            break
    return {
        "stride_frames_5fs": int(stride), "dt_ps": 0.1, "frames": int(T),
        "duration_ps": float((T - 1) * 0.1),
        "first_sustained_exchange_ps": first,
        "sustained_exchange_present": bool(first is not None),
        "max_assigned_OH_A": float(max_assigned),
        "max_exchange_count": int(counts.max()),
        "final_exchange_count": int(counts[-1]),
        "n_samples_with_exchange": int((counts > 0).sum()),
        "exchange_count_series": counts.tolist(),
    }


def ke_temperature_stats(q_prod, v_prod, cell, chunk=4096):
    n_atoms = q_prod.shape[1]
    z = np.where(np.arange(n_atoms) % 3 == 0, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(n_atoms // 3), 3)
    keys = ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]
    s = {k: 0.0 for k in keys}; ss = {k: 0.0 for k in keys}
    n_total = len(q_prod)
    for start in range(0, n_total, chunk):
        end = min(n_total, start + chunk)
        mp = motion_partition(
            np.asarray(q_prod[start:end], dtype=np.float64),
            np.asarray(v_prod[start:end], dtype=np.float64),
            cell, z, masses, mol)
        for k in keys:
            a = np.asarray(mp[k], dtype=np.float64)
            s[k] += float(a.sum()); ss[k] += float((a * a).sum())
    n = float(n_total)
    out = {"frames": int(n_total), "per_frame_values": {}}
    for k in keys:
        mean = s[k] / n
        var = max(ss[k] / n - mean * mean, 0.0)
        out["per_frame_values"][k] = {"mean": mean, "std": math.sqrt(var)}
    # Temperature from total KE per frame mean/std: T = 2 KE / ((3N-6) kB)
    tot_mean = s["total_KE_eV"] / n
    tot_std = math.sqrt(max(ss["total_KE_eV"] / n - tot_mean ** 2, 0.0))
    factor = 2.0 / ((3 * n_atoms - 6) * KB_EV_PER_K)
    out["temperature_K"] = {"mean": tot_mean * factor, "std": tot_std * factor,
                            "extra_dof": 6}
    out["energy_identity_note"] = "translation+rotation+internal=total kinetic energy enforced by motion_partition"
    return out


def oxygen_block_diffusion(q_prod, cell, block_ps=100.0, fit_lo=10.0, fit_hi=90.0, dt_fs=5.0):
    o = q_prod[:, ::3, :]
    unwrapped = unwrap_trajectory(o, cell)
    block_frames = int(round(block_ps * 1000.0 / dt_fs))
    fits = []
    for begin in range(0, len(unwrapped) - block_frames + 1, block_frames):
        seg = unwrapped[begin:begin + block_frames]
        msd = msd_3d(seg)
        fit = fit_diffusion(msd, dt_fs, [(fit_lo, fit_hi)])[0]
        if "error" in fit:
            raise RuntimeError(f"oxygen block fit failed: {fit}")
        fits.append({"block_index": len(fits), "start_ps": 20.0 + begin * dt_fs / 1000.0,
                     "clean_duration_ps": float((len(seg) - 1) * dt_fs / 1000.0),
                     "D_A2_per_ps": fit["D_A2_per_ps"], "slope_A2_per_ps": fit["slope_A2_per_ps"],
                     "r2": fit.get("r2"), "n_fit_points": fit["n"]})
    vals = np.array([f["D_A2_per_ps"] for f in fits], dtype=np.float64)
    return {
        "thermalization_ps": 20.0, "block_ps": block_ps,
        "fit_interval_ps": [fit_lo, fit_hi], "slope_divisor": 6.0,
        "n_complete_blocks": int(len(vals)),
        "D_mean_A2_per_ps": float(vals.mean()),
        "D_std_A2_per_ps": float(vals.std()),
        "D_abs_error_vs_0.189463": abs(float(vals.mean()) - D_REF),
        "blocks": fits,
    }


def analyze_arrays(seed_name, seed, arm, state, q_path, v_path, cell,
                   result_pointer=None, frames_expected=100001):
    t0 = time.time()
    q = np.load(q_path, mmap_mode="r")
    v = np.load(v_path, mmap_mode="r")
    if len(q) != frames_expected or len(v) != frames_expected:
        valid = min(len(q), len(v)) if result_pointer and result_pointer.get("steps") else frames_expected
        raise RuntimeError(f"unexpected array frames {len(q)}/{len(v)} expected {frames_expected}")
    finite = bool(np.isfinite(q).all() and np.isfinite(v).all())
    if not finite:
        raise RuntimeError("non-finite positions/velocities in completed trajectory")
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    # Production 20-500 ps inclusive at 5 fs (96001 frames)
    i0 = 4000
    qp = np.asarray(q[i0:100001], dtype=np.float64)
    vp = np.asarray(v[i0:100001], dtype=np.float64)
    D = oxygen_block_diffusion(qp, cell)
    keT = ke_temperature_stats(qp, vp, cell)
    # Same-window reference arrays
    ref = np.load(REF_NPZ)
    ref_r = np.asarray(ref["rdf_r"], dtype=np.float64)
    ref_g = np.asarray(ref["rdf_g"], dtype=np.float64)
    # O-O RDF production stride100 frames5fs = 0.5 ps; frames 4000..100000 step100 -> 961 frames
    rdf_q = np.asarray(q[4000:100001:100], dtype=np.float64)
    r, g = rdf_oo_fast(rdf_q, cell)
    mask = (r > 1.2) & (r <= r[-1])
    rdf_rmse = float(np.sqrt(np.mean((g[mask] - np.interp(r, ref_r, ref_g)[mask]) ** 2)))
    rdf_abs_dev = abs(rdf_rmse)
    # orientation integral on 0.1 ps production samples (4801 frames)
    q01 = np.asarray(q[4000:100001:20], dtype=np.float64)
    c_rot = T12.rotational_correlation(q01, cell, 20.0)
    lags_rot = np.arange(len(c_rot)) * 0.1
    rot_int = float(np.trapz(c_rot, lags_rot))
    ref_rot_int = float(ref["rot_integral"])
    rot_abs_dev = abs(rot_int - ref_rot_int)
    # Topology full 0-500 ps at 0.1 ps (5001 samples)
    ev = exchange_events_chunked(q, cell, stride=20)
    # COM MSD auxiliary production 0.1 ps; robust molecule COM
    n_atoms = q.shape[1]
    z = np.where(np.arange(n_atoms) % 3 == 0, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(n_atoms // 3), 3)
    com01 = molecule_com(q01, masses, mol, cell)
    com_un = unwrap_trajectory(com01, cell)
    com_msd = msd_3d(com_un)
    msd_0p1 = float(com_msd[1]); msd_1p0 = float(com_msd[10])
    ratio = msd_1p0 / (10.0 * msd_0p1) if msd_0p1 > 0 else None
    out = {
        "seed_name": seed_name, "seed": seed, "arm": arm, "initial": state,
        "q_path": str(q_path), "v_path": str(v_path),
        "frames": int(len(q)), "duration_ps": 500.0, "dt_fs": 5.0,
        "finite": finite,
        "D_oxygen_100ps_blocks": D,
        "D_raw_A2_per_ps": D["D_mean_A2_per_ps"],
        "D_abs_error_vs_0.189463": D["D_abs_error_vs_0.189463"],
        "reference_D_A2_per_ps": D_REF,
        "reference_D_std_A2_per_ps": D_REF_STD,
        "temperature_and_KE": keT,
        "rdf_OO": {
            "pair": "O-O", "rmax_A": 6.2, "bins": 155,
            "candidate_frames_stride_frames_5fs": 100,
            "candidate_frames": int(len(rdf_q)),
            "reference": str(REF_NPZ),
            "reference_window_ps": [20.0, 500.0],
            "rmse_vs_same_window_reference": rdf_rmse,
            "abs_deviation_vs_same_window_reference": rdf_abs_dev,
        },
        "orientation_correlation": {
            "lag_window_ps": [0.0, 20.0], "dt_ps": 0.1,
            "integral_0_20ps_ps": rot_int,
            "reference_same_window_integral_0_20ps_ps": ref_rot_int,
            "abs_deviation_vs_same_window_reference": rot_abs_dev,
            "c0": float(c_rot[0]),
        },
        "topology_events": {
            "detector": "official O-H exchange criterion; assigned O-H >1.3 A and nearest alternative O <1.3 A; sustained two consecutive 0.1ps samples",
            "stride_frames_5fs": 20,
            "first_sustained_exchange_ps": ev["first_sustained_exchange_ps"],
            "sustained_exchange_present": ev["sustained_exchange_present"],
            "max_assigned_OH_A": ev["max_assigned_OH_A"],
            "max_exchange_count": ev["max_exchange_count"],
            "final_exchange_count": ev["final_exchange_count"],
            "n_samples_with_exchange": ev["n_samples_with_exchange"],
        },
        "com_msd_auxiliary": {
            "numerator_lag_ps": 1.0, "denominator_lag_ps": 0.1,
            "msd_1ps_A2": msd_1p0, "msd_0p1ps_A2": msd_0p1,
            "ratio_1ps_over_10x_0p1ps": ratio,
            "note": "production-period whole-trajectory auxiliary only; not used for model selection",
        },
        "elapsed_s": time.time() - t0,
    }
    # Save arrays/events separately (JSON summary remains compact)
    return out, {"rdf_r": r, "rdf_g": g, "rot_lag_ps": lags_rot, "rot_corr": c_rot,
                 "com_msd_A2": com_msd, "exchange_count_series": np.asarray(ev["exchange_count_series"])}


def write_analysis(seed_name, seed, arm, state, out, arrays, extra_dir):
    d = extra_dir / f"{seed_name}_{arm}_{state}"
    d.mkdir(parents=True, exist_ok=True)
    R.write_json(d / "metrics.json", out)
    np.savez(d / "metric_arrays.npz", **arrays)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="optional seed_arm_state filter")
    args = ap.parse_args()
    torch_cfg = R.load_config()
    AN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    # baseline arrays
    base_dir = R.OUT / "p2_rollouts" / "baseline_arrays"
    for seed in R.SEED_ORDER:
        for state in ("val0", "val600"):
            name = f"{seed}_B_{state}"
            if args.only and args.only != name:
                continue
            qp = base_dir / f"{name}_positions.f32.npy"
            vp = base_dir / f"{name}_velocities.f32.npy"
            meta = base_dir / f"{name}.json"
            if not (qp.exists() and vp.exists() and meta.exists()):
                print(json.dumps({"event": "skip_missing_baseline", "name": name}), flush=True)
                continue
            m = json.loads(meta.read_text())
            out, arrays = analyze_arrays(seed, int(torch_cfg["p1_training"]["seeds"][seed]),
                                         "B", state, qp, vp, m["cell"])
            write_analysis(seed, int(torch_cfg["p1_training"]["seeds"][seed]), "B", state,
                           out, arrays, AN_DIR)
            rows.append(out)
            print(json.dumps({"event": "analyzed", "name": name,
                              "D": out["D_raw_A2_per_ps"],
                              "rdf_rmse": out["rdf_OO"]["rmse_vs_same_window_reference"],
                              "rot_int": out["orientation_correlation"]["integral_0_20ps_ps"],
                              "event_first": out["topology_events"]["first_sustained_exchange_ps"],
                              "elapsed": out["elapsed_s"]}), flush=True)
    # New arms completed
    roll_root = R.OUT / "p2_rollouts" / "rollouts"
    for seed in R.SEED_ORDER:
        for arm in R.ARM_ORDER:
            arm_dir = roll_root / f"{seed}_{arm}"
            if not (arm_dir / "ARM_COMPLETED").exists():
                continue
            for state in ("val0", "val600"):
                name = f"{seed}_{arm}_{state}"
                if args.only and args.only != name:
                    continue
                d = arm_dir / state
                qp = d / "positions.f32.npy"; vp = d / "velocities.f32.npy"
                prot = json.loads((arm_dir / "protocol.json").read_text())
                res = json.loads((d / "result.json").read_text())
                if not (qp.exists() and vp.exists()):
                    raise RuntimeError(f"missing arrays {d}")
                # read cell from first frame extxyz header via simple scan
                with open(d / "trajectory.extxyz") as f:
                    f.readline()
                    hdr = f.readline()
                import re
                cell = np.array([float(x) for x in re.search(r'Lattice="([^"]+)"', hdr).group(1).split()]).reshape(3, 3)
                out, arrays = analyze_arrays(seed, prot["seed"], arm, state, qp, vp, cell,
                                             result_pointer=res)
                write_analysis(seed, prot["seed"], arm, state, out, arrays, AN_DIR)
                rows.append(out)
                print(json.dumps({"event": "analyzed", "name": name,
                                  "D": out["D_raw_A2_per_ps"],
                                  "abs_err": out["D_abs_error_vs_0.189463"],
                                  "rdf_rmse": out["rdf_OO"]["rmse_vs_same_window_reference"],
                                  "rot_abs_dev": out["orientation_correlation"]["abs_deviation_vs_same_window_reference"],
                                  "event_first": out["topology_events"]["first_sustained_exchange_ps"],
                                  "elapsed": out["elapsed_s"]}), flush=True)
    # Write cumulative metrics CSV (flat key columns)
    flat = []
    for o in rows:
        flat.append({
            "seed_name": o["seed_name"], "seed": o["seed"], "arm": o["arm"],
            "initial": o["initial"],
            "D_raw_A2_per_ps": o["D_raw_A2_per_ps"],
            "D_std_A2_per_ps": o["D_oxygen_100ps_blocks"]["D_std_A2_per_ps"],
            "D_abs_error_vs_0.189463": o["D_abs_error_vs_0.189463"],
            "temperature_mean_K": o["temperature_and_KE"]["temperature_K"]["mean"],
            "temperature_std_K": o["temperature_and_KE"]["temperature_K"]["std"],
            "KE_translation_mean_eV": o["temperature_and_KE"]["per_frame_values"]["translation_eV"]["mean"],
            "KE_translation_std_eV": o["temperature_and_KE"]["per_frame_values"]["translation_eV"]["std"],
            "KE_rotation_mean_eV": o["temperature_and_KE"]["per_frame_values"]["rotation_eV"]["mean"],
            "KE_rotation_std_eV": o["temperature_and_KE"]["per_frame_values"]["rotation_eV"]["std"],
            "KE_internal_mean_eV": o["temperature_and_KE"]["per_frame_values"]["internal_eV"]["mean"],
            "KE_internal_std_eV": o["temperature_and_KE"]["per_frame_values"]["internal_eV"]["std"],
            "KE_total_mean_eV": o["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["mean"],
            "KE_total_std_eV": o["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["std"],
            "rdf_OO_rmse_vs_same_window_reference": o["rdf_OO"]["rmse_vs_same_window_reference"],
            "orientation_integral_0_20ps_ps": o["orientation_correlation"]["integral_0_20ps_ps"],
            "orientation_abs_deviation_vs_same_window_reference": o["orientation_correlation"]["abs_deviation_vs_same_window_reference"],
            "topology_first_sustained_exchange_ps": o["topology_events"]["first_sustained_exchange_ps"],
            "topology_sustained_exchange_present": o["topology_events"]["sustained_exchange_present"],
            "max_assigned_OH_A": o["topology_events"]["max_assigned_OH_A"],
            "max_exchange_count": o["topology_events"]["max_exchange_count"],
            "com_msd_1ps_over_10x0p1ps": o["com_msd_auxiliary"]["ratio_1ps_over_10x_0p1ps"],
        })
    if flat:
        csv_path = AN_DIR / "trajectory_metrics.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys())); w.writeheader(); w.writerows(flat)
        R.write_json(AN_DIR / "trajectory_metrics.json", rows)
        print(json.dumps({"event": "analysis_batch_done", "n": len(flat),
                          "csv": str(csv_path)}), flush=True)

if __name__ == "__main__":
    main()
