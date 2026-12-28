"""Unified Round-16 physical-fidelity analysis for 500 ps rollout trajectories.

Reads float32 arrays extracted by round16_extract_arrays.py (plus original-B
Round-15 baseline arrays and optional Round-15 T0 arrays) and computes:
  1. Oxygen MSD complete-100-ps-block diffusion coefficient D (existing R15 metric);
  2. COM MSD fit diffusion coefficient;
  3. corrected Green-Kubo COM diffusion coefficient (plateau 10-50 ps, R15 P0 fix);
  4. O-O / O-H / H-H RDF RMSE vs same-window (20-500 ps) Reference MD;
  5. translation / rotation / internal / total KE mean and std;
  6. molecular orientation correlation integral 0-20 ps;
  7. H and O VDOS (0.1 ps sampled) cosine similarity / overlap vs Reference MD;
  8. temperature mean and fluctuations;
  9. O-H topology events (official sustained-exchange detector);
 10. COM drift (unwrapped mean molecular COM drift rate and max displacement);
 11. O-H bond-length and H-O-H bond-angle distributions vs Reference MD.
No TEST data, no model selection on auxiliary metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_p2_analyze as A15
import round12_trajectory_consistency as T12
from analysis_v2 import msd_3d, molecule_com, unwrap_trajectory, minimum_image
from physics.units import KINETIC_TO_EV, KB_EV_PER_K

OUT = R.ROOT / "results/round16/rollout_metrics"
ARR = OUT / "arrays"
REF_NPZ = R.ROOT / "results/round10_collective_cache/water_prim_reference_2p5ns.npz"
REF_CACHE = OUT / "reference_same_window_v2.npz"
REF_JSON = OUT / "reference_same_window_v2.json"
D_REF = 0.189463
D_REF_STD = 0.0291
ZMASS = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
MASSES = ZMASS.astype(np.float64)
RDF_PAIRS = [("O-O", "O-O"), ("O-H", "O-H"), ("H-H", "H-H")]
RDF_RMAX = 6.2
RDF_BINS = 155
BOND_EDGES = np.linspace(0.7, 1.3, 121)
ANGLE_EDGES = np.linspace(80.0, 140.0, 121)


def _mic(d, cell):
    inv = np.linalg.inv(cell)
    f = d @ inv
    f -= np.rint(f)
    return f @ cell


def rdf_pair_fast(q, cell, pair, rmax=RDF_RMAX, bins=RDF_BINS, chunk=128):
    q = np.asarray(q, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    o = q[:, 0::3, :]
    h = np.concatenate([q[:, 1::3, :], q[:, 2::3, :]], axis=1)
    if pair == "O-O":
        a, b, same = o, o, True
    elif pair == "H-H":
        a, b, same = h, h, True
    elif pair == "O-H":
        a, b, same = o, h, False
    else:
        raise ValueError(pair)
    edges = np.linspace(0.0, rmax, bins + 1)
    hist = np.zeros(bins, dtype=np.float64)
    vol = abs(np.linalg.det(cell))
    if same:
        iu, ju = np.triu_indices(a.shape[1], k=1)
        for start in range(0, len(a), chunk):
            ac = a[start:start + chunk]
            delta = ac[:, iu, :] - ac[:, ju, :]
            delta = _mic(delta, cell)
            d = np.linalg.norm(delta, axis=-1)
            hh, _ = np.histogram(d, bins=edges)
            hist += hh * 2.0
        n = a.shape[1]
        shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        norm = len(q) * n * (n - 1) / vol * shell
    else:
        for start in range(0, len(a), chunk):
            ac = a[start:start + chunk]
            bc = b[start:start + chunk]
            delta = ac[:, :, None, :] - bc[:, None, :, :]
            delta = _mic(delta, cell)
            d = np.linalg.norm(delta, axis=-1)
            hh, _ = np.histogram(d, bins=edges)
            hist += hh
        shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        norm = len(q) * a.shape[1] * b.shape[1] / vol * shell
    r = 0.5 * (edges[1:] + edges[:-1])
    return r, hist / np.maximum(norm, np.finfo(float).tiny)


def bond_angle_hist(q, cell, chunk=128):
    q = np.asarray(q, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    bh = np.zeros(len(BOND_EDGES) - 1, dtype=np.float64)
    ah = np.zeros(len(ANGLE_EDGES) - 1, dtype=np.float64)
    nb = 0
    na = 0
    for start in range(0, len(q), chunk):
        qc = q[start:start + chunk]
        o = qc[:, 0::3, :]
        h1 = qc[:, 1::3, :]
        h2 = qc[:, 2::3, :]
        r1 = _mic(h1 - o, cell)
        r2 = _mic(h2 - o, cell)
        b1 = np.linalg.norm(r1, axis=-1)
        b2 = np.linalg.norm(r2, axis=-1)
        cos = np.sum(r1 * r2, axis=-1) / np.maximum(b1 * b2, 1e-12)
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        hb, _ = np.histogram(np.concatenate([b1.ravel(), b2.ravel()]), bins=BOND_EDGES)
        ha, _ = np.histogram(ang.ravel(), bins=ANGLE_EDGES)
        bh += hb; ah += ha
        nb += b1.size * 2
        na += ang.size
    bh = bh / max(nb, 1)
    ah = ah / max(na, 1)
    return {
        "bond_edges": BOND_EDGES.tolist(), "bond_density": bh.tolist(),
        "bond_mean_A": float(np.sum(0.5 * (BOND_EDGES[1:] + BOND_EDGES[:-1]) * bh)),
        "angle_edges_deg": ANGLE_EDGES.tolist(), "angle_density": ah.tolist(),
        "angle_mean_deg": float(np.sum(0.5 * (ANGLE_EDGES[1:] + ANGLE_EDGES[:-1]) * ah)),
    }


def vdos_spectrum(v, mask, dt_ps=0.1):
    """Normalized vibrational DOS proxy from 0.1-ps sampled mass-weighted velocities."""
    x = np.asarray(v[:, mask, :], dtype=np.float64) * np.sqrt(MASSES[mask])[None, :, None]
    x = x - x.mean(axis=0, keepdims=True)
    T = x.shape[0]
    win = np.hanning(T)[:, None, None]
    F = np.fft.rfft(x * win, axis=0)
    p = np.mean(np.abs(F) ** 2, axis=(1, 2))
    f = np.fft.rfftfreq(T, d=dt_ps)  # THz (1/ps)
    p = p / max(p.sum(), 1e-30)
    return f, p


def _spec_compare(f, pa, pr):
    pa = np.asarray(pa); pr = np.asarray(pr)
    cos = float(np.sum(pa * pr) / np.sqrt(np.sum(pa ** 2) * np.sum(pr ** 2)))
    overlap = float(np.sum(np.minimum(pa, pr)))  # both normalized to unit area on same grid
    l1 = float(np.sum(np.abs(pa - pr)))
    return {"cosine_similarity": cos, "overlap_integral_fraction": overlap,
            "l1_distance": l1}


def build_reference():
    if REF_CACHE.exists() and REF_JSON.exists():
        return
    z = np.load(REF_NPZ)
    q = z["q"].astype(np.float64); v = z["v"].astype(np.float64)
    cell = np.asarray(z["cell"], dtype=np.float64).reshape(3, 3)
    dt = float(z["dt_ps"])
    i0 = int(round(20.0 / dt)); i1 = int(round(500.0 / dt)) + 1
    qp = q[i0:i1]; vp = v[i0:i1]  # 4801 frames at 0.1 ps, 20-500 ps
    rdfs = {}
    for label, pair in RDF_PAIRS:
        r, g = rdf_pair_fast(qp[::5], cell, pair)
        rdfs[label] = {"r": r, "g": g}
    rot_c = T12.rotational_correlation(qp, cell, 20.0)
    rot_lags = np.arange(len(rot_c)) * dt
    series, _ = T12.analyze_series("reference", qp, vp, cell, MASSES, "reference")
    mask_o = np.arange(192) % 3 == 0
    mask_h = ~mask_o
    f_h, p_h = vdos_spectrum(vp, mask_h, dt_ps=dt)
    f_o, p_o = vdos_spectrum(vp, mask_o, dt_ps=dt)
    bh = bond_angle_hist(qp[::20], cell)  # 0.5 ps sample for speed, same as candidate? keep 0.1? use qp directly
    bh_full = bond_angle_hist(qp, cell)
    meta = {
        "source_npz": str(REF_NPZ), "window_ps": [20.0, 500.0],
        "dt_sampling_ps": dt, "n_frames": int(len(qp)),
        "rdf_pairs": {k: {"r": rdfs[k]["r"].tolist(), "g": rdfs[k]["g"].tolist()} for k in rdfs},
        "orientation_correlation": {"rot_lags_ps": rot_lags.tolist(), "rot_corr": rot_c.tolist(),
                                    "integral_0_20ps_ps": float(np.trapz(rot_c, rot_lags))},
        "com_series": {k: series[k] for k in (
            "D_GK_stored_plateau_10_50ps", "D_GK_step_plateau_10_50ps",
            "D_MSD_fit_10_90ps_A2_ps", "MSD_1ps_A2", "MSD_10ps_A2", "MSD_50ps_A2")},
        "ke_temperature": json.loads((R.OUT / "p2_reference_same_window.json").read_text()
                                     )["kinetic_partition_reference_20_500ps"],
        "vdos": {"f_THz": f_h.tolist(), "p_H": p_h.tolist(), "p_O": p_o.tolist()},
        "bond_angle": bh_full,
    }
    R.write_json(REF_JSON, meta)
    np.savez_compressed(REF_CACHE,
                        rdf_r={k: rdfs[k]["r"] for k in rdfs},
                        rdf_g={k: rdfs[k]["g"] for k in rdfs},
                        rot_lags=rot_lags, rot_corr=rot_c,
                        f_THz=f_h, p_H=p_h, p_O=p_o,
                        bond_edges=BOND_EDGES, bond_density=np.asarray(bh_full["bond_density"]),
                        angle_edges=ANGLE_EDGES, angle_density=np.asarray(bh_full["angle_density"]))


def analyze_one(name, seed_name, arm, state, q_path, v_path, cell, ref_json):
    t0 = time.time()
    q = np.load(q_path, mmap_mode="r")
    v = np.load(v_path, mmap_mode="r")
    if len(q) != 100001 or len(v) != 100001:
        raise RuntimeError(f"{name}: unexpected frames {len(q)}/{len(v)}")
    finite = bool(np.isfinite(q).all() and np.isfinite(v).all())
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    qp = np.asarray(q[4000:100001], dtype=np.float64)  # 20-500 ps at 5 fs
    vp = np.asarray(v[4000:100001], dtype=np.float64)
    D = A15.oxygen_block_diffusion(qp, cell)
    keT = A15.ke_temperature_stats(qp, vp, cell)
    # 0.1 ps production sample
    q01 = np.asarray(q[4000:100001:20], dtype=np.float64)
    v01 = np.asarray(v[4000:100001:20], dtype=np.float64)
    com = T12.molecule_com_positions(q01, MASSES, cell)  # [M,T,3] unwrapped
    com_series, _ = T12.analyze_series(name, q01, v01, cell, MASSES, name)
    # COM drift of ensemble mean (A/ps and total A) and max molecular COM displacement
    com_mean = com.mean(axis=0)  # [T,3]
    T_ps = (len(com_mean) - 1) * 0.1
    drift_vec = (com_mean[-1] - com_mean[0]) / T_ps
    com_drift = {
        "duration_ps": float(T_ps),
        "mean_com_total_displacement_A": float(np.linalg.norm(com_mean[-1] - com_mean[0])),
        "mean_com_drift_rate_A_per_ps": float(np.linalg.norm(drift_vec)),
        "mean_com_drift_vec_A_per_ps": drift_vec.tolist(),
        "max_molecule_com_displacement_A": float(
            np.linalg.norm(com[:, -1, :] - com[:, 0, :], axis=-1).max()),
    }
    # RDFs
    ref_rdf = ref_json["rdf_pairs"]
    rdf_out = {}
    for label, pair in RDF_PAIRS:
        r, g = rdf_pair_fast(q[4000:100001:100], cell, pair)
        rr = np.asarray(ref_rdf[label]["r"]); gr = np.asarray(ref_rdf[label]["g"])
        gi = np.interp(r, rr, gr)
        mask = (r > 1.2) & (r <= r[-1])
        rmse = float(np.sqrt(np.mean((g[mask] - gi[mask]) ** 2)))
        rdf_out[label] = {"pair": label, "rmax_A": RDF_RMAX, "bins": RDF_BINS,
                          "candidate_frames": int(len(q[4000:100001:100])),
                          "rmse_vs_same_window_reference": rmse,
                          "r": r.tolist(), "g": g.tolist()}
    # orientation
    c_rot = T12.rotational_correlation(q01, cell, 20.0)
    lags = np.arange(len(c_rot)) * 0.1
    rot_int = float(np.trapz(c_rot, lags))
    ref_rot_int = float(ref_json["orientation_correlation"]["integral_0_20ps_ps"])
    # VDOS
    mask_o = np.arange(192) % 3 == 0; mask_h = ~mask_o
    f_h, p_h = vdos_spectrum(v01, mask_h); f_o, p_o = vdos_spectrum(v01, mask_o)
    ref_f = np.asarray(ref_json["vdos"]["f_THz"])
    vdos_out = {
        "sampling_note": "0.1 ps sampled mass-weighted velocity power spectra; covers 0-5 THz (Nyquist) only; not high-frequency stretching",
        "H": _spec_compare(f_h, p_h, np.asarray(ref_json["vdos"]["p_H"])),
        "O": _spec_compare(f_o, p_o, np.asarray(ref_json["vdos"]["p_O"])),
    }
    # bond/angle hist
    bh = bond_angle_hist(q01, cell)
    ref_b = ref_json["bond_angle"]
    bdens = np.asarray(bh["bond_density"]); bdens_r = np.asarray(ref_b["bond_density"])
    adens = np.asarray(bh["angle_density"]); adens_r = np.asarray(ref_b["angle_density"])
    def js_l1(p, qq):
        p = np.asarray(p); qq = np.asarray(qq)
        m = 0.5 * (p + qq)
        kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)), 0.0)))
        return {"l1_distance": float(np.sum(np.abs(p - qq))),
                "js_divergence": 0.5 * kl(p, m) + 0.5 * kl(qq, m)}
    bond_cmp = {"model_mean_A": bh["bond_mean_A"], "reference_mean_A": ref_b["bond_mean_A"], **js_l1(bdens, bdens_r)}
    angle_cmp = {"model_mean_deg": bh["angle_mean_deg"], "reference_mean_deg": ref_b["angle_mean_deg"], **js_l1(adens, adens_r)}
    ev = A15.exchange_events_chunked(q, cell, stride=20)
    out = {
        "name": name, "seed_name": seed_name, "arm": arm, "initial": state,
        "q_path": str(q_path), "v_path": str(v_path),
        "frames": int(len(q)), "duration_ps": 500.0, "dt_fs": 5.0, "finite": finite,
        "D_oxygen_100ps_blocks": D,
        "D_raw_A2_per_ps": D["D_mean_A2_per_ps"],
        "D_abs_error_vs_0.189463": D["D_abs_error_vs_0.189463"],
        "reference_D_A2_per_ps": D_REF, "reference_D_std_A2_per_ps": D_REF_STD,
        "COM_MSD": {
            "D_MSD_fit_10_90ps_A2_per_ps": com_series["D_MSD_fit_10_90ps_A2_ps"],
            "MSD_1ps_A2": com_series["MSD_1ps_A2"],
            "MSD_10ps_A2": com_series["MSD_10ps_A2"],
            "MSD_50ps_A2": com_series["MSD_50ps_A2"],
            "absolute_error_vs_reference_D_MSD": abs(float(com_series["D_MSD_fit_10_90ps_A2_ps"]) -
                                                     float(ref_json["com_series"]["D_MSD_fit_10_90ps_A2_ps"]))
            if com_series.get("D_MSD_fit_10_90ps_A2_ps") is not None else None,
        },
        "Green_Kubo_corrected": {
            "D_GK_stored_plateau_10_50ps_A2_per_ps": com_series["D_GK_stored_plateau_10_50ps"],
            "D_GK_step_plateau_10_50ps_A2_per_ps": com_series["D_GK_step_plateau_10_50ps"],
            "reference_D_GK_stored_plateau_A2_per_ps": ref_json["com_series"]["D_GK_stored_plateau_10_50ps"],
            "absolute_error_vs_reference_D_GK_stored": abs(float(com_series["D_GK_stored_plateau_10_50ps"]) -
                                                            float(ref_json["com_series"]["D_GK_stored_plateau_10_50ps"])),
            "units_note": "corrected Round-15 P0: C(t)=<v(0)v(t)>/3 already; D_GK=plain integral; see round12_trajectory_consistency.py",
        },
        "temperature_and_KE": keT,
        "KE_reference_same_window": ref_json["ke_temperature"],
        "rdf": rdf_out,
        "orientation_correlation": {
            "lag_window_ps": [0.0, 20.0], "dt_ps": 0.1,
            "integral_0_20ps_ps": rot_int,
            "reference_same_window_integral_0_20ps_ps": ref_rot_int,
            "abs_deviation_vs_same_window_reference": abs(rot_int - ref_rot_int),
            "c0": float(c_rot[0]),
            "rot_lag_ps": lags.tolist(), "rot_corr": c_rot.tolist(),
        },
        "vdos_HO": vdos_out,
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
        "COM_drift": com_drift,
        "bond_length_distribution": bond_cmp,
        "bond_angle_distribution": angle_cmp,
        "elapsed_s": time.time() - t0,
    }
    arrays = {
        "rdf_r_OO": np.asarray(rdf_out["O-O"]["r"]), "rdf_g_OO": np.asarray(rdf_out["O-O"]["g"]),
        "rdf_r_OH": np.asarray(rdf_out["O-H"]["r"]), "rdf_g_OH": np.asarray(rdf_out["O-H"]["g"]),
        "rdf_r_HH": np.asarray(rdf_out["H-H"]["r"]), "rdf_g_HH": np.asarray(rdf_out["H-H"]["g"]),
        "rot_lag_ps": lags, "rot_corr": c_rot,
        "vdos_f_THz": f_h, "vdos_p_H": p_h, "vdos_p_O": p_o,
        "bond_edges": BOND_EDGES, "bond_density": bdens,
        "angle_edges": ANGLE_EDGES, "angle_density": adens,
    }
    return out, arrays


def discover_jobs():
    jobs = []
    for meta in sorted(ARR.glob("*.json")):
        rec = json.loads(meta.read_text())
        name = rec["name"]
        parts = name.split("_")
        if parts[0] == "round16":
            seed, arm, state = parts[1], parts[2], parts[3]
        elif parts[0] == "round15":
            seed, arm, state = parts[1], parts[2], parts[3]
        else:
            continue
        qp = rec.get("q_path") or str(ARR / f"{name}_positions.f32.npy")
        vp = rec.get("v_path") or str(ARR / f"{name}_velocities.f32.npy")
        jobs.append({"name": name, "seed_name": seed, "arm": arm, "state": state,
                     "q_path": qp, "v_path": vp, "cell": rec["cell"]})
    # original-B baseline arrays from Round-15 reused in place
    base_dir = R.OUT / "p2_rollouts/baseline_arrays"
    for seed in ["seed1", "seed2", "seed3"]:
        for state in ["val0", "val600"]:
            nm = f"{seed}_B_{state}"
            qp = base_dir / f"{nm}_positions.f32.npy"; vp = base_dir / f"{nm}_velocities.f32.npy"
            mp = base_dir / f"{nm}.json"
            if qp.is_file() and vp.is_file() and mp.is_file():
                rec = json.loads(mp.read_text())
                jobs.append({"name": f"round15_{seed}_B_{state}", "seed_name": seed, "arm": "B",
                             "state": state, "q_path": str(qp), "v_path": str(vp),
                             "cell": rec["cell"]})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-jobs", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    build_reference()
    ref_json = json.loads(REF_JSON.read_text())
    js = discover_jobs()
    if args.only:
        wanted = set(args.only.split(","))
        js = [j for j in js if j["name"] in wanted]
    if args.max_jobs:
        js = js[:args.max_jobs]
    print(json.dumps({"event": "analysis_start", "n_jobs": len(js),
                      "jobs": [j["name"] for j in js]}), flush=True)
    rows = []
    for j in js:
        d = OUT / "per_trajectory" / j["name"]
        d.mkdir(parents=True, exist_ok=True)
        out_p = d / "metrics.json"
        if out_p.exists():
            rec = json.loads(out_p.read_text())
        else:
            rec, arrays = analyze_one(j["name"], j["seed_name"], j["arm"], j["state"],
                                      j["q_path"], j["v_path"], j["cell"], ref_json)
            R.write_json(out_p, rec)
            np.savez_compressed(d / "metric_arrays.npz", **arrays)
            print(json.dumps({"event": "analyzed", "name": j["name"],
                              "D": rec["D_raw_A2_per_ps"], "elapsed_s": rec["elapsed_s"]}), flush=True)
        rows.append(rec)
    # aggregate ALL per-trajectory metrics found on disk (so incremental --only runs stay consistent)
    all_rows = []
    for mp in sorted((OUT / "per_trajectory").glob("*/metrics.json")):
        try:
            all_rows.append(json.loads(mp.read_text()))
        except Exception:
            pass
    if all_rows:
        rows = all_rows
    # aggregate per seed/arm (mean over two initial states)
    agg = {}
    for rec in rows:
        key = f"{rec['seed_name']}|{rec['arm']}"
        agg.setdefault(key, []).append(rec)
    summary = {}
    for key, rs in agg.items():
        seed, arm = key.split("|")
        def mean_of(fn):
            vals = [fn(r) for r in rs]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            return float(np.mean(vals)) if vals else None
        summary[key] = {
            "seed_name": seed, "arm": arm, "n_trajectories": len(rs),
            "D_raw_mean_A2_per_ps": mean_of(lambda r: r["D_raw_A2_per_ps"]),
            "D_abs_error_mean": mean_of(lambda r: r["D_abs_error_vs_0.189463"]),
            "COM_D_MSD_mean_A2_per_ps": mean_of(lambda r: r["COM_MSD"]["D_MSD_fit_10_90ps_A2_per_ps"]),
            "D_GK_corrected_mean_A2_per_ps": mean_of(lambda r: r["Green_Kubo_corrected"]["D_GK_stored_plateau_10_50ps_A2_per_ps"]),
            "KE_translation_eV": mean_of(lambda r: r["temperature_and_KE"]["per_frame_values"]["translation_eV"]["mean"]),
            "KE_rotation_eV": mean_of(lambda r: r["temperature_and_KE"]["per_frame_values"]["rotation_eV"]["mean"]),
            "KE_internal_eV": mean_of(lambda r: r["temperature_and_KE"]["per_frame_values"]["internal_eV"]["mean"]),
            "KE_total_eV": mean_of(lambda r: r["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["mean"]),
            "temperature_K": mean_of(lambda r: r["temperature_and_KE"]["temperature_K"]["mean"]),
            "temperature_std_K": mean_of(lambda r: r["temperature_and_KE"]["temperature_K"]["std"]),
            "rdf_OO_rmse": mean_of(lambda r: r["rdf"]["O-O"]["rmse_vs_same_window_reference"]),
            "rdf_OH_rmse": mean_of(lambda r: r["rdf"]["O-H"]["rmse_vs_same_window_reference"]),
            "rdf_HH_rmse": mean_of(lambda r: r["rdf"]["H-H"]["rmse_vs_same_window_reference"]),
            "orientation_abs_dev_ps": mean_of(lambda r: r["orientation_correlation"]["abs_deviation_vs_same_window_reference"]),
            "vdos_H_cosine": mean_of(lambda r: r["vdos_HO"]["H"]["cosine_similarity"]),
            "vdos_O_cosine": mean_of(lambda r: r["vdos_HO"]["O"]["cosine_similarity"]),
            "com_drift_A_per_ps": mean_of(lambda r: r["COM_drift"]["mean_com_drift_rate_A_per_ps"]),
            "bond_length_L1": mean_of(lambda r: r["bond_length_distribution"]["l1_distance"]),
            "bond_angle_L1": mean_of(lambda r: r["bond_angle_distribution"]["l1_distance"]),
            "any_sustained_exchange": bool(any(r["topology_events"]["sustained_exchange_present"] for r in rs)),
            "all_finite": bool(all(r["finite"] for r in rs)),
            "max_assigned_OH_A": float(max(r["topology_events"]["max_assigned_OH_A"] for r in rs)),
        }
    R.write_json(OUT / "trajectory_metrics.json", {"records": rows, "summary": summary})
    with open(OUT / "trajectory_metrics.csv", "w", newline="") as f:
        fieldnames = ["name", "seed_name", "arm", "initial", "D_raw_A2_per_ps",
                      "D_abs_error_vs_0.189463", "sustained_exchange_present", "finite"]
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
        for r in rows:
            w.writerow({"name": r["name"], "seed_name": r["seed_name"], "arm": r["arm"],
                        "initial": r["initial"], "D_raw_A2_per_ps": r["D_raw_A2_per_ps"],
                        "D_abs_error_vs_0.189463": r["D_abs_error_vs_0.189463"],
                        "sustained_exchange_present": r["topology_events"]["sustained_exchange_present"],
                        "finite": r["finite"]})
    print(json.dumps({"event": "analysis_done", "n": len(rows),
                      "summary_keys": list(summary.keys())}), flush=True)


if __name__ == "__main__":
    main()
