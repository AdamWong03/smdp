"""P0 sampling-interval control: stored COM velocity Green-Kubo at 5 fs vs 0.1 ps.

Reads available every-5-fs raw trajectories (seed1/2/3 B VAL0 500 ps and
Official matched VAL0 500 ps) and computes stored-velocity COM VACF/GK on the
identical 20-500 ps production window at 5 fs and every-20-frame (0.1 ps)
sampling.  No velocities are rescaled or thermostat-modified; no trajectory is
modified.  This is a sampling-aliasing control only, not independent evidence.
"""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_trajectory_consistency as T12

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round15/p0_offline"
MASSES = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)

def analyze(name, path):
    t0 = time.time()
    q, v, cell, nread = T12.read_sampled_extxyz(Path(path), stride=1, max_frames=100001)
    # production 20-500 ps: frame indices 4000..100000 inclusive (96001 frames)
    q = q[4000:100001]; v = v[4000:100001]
    res = {"name": name, "source": str(path), "raw_frames": int(nread),
           "production_frames_5fs": int(len(q)), "duration_ps": 480.0,
           "train_seed_stratum": name.split('_')[0] if name.startswith('seed') else 'official'}
    for label, stride, dt in (("5fs", 1, 0.005), ("0p1ps", 20, 0.1)):
        qq = q[::stride]; vv = v[::stride]
        vcom = T12.molecule_com_velocities(vv, MASSES) * 1000.0  # [M,T,3] A/ps
        C = T12.autocorr_vec(vcom.transpose(0, 2, 1))
        max_lag = min(len(C) - 1, int(round(50.0 / dt)))
        run = T12.green_kubo_running_integral(C, dt, max_lag)
        lags = np.arange(len(run)) * dt
        mask = (lags >= 10.0) & (lags <= 50.0)
        plateau = float(run[mask].mean())
        res[f"D_GK_stored_{label}_plateau_10_50ps_A2_ps"] = plateau
        res[f"C0_{label}_A2_ps2"] = float(C[0])
        res[f"n_frames_{label}"] = int(len(qq))
        res[f"VACF_{label}_0p1ps_norm"] = float(C[min(len(C)-1, int(round(0.1/dt)))] / C[0])
        res[f"VACF_{label}_0p5ps_norm"] = float(C[min(len(C)-1, int(round(0.5/dt)))] / C[0])
        res[f"VACF_{label}_1ps_norm"] = float(C[min(len(C)-1, int(round(1.0/dt)))] / C[0])
        if label == "5fs":
            # MSD-derived D at 0.1 ps from 5fs production positions (position-derived, not independent)
            qq01 = qq[::20]; com = T12.molecule_com_positions(qq01, MASSES, cell)
            msd = T12.msd_from_positions(com)
            res["D_MSD_fit_10_90ps_A2_ps"] = float(T12.fit_msd_diffusion(msd, 0.1, 10.0, 90.0))
        del qq, vv, vcom, C, run
    res["ratio_5fs_over_0p1ps_stored"] = (res["D_GK_stored_5fs_plateau_10_50ps_A2_ps"] /
                                          res["D_GK_stored_0p1ps_plateau_10_50ps_A2_ps"])
    res["elapsed_seconds"] = time.time() - t0
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("source")}), flush=True)
    return res

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trajs = {
        "seed1_B": ROOT / "results/round6_water_linear/B_val0_500ps/trajectory.extxyz",
        "seed2_B": ROOT / "results/round7_water_ind05/B_val0_500ps/trajectory.extxyz",
        "seed3_B": ROOT / "results/round11/water_three_seed/rollouts/B_val0_2p5ns/trajectory.extxyz",
        "official": ROOT / "results/round11/official_trajcast/traj_published_matched_val0_500ps/trajectory.extxyz",
    }
    rows = []
    for name, p in trajs.items():
        if not p.exists():
            print("missing", p, flush=True); continue
        rows.append(analyze(name, p))
    with open(OUT / "sampling_interval_control.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (OUT / "sampling_interval_control.json").write_text(json.dumps({
        "window": "20-500 ps production; stored molecular COM velocity; 5 fs raw frames vs every 20th frame (0.1 ps)",
        "conclusion": "0.1 ps sampling aliases stored velocity; 5 fs control quantifies the change; both remain stored-velocity estimates and are not independent of trajectory",
        "rows": rows}, indent=2) + "\n")
if __name__ == "__main__":
    main()
