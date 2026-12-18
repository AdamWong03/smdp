"""Analyze Round-11 D2 20 ps frozen intervention short rollouts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_collective_dynamics_v2 import sample_extxyz  # noqa: E402
from analysis_v2 import minimum_image  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
ROLL = EXP / "results/round11/mechanism/rollouts"


def load_trj(path):
    return sample_extxyz(path, stride=20, dt_ps=0.005, species_Z=8)


def analyze_one(path):
    q, v, cell, mask, dt_ps = load_trj(path)
    T = len(q)
    z = np.where(mask, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999)
    start = int(round(4.0 / dt_ps))  # 4 ps production start (0.1 ps sampling)
    start = min(start, T - 2)
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    temp = 2 * ke / ((3 * len(z) - 6) * KB)
    mol = np.repeat(np.arange(len(z) // 3), 3)
    motions = {k: [] for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV")}
    for i in range(start, T, 4):
        out = motion_partition(q[i][None], v[i][None], cell, z, masses, mol)
        for k in motions:
            motions[k].append(float(out[k][0]))
    # topology criterion on 0.1 ps samples (same as detect_water_events stride=20)
    o = np.where(z == 8)[0]; h = np.where(z == 1)[0]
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
            counts[i] = int((dist.min(axis=1) < 1.3).sum())
    first = None
    for i in range(1, T):
        if counts[i] > 0 and counts[i - 1] > 0:
            first = float((i - 1) * dt_ps)
            break
    COM = ((v * masses[None, :, None]).sum(1) / masses.sum())[start:]
    kcom = 0.5 * KINETIC_TO_EV * masses.sum() * np.sum(COM ** 2, axis=1)
    return {
        "q_final": q[-1], "v_final": v[-1], "cell": cell, "z": z,
        "T_mean_K": float(temp[start:].mean()), "T_std_K": float(temp[start:].std()),
        "KE_eV": {k: float(np.mean(val)) for k, val in motions.items()},
        "KE_std_eV": {k: float(np.std(val)) for k, val in motions.items()},
        "K_com_mean_eV": float(kcom.mean()), "K_com_max_eV": float(kcom.max()),
        "COM_speed_max_A_fs": float(np.linalg.norm(COM, axis=1).max()),
        "first_sustained_exchange_ps": first,
        "max_exchange_count": int(counts.max()), "final_exchange_count": int(counts[-1]),
        "max_assigned_OH_A": max_assigned,
        "n_samples": int(T), "production_start_ps": float(start * dt_ps),
    }


def main():
    out = {}
    rows = []
    groups = {}
    for d in sorted(ROLL.glob("*_20ps")):
        if not (d / "COMPLETED").exists() or not (d / "trajectory.extxyz").exists():
            continue
        label = d.name[:-4]
        parts = label.split("_")
        seed, ckpt_tag, variant, val = parts[0], parts[1], parts[2], parts[3]
        rec = analyze_one(d / "trajectory.extxyz")
        # protocol metadata
        proto = json.load(open(d / "trajectory.protocol.json"))
        key = f"{seed}_{ckpt_tag}_{val}"
        groups.setdefault(key, {})[variant] = (rec, proto)
    for key, variants in groups.items():
        base_rec, base_proto = variants["C"]
        for variant, (rec, proto) in variants.items():
            dq = minimum_image((rec["q_final"] - base_rec["q_final"])[None, :, :],
                               base_rec["cell"])[0]
            dv = rec["v_final"] - base_rec["v_final"]
            row = {
                "group": key, "seed": key.split("_")[0],
                "checkpoint_tag": key.split("_")[1],
                "val": key.split("_")[2], "variant": variant,
                "position_source": proto.get("round11_intervention", {}).get("collective_position_source"),
                "velocity_source": proto.get("round11_intervention", {}).get("collective_velocity_source"),
                "T_mean_K": rec["T_mean_K"], "T_std_K": rec["T_std_K"],
                "KE_translation_eV": rec["KE_eV"]["translation_eV"],
                "KE_rotation_eV": rec["KE_eV"]["rotation_eV"],
                "KE_internal_eV": rec["KE_eV"]["internal_eV"],
                "KE_total_eV": rec["KE_eV"]["total_KE_eV"],
                "K_com_mean_eV": rec["K_com_mean_eV"],
                "COM_speed_max_A_fs": rec["COM_speed_max_A_fs"],
                "first_sustained_exchange_ps": rec["first_sustained_exchange_ps"],
                "max_exchange_count": rec["max_exchange_count"],
                "max_assigned_OH_A": rec["max_assigned_OH_A"],
                "final_pos_rms_diff_vs_C_A": float(np.sqrt(np.mean(dq ** 2))),
                "final_vel_rms_diff_vs_C_A_fs": float(np.sqrt(np.mean(dv ** 2))),
                "checkpoint": proto.get("checkpoint"),
                "trajectory": str(ROLL / f"{key.split('_')[0]}_{key.split('_')[1]}_{variant}_{key.split('_')[2]}_20ps/trajectory.extxyz"),
            }
            rows.append(row)
            out.setdefault(key, {})[variant] = row
    odir = EXP / "results/round11/mechanism"
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "short_rollout_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(odir / "short_rollout_summary.csv", index=False)
        print(df.groupby("variant")[["T_mean_K", "KE_internal_eV",
                                     "final_pos_rms_diff_vs_C_A",
                                     "final_vel_rms_diff_vs_C_A_fs"]].mean().to_string())
    print("runs", len(rows))


if __name__ == "__main__":
    main()
