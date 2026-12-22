"""Aggregate Round-12 F2 short-rollout per-model files into final tables."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round12/seed_sensitivity"
WORK = OUT / "_short_work"


def main():
    row_files = sorted(WORK.glob("*_rows.json"))
    per_step = []; per_config = []
    for f in row_files:
        key_ensemble = f.stem.replace("_rows", "")
        rows = json.load(open(f))
        per_step.extend(rows)
        # group by checkpoint/ensemble/config
        groups = {}
        for r in rows:
            groups.setdefault((r["checkpoint"], r["ensemble"], r["config_index"]), []).append(r)
        for (ck, ens, ci), grp in groups.items():
            grp = sorted(grp, key=lambda x: x["step"])
            r0 = grp[0]; rlast = grp[-1]
            # full 9 K points expected if not failed
            rec = {
                "checkpoint": ck, "seed": r0["seed"], "model": r0["model"],
                "ensemble": ens, "config_index": ci, "frame": r0["frame"],
                "n_K_points": len(grp), "last_step": rlast["step"],
                "last_time_fs": rlast["time_fs"],
                "failed_step": r0.get("failed_step", -1),
                "finite_all": all(x["finite"] for x in grp),
            }
            for k in ["T_K", "KE_total_eV", "KE_translation_eV", "KE_rotation_eV", "KE_internal_eV",
                      "COM_speed_system_A_fs", "mol_COM_speed_RMS_A_fs", "OH_bond_mean_A",
                      "OH_bond_std_A", "OH_bond_max_A", "HOH_angle_mean_deg", "HOH_angle_std_deg",
                      "velocity_cos_v0_vt"]:
                vals = [x[k] for x in grp]
                rec[f"initial_{k}"] = float(vals[0])
                rec[f"final_{k}"] = float(vals[-1])
                rec[f"delta_final_minus_initial_{k}"] = float(vals[-1] - vals[0])
                rec[f"max_abs_drift_{k}"] = float(max(abs(v - vals[0]) for v in vals))
            rec["max_original_OH_A"] = float(max(x["max_original_OH_A"] for x in grp))
            rec["max_nearest_OH_A"] = float(max(x["max_nearest_OH_A"] for x in grp))
            rec["sum_original_OH_gt1p3_across_K"] = int(sum(x["n_original_OH_gt1p3"] for x in grp))
            rec["n_K_with_original_OH_gt1p3"] = int(sum(1 for x in grp if x["n_original_OH_gt1p3"] > 0))
            rec["sum_nearest_O_changed_across_K"] = int(sum(x["n_nearest_O_changed"] for x in grp))
            rec["max_nearest_O_changed_any_K"] = int(max(x["n_nearest_O_changed"] for x in grp))
            per_config.append(rec)
    # write per-step
    def wcsv(path, rows):
        if not rows:
            path.write_text("")
            return
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    wcsv(OUT / "short_rollout_per_step.csv", per_step)
    wcsv(OUT / "short_rollout_config_summary.csv", per_config)
    # aggregate by checkpoint/ensemble
    agg_groups = {}
    for r in per_config:
        agg_groups.setdefault((r["checkpoint"], r["ensemble"]), []).append(r)
    agg_rows = []
    keys_mean = ["final_T_K", "max_abs_drift_T_K", "final_KE_total_eV", "final_KE_translation_eV",
                 "final_KE_rotation_eV", "final_KE_internal_eV",
                 "max_abs_drift_KE_total_eV", "max_abs_drift_KE_translation_eV",
                 "max_abs_drift_KE_rotation_eV", "max_abs_drift_KE_internal_eV",
                 "final_COM_speed_system_A_fs", "final_mol_COM_speed_RMS_A_fs",
                 "final_OH_bond_mean_A", "final_OH_bond_std_A", "final_HOH_angle_mean_deg",
                 "final_HOH_angle_std_deg", "final_velocity_cos_v0_vt",
                 "delta_final_minus_initial_T_K", "delta_final_minus_initial_KE_total_eV",
                 "delta_final_minus_initial_KE_internal_eV"]
    for (ck, ens), rs in sorted(agg_groups.items()):
        row = {"checkpoint": ck, "seed": rs[0]["seed"], "model": rs[0]["model"],
               "ensemble": ens, "n_configs": len(rs),
               "all_finite_configs": bool(all(r["finite_all"] for r in rs)),
               "n_failed_configs": int(sum(1 for r in rs if r["failed_step"] != -1)),
               "max_original_OH_A": float(max(r["max_original_OH_A"] for r in rs)),
               "max_nearest_OH_A": float(max(r["max_nearest_OH_A"] for r in rs)),
               "total_K_points_with_original_OH_gt1p3": int(sum(r["n_K_with_original_OH_gt1p3"] for r in rs)),
               "total_nearest_O_changed_events": int(sum(r["sum_nearest_O_changed_across_K"] for r in rs)),
               "max_nearest_O_changed_any_K": int(max(r["max_nearest_O_changed_any_K"] for r in rs)),
               "max_failed_step": int(max(r["failed_step"] for r in rs)),
               }
        for k in keys_mean:
            vals = [r[k] for r in rs]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{k}_min"] = float(np.min(vals))
            row[f"{k}_max"] = float(np.max(vals))
        agg_rows.append(row)
    wcsv(OUT / "short_rollout_model_summary.csv", agg_rows)
    # JSON summary
    C = __import__("round12_common")
    C.write_json(OUT / "short_rollout_summary.json", {
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "primary_ensemble": "NVE no thermostat, round6-com-v1 momentum linear every 1 / angular every 100, dt=5 fs, K=0..128 steps (max 640 fs), 16 fixed VAL frames",
        "nvt_control": "CSVR Tdamp=50 fs target 300 K, extra_dof=6, same momentum/diag; seed1_B/seed2_B/seed3_B only",
        "fixed_frames": [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750],
        "K_steps": [0, 1, 2, 4, 8, 16, 32, 64, 128],
        "n_per_step_rows": len(per_step), "n_config_rows": len(per_config),
        "model_ensemble_groups": len(agg_rows),
        "aggregates": agg_rows,
        "files": ["short_rollout_per_step.csv", "short_rollout_config_summary.csv",
                  "short_rollout_model_summary.csv", "short_rollout_summary.json"],
    })
    print("aggregated", len(per_step), len(per_config), len(agg_rows), flush=True)
    for r in agg_rows:
        print(f"{r['checkpoint']:10s} {r['ensemble']:3s} Tfinal={r['final_T_K_mean']:.2f} dTmax={r['max_abs_drift_T_K_mean']:.2f} KEint={r['final_KE_internal_eV_mean']:.4f} dKEintmax={r['max_abs_drift_KE_internal_eV_mean']:.4f} maxOH={r['max_original_OH_A']:.3f} brokeK={r['total_K_points_with_original_OH_gt1p3']} nearc={r['total_nearest_O_changed_events']} cos={r['final_velocity_cos_v0_vt_mean']:.3f} finite={r['all_finite_configs']}")


if __name__ == "__main__":
    main()
