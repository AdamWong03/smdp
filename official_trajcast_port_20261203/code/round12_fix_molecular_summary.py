"""Normalize molecular summary RMSE fields to global RMS over all frames/atoms.

The first postprocessing pass stored mean-of-per-frame-RMSE under pos_RMSE_A
(and overwrote global sqrt(mean MSE) with that mean).  Canonical endpoint
definitions match stored test_metrics (sqrt of mean atom-component MSE).  This
script recomputes canonical global RMS from retained mean MSE fields in the
per-checkpoint cached summaries; per-sample rows (already per-frame) unchanged.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round12/molecular_errors"
WORK = ROOT / "results/round12/_work"
sys.path.insert(0, str(ROOT / "code"))
import round12_common as C

CACHE_NS = "\n"


def main():
    keys = ["official","seed1_base","seed1_A","seed1_B","seed1_C","seed2_base","seed2_A","seed2_B","seed2_C","seed3_base","seed3_A","seed3_B","seed3_C"]
    summaries = []
    for key in keys:
        p = WORK / f"{key}_val_summary.json"
        s = json.load(open(p))
        # preserve old mean-frame values
        for k in ["pos_RMSE_A", "vel_RMSE_A_fs", "pos_RMSE_H_A", "pos_RMSE_O_A",
                  "vel_RMSE_H_A_fs", "vel_RMSE_O_A_fs"]:
            if k in s and not k.startswith("mean_frame_"):
                s[f"mean_frame_{k}"] = s[k]
        s["pos_RMSE_A"] = math.sqrt(max(float(s["pos_MSE_A2"]), 0.0))
        s["vel_RMSE_A_fs"] = math.sqrt(max(float(s["vel_MSE_A2_fs2"]), 0.0))
        s["pos_RMSE_H_A"] = math.sqrt(max(float(s["pos_MSE_H_A2"]), 0.0))
        s["pos_RMSE_O_A"] = math.sqrt(max(float(s["pos_MSE_O_A2"]), 0.0))
        s["vel_RMSE_H_A_fs"] = math.sqrt(max(float(s["vel_MSE_H_A2_fs2"]), 0.0))
        s["vel_RMSE_O_A_fs"] = math.sqrt(max(float(s["vel_MSE_O_A2_fs2"]), 0.0))
        s["rmse_definition"] = "global sqrt(mean atom-component MSE over all VAL frames); mean_frame_* fields retain mean of per-frame RMSE"
        summaries.append(s)
    C.write_json(OUT / "molecular_summary.json", summaries)
    # write summary CSV excluding nested distributions/covariances
    rows = [{k: v for k, v in s.items() if k not in ("molecule_distributions", "error_covariances")} for s in summaries]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT / "val_molecular_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    # rebuild species attribution
    official = next(s for s in summaries if s["checkpoint"] == "official")
    sp_rows = []
    nH, nO = 128.0, 64.0
    for r in summaries:
        extra_pos = r["pos_MSE_A2"] - official["pos_MSE_A2"]
        extra_vel = r["vel_MSE_A2_fs2"] - official["vel_MSE_A2_fs2"]
        cHp = (nH / 192.0) * (r["pos_MSE_H_A2"] - official["pos_MSE_H_A2"]) / extra_pos if abs(extra_pos) > 1e-30 else None
        cOp = (nO / 192.0) * (r["pos_MSE_O_A2"] - official["pos_MSE_O_A2"]) / extra_pos if abs(extra_pos) > 1e-30 else None
        cHv = (nH / 192.0) * (r["vel_MSE_H_A2_fs2"] - official["vel_MSE_H_A2_fs2"]) / extra_vel if abs(extra_vel) > 1e-30 else None
        cOv = (nO / 192.0) * (r["vel_MSE_O_A2_fs2"] - official["vel_MSE_O_A2_fs2"]) / extra_vel if abs(extra_vel) > 1e-30 else None
        sp_rows.append({
            "checkpoint": r["checkpoint"], "seed": r["seed"], "model": r["model"],
            "pos_RMSE_A": r["pos_RMSE_A"], "vel_RMSE_A_fs": r["vel_RMSE_A_fs"],
            "H_pos_RMSE_A": r["pos_RMSE_H_A"], "O_pos_RMSE_A": r["pos_RMSE_O_A"],
            "H_vel_RMSE_A_fs": r["vel_RMSE_H_A_fs"], "O_vel_RMSE_A_fs": r["vel_RMSE_O_A_fs"],
            "H_pos_over_O_pos_RMSE": r["pos_RMSE_H_A"] / max(r["pos_RMSE_O_A"], 1e-30),
            "H_vel_over_O_vel_RMSE": r["vel_RMSE_H_A_fs"] / max(r["vel_RMSE_O_A_fs"], 1e-30),
            "H_pos_target_normalized_RMSE": r["pos_RMSE_H_A"] / (0.05754248797893524 * 0.5),
            "O_pos_target_normalized_RMSE": r["pos_RMSE_O_A"] / (0.05754248797893524 * 0.5),
            "H_vel_target_normalized_RMSE": r["vel_RMSE_H_A_fs"] / (0.013043714687228203 * 0.5),
            "O_vel_target_normalized_RMSE": r["vel_RMSE_O_A_fs"] / (0.013043714687228203 * 0.5),
            "mass_weighted_pos_MSE": r["mass_weighted_pos_MSE"],
            "mass_weighted_vel_MSE": r["mass_weighted_vel_MSE"],
            "official_own_H_pos_MSE_fraction": ((nH / 192.0) * r["pos_MSE_H_A2"]) / r["pos_MSE_A2"] if r["checkpoint"] == "official" else None,
            "official_own_O_pos_MSE_fraction": ((nO / 192.0) * r["pos_MSE_O_A2"]) / r["pos_MSE_A2"] if r["checkpoint"] == "official" else None,
            "official_own_H_vel_MSE_fraction": ((nH / 192.0) * r["vel_MSE_H_A2_fs2"]) / r["vel_MSE_A2_fs2"] if r["checkpoint"] == "official" else None,
            "official_own_O_vel_MSE_fraction": ((nO / 192.0) * r["vel_MSE_O_A2_fs2"]) / r["vel_MSE_A2_fs2"] if r["checkpoint"] == "official" else None,
            "H_extra_pos_MSE_fraction_vs_official": cHp,
            "O_extra_pos_MSE_fraction_vs_official": cOp,
            "H_extra_vel_MSE_fraction_vs_official": cHv,
            "O_extra_vel_MSE_fraction_vs_official": cOv,
            "pos_extra_MSE_vs_official": extra_pos,
            "vel_extra_MSE_vs_official": extra_vel,
        })
    with open(OUT / "val_species_attribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sp_rows[0].keys()))
        w.writeheader(); w.writerows(sp_rows)
    print("updated", len(summaries), "summaries")
    for s in summaries:
        print(f"{s['checkpoint']:10s} global pos={s['pos_RMSE_A']:.6e} (mean-frame {s['mean_frame_pos_RMSE_A']:.6e}) vel={s['vel_RMSE_A_fs']:.6e} (mean-frame {s['mean_frame_vel_RMSE_A_fs']:.6e}) H/O pos={s['pos_RMSE_H_A']:.6e}/{s['pos_RMSE_O_A']:.6e}")


if __name__ == "__main__":
    main()
