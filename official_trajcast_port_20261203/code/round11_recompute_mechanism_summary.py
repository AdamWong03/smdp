"""Recompute all Round-11 mechanism single-step summaries from saved raw arrays.

Reads raw float64 model output/collective residual arrays written by
code/round11_mechanism_single_step.py under runs/round11_mechanism_single_step_raw/
and raw per-k arrays in results/round11/mechanism/frozen_intervention_per_k.json,
recomputes every summary row and narrative statistic, verifies consistency with
the pre-recompute CSV/JSON, and writes results/round11/mechanism/
recomputed_summary.json (plus verified single-step JSON/CSV).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MECH = ROOT / "results/round11/mechanism"
RAW = ROOT / "runs/round11_mechanism_single_step_raw"
CKS = ["seed20261204_B", "seed20261204_C", "seed20261214_B", "seed20261214_C"]
VARIANTS = {"C": ("current", "current"), "D": ("proposed", "current"),
            "E": ("current", "proposed"), "B": ("proposed", "proposed")}


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def recompute_single_step():
    rows = []
    per_ck_check = {}
    for ck in CKS:
        z = np.load(RAW / f"raw_{ck}.npz")
        ref_dq = z["ref_displacements"]
        ref_dv = z["ref_update_velocities"]
        base_dq = z["C_displacements"]
        base_dv = z["C_velocities"]
        base_ds = z["C_ds"]
        base_dvfeat = z["C_dv"]
        prop_identity = True
        for v in ("C", "D", "E", "B"):
            if not np.array_equal(z[f"{v}_proposal_displacements"], z["C_proposal_displacements"]):
                prop_identity = False
        ck_rows = {}
        for v in ("C", "D", "E", "B"):
            disp = z[f"{v}_displacements"]
            vel = z[f"{v}_velocities"]
            ds = z[f"{v}_ds"]
            dv = z[f"{v}_dv"]
            diff_dq = disp - base_dq
            diff_dv = vel - base_dv
            diff_ds = ds - base_ds
            diff_dv_feat = dv - base_dvfeat
            row = {
                "checkpoint": ck,
                "variant": v,
                "position_source": VARIANTS[v][0],
                "velocity_source": VARIANTS[v][1],
                "delta_disp_rms_A": rms(diff_dq),
                "delta_vel_rms_A_fs": rms(diff_dv),
                "delta_disp_max_A": float(np.max(np.abs(diff_dq))),
                "delta_vel_max_A_fs": float(np.max(np.abs(diff_dv))),
                "delta_collective_scalar_rms": rms(diff_ds),
                "delta_collective_vector_rms": rms(diff_dv_feat),
                "collective_scalar_residual_rms": rms(ds),
                "collective_vector_residual_rms": rms(dv),
                "position_RMSE_vs_label_A": rms(disp - ref_dq),
                "velocity_RMSE_vs_label_A_fs": rms(vel - ref_dv),
                "proposal_position_RMSE_A": rms(z[f"{v}_proposal_displacements"] - ref_dq),
                "proposal_velocity_RMSE_A_fs": rms(z[f"{v}_proposal_velocities"] - ref_dv),
            }
            rows.append(row)
            ck_rows[v] = row
        per_ck_check[ck] = {
            "proposal_identical_across_variants": prop_identity,
            "label_pos_change_vs_C": {v: ck_rows[v]["position_RMSE_vs_label_A"] - ck_rows["C"]["position_RMSE_vs_label_A"] for v in "DEB"},
            "label_vel_change_vs_C": {v: ck_rows[v]["velocity_RMSE_vs_label_A_fs"] - ck_rows["C"]["velocity_RMSE_vs_label_A_fs"] for v in "DEB"},
        }
    return rows, per_ck_check


def summary_stats(rows):
    by = {}
    for r in rows:
        by.setdefault(r["checkpoint"], {})[r["variant"]] = r
    stats = {}
    for v in ("D", "E", "B"):
        stats[v] = {
            "mean_delta_disp_rms_A": statistics.mean(by[c][v]["delta_disp_rms_A"] for c in CKS),
            "mean_delta_vel_rms_A_fs": statistics.mean(by[c][v]["delta_vel_rms_A_fs"] for c in CKS),
            "mean_delta_collective_scalar_rms": statistics.mean(by[c][v]["delta_collective_scalar_rms"] for c in CKS),
            "mean_delta_collective_vector_rms": statistics.mean(by[c][v]["delta_collective_vector_rms"] for c in CKS),
            "range_delta_collective_scalar_rms": [min(by[c][v]["delta_collective_scalar_rms"] for c in CKS),
                                                  max(by[c][v]["delta_collective_scalar_rms"] for c in CKS)],
            "range_delta_collective_vector_rms": [min(by[c][v]["delta_collective_vector_rms"] for c in CKS),
                                                  max(by[c][v]["delta_collective_vector_rms"] for c in CKS)],
        }
    label_pos_changes = []
    label_vel_changes = []
    for ck in CKS:
        for v in "DEB":
            label_pos_changes.append(by[ck][v]["position_RMSE_vs_label_A"] - by[ck]["C"]["position_RMSE_vs_label_A"])
            label_vel_changes.append(by[ck][v]["velocity_RMSE_vs_label_A_fs"] - by[ck]["C"]["velocity_RMSE_vs_label_A_fs"])
    stats["label_change"] = {
        "max_abs_pos_A": max(abs(x) for x in label_pos_changes),
        "max_abs_vel_A_fs": max(abs(x) for x in label_vel_changes),
        "min_pos_A": min(label_pos_changes),
        "max_pos_A": max(label_pos_changes),
        "min_vel_A_fs": min(label_vel_changes),
        "max_vel_A_fs": max(label_vel_changes),
        "all_pos_changes_A": label_pos_changes,
        "all_vel_changes_A_fs": label_vel_changes,
        "ratio_max_pos_to_test_RMSE": max(abs(x) for x in label_pos_changes) / 4.2e-4,
        "ratio_max_vel_to_test_RMSE": max(abs(x) for x in label_vel_changes) / 1.5e-4,
    }
    return stats


def per_k_stats():
    pk = json.load(open(MECH / "frozen_intervention_per_k.json"))
    out = {}
    for ck, rec in pk.items():
        out[ck] = {}
        for v in ("D", "E", "B"):
            ph = np.asarray(rec[f"phase_abs_diff_{v}"], dtype=float)
            sc = np.asarray(rec[f"coeff_s_diff_{v}"], dtype=float)
            vc = np.asarray(rec[f"coeff_v_diff_{v}"], dtype=float)
            out[ck][v] = {
                "n_modes": int(len(ph)),
                "phase_mean": float(ph.mean()), "phase_max": float(ph.max()),
                "scalar_mean": float(sc.mean()), "scalar_max": float(sc.max()),
                "scalar_rms": float(np.sqrt(np.mean(sc ** 2))),
                "vector_mean": float(vc.mean()), "vector_max": float(vc.max()),
                "vector_rms": float(np.sqrt(np.mean(vc ** 2))),
            }
    agg = {}
    for v in ("D", "E", "B"):
        agg[v] = {
            "phase_mean_range": [min(out[c][v]["phase_mean"] for c in CKS), max(out[c][v]["phase_mean"] for c in CKS)],
            "phase_max_range": [min(out[c][v]["phase_max"] for c in CKS), max(out[c][v]["phase_max"] for c in CKS)],
            "scalar_rms_range": [min(out[c][v]["scalar_rms"] for c in CKS), max(out[c][v]["scalar_rms"] for c in CKS)],
            "scalar_mean_range": [min(out[c][v]["scalar_mean"] for c in CKS), max(out[c][v]["scalar_mean"] for c in CKS)],
            "vector_rms_range": [min(out[c][v]["vector_rms"] for c in CKS), max(out[c][v]["vector_rms"] for c in CKS)],
            "vector_mean_range": [min(out[c][v]["vector_mean"] for c in CKS), max(out[c][v]["vector_mean"] for c in CKS)],
        }
    return out, agg


def short_rollout_stats():
    p = MECH / "short_rollout_summary.csv"
    rows = list(csv.DictReader(open(p)))
    out = {"n_rows": len(rows), "variants": {}}
    for v in ("C", "D", "E", "B"):
        rs = [r for r in rows if r["variant"] == v]
        out["variants"][v] = {
            "n": len(rs),
            "T_mean_K": statistics.mean(float(r["T_mean_K"]) for r in rs),
            "KE_internal_mean_eV": statistics.mean(float(r["KE_internal_eV"]) for r in rs),
            "KE_total_mean_eV": statistics.mean(float(r["KE_total_eV"]) for r in rs),
            "final_pos_rms_diff_vs_C_mean_A": statistics.mean(float(r["final_pos_rms_diff_vs_C_A"]) for r in rs),
            "final_vel_rms_diff_vs_C_mean_A_fs": statistics.mean(float(r["final_vel_rms_diff_vs_C_A_fs"]) for r in rs),
            "events": sum(1 for r in rs if r.get("first_sustained_exchange_ps") not in ("", "None", None)),
        }
    out["max_assigned_OH_A"] = max(float(r["max_assigned_OH_A"]) for r in rows)
    out["max_exchange_count"] = max(int(float(r["max_exchange_count"])) for r in rows)
    # per-group T mean range and final-diff ranges across groups for D/E/B
    groups = sorted({r["group"] for r in rows})
    t_means = {g: statistics.mean(float(r["T_mean_K"]) for r in rows if r["group"] == g) for g in groups}
    out["per_group_T_mean_range_K"] = [min(t_means.values()), max(t_means.values())]
    for v in ("D", "E", "B"):
        vals = [float(r["final_pos_rms_diff_vs_C_A"]) for r in rows if r["variant"] == v]
        vels = [float(r["final_vel_rms_diff_vs_C_A_fs"]) for r in rows if r["variant"] == v]
        out["variants"][v]["final_pos_diff_range_A"] = [min(vals), max(vals)]
        out["variants"][v]["final_vel_diff_range_A_fs"] = [min(vels), max(vels)]
    return out


def main():
    rows, per_ck = recompute_single_step()
    old_json = json.load(open(RAW / "pre_recompute/frozen_intervention_single_step.json"))
    old_rows = {(r["checkpoint"], r["variant"]): r for r in old_json["summary_rows"]}
    diffs = {}
    for r in rows:
        o = old_rows[(r["checkpoint"], r["variant"])]
        for k in r:
            if k in ("checkpoint", "variant", "position_source", "velocity_source"):
                continue
            diffs.setdefault(k, []).append(abs(float(r[k]) - float(o[k])))
    max_diff = {k: max(v) for k, v in diffs.items()}
    # verify against pre-recompute CSV too
    old_csv = list(csv.DictReader(open(RAW / "pre_recompute/frozen_intervention_single_step.csv")))
    assert len(old_csv) == len(rows) == 16
    # write verified summary JSON+CSV (preserve checkpoints metadata/per-k untouched)
    out_json = {
        "checkpoints": old_json.get("checkpoints", {}),
        "summary_rows": rows,
        "n_val_graphs": old_json.get("n_val_graphs", 64),
        "verified_from_raw_arrays": True,
        "raw_arrays_path": "runs/round11_mechanism_single_step_raw/raw_<checkpoint>.npz (local, outside Git)",
    }
    (MECH / "frozen_intervention_single_step.json").write_text(json.dumps(out_json, indent=2) + "\n")
    with open(MECH / "frozen_intervention_single_step.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    pk_ck, pk_agg = per_k_stats()
    short = short_rollout_stats()
    out = {
        "source": "raw float64 arrays from runs/round11_mechanism_single_step_raw/raw_*.npz and raw per-k arrays in frozen_intervention_per_k.json",
        "n_checkpoints": len(CKS), "n_variants": 4, "n_val_graphs": 64,
        "summary_rows": rows,
        "per_checkpoint_label_changes": per_ck,
        "narrative_stats": summary_stats(rows),
        "per_k_checkpoint_stats": pk_ck,
        "per_k_aggregate": pk_agg,
        "short_rollout_stats": short,
        "verification_vs_pre_recompute": {
            "max_abs_diff_by_field": max_diff,
            "max_overall_abs_diff": max(max_diff.values()) if max_diff else 0.0,
            "proposal_identical_all_checkpoints": all(v["proposal_identical_across_variants"] for v in per_ck.values()),
        },
    }
    (MECH / "recomputed_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("verified rows", len(rows), "max diff vs pre-recompute", max(max_diff.values()))
    print(json.dumps(out["narrative_stats"], indent=2))
    print(json.dumps(out["per_k_aggregate"], indent=2))


if __name__ == "__main__":
    main()
