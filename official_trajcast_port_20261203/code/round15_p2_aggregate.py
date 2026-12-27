"""Aggregate Round-15 P2 trajectory metrics + P1 final VAL metrics into the
pre-registered threshold decision and per-seed/per-trajectory CSV tables."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

CFG = R.load_config()
P2 = CFG["p2_rollouts"]
AN = R.OUT / "p2_rollouts" / "analysis"
ROLL = R.OUT / "p2_rollouts" / "rollouts"
D_REF = float(P2["analysis"]["reference_D_A2_per_ps"])
ROT_REF = float(P2["thresholds"]["orientation_reference_value_ps"])
TOL = float(P2["thresholds"]["equivalence_tolerance_abs_D_error_A2_per_ps"])


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def load_traj_metrics(seed, arm, state):
    return load_json(AN / f"{seed}_{arm}_{state}" / "metrics.json")


def arm_p1_info(seed, arm):
    rd = R.ROOT / "runs" / f"round15_{seed}_{arm}"
    res = load_json(rd / "result.json")
    fail = load_json(rd / "failure.json")
    return {"result": res, "failure": fail,
            "completed": bool(res and res.get("state") == "completed")}


def arm_roll_info(seed, arm):
    d = ROLL / f"{seed}_{arm}"
    return {
        "completed": (d / "ARM_COMPLETED").exists(),
        "safety_passed_100ps": (d / "SAFETY_PASSED_100PS").exists(),
        "safety": load_json(d / "safety_100ps.json"),
        "failure": load_json(d / "failure.json"),
        "result": load_json(d / "result.json"),
        "protocol": load_json(d / "protocol.json"),
    }


def train_stats_summary(seed, arm):
    p = R.ROOT / "runs" / f"round15_{seed}_{arm}" / "stats_diagnostics.jsonl"
    if not p.is_file():
        return None
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return None
    k = max(5, len(rows) // 10)
    def avg(xs, f):
        vals = [float(f(x)) for x in xs if f(x) is not None and math.isfinite(float(f(x)))]
        return float(sum(vals) / len(vals)) if vals else None
    first, last = rows[:k], rows[-k:]
    q = lambda x: (x.get("mean_squared_standardized_bias_full")
                   if isinstance(x, dict) else None)
    first_bias = avg(first, lambda x: x.get("mean_squared_standardized_bias_full"))
    last_bias = avg(last, lambda x: x.get("mean_squared_standardized_bias_full"))
    first_loss = avg(first, lambda x: x.get("stats_loss"))
    last_loss = avg(last, lambda x: x.get("stats_loss"))
    return {
        "n_stats_updates": len(rows),
        "first_window_n": len(first), "last_window_n": len(last),
        "window_fraction": 0.10,
        "first_mean_stats_loss": first_loss,
        "last_mean_stats_loss": last_loss,
        "first_mean_full_standardized_bias_sq": first_bias,
        "last_mean_full_standardized_bias_sq": last_bias,
        "objective_improved_bias_sq": (bool(last_bias < first_bias) if (first_bias is not None and last_bias is not None) else None),
        "objective_matched_final_bias_sq_lt_0p1": (bool(last_bias is not None and last_bias < 0.1)),
        "last_mean_variance_ratio": avg(last, lambda x: float(np.mean(x.get("variance_ratio_full_over_ref", []))) if x.get("variance_ratio_full_over_ref") else None),
        "last_mean_stats_grad_norm": avg(last, lambda x: x.get("stats_grad_norm")),
        "zero_stats_grad_rows": int(sum(1 for x in rows if x.get("stats_treated_zero"))),
    }


def main():
    base_val = load_json(R.OUT / "p1_training" / "baseline_B_val_rmse.json") or {}
    ref_meta = load_json(R.OUT / "p2_reference_same_window.json") or {}
    ref_ke = ref_meta.get("kinetic_partition_reference_20_500ps")
    traj_rows = []
    details = {}
    # Per trajectory metrics (B + T0/T1/T2)
    for seed in R.SEED_ORDER:
        for arm in ["B"] + R.ARM_ORDER:
            seed_int = int(CFG["p1_training"]["seeds"][seed])
            p1 = ({"completed": True, "result": {"val_metrics": base_val.get(seed, {}).get("val_metrics", {})},
                   "failure": None} if arm == "B" else arm_p1_info(seed, arm))
            roll = ({"completed": True, "safety_passed_100ps": None, "safety": None,
                     "failure": None, "result": None, "protocol": None} if arm == "B" else arm_roll_info(seed, arm))
            val = (p1.get("result") or {}).get("val_metrics") or {}
            for state in ("val0", "val600"):
                m = load_traj_metrics(seed, arm, state)
                if m is None:
                    traj_rows.append({
                        "seed_name": seed, "seed": seed_int, "arm": arm, "initial": state,
                        "available": False, "rollout_completed": bool(roll["completed"]),
                        "p1_completed": bool(p1["completed"]),
                        "failure": ((roll.get("failure") or p1.get("failure") or {}) or {}).get("reason"),
                        "val_position_RMSE_A": val.get("position_RMSE_A"),
                        "val_velocity_RMSE_A_fs": val.get("velocity_RMSE_A_fs"),
                    })
                    continue
                row = {
                    "seed_name": seed, "seed": seed_int, "arm": arm, "initial": state,
                    "available": True,
                    "rollout_completed": bool(roll["completed"]),
                    "safety_passed_100ps": roll["safety_passed_100ps"],
                    "p1_completed": bool(p1["completed"]),
                    "D_raw_A2_per_ps": m["D_raw_A2_per_ps"],
                    "D_std_A2_per_ps": m["D_oxygen_100ps_blocks"]["D_std_A2_per_ps"],
                    "D_abs_error_A2_per_ps": m["D_abs_error_vs_0.189463"],
                    "n_complete_blocks": m["D_oxygen_100ps_blocks"]["n_complete_blocks"],
                    "temperature_mean_K": m["temperature_and_KE"]["temperature_K"]["mean"],
                    "temperature_std_K": m["temperature_and_KE"]["temperature_K"]["std"],
                    "KE_translation_mean_eV": m["temperature_and_KE"]["per_frame_values"]["translation_eV"]["mean"],
                    "KE_translation_std_eV": m["temperature_and_KE"]["per_frame_values"]["translation_eV"]["std"],
                    "KE_rotation_mean_eV": m["temperature_and_KE"]["per_frame_values"]["rotation_eV"]["mean"],
                    "KE_rotation_std_eV": m["temperature_and_KE"]["per_frame_values"]["rotation_eV"]["std"],
                    "KE_internal_mean_eV": m["temperature_and_KE"]["per_frame_values"]["internal_eV"]["mean"],
                    "KE_internal_std_eV": m["temperature_and_KE"]["per_frame_values"]["internal_eV"]["std"],
                    "KE_total_mean_eV": m["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["mean"],
                    "KE_total_std_eV": m["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["std"],
                    "rdf_OO_rmse_vs_same_window_reference": m["rdf_OO"]["rmse_vs_same_window_reference"],
                    "orientation_integral_0_20ps_ps": m["orientation_correlation"]["integral_0_20ps_ps"],
                    "orientation_abs_deviation_vs_same_window_reference": m["orientation_correlation"]["abs_deviation_vs_same_window_reference"],
                    "topology_first_sustained_exchange_ps": m["topology_events"]["first_sustained_exchange_ps"],
                    "topology_sustained_exchange_present": m["topology_events"]["sustained_exchange_present"],
                    "max_assigned_OH_A": m["topology_events"]["max_assigned_OH_A"],
                    "max_exchange_count": m["topology_events"]["max_exchange_count"],
                    "com_msd_1ps_over_10x0p1ps": m["com_msd_auxiliary"]["ratio_1ps_over_10x_0p1ps"],
                    "val_position_RMSE_A": val.get("position_RMSE_A"),
                    "val_velocity_RMSE_A_fs": val.get("velocity_RMSE_A_fs"),
                }
                traj_rows.append(row)
    # per seed-arm summary
    seed_summary = {}
    for seed in R.SEED_ORDER:
        seed_summary[seed] = {}
        for arm in ["B"] + R.ARM_ORDER:
            trs = [r for r in traj_rows if r["seed_name"] == seed and r["arm"] == arm and r.get("available")]
            finite_ok = bool(trs) and all(math.isfinite(float(r["D_raw_A2_per_ps"])) and
                                         math.isfinite(float(r["rdf_OO_rmse_vs_same_window_reference"])) and
                                         math.isfinite(float(r["orientation_integral_0_20ps_ps"]))
                                         for r in trs)
            def mean(key):
                vals = [float(r[key]) for r in trs if r.get(key) is not None]
                return float(np.mean(vals)) if vals else None
            b = seed_summary.get(seed, {}).get("B")
            base_wp = base_val.get(seed, {}).get("val_metrics", {})
            if arm == "B":
                wp = base_wp.get("position_RMSE_A"); wv = base_wp.get("velocity_RMSE_A_fs")
            else:
                p1 = arm_p1_info(seed, arm)
                v = (p1.get("result") or {}).get("val_metrics") or {}
                wp = v.get("position_RMSE_A"); wv = v.get("velocity_RMSE_A_fs")
            b_wp = base_wp.get("position_RMSE_A"); b_wv = base_wp.get("velocity_RMSE_A_fs")
            rec = {
                "n_trajectories": len(trs),
                "mean_D_raw_A2_per_ps": mean("D_raw_A2_per_ps"),
                "mean_D_abs_error_A2_per_ps": mean("D_abs_error_A2_per_ps"),
                "mean_temperature_K": mean("temperature_mean_K"),
                "mean_temperature_std_K": mean("temperature_std_K"),
                "mean_KE_total_eV": mean("KE_total_mean_eV"),
                "mean_KE_translation_eV": mean("KE_translation_mean_eV"),
                "mean_KE_rotation_eV": mean("KE_rotation_mean_eV"),
                "mean_KE_internal_eV": mean("KE_internal_mean_eV"),
                "mean_KE_total_std_eV": mean("KE_total_std_eV"),
                "mean_rdf_OO_rmse": mean("rdf_OO_rmse_vs_same_window_reference"),
                "mean_orientation_integral_ps": mean("orientation_integral_0_20ps_ps"),
                "mean_orientation_abs_deviation_ps": mean("orientation_abs_deviation_vs_same_window_reference"),
                "any_sustained_exchange": bool(any(bool(r.get("topology_sustained_exchange_present")) for r in trs)) if trs else None,
                "max_assigned_OH_A": max([float(r["max_assigned_OH_A"]) for r in trs]) if trs else None,
                "all_finite": finite_ok if trs else False,
                "val_position_RMSE_A": wp,
                "val_velocity_RMSE_A_fs": wv,
                "val_position_worsening_fraction_vs_B": ((wp - b_wp) / b_wp) if (wp is not None and b_wp) else None,
                "val_velocity_worsening_fraction_vs_B": ((wv - b_wv) / b_wv) if (wv is not None and b_wv) else None,
                "rollout_completed": bool((ROLL / f"{seed}_{arm}" / "ARM_COMPLETED").exists()) if arm != "B" else True,
                "safety_passed_100ps": ((ROLL / f"{seed}_{arm}" / "SAFETY_PASSED_100PS").exists() if arm != "B" else None),
                "rollout_failure": load_json(ROLL / f"{seed}_{arm}" / "failure.json") if arm != "B" else None,
                "p1_completed": (load_json(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "result.json") or {}).get("state") == "completed" if arm != "B" else None,
                "p1_failure": load_json(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "failure.json") if arm != "B" else None,
            }
            seed_summary[seed][arm] = rec
    # thresholds and decision
    checks = {}
    def get(seed, arm, key):
        return seed_summary.get(seed, {}).get(arm, {}).get(key)
    reduction = {}
    for seed in ("seed2", "seed3"):
        b = get(seed, "B", "mean_D_abs_error_A2_per_ps")
        t2 = get(seed, "T2", "mean_D_abs_error_A2_per_ps")
        t0 = get(seed, "T0", "mean_D_abs_error_A2_per_ps")
        t1 = get(seed, "T1", "mean_D_abs_error_A2_per_ps")
        reduction[seed] = {
            "B_abs_error": b, "T2_abs_error": t2, "T0_abs_error": t0, "T1_abs_error": t1,
            "T2_reduction_fraction_vs_B": ((b - t2) / b) if (b and t2 is not None) else None,
            "T2_abs_error_minus_T0": (t2 - t0) if (t2 is not None and t0 is not None) else None,
            "T2_abs_error_minus_T1": (t2 - t1) if (t2 is not None and t1 is not None) else None,
        }
    checks["t2_seed2_seed3_D_reduction_ge_50pct"] = bool(all(
        v["T2_reduction_fraction_vs_B"] is not None and v["T2_reduction_fraction_vs_B"] >= 0.50
        for v in reduction.values()))
    checks["t2_beats_T0_and_T1_on_seed2_seed3"] = bool(all(
        v["T2_abs_error_minus_T0"] is not None and v["T2_abs_error_minus_T0"] < 0 and
        v["T2_abs_error_minus_T1"] is not None and v["T2_abs_error_minus_T1"] < 0
        for v in reduction.values()))
    b1 = get("seed1", "B", "mean_D_abs_error_A2_per_ps"); t21 = get("seed1", "T2", "mean_D_abs_error_A2_per_ps")
    checks["seed1_T2_increase_le_0p01"] = bool(t21 is not None and b1 is not None and (t21 - b1) <= 0.01)
    checks["T2_all_seeds_finite_and_no_sustained_exchange"] = bool(all(
        get(s, "T2", "all_finite") and get(s, "T2", "any_sustained_exchange") is False and
        get(s, "T2", "rollout_completed") and get(s, "T2", "safety_passed_100ps")
        for s in R.SEED_ORDER))
    checks["T2_all_seeds_VAL_pos_vel_within_10pct_of_B"] = bool(all(
        get(s, "T2", "val_position_worsening_fraction_vs_B") is not None and
        get(s, "T2", "val_position_worsening_fraction_vs_B") <= 0.10 and
        get(s, "T2", "val_velocity_worsening_fraction_vs_B") is not None and
        get(s, "T2", "val_velocity_worsening_fraction_vs_B") <= 0.10
        for s in R.SEED_ORDER))
    checks["T2_seed2_seed3_RDF_abs_deviation_decreases_vs_B"] = bool(all(
        get(s, "T2", "mean_rdf_OO_rmse") is not None and get(s, "B", "mean_rdf_OO_rmse") is not None and
        get(s, "T2", "mean_rdf_OO_rmse") < get(s, "B", "mean_rdf_OO_rmse")
        for s in ("seed2", "seed3")))
    checks["T2_seed2_seed3_orientation_abs_deviation_decreases_vs_B"] = bool(all(
        get(s, "T2", "mean_orientation_abs_deviation_ps") is not None and
        get(s, "B", "mean_orientation_abs_deviation_ps") is not None and
        get(s, "T2", "mean_orientation_abs_deviation_ps") < get(s, "B", "mean_orientation_abs_deviation_ps")
        for s in ("seed2", "seed3")))
    # kinetic reference deviations
    ke_diag = {}
    if ref_ke:
        for seed in ("seed2", "seed3"):
            for arm in ("B", "T2"):
                rec = seed_summary[seed].get(arm, {})
                diffs = {}
                for k, refk in [("mean_KE_translation_eV", "translation_eV"),
                                ("mean_KE_rotation_eV", "rotation_eV"),
                                ("mean_KE_internal_eV", "internal_eV"),
                                ("mean_KE_total_eV", "total_KE_eV")]:
                    val = rec.get(k); refv = ref_ke[refk]["mean"]
                    diffs[k] = abs(val - refv) if val is not None else None
                ke_diag[f"{seed}_{arm}"] = diffs
    kinetic_only = False
    kinetic_detail = {}
    if ref_ke:
        for seed in ("seed2", "seed3"):
            b = ke_diag[f"{seed}_B"]; t = ke_diag[f"{seed}_T2"]
            ke_improves = bool(t.get("mean_KE_total_eV") is not None and b.get("mean_KE_total_eV") is not None and
                               t["mean_KE_total_eV"] < b["mean_KE_total_eV"])
            rot_improves = bool(get(seed, "T2", "mean_orientation_abs_deviation_ps") is not None and
                                get(seed, "B", "mean_orientation_abs_deviation_ps") is not None and
                                get(seed, "T2", "mean_orientation_abs_deviation_ps") < get(seed, "B", "mean_orientation_abs_deviation_ps"))
            rdf_improves = bool(get(seed, "T2", "mean_rdf_OO_rmse") is not None and
                                get(seed, "B", "mean_rdf_OO_rmse") is not None and
                                get(seed, "T2", "mean_rdf_OO_rmse") < get(seed, "B", "mean_rdf_OO_rmse"))
            diff_improves = bool(reduction[seed]["T2_reduction_fraction_vs_B"] is not None and
                                 reduction[seed]["T2_reduction_fraction_vs_B"] >= 0.50)
            kinetic_detail[seed] = {
                "B_KE_total_abs_dev_eV": b.get("mean_KE_total_eV"),
                "T2_KE_total_abs_dev_eV": t.get("mean_KE_total_eV"),
                "B_KE_component_abs_dev_eV": {k: b.get(k) for k in ("mean_KE_translation_eV", "mean_KE_rotation_eV", "mean_KE_internal_eV")},
                "T2_KE_component_abs_dev_eV": {k: t.get(k) for k in ("mean_KE_translation_eV", "mean_KE_rotation_eV", "mean_KE_internal_eV")},
                "ke_improves": ke_improves, "diffusion_improves": diff_improves,
                "rotation_improves": rot_improves, "rdf_improves": rdf_improves}
            if ke_improves and not (rot_improves and diff_improves and rdf_improves):
                kinetic_only = True
    checks["stop_if_T2_only_repairs_kinetic_but_not_diffusion_or_rotation"] = bool(kinetic_only)
    # equality / attribution diagnostics
    t1_equals = {}
    t0_equals = {}
    for seed in ("seed2", "seed3"):
        t2 = reduction[seed]["T2_abs_error"]; t1 = reduction[seed]["T1_abs_error"]; t0 = reduction[seed]["T0_abs_error"]
        t1_equals[seed] = bool((t1 is not None and t2 is not None and abs(t1 - t2) <= TOL) or
                               (reduction[seed]["T1_abs_error"] is not None and get(seed, "T1", "mean_D_abs_error_A2_per_ps") is not None and
                                ((get(seed, "B", "mean_D_abs_error_A2_per_ps") - get(seed, "T1", "mean_D_abs_error_A2_per_ps")) /
                                 get(seed, "B", "mean_D_abs_error_A2_per_ps")) >= 0.50 if get(seed, "B", "mean_D_abs_error_A2_per_ps") else False))
        t0_equals[seed] = bool((t0 is not None and t2 is not None and abs(t0 - t2) <= TOL) or
                               (reduction[seed]["T0_abs_error"] is not None and get(seed, "B", "mean_D_abs_error_A2_per_ps") is not None and
                                ((get(seed, "B", "mean_D_abs_error_A2_per_ps") - get(seed, "T0", "mean_D_abs_error_A2_per_ps")) /
                                 get(seed, "B", "mean_D_abs_error_A2_per_ps")) >= 0.50 if get(seed, "B", "mean_D_abs_error_A2_per_ps") else False))
    checks["stop_if_T1_equals_T2"] = bool(any(t1_equals.values()))
    checks["stop_if_T0_equals_T2"] = bool(any(t0_equals.values()))
    # stats diagnostics for optimization-vs-hypothesis distinction
    stats_diag = {(s, a): train_stats_summary(s, a) for s in R.SEED_ORDER for a in ("T1", "T2")}
    # all arms complete/safe (for experiment validity)
    all_complete = all(seed_summary[s][a]["rollout_completed"] and seed_summary[s][a]["safety_passed_100ps"]
                       for s in R.SEED_ORDER for a in R.ARM_ORDER)
    prereq_keys = [
        "t2_seed2_seed3_D_reduction_ge_50pct",
        "t2_beats_T0_and_T1_on_seed2_seed3",
        "seed1_T2_increase_le_0p01",
        "T2_all_seeds_finite_and_no_sustained_exchange",
        "T2_all_seeds_VAL_pos_vel_within_10pct_of_B",
        "T2_seed2_seed3_RDF_abs_deviation_decreases_vs_B",
        "T2_seed2_seed3_orientation_abs_deviation_decreases_vs_B",
    ]
    thresholds_pass = bool(all(checks[k] for k in prereq_keys))
    attribution_clear = not (checks["stop_if_T1_equals_T2"] or checks["stop_if_T0_equals_T2"])
    recommend = bool(all_complete and thresholds_pass and attribution_clear and
                     not checks["stop_if_T2_only_repairs_kinetic_but_not_diffusion_or_rotation"])
    # optimization vs hypothesis if D fails
    opt_diag = {}
    for seed in R.SEED_ORDER:
        sd_t2 = stats_diag[(seed, "T2")]
        sd_t1 = stats_diag[(seed, "T1")]
        matched = bool(sd_t2 and sd_t2.get("objective_matched_final_bias_sq_lt_0p1"))
        improved = bool(sd_t2 and sd_t2.get("objective_improved_bias_sq"))
        if sd_t2:
            trend = "improved_but_far_from_target" if (improved and not matched) else (
                "worsened" if (not improved and not matched) else "matched")
        else:
            trend = "insufficient_stats_log"
        opt_diag[seed] = {
            "T2_objective_matched_final_bias_sq_lt_0p1": matched,
            "T2_objective_improved_first_to_last_bias_sq": improved,
            "T2_objective_trend": trend,
            "T2_stats_diagnostics": sd_t2,
            "T1_stats_diagnostics": sd_t1,
            "interpretation_if_D_fails": (
                "optimization_failure_suspected_T2_objective_never_reached_TRAIN_distribution" if sd_t2 and not matched else
                "hypothesis_or_objective_mismatch_if_objective_matched_but_D_failed" if matched else "insufficient_stats_log"),
        }
    aggregate = {
        "round": 15, "config_sha256": R.sha256_file(R.CONFIG),
        "reference_D_A2_per_ps": D_REF,
        "reference_orientation_integral_ps": ROT_REF,
        "reference_same_window_json": str(R.OUT / "p2_reference_same_window.json"),
        "reference_kinetic_partition": ref_ke,
        "trajectory_rows": traj_rows,
        "seed_arm_summary": seed_summary,
        "D_reduction_diagnostics": reduction,
        "checks": checks,
        "prereg_threshold_keys": prereq_keys,
        "all_prereg_thresholds_pass": thresholds_pass,
        "attribution_clear": attribution_clear,
        "all_9_arms_completed_and_safety_passed": bool(all_complete),
        "kinetic_only_detail": kinetic_detail,
        "T1_equals_T2_by_seed": t1_equals,
        "T0_equals_T2_by_seed": t0_equals,
        "kinetic_deviation_from_reference": ke_diag,
        "optimization_vs_hypothesis_diagnostics": opt_diag,
        "recommend_next_round_new_seeds_and_unseen_initials": recommend,
        "decision_constraints_note": "No automatic extension to 2.5 ns/new seeds/larger timesteps; current round is development evidence on existing three seeds only.",
    }
    R.write_json(AN / "aggregate.json", aggregate)
    # seed-arm CSV
    csv_rows = []
    for seed in R.SEED_ORDER:
        for arm in ["B"] + R.ARM_ORDER:
            rec = seed_summary[seed][arm]
            csv_rows.append({"seed_name": seed, **{k: v for k, v in rec.items() if not isinstance(v, (dict, list))}})
    if csv_rows:
        keys = []
        for r in csv_rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(AN / "seed_arm_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(csv_rows)
    # flat trajectory CSV
    if traj_rows:
        keys = []
        for r in traj_rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(AN / "trajectory_metrics_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(traj_rows)
    print(json.dumps({"event": "p2_aggregate_done", "thresholds_pass": thresholds_pass,
                      "all_complete": bool(all_complete),
                      "recommend_next_round": recommend,
                      "checks": checks}, indent=2), flush=True)

if __name__ == "__main__":
    main()
