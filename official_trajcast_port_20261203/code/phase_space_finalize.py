"""Merge frozen-weight diagnostic outputs into canonical JSON/CSV and summary.

No model inference, no training. Reads:
  results/phase_space_diagnostics/diagnostics.json        (first-pass model probe)
  results/phase_space_diagnostics/flatness_fixed.json     (fixed flatness rerun)
  results/phase_space_diagnostics/branch_ablation.json    (if present)
  results/phase_space_diagnostics/replication.json        (if present)
  results/phase_space_diagnostics/thermostat_control.json (if present)
Writes:
  diagnostics.json / diagnostics.csv (updated with behavior + fixed flatness)
  summary_for_report.json
"""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD

OUT = PSD.OUT
CFG = PSD.CONFIG


def rank(v):
    v = np.asarray(v, dtype=float)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=float)
    r[o] = np.arange(len(v), dtype=float)
    return r


def spearman(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None
    return float(np.corrcoef(rank(x[m]), rank(y[m]))[0, 1])


def pearson(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None
    return float(np.corrcoef(x[m], y[m])[0, 1])


def partial_spearman(x, y, controls):
    rx, ry = rank(x), rank(y)
    cols = [np.ones(len(rx))] + [rank(c) for c in controls]
    A = np.column_stack(cols)
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def metric(it, name):
    if name == "mass_weighted_loss":
        return it["one_step_loss"]["mass_weighted_loss"]
    if name == "position_RMSE_A":
        return it["one_step_loss"]["position_RMSE_A"]
    if name == "velocity_RMSE_A_fs":
        return it["one_step_loss"]["velocity_RMSE_A_fs"]
    if name == "one_step_internal_KE_bias_eV":
        return it["one_step_mode_bias"]["internal_eV"]
    if name == "one_step_total_KE_bias_eV":
        return it["one_step_mode_bias"]["total_KE_eV"]
    if name == "short_nve_delta_total_KE_eV":
        return it["short_nve"]["delta_total_KE_eV"]
    if name == "short_nve_delta_internal_eV":
        return it["short_nve"]["delta_internal_eV"]
    if name.startswith("sym_k") and name.endswith("_rel_frob"):
        k = name[len("sym_k"):-len("_rel_frob")]
        return it["symplectic"][f"k{k}"]["relative_frobenius_defect"]
    if name.startswith("sym_k") and name.endswith("_cross"):
        k = name[len("sym_k"):-len("_cross")]
        return it["symplectic"][f"k{k}"]["cross_pattern_leakage_rms"]
    if name.startswith("sym_k") and name.endswith("_pairmean"):
        k = name[len("sym_k"):-len("_pairmean")]
        return float(np.mean(it["symplectic"][f"k{k}"]["canonical_pair_abs_deviation"]))
    if name.startswith("sym_k") and "_pair_" in name:
        k, pat = name[len("sym_k"):].split("_pair_", 1)
        return it["symplectic"][f"k{k}"]["pattern_pair_defect"][pat]
    raise KeyError(name)


def main():
    diag = json.loads((OUT / "diagnostics.json").read_text())
    flat_path = OUT / "flatness_fixed.json"
    if flat_path.exists():
        flat = json.loads(flat_path.read_text())
        diag["flatness"] = flat["flatness"]
        diag["flatness_source"] = "flatness_fixed.json"
        diag["flatness_note"] = ("Original flatness pass had a slice-order bug in "
                                 "state_dict_from_vector (sorted vector assigned in "
                                 "insertion order); fixed with sorted-key inverse and "
                                 "deterministic SHA256-seeded random directions, then rerun "
                                 "via --flatness-only. Distances in model items were unaffected.")
    behavior = PSD.behavior_map()
    for it in diag["models"]:
        it["behavior"] = behavior.get(it["id"])
    diag["correlations"] = PSD.make_correlations(diag["models"])
    diag["finalize_script_sha256"] = R.sha256_file(Path(__file__).resolve())
    R.write_json(OUT / "diagnostics.json", diag)

    # rebuild CSV with behavior columns populated
    rows = []
    for it in diag["models"]:
        row = {
            "id": it["id"], "arm": it["arm"], "seed": it["seed"],
            "checkpoint": it["relpath"], "checkpoint_sha256": it["sha256"],
            "mass_weighted_loss": it["one_step_loss"]["mass_weighted_loss"],
            "position_RMSE_A": it["one_step_loss"]["position_RMSE_A"],
            "velocity_RMSE_A_fs": it["one_step_loss"]["velocity_RMSE_A_fs"],
            "one_step_internal_KE_bias_eV": it["one_step_internal_KE_bias_eV"],
            "one_step_total_KE_bias_eV": it["one_step_total_KE_bias_eV"],
            "param_distance_rel_to_B": it.get("parameter_distance_to_same_seed_B_rel"),
            "param_cosine_to_B": it.get("parameter_cosine_to_same_seed_B"),
            "short_nve_delta_total_KE_eV": it.get("short_nve", {}).get("delta_total_KE_eV"),
            "short_nve_relative_delta_total_KE": it.get("short_nve", {}).get("relative_delta_total_KE"),
            "short_nve_delta_internal_eV": it.get("short_nve", {}).get("delta_internal_eV"),
        }
        sym = it.get("symplectic", {})
        for k in (1, 2, 4):
            sk = sym.get(f"k{k}", {})
            row[f"symplectic_k{k}_rel_frob"] = sk.get("relative_frobenius_defect")
            row[f"symplectic_k{k}_pair_defect_mean"] = (
                float(np.mean(sk["canonical_pair_abs_deviation"]))
                if sk.get("canonical_pair_abs_deviation") else None)
            row[f"symplectic_k{k}_cross_leak_rms"] = sk.get("cross_pattern_leakage_rms")
            row[f"symplectic_k{k}_det_ratio"] = sk.get("det_Sk_over_det_S0")
            for p in ["local_internal", "local_rotation", "long_wave_collective", "local_collective_mixed"]:
                row[f"symplectic_k{k}_pairdef_{p}"] = sk.get("pattern_pair_defect", {}).get(p)
        b = it.get("behavior") or {}
        for k in ("D_raw", "D_abs_error", "KE_internal", "KE_total", "RDF_RMSE", "orientation_abs_dev"):
            row[f"behavior_{k}"] = b.get(k)
        rows.append(row)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "diagnostics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    # -------- summary for report --------
    with_beh = [it for it in diag["models"] if it.get("behavior")]
    no_out = [it for it in with_beh if it["id"] != "T1_seed2"]
    behaviors = ["D_raw", "D_abs_error", "KE_internal", "KE_total", "RDF_RMSE", "orientation_abs_dev"]
    preds = ["mass_weighted_loss", "position_RMSE_A", "velocity_RMSE_A_fs",
             "one_step_internal_KE_bias_eV", "one_step_total_KE_bias_eV",
             "short_nve_delta_total_KE_eV", "short_nve_delta_internal_eV"]
    for k in (1, 2, 4):
        preds += [f"sym_k{k}_rel_frob", f"sym_k{k}_pairmean", f"sym_k{k}_cross"]
        for pat in ["local_internal", "local_rotation", "long_wave_collective", "local_collective_mixed"]:
            preds.append(f"sym_k{k}_pair_{pat}")
    corr_no_out = {}
    corr_all = {}
    for p in preds:
        for b in behaviors:
            xs = [metric(it, p) for it in no_out]
            ys = [it["behavior"][b] for it in no_out]
            corr_no_out[f"{p}__vs__{b}"] = {
                "n": len(no_out), "spearman_rho": spearman(xs, ys), "pearson_r": pearson(xs, ys)}
            xs_all = [metric(it, p) for it in with_beh]
            ys_all = [it["behavior"][b] for it in with_beh]
            corr_all[f"{p}__vs__{b}"] = {
                "n": len(with_beh), "spearman_rho": spearman(xs_all, ys_all),
                "pearson_r": pearson(xs_all, ys_all)}
    # T0-vs-B direction consistency against pooled sign
    direction = {}
    for arm in ["T0", "T1", "T2"]:
        direction[arm] = {}
        for p in ["mass_weighted_loss", "position_RMSE_A", "one_step_internal_KE_bias_eV",
                  "short_nve_delta_total_KE_eV", "sym_k1_rel_frob", "sym_k2_rel_frob",
                  "sym_k4_rel_frob", "sym_k1_cross", "sym_k1_pair_local_internal"]:
            direction[arm][p] = {}
            for b in behaviors:
                pooled = corr_no_out[f"{p}__vs__{b}"]["spearman_rho"]
                if pooled is None or abs(pooled) < 1e-12:
                    relation = 0
                else:
                    relation = 1 if pooled > 0 else -1
                per_seed = {}
                agree = 0
                for s in ["seed1", "seed2", "seed3"]:
                    mb = next(it for it in with_beh if it["id"] == f"B_{s}")
                    mt = next(it for it in with_beh if it["id"] == f"{arm}_{s}")
                    dx = metric(mt, p) - metric(mb, p)
                    dy = mt["behavior"][b] - mb["behavior"][b]
                    ok = bool(relation != 0 and np.sign(dx) == relation * np.sign(dy))
                    per_seed[s] = {"delta_metric": dx, "delta_behavior": dy,
                                   "consistent_with_pooled_sign": ok}
                    agree += int(ok)
                direction[arm][p][b] = {"pooled_relation_sign": relation,
                                        "consistent_seeds": agree, "per_seed": per_seed}
    # partial correlations on key axis
    def col(items, p):
        return [metric(it, p) for it in items]
    partials = {
        "k1_vs_D_given_KEint": partial_spearman(
            col(no_out, "sym_k1_rel_frob"), [it["behavior"]["D_raw"] for it in no_out],
            [[it["behavior"]["KE_internal"] for it in no_out]]),
        "k1_vs_KEint_given_D": partial_spearman(
            col(no_out, "sym_k1_rel_frob"), [it["behavior"]["KE_internal"] for it in no_out],
            [[it["behavior"]["D_raw"] for it in no_out]]),
        "k1_vs_D_given_pos": partial_spearman(
            col(no_out, "sym_k1_rel_frob"), [it["behavior"]["D_raw"] for it in no_out],
            [col(no_out, "position_RMSE_A")]),
        "k1_vs_KEint_given_pos": partial_spearman(
            col(no_out, "sym_k1_rel_frob"), [it["behavior"]["KE_internal"] for it in no_out],
            [col(no_out, "position_RMSE_A")]),
        "D_vs_KEint_given_k1": partial_spearman(
            [it["behavior"]["D_raw"] for it in no_out],
            [it["behavior"]["KE_internal"] for it in no_out], [col(no_out, "sym_k1_rel_frob")]),
        "k1_vs_D_given_KEint_and_pos": partial_spearman(
            col(no_out, "sym_k1_rel_frob"), [it["behavior"]["D_raw"] for it in no_out],
            [[it["behavior"]["KE_internal"] for it in no_out], col(no_out, "position_RMSE_A")]),
        "D_vs_KEint_raw": spearman([it["behavior"]["D_raw"] for it in no_out],
                                   [it["behavior"]["KE_internal"] for it in no_out]),
        "k1_internal_vs_D_given_KEint": partial_spearman(
            col(no_out, "sym_k1_pair_local_internal"),
            [it["behavior"]["D_raw"] for it in no_out],
            [[it["behavior"]["KE_internal"] for it in no_out]]),
    }
    # leave-one-seed-out for k1
    loso = {}
    for drop in ["seed1", "seed2", "seed3"]:
        sub = [it for it in no_out if not it["id"].endswith("_" + drop)]
        loso[drop] = {
            "n": len(sub),
            "rho_D_raw": spearman(col(sub, "sym_k1_rel_frob"),
                                  [it["behavior"]["D_raw"] for it in sub]),
            "rho_KE_internal": spearman(col(sub, "sym_k1_rel_frob"),
                                        [it["behavior"]["KE_internal"] for it in sub]),
        }
    # per-frame / within-seed summary
    within_seed = {}
    for s in ["seed1", "seed2", "seed3"]:
        sub = [it for it in with_beh if it["id"].endswith("_" + s)]
        within_seed[s] = {
            "n_arms": len(sub),
            "rho_k1_D_raw": spearman(col(sub, "sym_k1_rel_frob"),
                                     [it["behavior"]["D_raw"] for it in sub]),
            "rho_k1_KE_internal": spearman(col(sub, "sym_k1_rel_frob"),
                                           [it["behavior"]["KE_internal"] for it in sub]),
        }
    flatness = diag.get("flatness", {})
    flat_summary = {}
    for s, f in flatness.items():
        flat_summary[s] = {
            "rel_param_distance": f["B_to_T0_relative_parameter_distance"],
            "loss_B": f["single_step_loss_B"], "loss_T0": f["single_step_loss_T0"],
            "loss_rel_change": f["single_step_loss_relative_change"],
            "random_mean_abs_delta": f["random_mean_abs_delta"],
            "abs_T0_delta_over_random_mean_abs_delta": f["abs_T0_delta_over_random_mean_abs_delta"],
            "path_max_deviation": f["path_max_deviation_from_linear"],
            "random_mean_abs_midpoint_dev": f["random_mean_abs_midpoint_deviation"],
            "midpoint_dev_ratio": f["T0_midpoint_dev_over_random_mean_abs_mid_dev"],
        }
    b_to_d = {}
    base_ids = [it for it in with_beh if it["arm"] == "B"]
    for s1 in ["seed1", "seed2", "seed3"]:
        for s2 in ["seed1", "seed2", "seed3"]:
            if s1 >= s2:
                continue
            # item-level relative distance to same-seed B not available across seeds; compute from symmetry later if needed
    summary = {
        "config_sha256": R.sha256_file(CFG),
        "models_with_behavior": [it["id"] for it in with_beh],
        "excluded_outlier": "T1_seed2 (val600 sustained exchange from 363.2 ps, T~3062 K, D~59.5; aggregate mean D=30.07)",
        "symplectic_correlations_excl_T1_seed2": corr_no_out,
        "symplectic_correlations_all12": corr_all,
        "direction_consistency_vs_B": direction,
        "partial_spearman": partials,
        "leave_one_seed_out_k1": loso,
        "within_seed_k1": within_seed,
        "flatness_summary": flat_summary,
    }
    # optional branch ablation summary
    ba_path = OUT / "branch_ablation.json"
    if ba_path.exists():
        ba = json.loads(ba_path.read_text())
        tab = {}
        for r in ba["rows"]:
            tab.setdefault(r["id"], {})[r["variant"]] = r
        out = {}
        for mid, vs in tab.items():
            full = vs.get("full"); coll = vs.get("collective_off"); prop = vs.get("proposal_only")
            if not (full and coll and prop):
                continue
            out[mid] = {
                "loss_full": full["mass_weighted_loss"],
                "loss_collective_off": coll["mass_weighted_loss"],
                "loss_proposal_only": prop["mass_weighted_loss"],
                "collective_off_loss_ratio": coll["mass_weighted_loss"] / full["mass_weighted_loss"],
                "proposal_only_loss_ratio": prop["mass_weighted_loss"] / full["mass_weighted_loss"],
                "collective_off_loss_delta": coll["mass_weighted_loss"] - full["mass_weighted_loss"],
                "proposal_only_loss_delta": prop["mass_weighted_loss"] - full["mass_weighted_loss"],
                "nve_full_delta_total_KE": full["nve_delta_total_KE_eV"],
                "nve_collective_off_delta_total_KE": coll["nve_delta_total_KE_eV"],
                "nve_proposal_only_delta_total_KE": prop["nve_delta_total_KE_eV"],
                "internal_bias_full": full["one_step_internal_KE_bias_eV"],
                "internal_bias_collective_off": coll["one_step_internal_KE_bias_eV"],
                "internal_bias_proposal_only": prop["one_step_internal_KE_bias_eV"],
            }
        summary["branch_ablation"] = {
            "per_model": out,
            "mean_collective_off_loss_ratio": float(np.mean([v["collective_off_loss_ratio"] for v in out.values()])),
            "min_max_collective_off_loss_ratio": [float(min(v["collective_off_loss_ratio"] for v in out.values())),
                                                  float(max(v["collective_off_loss_ratio"] for v in out.values()))],
            "mean_proposal_only_loss_ratio": float(np.mean([v["proposal_only_loss_ratio"] for v in out.values()])),
            "min_max_proposal_only_loss_ratio": [float(min(v["proposal_only_loss_ratio"] for v in out.values())),
                                                 float(max(v["proposal_only_loss_ratio"] for v in out.values()))],
        }
    # optional branch symplectic summary
    bs_path = OUT / "branch_symplectic.json"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text())
        bt = {}
        for r in bs["rows"]:
            bt.setdefault(r["id"], {})[r["variant"]] = r
        out_bs = {}
        for mid, vs in bt.items():
            if not all(v in vs for v in ["full", "collective_off", "proposal_only"]):
                continue
            f, c, pr = vs["full"], vs["collective_off"], vs["proposal_only"]
            out_bs[mid] = {
                "k1_full": f["k1_relative_frobenius_defect"],
                "k1_collective_off": c["k1_relative_frobenius_defect"],
                "k1_proposal_only": pr["k1_relative_frobenius_defect"],
                "k1_ratio_collective_off_over_full": c["k1_relative_frobenius_defect"] / f["k1_relative_frobenius_defect"],
                "k1_ratio_proposal_only_over_full": pr["k1_relative_frobenius_defect"] / f["k1_relative_frobenius_defect"],
                "local_internal_full": f["k1_pairdef_local_internal"],
                "local_internal_collective_off": c["k1_pairdef_local_internal"],
                "cross_full": f["k1_cross_pattern_leakage_rms"],
                "cross_collective_off": c["k1_cross_pattern_leakage_rms"],
                "cross_proposal_only": pr["k1_cross_pattern_leakage_rms"],
            }
        if out_bs:
            cr = [v["k1_ratio_collective_off_over_full"] for v in out_bs.values()]
            pr = [v["k1_ratio_proposal_only_over_full"] for v in out_bs.values()]
            cx = [v["cross_collective_off"] / v["cross_full"] for v in out_bs.values()]
            summary["branch_symplectic"] = {
                "per_model": out_bs,
                "collective_off_ratio_median": float(np.median(cr)),
                "collective_off_ratio_range": [float(min(cr)), float(max(cr))],
                "collective_off_cross_ratio_median": float(np.median(cx)),
                "collective_off_cross_ratio_range": [float(min(cx)), float(max(cx))],
                "proposal_only_ratio_median": float(np.median(pr)),
                "proposal_only_ratio_range": [float(min(pr)), float(max(pr))],
            }

    # optional multi-frame replication summary
    rep_path = OUT / "replication.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        sm = rep["summaries"]
        rs = {}
        for col, s in sm.items():
            rs[col] = {k: s[k] for k in s if k != "per_frame"}
            rs[col]["per_frame_rho_D_raw"] = {fr: v["rho_D_raw"] for fr, v in s["per_frame"].items()}
            rs[col]["per_frame_rho_KE_internal"] = {fr: v["rho_KE_internal"] for fr, v in s["per_frame"].items()}
        # pooled correlation across models using per-model median over frames for k1
        per_model = rep["per_model"]
        ids = [i for i in per_model if i in behavior and i != "T1_seed2"]
        col_med = {}
        for metricname in ["k1_relative_frobenius_defect", "k1_pairdef_local_internal",
                           "k1_pairdef_local_rotation", "k1_pairdef_long_wave_collective",
                           "k1_cross_leakage_rms"]:
            xs = [per_model[i][metricname]["median"] for i in ids if metricname in per_model[i]]
            if len(xs) != len(ids):
                continue
            col_med[metricname] = {
                "rho_D_raw": spearman(xs, [behavior[i]["D_raw"] for i in ids]),
                "rho_KE_internal": spearman(xs, [behavior[i]["KE_internal"] for i in ids]),
                "rho_D_abs_error": spearman(xs, [behavior[i]["D_abs_error"] for i in ids]),
            }
        summary["replication"] = {"frames": rep["frames"], "metrics": rs, "per_model_median_correlations": col_med}
    # optional thermostat control summary
    th_path = OUT / "thermostat_control.json"
    if th_path.exists():
        th = json.loads(th_path.read_text())
        by = {}
        for r in th["rows"]:
            by.setdefault(r["id"], {})[r["protocol"]] = r
        ids = [i for i in by if i in behavior]
        out = {}
        for i in ids:
            d = {"behavior": behavior[i]}
            for p, r in by[i].items():
                d[p] = {k: r.get(k) for k in [
                    "initial_T_K", "final_T_K", "mean_T_K", "std_T_K",
                    "delta_total_KE_eV", "relative_delta_total_KE",
                    "delta_internal_KE_eV", "final_msd_internal_A2",
                    "final_com_msd_A2", "n_completed", "finite"]}
            out[i] = d
        corr = {}
        for p in sorted({p for v in by.values() for p in v}):
            for fld in ["delta_total_KE_eV", "delta_internal_KE_eV", "final_msd_internal_A2"]:
                xs = [by[i][p][fld] for i in ids if i != "T1_seed2" and p in by[i]]
                sub = [i for i in ids if i != "T1_seed2" and p in by[i]]
                if len(xs) < 4:
                    continue
                for b in ["D_raw", "KE_internal", "D_abs_error", "RDF_RMSE", "orientation_abs_dev"]:
                    ys = [behavior[i][b] for i in sub]
                    corr[f"{p}|{fld}__vs__{b}"] = {
                        "n": len(sub), "spearman_rho": spearman(xs, ys), "pearson_r": pearson(xs, ys)}
        summary["thermostat_control"] = {
            "protocols": th["protocols"], "steps": th["steps"], "by_model": out,
            "correlations_excl_T1_seed2": corr,
        }
    R.write_json(OUT / "summary_for_report.json", summary)
    print(json.dumps({"event": "finalize_done",
                      "diagnostics_json": str(OUT / "diagnostics.json"),
                      "summary_json": str(OUT / "summary_for_report.json"),
                      "has_branch": ba_path.exists(),
                      "has_replication": rep_path.exists(),
                      "has_thermostat": th_path.exists()}, indent=2))


if __name__ == "__main__":
    main()
