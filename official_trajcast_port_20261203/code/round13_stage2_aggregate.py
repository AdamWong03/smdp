"""Aggregate Round-13 Stage-2 outputs: full 0-100k curves, node diagnostics,
P3-vs-P0 bootstrap/tail means, 640 fs rollouts, 100 ps NVT analyses, answers."""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13

ROOT = R13.ROOT
S1 = ROOT / "results/round13"
S2 = ROOT / "results/round13_stage2"
WORK = S2 / "_work/eval"
SHORT = S2 / "_short_work"
NVT = S2 / "nvt100ps"
ANV = S2 / "nvt100ps_analysis"
REFS = S2 / "nvt100ps_refs"
BOOT_B = 2000
SEED = 20261222
LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]
SEEDS = ["seed1", "seed2"]
NODES = ["40k", "60k", "80k", "100k", "best"]
METRICS = {
    "position_RMSE_A": "final_pos_RMSE_A",
    "velocity_RMSE_A_fs": "final_vel_RMSE_A_fs",
    "H_position_RMSE_A": "final_H_pos_RMSE_A",
    "O_position_RMSE_A": "final_O_pos_RMSE_A",
    "H_velocity_RMSE_A_fs": "final_H_vel_RMSE_A_fs",
    "O_velocity_RMSE_A_fs": "final_O_vel_RMSE_A_fs",
}
D_REF = 0.189463
D_REF_STD = 0.029100
KE_SOURCE = {"translation_eV": 2.463, "rotation_eV": 2.478, "internal_eV": 2.398, "total_KE_eV": 7.339}
KB = 8.617333262e-5


def write_csv(path: Path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = obj


def jload(p):
    return R13.read_json(Path(p))


def load_curves():
    # Stage1 rows (only overlap P0/P3 lines)
    s1_rows = list(csv.DictReader(open(S1 / "learning_curves.csv")))
    out = []
    for r in s1_rows:
        if r["run_id"] in LINES:
            r = dict(r)
            r["stage"] = 1
            out.append(r)
    s2_rows = []
    for line in LINES:
        p = ROOT / f"runs/round13_stage2_{line}/training_curve.jsonl"
        variant, seed_name = line.split("_")
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            flat = {}
            flatten("", rec, flat)
            flat.update({"run_id": line, "variant": variant, "seed_name": seed_name,
                         "stage": 2})
            s2_rows.append(flat)
            out.append(flat)
    # numeric sort
    out.sort(key=lambda r: (LINES.index(r["run_id"]), int(r["step"])))
    write_csv(S2 / "full_training_curves_0_100k.csv", out)
    R13.write_json(S2 / "full_training_curves_0_100k.json", out)
    write_csv(S2 / "stage2_training_curves.csv", s2_rows)
    # 80-row per-stage1 + stage2 total 160 rows expected
    return out, s2_rows


def official_ref():
    return jload(S1 / "official_reference.json")


def load_node_summaries():
    rows = []
    for line in LINES:
        for node in NODES:
            for split in ("val", "test"):
                p = WORK / f"{line}__{node}__{split}_summary.json"
                if not p.exists():
                    print(f"[agg] missing node summary {p}", flush=True)
                    continue
                d = jload(p)
                d["node"] = node
                d["which"] = node
                rows.append(d)
    write_csv(S2 / "node_endpoint_summary.csv", rows)
    R13.write_json(S2 / "node_endpoint_summary.json", rows)

    coll = []
    for line in LINES:
        for node in NODES:
            p = WORK / f"{line}__{node}__collective.json"
            if not p.exists():
                continue
            d = jload(p)
            d["node"] = node
            d["label"] = node
            coll.append(d)
    write_csv(S2 / "node_collective_summary.csv", coll)
    R13.write_json(S2 / "node_collective_summary.json", coll)
    gaps = []
    cidx = {(r["run_id"], r["node"]): r for r in coll}
    metrics = ["collective_scalar_relative_residual_RMS", "collective_vector_relative_residual_RMS",
               "collective_output_change_position_RMS_A", "collective_output_change_velocity_RMS_A_fs",
               "delta_position_RMSE_with_minus_without_collective_A",
               "delta_velocity_RMSE_with_minus_without_collective_A_fs"]
    for v in ("P0", "P3"):
        for node in NODES:
            a = cidx.get((f"{v}_seed1", node)); b = cidx.get((f"{v}_seed2", node))
            if not a or not b:
                continue
            for m in metrics:
                va, vb = float(a[m]), float(b[m])
                gaps.append({"variant": v, "node": node, "metric": m,
                             "seed1_value": va, "seed2_value": vb,
                             "seed1_minus_seed2": va - vb, "abs_seed_gap": abs(va - vb),
                             "ratio_seed1_over_seed2": (va / vb) if vb != 0 else None})
    write_csv(S2 / "node_collective_seed_gap.csv", gaps)
    return rows, coll, gaps


def relative_changes(rows, official):
    metric_keys = [
        "position_RMSE_A", "velocity_RMSE_A_fs",
        "H_position_RMSE_A", "O_position_RMSE_A",
        "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
        "position_MAE_A", "velocity_MAE_A_fs",
        "mass_weighted_position_RMSE_A", "mass_weighted_velocity_RMSE_A_fs",
        "proposal_position_RMSE_A", "proposal_velocity_RMSE_A_fs",
        "proposal_H_position_RMSE_A", "proposal_O_position_RMSE_A",
        "proposal_H_velocity_RMSE_A_fs", "proposal_O_velocity_RMSE_A_fs",
        "bond_length_RMSE_A", "angle_RMSE_deg", "HH_RMSE_A",
        "com_displacement_RMSE_A", "orientation_error_deg_mean",
        "disp_error_trans_RMS_A", "disp_error_rot_RMS_A", "disp_error_internal_RMS_A",
        "vel_trans_RMS_A_fs", "vel_rot_tangential_RMS_A_fs", "vel_internal_RMS_A_fs",
        "vel_OH_stretch_RMS_A_fs", "vel_bend_RMS_A_fs",
        "KE_trans_MAE_per_molecule_eV", "KE_rot_MAE_per_molecule_eV",
        "KE_internal_MAE_per_molecule_eV", "KE_total_MAE_per_molecule_eV",
    ]
    idx = {(r["run_id"], r["node"], r["split"]): r for r in rows}
    p0rows = []
    offrows = []
    for r in rows:
        p0 = idx.get((f"P0_{r['seed_name']}", r["node"], r["split"]))
        off = official.get(r["split"], {})
        for k in metric_keys:
            if r.get(k) is None:
                continue
            val = float(r[k])
            p0v = float(p0[k]) if p0 and p0.get(k) is not None else None
            ov = off.get(k)
            p0rows.append({
                "run_id": r["run_id"], "variant": r["variant"], "seed_name": r["seed_name"],
                "node": r["node"], "split": r["split"], "metric": k, "value": val,
                "p0_same_seed_value": p0v,
                "pct_improvement_vs_p0_same_seed": (100.0 * (p0v - val) / p0v) if p0v not in (None, 0) else None,
            })
            offrows.append({
                "run_id": r["run_id"], "variant": r["variant"], "seed_name": r["seed_name"],
                "node": r["node"], "split": r["split"], "metric": k, "value": val,
                "official_value": float(ov) if isinstance(ov, (int, float)) else None,
                "pct_change_vs_official": (100.0 * (val - float(ov)) / float(ov))
                if isinstance(ov, (int, float)) and ov != 0 else None,
            })
    write_csv(S2 / "relative_changes_vs_p0.csv", p0rows)
    write_csv(S2 / "relative_changes_vs_official.csv", offrows)
    return p0rows, offrows


def read_per_frame(line, node, split, cols):
    p = WORK / f"{line}__{node}__{split}_per_frame.csv.gz"
    data = {c: [] for c in cols}
    with gzip.open(p, "rt", newline="") as f:
        for row in csv.DictReader(f):
            for c in cols:
                data[c].append(float(row[c]))
    return {c: np.asarray(v, dtype=np.float64) for c, v in data.items()}


def node_significance():
    idx_cache = {}
    for node in NODES:
        for split in ("val", "test"):
            n = 1250 if split == "val" else 1000
            for si, seed_name in enumerate(SEEDS):
                rng = np.random.default_rng(SEED + 100000 * NODES.index(node) +
                                            (50000 if split == "test" else 0) + si * 1000)
                idx_cache[(node, split, seed_name)] = rng.integers(0, n, size=(BOOT_B, n), dtype=np.int32)
    by_seed = []
    summary = []
    for node in NODES:
        for split in ("val", "test"):
            for mkey, col in METRICS.items():
                seed_recs = []
                for seed_name in SEEDS:
                    try:
                        a0 = read_per_frame(f"P0_{seed_name}", node, split, {col})[col]
                        ap = read_per_frame(f"P3_{seed_name}", node, split, {col})[col]
                    except FileNotFoundError:
                        continue
                    mse0 = a0 ** 2; msep = ap ** 2
                    r0 = float(np.sqrt(mse0.mean())); rp = float(np.sqrt(msep.mean()))
                    rel = 100.0 * (r0 - rp) / r0
                    idx = idx_cache[(node, split, seed_name)]
                    r0b = np.sqrt(mse0[idx].mean(axis=1)); rpb = np.sqrt(msep[idx].mean(axis=1))
                    diff_b = rpb - r0b
                    rel_b = 100.0 * (r0b - rpb) / np.maximum(r0b, 1e-30)
                    dlo, dhi = np.percentile(diff_b, [2.5, 97.5])
                    rlo, rhi = np.percentile(rel_b, [2.5, 97.5])
                    rec = {
                        "node": node, "seed_name": seed_name, "split": split, "metric": mkey,
                        "n_frames": int(len(a0)), "p0_RMSE": r0, "p3_RMSE": rp,
                        "delta_RMSE_p3_minus_p0": rp - r0,
                        "relative_improvement_pct": rel,
                        "bootstrap_reps": BOOT_B,
                        "bootstrap_delta_RMSE_ci95_low": float(dlo),
                        "bootstrap_delta_RMSE_ci95_high": float(dhi),
                        "bootstrap_relative_improvement_ci95_low_pct": float(rlo),
                        "bootstrap_relative_improvement_ci95_high_pct": float(rhi),
                        "ci95_excludes_zero": bool(dhi < 0 or dlo > 0),
                        "significant_improvement_ci95": bool(dhi < 0),
                        "meets_2pct": bool(rel >= 2.0),
                        "seed_pass_threshold": bool(rel >= 2.0 and dhi < 0),
                    }
                    by_seed.append(rec); seed_recs.append(rec)
                if len(seed_recs) == 2:
                    rels = [x["relative_improvement_pct"] for x in seed_recs]
                    summary.append({
                        "node": node, "split": split, "metric": mkey,
                        "seed1_relative_improvement_pct": rels[0],
                        "seed2_relative_improvement_pct": rels[1],
                        "seed_mean_relative_improvement_pct": float(np.mean(rels)),
                        "seed1_seed_pass_threshold": seed_recs[0]["seed_pass_threshold"],
                        "seed2_seed_pass_threshold": seed_recs[1]["seed_pass_threshold"],
                        "n_seeds_pass_threshold": int(sum(x["seed_pass_threshold"] for x in seed_recs)),
                        "both_seeds_pass_threshold": bool(all(x["seed_pass_threshold"] for x in seed_recs)),
                        "both_seeds_positive": bool(all(x > 0 for x in rels)),
                    })
    write_csv(S2 / "p3_vs_p0_significance_by_seed.csv", by_seed)
    write_csv(S2 / "p3_vs_p0_significance_summary.csv", summary)
    R13.write_json(S2 / "p3_vs_p0_significance.json", {
        "bootstrap": "paired-frame bootstrap 2000 reps, same resample indices within seed/node/split across metrics; global RMSE from per-frame MSE",
        "threshold": ">=2% relative RMSE improvement P3 vs P0 same seed + paired bootstrap 95% CI excluding 0, both seeds",
        "by_seed": by_seed, "summary": summary})
    return by_seed, summary


def tail_3point(full_curves):
    steps = [90000, 95000, 100000]
    rows = []
    by = defaultdict(dict)
    for r in full_curves:
        st = int(r["step"])
        if st in steps:
            by[r["run_id"]][st] = r
    out = []
    for variant in ("P0", "P3"):
        for seed_name in SEEDS:
            line = f"{variant}_{seed_name}"
            for st in steps:
                r = by.get(line, {}).get(st)
                if r is None:
                    continue
                out.append({
                    "run_id": line, "variant": variant, "seed_name": seed_name, "step": st,
                    "val_pos_RMSE_A": float(r["validation.position_RMSE_A"]),
                    "val_vel_RMSE_A_fs": float(r["validation.velocity_RMSE_A_fs"]),
                    "val_H_pos_RMSE_A": float(r["validation.H_position_RMSE_A"]),
                    "val_O_pos_RMSE_A": float(r["validation.O_position_RMSE_A"]),
                    "val_H_vel_RMSE_A_fs": float(r["validation.H_velocity_RMSE_A_fs"]),
                    "val_O_vel_RMSE_A_fs": float(r["validation.O_velocity_RMSE_A_fs"]),
                })
    # 3-point means
    for variant in ("P0", "P3"):
        for seed_name in SEEDS:
            line = f"{variant}_{seed_name}"
            rs = [r for r in out if r["run_id"] == line]
            if len(rs) != 3:
                continue
            rec = {"run_id": line, "variant": variant, "seed_name": seed_name,
                   "n_points": len(rs)}
            for k in ["val_pos_RMSE_A", "val_vel_RMSE_A_fs", "val_H_pos_RMSE_A",
                      "val_O_pos_RMSE_A", "val_H_vel_RMSE_A_fs", "val_O_vel_RMSE_A_fs"]:
                rec[f"mean3_{k}"] = float(np.mean([r[k] for r in rs]))
            rows.append(rec)
    imp = []
    rmap = {r["run_id"]: r for r in rows}
    metrics = ["val_pos_RMSE_A", "val_vel_RMSE_A_fs", "val_H_pos_RMSE_A",
               "val_O_pos_RMSE_A", "val_H_vel_RMSE_A_fs", "val_O_vel_RMSE_A_fs"]
    for seed_name in SEEDS:
        p0 = rmap[f"P0_{seed_name}"]; p3 = rmap[f"P3_{seed_name}"]
        for k in metrics:
            a, b = p0[f"mean3_{k}"], p3[f"mean3_{k}"]
            imp.append({"seed_name": seed_name, "metric": k, "p0_mean3": a, "p3_mean3": b,
                        "p3_minus_p0": b - a, "p3_relative_improvement_pct": 100.0 * (a - b) / a})
    # summarize both seeds per metric
    summ = []
    for k in metrics:
        rs = [r for r in imp if r["metric"] == k]
        summ.append({"metric": k,
                     "seed1_improvement_pct": rs[0]["p3_relative_improvement_pct"],
                     "seed2_improvement_pct": rs[1]["p3_relative_improvement_pct"],
                     "seed_mean_improvement_pct": float(np.mean([r["p3_relative_improvement_pct"] for r in rs])),
                     "both_seeds_positive": bool(all(r["p3_relative_improvement_pct"] > 0 for r in rs))})
    write_csv(S2 / "tail_3point_val_points.csv", out)
    write_csv(S2 / "tail_3point_mean_val.csv", rows)
    write_csv(S2 / "tail_3point_improvement.csv", imp)
    write_csv(S2 / "tail_3point_summary.csv", summ)
    R13.write_json(S2 / "tail_3point_summary.json", {"points": out, "means": rows,
                                                      "improvements": imp, "summary": summ})
    return summ


def load_short_rollouts():
    off_rows = list(csv.DictReader(open(ROOT / "results/round12/seed_sensitivity/short_rollout_config_summary.csv")))
    official = {int(r["config_index"]): r for r in off_rows
                if r["checkpoint"] == "official" and r["ensemble"] == "nve"}
    config_rows = []; model_rows = []; paired_rows = []
    for line in LINES:
        variant, seed_name = line.split("_")
        meta = jload(ROOT / f"runs/round13_stage2_{line}/metadata.json")
        for node in NODES:
            p = SHORT / f"{line}__{node}__config_summaries.json"
            if not p.exists():
                print(f"[agg] missing short {p}", flush=True)
                continue
            d = jload(p)
            recs = d["rows"]
            local_paired = []
            for rec in recs:
                ci = int(rec["config_index"])
                off = official[ci]
                off_final = float(off["final_KE_internal_eV"])
                off_delta = float(off["delta_final_minus_initial_KE_internal_eV"])
                paired_final = float(rec["final_KE_internal_eV"]) - off_final
                paired_delta = float(rec["delta_final_minus_initial_KE_internal_eV"]) - off_delta
                rec2 = {
                    "run_id": line, "variant": variant, "seed_name": seed_name,
                    "seed": d["seed"], "node": node, "checkpoint_step": d["checkpoint_step"],
                    "alpha": d["alpha"], "beta": d["beta"], **rec,
                    "official_final_KE_internal_eV": off_final,
                    "official_delta_KE_internal_eV": off_delta,
                    "paired_final_KE_internal_diff_vs_official_eV": paired_final,
                    "paired_delta_KE_internal_diff_vs_official_eV": paired_delta,
                }
                config_rows.append(rec2)
                pr = {
                    "run_id": line, "variant": variant, "seed_name": seed_name,
                    "seed": d["seed"], "node": node, "checkpoint_step": d["checkpoint_step"],
                    "config_index": ci, "frame": rec["frame"],
                    "model_final_KE_internal_eV": rec["final_KE_internal_eV"],
                    "official_final_KE_internal_eV": off_final,
                    "paired_internal_KE_drift_eV": paired_final,
                    "model_delta_KE_internal_eV": rec["delta_final_minus_initial_KE_internal_eV"],
                    "official_delta_KE_internal_eV": off_delta,
                    "paired_delta_KE_drift_eV": paired_delta,
                }
                paired_rows.append(pr); local_paired.append(paired_final)
            arr = np.asarray(local_paired, dtype=np.float64)
            rng = np.random.default_rng(SEED + 7)
            idx = rng.integers(0, len(arr), size=(2000, len(arr)))
            ci_lo, ci_hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
            model_rows.append({
                "run_id": line, "variant": variant, "seed_name": seed_name,
                "seed": d["seed"], "node": node, "checkpoint_step": d["checkpoint_step"],
                "alpha": d["alpha"], "beta": d["beta"], "n_configs": len(recs),
                "all_finite_configs": bool(all(r["finite_all"] for r in recs)),
                "n_failed_configs": int(sum(1 for r in recs if int(r["failed_step"]) != -1)),
                "max_original_OH_A": float(max(r["max_original_OH_A"] for r in recs)),
                "max_nearest_OH_A": float(max(r["max_nearest_OH_A"] for r in recs)),
                "total_K_points_with_original_OH_gt1p3": int(sum(r["n_K_with_original_OH_gt1p3"] for r in recs)),
                "total_nearest_O_changed_events": int(sum(r["sum_nearest_O_changed_across_K"] for r in recs)),
                "max_nearest_O_changed_any_K": int(max(r["max_nearest_O_changed_any_K"] for r in recs)),
                "max_failed_step": int(max((r["failed_step"] for r in recs), default=-1)),
                "final_T_K_mean": float(np.mean([r["final_T_K"] for r in recs])),
                "delta_T_K_mean": float(np.mean([r["delta_final_minus_initial_T_K"] for r in recs])),
                "final_KE_internal_eV_mean": float(np.mean([r["final_KE_internal_eV"] for r in recs])),
                "delta_KE_internal_eV_mean": float(np.mean([r["delta_final_minus_initial_KE_internal_eV"] for r in recs])),
                "delta_KE_total_eV_mean": float(np.mean([r["delta_final_minus_initial_KE_total_eV"] for r in recs])),
                "paired_internal_KE_drift_vs_official_mean_eV": float(arr.mean()),
                "paired_internal_KE_drift_vs_official_std_eV": float(arr.std(ddof=1)),
                "paired_internal_KE_drift_vs_official_median_eV": float(np.median(arr)),
                "paired_internal_KE_drift_vs_official_min_eV": float(arr.min()),
                "paired_internal_KE_drift_vs_official_max_eV": float(arr.max()),
                "paired_internal_KE_drift_bootstrap95_low_eV": float(ci_lo),
                "paired_internal_KE_drift_bootstrap95_high_eV": float(ci_hi),
                "paired_delta_KE_internal_drift_vs_official_mean_eV": float(arr.mean()),
                "paired_delta_KE_internal_drift_vs_official_std_eV": float(arr.std(ddof=1)),
                "final_velocity_cos_v0_vt_mean": float(np.mean([r["final_velocity_cos_v0_vt"] for r in recs])),
            })
    def key(r): return (LINES.index(r["run_id"]), NODES.index(r["node"]))
    config_rows.sort(key=key); paired_rows.sort(key=key); model_rows.sort(key=key)
    write_csv(S2 / "short_rollout_config_summary.csv", config_rows)
    write_csv(S2 / "paired_internal_KE_by_config.csv", paired_rows)
    write_csv(S2 / "short_rollout_model_summary.csv", model_rows)
    R13.write_json(S2 / "short_rollout_model_summary.json", model_rows)
    gaps = []
    midx = {(r["run_id"], r["node"]): r for r in model_rows}
    for v in ("P0", "P3"):
        for node in NODES:
            a = midx.get((f"{v}_seed1", node)); b = midx.get((f"{v}_seed2", node))
            if not a or not b:
                continue
            va = a["paired_internal_KE_drift_vs_official_mean_eV"]
            vb = b["paired_internal_KE_drift_vs_official_mean_eV"]
            gaps.append({"variant": v, "node": node,
                         "seed1_paired_KE_drift_mean_eV": va,
                         "seed2_paired_KE_drift_mean_eV": vb,
                         "seed1_minus_seed2_eV": va - vb, "abs_seed_gap_eV": abs(va - vb)})
    write_csv(S2 / "short_rollout_seed_gap.csv", gaps)
    return model_rows, gaps


def rdf_rmse_against_csv(production, ref_csv):
    ref = defaultdict(lambda: [[], []])
    with open(ref_csv) as f:
        for r in csv.DictReader(f):
            pair = r["pair"]
            ref[pair][0].append(float(r["r_A"])); ref[pair][1].append(float(r["g"]))
    out = {}
    for pair in ("O-O", "O-H", "H-H"):
        if pair not in production or pair not in ref:
            continue
        r = np.asarray(production[pair]["r_A"], dtype=np.float64)
        g = np.asarray(production[pair]["g"], dtype=np.float64)
        rr = np.asarray(ref[pair][0], dtype=np.float64)
        rg = np.asarray(ref[pair][1], dtype=np.float64)
        mask = (r > 1.2) & (r <= r[-1])
        out[pair] = float(np.sqrt(np.mean((g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return out


def load_nvt100ps():
    rows = []
    # Stage2 trajectories + Official refs
    traj_specs = []
    for line in LINES:
        meta = jload(ROOT / f"runs/round13_stage2_{line}/metadata.json")
        bm = jload(ROOT / f"runs/round13_stage2_{line}/best_meta.json")
        for state in (0, 600):
            d = NVT / f"{line}_val{state}_100ps"
            traj_specs.append({
                "run_id": line, "variant": meta["variant"], "seed_name": meta["seed_name"],
                "seed": meta["seed"], "state": state, "kind": "stage2",
                "checkpoint_step": int(bm["best_step"]),
                "trajectory_dir": d, "analysis_dir": ANV / f"{line}_val{state}_100ps",
                "completed": (d / "COMPLETED").exists(),
            })
    for state in (0, 600):
        traj_specs.append({
            "run_id": f"official_val{state}", "variant": "Official", "seed_name": "official",
            "seed": None, "state": state, "kind": "official", "checkpoint_step": None,
            "trajectory_dir": REFS / f"official_val{state}_100ps",
            "analysis_dir": REFS / f"official_val{state}_100ps",
            "completed": (REFS / f"official_val{state}_100ps" / "analysis_v2.json").exists(),
        })
    ref_csv = ROOT / jload(ROOT / "configs/round13_stage2.json")["diagnostics"]["nvt100ps"]["reference_rdf_csv"]
    official_by_state = {}
    for spec in traj_specs:
        ad = spec["analysis_dir"]
        a_path = ad / "analysis_v2.json"
        if not a_path.exists():
            print(f"[agg] missing NVT analysis {a_path}", flush=True)
            continue
        a = jload(a_path)
        ev = jload(ad / "events.json") if (ad / "events.json").exists() else {}
        tm = jload(ad / "traj_metrics.json") if (ad / "traj_metrics.json").exists() else {}
        ke = a["kinetic_partition_eV"]
        T = a["temperature_K"]
        # main D: unified 0.1 ps sampled COM fit 10-60 from traj_metrics; fallback analysis_v2 fit
        D_main = tm.get("D_COM_fit_A2_ps")
        if D_main is None and a.get("com_msd", {}).get("fits"):
            D_main = a["com_msd"]["fits"][0].get("D_A2_per_ps")
        Ttrans = 2.0 * ke["translation_eV"] / (192.0 * KB)
        Trot = 2.0 * ke["rotation_eV"] / (192.0 * KB)
        Tint = 2.0 * ke["internal_eV"] / (192.0 * KB)
        Ttot = 2.0 * ke["total_KE_eV"] / (570.0 * KB)
        rdf_ref = rdf_rmse_against_csv(a["rdf"]["production"], ref_csv)
        row = {
            "run_id": spec["run_id"], "variant": spec["variant"],
            "seed_name": spec["seed_name"], "seed": spec["seed"],
            "state": spec["state"], "kind": spec["kind"],
            "checkpoint_step": spec["checkpoint_step"],
            "completed": bool(spec["completed"]),
            "n_frames": a["n_frames"], "duration_ps": a["duration_ps"],
            "production_duration_ps": a["production_duration_ps"],
            "temperature_K_mean": T["production_mean"], "temperature_K_std": T["production_std"],
            "KE_translation_eV": ke["translation_eV"], "KE_rotation_eV": ke["rotation_eV"],
            "KE_internal_eV": ke["internal_eV"], "KE_total_eV": ke["total_KE_eV"],
            "T_eff_translation_K": Ttrans, "T_eff_rotation_K": Trot,
            "T_eff_internal_K": Tint, "T_eff_total_K": Ttot,
            "KE_translation_minus_source_eV": ke["translation_eV"] - KE_SOURCE["translation_eV"],
            "KE_rotation_minus_source_eV": ke["rotation_eV"] - KE_SOURCE["rotation_eV"],
            "KE_internal_minus_source_eV": ke["internal_eV"] - KE_SOURCE["internal_eV"],
            "KE_total_minus_source_eV": ke["total_KE_eV"] - KE_SOURCE["total_KE_eV"],
            "D_COM_A2_ps": D_main,
            "D_COM_analysis_v2_fit10_60_A2_ps": (a.get("com_msd", {}).get("fits", [{}])[0].get("D_A2_per_ps")
                                                 if a.get("com_msd", {}).get("fits") else None),
            "D_signed_error_vs_referenceMD_formal_A2_ps": (D_main - D_REF) if D_main is not None else None,
            "D_abs_error_vs_referenceMD_formal_A2_ps": abs(D_main - D_REF) if D_main is not None else None,
            "D_relative_error_vs_referenceMD_formal_pct": (100.0 * (D_main - D_REF) / D_REF) if D_main is not None else None,
            "RDF_rmse_vs_official_snapshot_O-O": a["rdf"]["rmse"]["O-O"],
            "RDF_rmse_vs_official_snapshot_O-H": a["rdf"]["rmse"]["O-H"],
            "RDF_rmse_vs_official_snapshot_H-H": a["rdf"]["rmse"].get("H-H"),
            "RDF_rmse_vs_referenceMD_O-O": rdf_ref.get("O-O"),
            "RDF_rmse_vs_referenceMD_O-H": rdf_ref.get("O-H"),
            "RDF_rmse_vs_referenceMD_H-H": rdf_ref.get("H-H"),
            "max_original_OH_A_traj_metrics": tm.get("max_original_OH_A"),
            "n_frames_with_original_OH_gt1p3": tm.get("n_frames_with_original_OH_gt1p3"),
            "total_bond_frames_original_OH_gt1p3": tm.get("total_bond_frames_original_OH_gt1p3"),
            "total_nearest_O_changed_events": tm.get("total_nearest_O_changed_events"),
            "n_frames_with_nearest_O_changed": tm.get("n_frames_with_nearest_O_changed"),
            "max_assigned_OH_A_events": ev.get("max_assigned_OH_A"),
            "first_sustained_exchange_ps": ev.get("first_sustained_exchange_ps"),
            "max_exchange_count": ev.get("max_exchange_count"),
            "rot_corr_1ps": tm.get("rot_corr_1ps"),
            "rot_corr_2ps": tm.get("rot_corr_2ps"),
            "rot_corr_integral_0_20ps_ps": tm.get("rot_corr_integral_0_20ps_ps"),
            "rot_corr_e_fold_ps": tm.get("rot_corr_e_fold_ps"),
            "rot_corr_zero_crossing_ps": tm.get("rot_corr_zero_crossing_ps"),
            "source_analysis": str(a_path.relative_to(ROOT)),
        }
        if spec["kind"] == "official":
            official_by_state[spec["state"]] = row
        rows.append(row)
    # Reference MD row from npz metrics (formal KE source reference, D formal plus 100ps diagnostic)
    rt = jload(REFS / "reference_md_100ps/traj_metrics.json")
    ref_row = {
        "run_id": "reference_MD_192", "variant": "Reference_MD", "seed_name": "reference",
        "seed": None, "state": "reference", "kind": "reference_md",
        "checkpoint_step": None, "completed": True,
        "n_frames": rt.get("n_total_frames"), "duration_ps": 2500.0,
        "production_duration_ps": rt.get("production_duration_ps"),
        "temperature_K_mean": None, "temperature_K_std": None,
        "KE_translation_eV": KE_SOURCE["translation_eV"], "KE_rotation_eV": KE_SOURCE["rotation_eV"],
        "KE_internal_eV": KE_SOURCE["internal_eV"], "KE_total_eV": KE_SOURCE["total_KE_eV"],
        "T_eff_translation_K": 2.0 * KE_SOURCE["translation_eV"] / (192.0 * KB),
        "T_eff_rotation_K": 2.0 * KE_SOURCE["rotation_eV"] / (192.0 * KB),
        "T_eff_internal_K": 2.0 * KE_SOURCE["internal_eV"] / (192.0 * KB),
        "T_eff_total_K": 2.0 * KE_SOURCE["total_KE_eV"] / (570.0 * KB),
        "KE_translation_minus_source_eV": 0.0, "KE_rotation_minus_source_eV": 0.0,
        "KE_internal_minus_source_eV": 0.0, "KE_total_minus_source_eV": 0.0,
        "D_COM_A2_ps": D_REF,
        "D_COM_analysis_v2_fit10_60_A2_ps": None,
        "D_COM_first100ps_diagnostic_A2_ps": rt.get("D_COM_fit_A2_ps"),
        "D_signed_error_vs_referenceMD_formal_A2_ps": 0.0,
        "D_abs_error_vs_referenceMD_formal_A2_ps": 0.0,
        "D_relative_error_vs_referenceMD_formal_pct": 0.0,
        "RDF_rmse_vs_official_snapshot_O-O": None,
        "RDF_rmse_vs_official_snapshot_O-H": None,
        "RDF_rmse_vs_official_snapshot_H-H": None,
        "RDF_rmse_vs_referenceMD_O-O": 0.0, "RDF_rmse_vs_referenceMD_O-H": 0.0,
        "RDF_rmse_vs_referenceMD_H-H": 0.0,
        "max_original_OH_A_traj_metrics": rt.get("max_original_OH_A"),
        "n_frames_with_original_OH_gt1p3": rt.get("n_frames_with_original_OH_gt1p3"),
        "total_bond_frames_original_OH_gt1p3": rt.get("total_bond_frames_original_OH_gt1p3"),
        "total_nearest_O_changed_events": rt.get("total_nearest_O_changed_events"),
        "n_frames_with_nearest_O_changed": rt.get("n_frames_with_nearest_O_changed"),
        "max_assigned_OH_A_events": rt.get("max_original_OH_A"),
        "first_sustained_exchange_ps": None, "max_exchange_count": None,
        "rot_corr_1ps": rt.get("rot_corr_1ps"), "rot_corr_2ps": rt.get("rot_corr_2ps"),
        "rot_corr_integral_0_20ps_ps": rt.get("rot_corr_integral_0_20ps_ps"),
        "rot_corr_e_fold_ps": rt.get("rot_corr_e_fold_ps"),
        "rot_corr_zero_crossing_ps": rt.get("rot_corr_zero_crossing_ps"),
        "source_analysis": "nvt100ps_refs/reference_md_100ps/traj_metrics.json",
    }
    rows.append(ref_row)
    # Add comparisons vs Official same state where available
    for r in rows:
        if r["kind"] == "stage2":
            off = official_by_state.get(r["state"])
            if off and r.get("D_COM_A2_ps") is not None and off.get("D_COM_A2_ps") is not None:
                r["D_signed_error_vs_official_same_state_A2_ps"] = r["D_COM_A2_ps"] - off["D_COM_A2_ps"]
                r["D_abs_error_vs_official_same_state_A2_ps"] = abs(r["D_COM_A2_ps"] - off["D_COM_A2_ps"])
                r["D_relative_error_vs_official_same_state_pct"] = 100.0 * (r["D_COM_A2_ps"] - off["D_COM_A2_ps"]) / off["D_COM_A2_ps"]
    write_csv(S2 / "nvt100ps_summary.csv", rows)
    R13.write_json(S2 / "nvt100ps_summary.json", rows)
    gaps = []
    idx = {(r["variant"], r["seed_name"], r["state"]): r for r in rows if r["kind"] == "stage2"}
    for v in ("P0", "P3"):
        for state in (0, 600):
            a = idx.get((v, "seed1", state)); b = idx.get((v, "seed2", state))
            if not a or not b:
                continue
            for k in ("D_COM_A2_ps", "KE_internal_eV", "KE_translation_eV",
                      "KE_rotation_eV", "KE_total_eV", "rot_corr_integral_0_20ps_ps"):
                va, vb = a.get(k), b.get(k)
                if va is None or vb is None:
                    continue
                gaps.append({"variant": v, "state": state, "metric": k,
                             "seed1_value": va, "seed2_value": vb,
                             "seed1_minus_seed2": va - vb, "abs_seed_gap": abs(va - vb),
                             "ratio_seed1_over_seed2": (va / vb) if vb != 0 else None})
    write_csv(S2 / "nvt100ps_seed_gap.csv", gaps)
    return rows, gaps


def build_run_summary(node_rows):
    rows = []
    for line in LINES:
        rd = ROOT / f"runs/round13_stage2_{line}"
        meta = jload(rd / "metadata.json")
        comp = jload(rd / "stage2_complete.json")
        bm = jload(rd / "best_meta.json")
        rows.append({
            "run_id": line, "variant": meta["variant"], "seed_name": meta["seed_name"],
            "seed": meta["seed"], "alpha": meta["alpha"], "beta": meta["beta"],
            "stage1_final_sha256": meta.get("stage1_final_sha256"),
            "stage2_added_steps": comp["stage2_added_steps"],
            "optimizer_steps": comp["optimizer_steps"],
            "scheduler_last_epoch": comp["scheduler_last_epoch"],
            "final_lr_after_stage2": comp["final_lr_after_stage2"],
            "best_step": comp["best_step"], "best_selection_loss": comp["best_selection_loss"],
            "final_val_pos_RMSE_A": comp["final_validation"]["position_RMSE_A"],
            "final_val_vel_RMSE_A_fs": comp["final_validation"]["velocity_RMSE_A_fs"],
            "final_val_H_pos_RMSE_A": comp["final_validation"]["H_position_RMSE_A"],
            "final_val_O_pos_RMSE_A": comp["final_validation"]["O_position_RMSE_A"],
            "stage2_elapsed_seconds": comp["stage2_elapsed_seconds"],
            "completed_at": comp["completed_at"],
        })
    write_csv(S2 / "run_summary.csv", rows)
    R13.write_json(S2 / "run_summary.json", rows)
    return rows


def main():
    print("[agg2] curves", flush=True)
    full, s2curves = load_curves()
    print("[agg2] endpoints/collective", flush=True)
    node_rows, coll, cgap = load_node_summaries()
    p0rel, offrel = relative_changes(node_rows, official_ref())
    print("[agg2] significance", flush=True)
    bs, bs_sum = node_significance()
    print("[agg2] tail mean", flush=True)
    tail = tail_3point(full)
    print("[agg2] short rollouts", flush=True)
    short, short_gap = load_short_rollouts()
    print("[agg2] 100ps NVT", flush=True)
    nvt, nvt_gap = load_nvt100ps()
    print("[agg2] run summary/answers", flush=True)
    runs = build_run_summary(node_rows)
    # Build concise answers
    def find_sig(node, split, metric):
        return next((r for r in bs_sum if r["node"] == node and r["split"] == split and r["metric"] == metric), None)
    answers = {
        "a_tail_and_stage2_best": {
            "tail_3point_mean": tail,
            "by_node_60s": {
                node: {m: find_sig(node, "val", m) for m in
                       ("position_RMSE_A", "velocity_RMSE_A_fs", "H_position_RMSE_A", "O_position_RMSE_A")}
                for node in ("40k", "60k", "80k", "100k", "best")
            },
        },
        "b_O_and_COM": {},
        "c_dynamics": {"short_seed_gaps": short_gap, "nvt100ps_seed_gaps": nvt_gap},
        "d_official_gap": {},
    }
    # O / COM at 100k and best
    for node in ("100k", "best"):
        answers["b_O_and_COM"][node] = {}
        for seed_name in SEEDS:
            rec = {}
            for v in ("P0", "P3"):
                r = next((x for x in node_rows if x["run_id"] == f"{v}_{seed_name}" and x["node"] == node and x["split"] == "val"), None)
                if r:
                    rec[v] = {k: float(r[k]) for k in ("position_RMSE_A", "velocity_RMSE_A_fs",
                                                       "H_position_RMSE_A", "O_position_RMSE_A",
                                                       "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
                                                       "com_displacement_RMSE_A", "bond_length_RMSE_A",
                                                       "angle_RMSE_deg", "orientation_error_deg_mean")}
            if "P0" in rec and "P3" in rec:
                rec["improvement_pct"] = {k: 100.0 * (rec["P0"][k] - rec["P3"][k]) / rec["P0"][k] for k in rec["P0"]}
            answers["b_O_and_COM"][node][seed_name] = rec
    # official gap at 100k / best (seed mean)
    official = official_ref()
    for node in ("100k", "best"):
        for split in ("val", "test"):
            for metric in ("position_RMSE_A", "velocity_RMSE_A_fs"):
                p3vals = [float(r[metric]) for r in node_rows if r["variant"] == "P3" and r["node"] == node and r["split"] == split]
                if not p3vals:
                    continue
                m = float(np.mean(p3vals)); ov = float(official[split][metric])
                answers["d_official_gap"][f"{node}_{split}_{metric}"] = {
                    "p3_seed_mean": m, "official": ov, "factor_p3_over_official": m / ov,
                    "pct_worse_vs_official": 100.0 * (m - ov) / ov,
                }
    R13.write_json(S2 / "q_answers.json", answers)
    R13.write_json(S2 / "aggregation_metadata.json", {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "full_curve_rows": len(full), "stage2_curve_rows": len(s2curves),
        "node_endpoint_rows": len(node_rows), "collective_rows": len(coll),
        "sig_by_seed_rows": len(bs), "sig_summary_rows": len(bs_sum),
        "short_model_rows": len(short), "nvt100ps_rows": len(nvt),
    })
    print("[agg2] DONE", len(full), len(node_rows), len(bs_sum), len(short), len(nvt), flush=True)


if __name__ == "__main__":
    main()
