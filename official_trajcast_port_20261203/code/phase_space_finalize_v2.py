"""Merge Phase-Space Diagnostics v2 shards and compute corrected summaries.

No inference, no training. Reads shard JSON/NPZ produced by
phase_space_diagnostics_v2.py and writes merged replication/branch tables,
combined tensors archive, correlation summaries, and machine-readable
checks for the v2 report.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
import phase_space_diagnostics_v2 as V2

OUT = V2.OUT
CFG = V2.CONFIG


def _load(p):
    return json.loads(Path(p).read_text()) if Path(p).is_file() else None


def merge_replication():
    rows = []
    tensors = {}
    basis = {}
    shard_files = sorted(OUT.glob("replicate_v2_shard*.json"))
    for f in shard_files:
        j = _load(f)
        rows.extend(j["rows"])
        if not basis:
            basis = j["frame_basis_diagnostics"]
    rows.sort(key=lambda r: (r["id"], r["frame_id"]))
    # merge npz tensors
    for f in sorted(OUT.glob("tensors/replicate_tensors_shard*.npz")):
        z = np.load(f)
        for k in z.files:
            tensors[k] = z[k]
    if tensors:
        out_npz = OUT / "tensors" / "replication_tensors_v2.npz"
        np.savez_compressed(out_npz, **tensors)
    # summaries per metric per frame
    metric_cols = []
    for k in (1, 2, 4):
        metric_cols += [f"k{k}_relative_frobenius_defect", f"k{k}_max_abs_defect",
                        f"k{k}_pair_defect_mean", f"k{k}_cross_leakage_rms"]
        for pat in V2.PATTERN_NAMES:
            metric_cols.append(f"k{k}_pairdef_{pat}")
    behavior = PSD.behavior_map()
    exclude = "T1_seed2"
    ids = sorted({r["id"] for r in rows if r["id"] != exclude and r["id"] in behavior})
    frames = sorted({r["frame_id"] for r in rows})
    summaries = {}
    for col in metric_cols:
        per_frame = {}
        for fid in frames:
            xs, ys, zs, ws = [], [], [], []
            for mid in ids:
                rec = next((r for r in rows if r["id"] == mid and r["frame_id"] == fid), None)
                if rec is None or col not in rec or rec[col] is None:
                    continue
                xs.append(rec[col])
                ys.append(behavior[mid]["D_raw"])
                zs.append(behavior[mid]["KE_internal"])
                ws.append(behavior[mid]["D_abs_error"])
            per_frame[fid] = {
                "rho_D_raw": PSD.spearman(xs, ys),
                "rho_KE_internal": PSD.spearman(xs, zs),
                "rho_D_abs_error": PSD.spearman(xs, ws),
                "n": len(xs),
            }
        rD = [v["rho_D_raw"] for v in per_frame.values() if v["rho_D_raw"] is not None]
        rK = [v["rho_KE_internal"] for v in per_frame.values() if v["rho_KE_internal"] is not None]
        rA = [v["rho_D_abs_error"] for v in per_frame.values() if v["rho_D_abs_error"] is not None]
        summaries[col] = {
            "per_frame": per_frame,
            "D_raw_rho_min": float(min(rD)), "D_raw_rho_median": float(np.median(rD)),
            "D_raw_rho_max": float(max(rD)),
            "D_raw_positive_fraction": float(np.mean([x > 0 for x in rD])),
            "D_raw_abs_ge_0p6_fraction": float(np.mean([abs(x) >= 0.6 for x in rD])),
            "KE_internal_rho_min": float(min(rK)), "KE_internal_rho_median": float(np.median(rK)),
            "KE_internal_rho_max": float(max(rK)),
            "KE_internal_negative_fraction": float(np.mean([x < 0 for x in rK])),
            "D_abs_error_rho_min": float(min(rA)), "D_abs_error_rho_median": float(np.median(rA)),
            "D_abs_error_rho_max": float(max(rA)),
        }
    # per-model frame variability for main k1/k2/k4 rel frob
    per_model = {}
    for mid in sorted({r["id"] for r in rows}):
        rec = {"behavior": behavior.get(mid)}
        for k in (1, 2, 4):
            col = f"k{k}_relative_frobenius_defect"
            vals = [r[col] for r in rows if r["id"] == mid and col in r]
            rec[col] = {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                        "min": float(np.min(vals)), "max": float(np.max(vals))}
            rec[f"{col}_rel_std_over_median"] = rec[col]["std"] / max(abs(rec[col]["median"]), 1e-30)
        per_model[mid] = rec
    res = {
        "stage": "replicate_merged",
        "n_rows": len(rows),
        "shards": [str(x.name) for x in shard_files],
        "frames": frames,
        "ids": sorted({r["id"] for r in rows}),
        "frame_basis_diagnostics": basis,
        "summaries": summaries,
        "per_model": per_model,
        "rows": rows,
        "training_updates": 0, "test_split_used": False,
    }
    (OUT / "replication_v2.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "replication_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return res


def merge_branch():
    rows, branch_rows = [], []
    tensors = {}
    shard_files = sorted(OUT.glob("branch_v2_shard*.json"))
    for f in shard_files:
        j = _load(f)
        rows.extend(j["rows"])
        # tensors_json holds S0/cross blocks; npz holds full Sk; keep both
    for f in sorted(OUT.glob("tensors/branch_tensors_shard*.npz")):
        z = np.load(f)
        for k in z.files:
            tensors[k] = z[k]
    if tensors:
        np.savez_compressed(OUT / "tensors" / "branch_tensors_v2.npz", **tensors)
    for f in sorted(OUT.glob("branch_ablation_v2_shard*.json")):
        j = _load(f)
        branch_rows.extend(j["rows"])
    rows.sort(key=lambda r: (r["id"], r["variant"], r["frame_id"]))
    branch_rows.sort(key=lambda r: (r["id"], r["variant"]))

    def by_id_variant(rs):
        out = {}
        for r in rs:
            out[(r["id"], r["variant"])] = r
        return out
    sym = by_id_variant(rows)
    abl = by_id_variant(branch_rows)
    ids = sorted({r["id"] for r in branch_rows})
    # branch comparison summaries (one-step / NVE from branch ablation rows)
    loss_collective_up = []
    signed_nve_collective_down = []
    abs_nve_collective_down = []
    proposal_only_loss_ratio = []
    sym_defect_ratio = {k: {"collective_off": [], "proposal_only": []} for k in (1, 2, 4)}
    sym_cross_ratio = {k: {"collective_off": [], "proposal_only": []} for k in (1, 2, 4)}
    for mid in ids:
        f = abl.get((mid, "full")); c = abl.get((mid, "collective_off")); p = abl.get((mid, "proposal_only"))
        if f and c:
            loss_collective_up.append(c["mass_weighted_loss"] > f["mass_weighted_loss"])
            sv = c["nve_delta_total_KE_eV"]
            fv = f["nve_delta_total_KE_eV"]
            signed_nve_collective_down.append(sv < fv)
            abs_nve_collective_down.append(abs(sv) < abs(fv))
            proposal_only_loss_ratio.append(None)
        if f and p:
            proposal_only_loss_ratio[-1] = p["mass_weighted_loss"] / max(f["mass_weighted_loss"], 1e-30)
        for k in (1, 2, 4):
            for var, label in ((c, "collective_off"), (p, "proposal_only")):
                if not var:
                    continue
                r_full = sym.get((mid, "full"))
                r_var = sym.get((mid, label))
                if not (r_full and r_var):
                    continue
                rk = f"k{k}_relative_frobenius_defect"
                sym_defect_ratio[k][label].append(r_var[rk] / max(r_full[rk], 1e-30))
                rk2 = f"k{k}_cross_leakage_rms"
                sym_cross_ratio[k][label].append(r_var[rk2] / max(r_full[rk2], 1e-30))
    def stat(xs):
        xs = [float(x) for x in xs if x is not None]
        if not xs:
            return None
        return {"n": len(xs), "mean": float(np.mean(xs)), "median": float(np.median(xs)),
                "min": float(np.min(xs)), "max": float(np.max(xs))}
    res = {
        "stage": "branch_merged",
        "n_symplectic_rows": len(rows),
        "n_branch_ablation_rows": len(branch_rows),
        "variants": ["full", "collective_off", "proposal_only"],
        "frames": sorted({r["frame_id"] for r in rows}),
        "ids": ids,
        "symplectic_rows": rows,
        "branch_ablation_rows": branch_rows,
        "comparison": {
            "n_ids": len(ids),
            "collective_off_increases_one_step_loss_count": int(sum(loss_collective_up)),
            "collective_off_one_step_loss_increases_all": bool(loss_collective_up and all(loss_collective_up)),
            "collective_off_signed_nve_delta_lower_count": int(sum(signed_nve_collective_down)),
            "collective_off_abs_nve_delta_lower_count": int(sum(abs_nve_collective_down)),
            "collective_off_abs_nve_delta_lower_ids": [mid for mid, x in zip(ids, abs_nve_collective_down) if x],
            "collective_off_abs_nve_delta_not_lower_ids": [mid for mid, x in zip(ids, abs_nve_collective_down) if not x],
            "proposal_only_over_full_loss_ratio": stat(proposal_only_loss_ratio),
            "symplectic_defect_ratio": {f"k{k}": {v: stat(a) for v, a in d.items()}
                                        for k, d in sym_defect_ratio.items()},
            "symplectic_cross_leakage_ratio": {f"k{k}": {v: stat(a) for v, a in d.items()}
                                               for k, d in sym_cross_ratio.items()},
        },
        "training_updates": 0, "test_split_used": False,
    }
    (OUT / "branch_v2.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "branch_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    keys = []
    for r in branch_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "branch_ablation_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(branch_rows)
    return res


def main():
    diag = _load(OUT / "diagnostics_v2.json")
    rep = merge_replication()
    br = merge_branch()
    # expected-vs-observed correlation check on main TRAIN0
    expected = json.loads(CFG.read_text()).get("reference_checks_expected_from_v1_diagnostics", {})
    obs = {}
    if diag:
        corr_no = diag.get("correlations", {}).get("exclude_T1_seed2", {})
        for k in (1, 2, 4):
            for b in ("D_raw", "D_abs_error", "KE_internal"):
                dk = f"symplectic_k{k}_relative_frobenius_defect__vs__{b}"
                rec = corr_no.get(dk)
                obs[f"k{k}_rho_{b}"] = None if rec is None else rec["spearman_rho"]
    check = {}
    for k in (1, 2, 4):
        for b in ("D_raw", "D_abs_error"):
            ek = f"k{k}_rho_{b}"
            e = expected.get(ek)
            o = obs.get(ek)
            check[ek] = {"expected": e, "observed_v2": o,
                         "abs_diff": (abs(o - e) if (e is not None and o is not None) else None),
                         "approx_match_tol_0p02": (bool(abs(o - e) <= 0.02) if (e is not None and o is not None) else None)}
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_sha256": R.sha256_file(CFG),
        "main_models": len(diag["models"]) if diag else 0,
        "main_basis_diagnostics": diag.get("basis_diagnostics") if diag else None,
        "main_s0_errors": ({m["id"]: m["symplectic"]["s0_expected_max_abs_err"]
                            for m in diag["models"] if m.get("symplectic")} if diag else {}),
        "eps_convergence": diag.get("eps_convergence") if diag else None,
        "correlation_expected_vs_observed": check,
        "obs_correlations": obs,
        "replication": {
            "n_rows": rep["n_rows"],
            "frames": rep["frames"],
            "basis_min_orthonormality_err": min(v["orthonormality_max_abs_err"]
                                                  for v in rep["frame_basis_diagnostics"].values()),
            "basis_min_singular_value": min(v["s_min"] for v in rep["frame_basis_diagnostics"].values()),
            "basis_min_pre_residual_norm": min(min(v["pre_normalization_residual_norms"])
                                               for v in rep["frame_basis_diagnostics"].values()),
            "k1_rel_frob_summary": rep["summaries"]["k1_relative_frobenius_defect"],
            "k2_rel_frob_summary": rep["summaries"]["k2_relative_frobenius_defect"],
            "k4_rel_frob_summary": rep["summaries"]["k4_relative_frobenius_defect"],
            "per_model_k1_rel_std_over_median": {
                mid: rec["k1_relative_frobenius_defect_rel_std_over_median"]
                for mid, rec in rep["per_model"].items() if mid != "T1_seed2"},
        },
        "branch": br["comparison"],
        "training_updates": 0,
        "test_split_used": False,
    }
    (OUT / "finalize_v2.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("main_models", "correlation_expected_vs_observed",
                                          "obs_correlations", "eps_convergence")}, indent=2, default=str)[:4000])
    print(json.dumps({"replication_n": rep["n_rows"], "branch": br["comparison"]}, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
