"""Round-16B attribution / identifiability verdict (pure-Python, no torch, no GPU).

Implements the analyses registered in `ROUND16B_ATTRIBUTION_ADDENDUM.md`:
  A. original pre-registered 16B gate (unchanged thresholds);
  B. attribution rule vs same-seed Round-15 T0 and R16_Aug;
  C. cross-seed identifiability (range / CV of seed-mean D_raw and KE_int);
  D. mechanism consistency (frozen K8 reversal error change vs |D-D_ref| change);
  Tier 2. optional T0 data-order replicates (arms named `T0_r1`, `T0_r2`, ...).

Inputs (all already produced by the existing Round-16 pipeline):
  results/round16/rollout_metrics/trajectory_metrics.json   (round16_analyze.py)
  results/round16/endpoint_metrics/val1250_endpoint_metrics.json
  results/round16/reversibility_metrics/probe_eval.json      (optional, for D)
Outputs:
  results/round16/attribution/attribution_verdict.json
  results/round16/attribution/ATTRIBUTION_VERDICT.md

Every criterion reports PENDING (never pass/fail) while its inputs are incomplete.
Usage:  python code/round16_attribution_analysis.py [--root <experiment dir>]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

D_REF = 0.189463
SEEDS = ["seed1", "seed2", "seed3"]
REV_ARMS = ["R16_Rev1", "R16_Rev2"]
CONTROL_ARMS = ["T0", "R16_Aug"]
ALL_ARMS = ["B", "T0", "R16_Aug", "R16_Rev1", "R16_Rev2"]
INITIALS = ["val0", "val600"]
MIN_DURATION_PS = 499.0


# ----------------------------------------------------------------------------- helpers
def _rank(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((p - ma) * (q - mb) for p, q in zip(ra, rb))
    den = math.sqrt(sum((p - ma) ** 2 for p in ra) * sum((q - mb) ** 2 for q in rb))
    return num / den if den > 0 else None


def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


# ----------------------------------------------------------------------------- aggregation
def trajectory_ok(r):
    return bool(r.get("finite", False)) and float(r.get("duration_ps") or 0.0) >= MIN_DURATION_PS


def aggregate(records):
    """(seed, arm) -> seed-level summary over VAL0/VAL600 (complete only if both present)."""
    groups = {}
    for r in records:
        groups.setdefault((r.get("seed_name"), r.get("arm")), {})[r.get("initial")] = r
    out = {}
    for (seed, arm), by_init in groups.items():
        trajs = [by_init[i] for i in INITIALS if i in by_init]
        complete = len(trajs) == len(INITIALS) and all(trajectory_ok(t) for t in trajs)
        row = {"seed": seed, "arm": arm, "n_trajectories": len(trajs), "complete": complete,
               "initials_present": sorted(by_init)}
        if trajs:
            D = [float(t["D_raw_A2_per_ps"]) for t in trajs]
            sd = [float(_get(t, "D_oxygen_100ps_blocks", "D_std_A2_per_ps", default=0.0) or 0.0) for t in trajs]
            ke = [float(_get(t, "temperature_and_KE", "per_frame_values", "internal_eV", "mean")) for t in trajs]
            ke_ref = [_get(t, "KE_reference_same_window", "internal_eV", "mean") for t in trajs]
            ke_ref = [float(x) for x in ke_ref if x is not None]
            exch = [bool(_get(t, "topology_events", "sustained_exchange_present", default=False)) for t in trajs]
            row.update({
                "D_raw_mean": sum(D) / len(D),
                "abs_D_err_mean": sum(abs(x - D_REF) for x in D) / len(D),
                "D_block_sd_pooled": math.sqrt(sum(s * s for s in sd) / len(sd)),
                "KE_int_mean_eV": sum(ke) / len(ke),
                "KE_int_ref_eV": (sum(ke_ref) / len(ke_ref)) if ke_ref else None,
                "sustained_exchange_any": any(exch),
                "all_finite": all(bool(t.get("finite", False)) for t in trajs),
            })
            if row["KE_int_ref_eV"] is not None:
                row["abs_KE_int_err_eV"] = abs(row["KE_int_mean_eV"] - row["KE_int_ref_eV"])
        out[(seed, arm)] = row
    return out


def endpoint_lookup(endpoint_list):
    table = {}
    for e in endpoint_list or []:
        seed, arm = e.get("seed_name"), e.get("arm")
        if seed and arm and e.get("position_RMSE_A") is not None:
            table[(seed, arm)] = e
    return table


# ----------------------------------------------------------------------------- criteria
def gate_a(agg, ep, arm):
    need = [(s, "B") for s in SEEDS] + [(s, arm) for s in SEEDS]
    if not all(agg.get(k, {}).get("complete") for k in need):
        return {"status": "PENDING", "reason": "missing complete 500 ps VAL0+VAL600 for B or arm"}
    checks = {}
    for s in ["seed2", "seed3"]:
        b, a = agg[(s, "B")]["abs_D_err_mean"], agg[(s, arm)]["abs_D_err_mean"]
        checks[f"{s}_absD_reduction_ge_50pct"] = {"B": b, "arm": a, "bound": 0.5 * b, "pass": a <= 0.5 * b}
    b1, a1 = agg[("seed1", "B")]["abs_D_err_mean"], agg[("seed1", arm)]["abs_D_err_mean"]
    checks["seed1_absD_increase_le_0p015"] = {"B": b1, "arm": a1, "bound": b1 + 0.015, "pass": a1 - b1 <= 0.015}
    checks["no_exchange_all_finite"] = {
        "pass": all(agg[(s, arm)]["all_finite"] and not agg[(s, arm)]["sustained_exchange_any"] for s in SEEDS)}
    val = {}
    val_ok = True
    for s in SEEDS:
        e = ep.get((s, arm))
        if e is None or e.get("position_worsening_pct_vs_B") is None:
            return {"status": "PENDING", "reason": f"missing VAL1250 endpoint metrics for {s} {arm}", "checks": checks}
        pw, vw = float(e["position_worsening_pct_vs_B"]), float(e["velocity_worsening_pct_vs_B"])
        val[s] = {"pos_worsen_pct": pw, "vel_worsen_pct": vw, "pass": pw <= 5.0 and vw <= 5.0}
        val_ok &= val[s]["pass"]
    checks["val1250_worsening_le_5pct"] = {"per_seed": val, "pass": val_ok}
    return {"status": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL", "checks": checks}


def gate_b(agg, arm):
    need = [(s, a) for s in SEEDS for a in [arm] + CONTROL_ARMS]
    if not all(agg.get(k, {}).get("complete") for k in need):
        return {"status": "PENDING", "reason": "missing complete arm/T0/R16_Aug trajectories"}
    per_seed, d_wins, d_margin, ke_wins = {}, 0, 0, 0
    for s in SEEDS:
        r = agg[(s, arm)]
        ctrls = {c: agg[(s, c)] for c in CONTROL_ARMS}
        best_c = min(ctrls, key=lambda c: ctrls[c]["abs_D_err_mean"])
        diff = ctrls[best_c]["abs_D_err_mean"] - r["abs_D_err_mean"]
        pooled = math.sqrt((r["D_block_sd_pooled"] ** 2 + ctrls[best_c]["D_block_sd_pooled"] ** 2) / 2.0)
        d_win = all(r["abs_D_err_mean"] < c["abs_D_err_mean"] for c in ctrls.values())
        ke_ok = r.get("abs_KE_int_err_eV") is not None and all(
            c.get("abs_KE_int_err_eV") is not None and r["abs_KE_int_err_eV"] < c["abs_KE_int_err_eV"]
            for c in ctrls.values())
        d_wins += int(d_win)
        d_margin += int(d_win and diff > pooled)
        ke_wins += int(ke_ok)
        per_seed[s] = {"arm_absD": r["abs_D_err_mean"],
                       "control_absD": {c: v["abs_D_err_mean"] for c, v in ctrls.items()},
                       "best_control": best_c, "improvement_vs_best_control": diff,
                       "pooled_block_sd": pooled, "beats_both_controls_D": d_win,
                       "distinguishable_margin": d_win and diff > pooled,
                       "arm_absKE": r.get("abs_KE_int_err_eV"),
                       "control_absKE": {c: v.get("abs_KE_int_err_eV") for c, v in ctrls.items()},
                       "beats_both_controls_KE": ke_ok}
    passed = d_wins == 3 and ke_wins >= 2 and d_margin == 3
    return {"status": "PASS" if passed else "FAIL", "D_wins_3of3": d_wins, "D_wins_with_margin": d_margin,
            "KE_wins_ge2of3": ke_wins, "per_seed": per_seed}


def spread(agg, arm):
    rows = [agg.get((s, arm)) for s in SEEDS]
    if not all(r and r.get("complete") for r in rows):
        return None
    out = {}
    for key in ["D_raw_mean", "KE_int_mean_eV"]:
        v = [r[key] for r in rows]
        m = sum(v) / 3.0
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / 2.0)
        out[key] = {"values": v, "range": max(v) - min(v), "cv": sd / m if m else None}
    return out


def gate_c(agg, arm):
    sp = {a: spread(agg, a) for a in ALL_ARMS}
    if sp.get(arm) is None or any(sp.get(c) is None for c in ["B", "T0", "R16_Aug"]):
        return {"status": "PENDING", "spreads": sp}
    ok = all(sp[arm][k]["range"] < sp[c][k]["range"]
             for k in ["D_raw_mean", "KE_int_mean_eV"] for c in ["B", "T0", "R16_Aug"])
    return {"status": "PASS" if ok else "FAIL", "spreads": sp}


def mechanism(agg, probe):
    if not probe:
        return {"status": "PENDING", "reason": "probe_eval.json missing"}
    k8 = {}
    for rec in probe.get("records", []):
        lab = rec.get("label", "")
        val = _get(rec, "time_reversal", "K8", "rev_pos_rmse_A_mean")
        if val is None or "_seed" not in lab:
            continue
        arm, seed = lab.rsplit("_", 1)
        k8[(seed, arm)] = float(val)
    xs, ys, pts = [], [], []
    for (seed, arm), v in k8.items():
        if arm == "B" or (seed, "B") not in k8:
            continue
        a, b = agg.get((seed, arm)), agg.get((seed, "B"))
        if not (a and b and a.get("complete") and b.get("complete")):
            continue
        dx = v - k8[(seed, "B")]
        dy = a["abs_D_err_mean"] - b["abs_D_err_mean"]
        xs.append(dx); ys.append(dy)
        pts.append({"seed": seed, "arm": arm, "delta_K8_rev_pos_A": dx, "delta_absD": dy})
    rho = spearman(xs, ys)
    return {"status": "COMPUTED" if rho is not None else "PENDING", "n": len(xs),
            "spearman_deltaK8_vs_deltaAbsD": rho, "points": pts,
            "note": "descriptive; checkpoints share base weights; positive rho expected if lower reversal error tracks lower transport error"}


def tier2(agg, arm):
    reps = sorted({a for (_, a) in agg if a == "T0" or a.startswith("T0_r")})
    if len(reps) < 2:
        return {"status": "NOT_RUN", "replicate_arms": reps}
    wins, per_seed = 0, {}
    for s in SEEDS:
        fam = [agg[(s, a)]["abs_D_err_mean"] for a in reps if agg.get((s, a), {}).get("complete")]
        r = agg.get((s, arm))
        if len(fam) < len(reps) or not (r and r.get("complete")):
            return {"status": "PENDING", "replicate_arms": reps}
        outside = r["abs_D_err_mean"] < min(fam)
        wins += int(outside)
        per_seed[s] = {"T0_family_absD": fam, "arm_absD": r["abs_D_err_mean"], "below_T0_family": outside}
    return {"status": "PASS" if wins >= 2 else "FAIL", "wins": wins, "per_seed": per_seed, "replicate_arms": reps}


# ----------------------------------------------------------------------------- report
def overall(res):
    a, b, c = res["gate_A"]["status"], res["gate_B_attribution"]["status"], res["gate_C_identifiability"]["status"]
    if "PENDING" in (a, b, c):
        return "PENDING"
    if a == "PASS" and b == "PASS" and c == "PASS":
        return "LOCK_CANDIDATE (A+B+C pass)"
    if a == "PASS":
        return "NOT_ATTRIBUTABLE (A pass, B or C fail)"
    return "NEGATIVE (A fail)"


def fmt(x, nd=4):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_markdown(path, summary, agg):
    L = ["# Round-16B Attribution Verdict (auto-generated)", "",
         "Generated by `code/round16_attribution_analysis.py` following `ROUND16B_ATTRIBUTION_ADDENDUM.md`.",
         "PENDING means inputs are incomplete; it is never a pass.", "",
         "## Seed-level 500 ps summary (mean over VAL0/VAL600)", "",
         "| seed | arm | complete | D_raw | \\|D−D_ref\\| | block SD | KE_int (eV) | KE_int ref | \\|ΔKE_int\\| | exchange |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for a in sorted({k[1] for k in agg if k[0] == s}, key=lambda x: (x not in ALL_ARMS, x)):
            r = agg[(s, a)]
            L.append(f"| {s} | {a} | {r['complete']} | {fmt(r.get('D_raw_mean'))} | {fmt(r.get('abs_D_err_mean'))} | "
                     f"{fmt(r.get('D_block_sd_pooled'))} | {fmt(r.get('KE_int_mean_eV'), 3)} | {fmt(r.get('KE_int_ref_eV'), 3)} | "
                     f"{fmt(r.get('abs_KE_int_err_eV'), 3)} | {r.get('sustained_exchange_any')} |")
    L += ["", "## Verdicts per Rev arm", ""]
    for arm, res in summary["per_rev_arm"].items():
        L += [f"### {arm}: **{res['overall']}**", "",
              f"- Gate A (original): {res['gate_A']['status']} {res['gate_A'].get('reason', '')}",
              f"- Gate B (attribution vs T0 & R16_Aug): {res['gate_B_attribution']['status']} {res['gate_B_attribution'].get('reason', '')}",
              f"- Gate C (cross-seed identifiability): {res['gate_C_identifiability']['status']}",
              f"- Tier 2 (T0 replicate null): {res['tier2_null']['status']}", ""]
    m = summary["mechanism_D"]
    L += ["## Mechanism consistency (D)", "",
          f"Spearman(ΔK8 reversal error, Δ|D−D_ref|) vs same-seed B: {fmt(m.get('spearman_deltaK8_vs_deltaAbsD'), 3)} (n={m.get('n')}; descriptive).", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    root = args.root
    tm = load_json(root / "results/round16/rollout_metrics/trajectory_metrics.json") or {"records": []}
    ep_raw = load_json(root / "results/round16/endpoint_metrics/val1250_endpoint_metrics.json") or []
    probe = load_json(root / "results/round16/reversibility_metrics/probe_eval.json")
    records = tm.get("records", []) if isinstance(tm, dict) else tm
    agg = aggregate(records)
    ep = endpoint_lookup(ep_raw if isinstance(ep_raw, list) else ep_raw.get("records", []))

    per_arm = {}
    for arm in REV_ARMS:
        res = {"gate_A": gate_a(agg, ep, arm), "gate_B_attribution": gate_b(agg, arm),
               "gate_C_identifiability": gate_c(agg, arm), "tier2_null": tier2(agg, arm)}
        res["overall"] = overall(res)
        per_arm[arm] = res
    summary = {
        "inputs": {"n_trajectory_records": len(records), "n_endpoint_records": len(ep),
                   "probe_present": probe is not None},
        "D_ref": D_REF,
        "seed_level": {f"{s}|{a}": v for (s, a), v in sorted(agg.items())},
        "per_rev_arm": per_arm,
        "mechanism_D": mechanism(agg, probe),
    }
    out_dir = root / "results/round16/attribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "attribution_verdict.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(out_dir / "ATTRIBUTION_VERDICT.md", summary, agg)
    print(json.dumps({arm: r["overall"] for arm, r in per_arm.items()}, indent=2))


if __name__ == "__main__":
    main()
