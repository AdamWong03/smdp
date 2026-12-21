"""Post-snapshot completion analysis for Round 11 (CPU, reads completed formal artifacts).

Generates lightweight structured tables for:
  - third independent training seed 20261218 (endpoint + 500 ps / 2.5 ns rollouts)
  - matched D/E 50k mechanism trainings + 8x500 ps factorial (position/velocity/interaction)
  - official TrajCast matched-protocol VAL0/VAL600 unified analysis
All values are read from completed analysis/event/VDOS JSONs or test_metrics.json;
nothing is imputed for absent runs.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DREF = 0.189463
DREF_TS = 0.029100
KE_SOURCE = {"translation_eV": 2.463, "rotation_eV": 2.478,
             "internal_eV": 2.398, "total_KE_eV": 7.339}


def jload(p: Path):
    with open(p) as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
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


def vdos_summary(run_dir: Path, event_ps):
    p = run_dir / "vdos_windows.json"
    if not p.exists():
        return {"vdos_H_vs_MD_window_mean": None, "vdos_O_vs_MD_window_mean": None,
                "vdos_n_windows_pre_event_used": 0, "vdos_n_windows_total": None}
    windows = jload(p).get("windows", [])
    vh, vo, n = [], [], 0
    for w in windows:
        pre = True if event_ps is None else float(w.get("stop_ps", 0.0)) <= float(event_ps) + 1e-9
        if not pre:
            continue
        n += 1
        if w.get("vdos_H_vs_md") is not None:
            vh.append(float(w["vdos_H_vs_md"]))
        if w.get("vdos_O_vs_md") is not None:
            vo.append(float(w["vdos_O_vs_md"]))
    return {
        "vdos_H_vs_MD_window_mean": statistics.mean(vh) if vh else None,
        "vdos_O_vs_MD_window_mean": statistics.mean(vo) if vo else None,
        "vdos_n_windows_pre_event_used": n,
        "vdos_n_windows_total": len(windows),
    }


def summarize_run(run_dir: Path, analysis_path: Path | None = None,
                   vdos_dir: Path | None = None, event_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    ap = Path(analysis_path) if analysis_path else run_dir / "analysis_v2.json"
    a = jload(ap)
    ev_dir = Path(event_dir) if event_dir else run_dir
    events_path = ev_dir / "events.json"
    ev = jload(events_path) if events_path.exists() else {}
    T = a.get("temperature_K", {}) or {}
    ke = a.get("kinetic_partition_eV", {}) or {}
    rdf = (a.get("rdf", {}) or {}).get("rmse", {}) or {}
    msd = a.get("oxygen_msd", {}) or {}
    blocks = msd.get("blocks", {}) or {}
    ev_first = ev.get("first_sustained_exchange_ps")
    vd = vdos_summary(Path(vdos_dir) if vdos_dir else run_dir, ev_first)
    D = blocks.get("D_mean_A2_per_ps")
    out = {
        "status": "completed",
        "analysis_path": str(ap),
        "duration_ps": a.get("duration_ps"),
        "production_duration_ps": a.get("production_duration_ps"),
        "T_prod_mean_K": T.get("production_mean"),
        "T_prod_std_K": T.get("production_std"),
        "T_prod_min_K": T.get("production_min"),
        "T_prod_max_K": T.get("production_max"),
        "KE_translation_eV": ke.get("translation_eV"),
        "KE_rotation_eV": ke.get("rotation_eV"),
        "KE_internal_eV": ke.get("internal_eV"),
        "KE_total_eV": ke.get("total_KE_eV"),
        "RDF_rmse_O-O": rdf.get("O-O"),
        "RDF_rmse_O-H": rdf.get("O-H"),
        "RDF_rmse_H-H": rdf.get("H-H"),
        "block_D_mean_A2_per_ps": D,
        "block_D_std_A2_per_ps": blocks.get("D_std_A2_per_ps"),
        "block_D_n_blocks": blocks.get("n_blocks"),
        "block_D_block_ps": blocks.get("block_ps"),
        "D_signed_error_vs_0.189463": (None if D is None else D - DREF),
        "D_absolute_error_vs_0.189463": (None if D is None else abs(D - DREF)),
        "event_first_sustained_ps": ev_first,
        "event_max_exchange_count": ev.get("max_exchange_count"),
        "event_final_exchange_count": ev.get("final_exchange_count"),
        "event_max_assigned_OH_A": ev.get("max_assigned_OH_A"),
        **vd,
    }
    for k, ref in KE_SOURCE.items():
        val = out.get(f"KE_{k}")
        out[f"KE_dev_{k}_vs_source"] = None if val is None else val - ref
    out["T_abs_dev_300K"] = None if out["T_prod_mean_K"] is None else abs(out["T_prod_mean_K"] - 300.0)
    return out


def selection_info(run_dir: Path) -> dict:
    p = run_dir / "test_metrics.json"
    if not p.exists():
        return {}
    tm = jload(p)
    hist = run_dir / "history.jsonl"
    elapsed = None
    if hist.exists():
        total = 0.0
        for line in hist.read_text().splitlines():
            if line.strip():
                try:
                    total += float(json.loads(line).get("epoch_seconds") or 0.0)
                except Exception:
                    pass
        elapsed = total
    return {
        "selected_epoch": tm.get("selected_epoch"),
        "selected_optimizer_steps": tm.get("selected_optimizer_steps"),
        "test_position_RMSE_A": tm.get("position_RMSE_A"),
        "test_velocity_RMSE_A_fs": tm.get("velocity_RMSE_A_fs"),
        "test_position_MAE_A": tm.get("position_MAE_A"),
        "test_velocity_MAE_A_fs": tm.get("velocity_MAE_A_fs"),
        "test_selection_loss": tm.get("selection_loss"),
        "test_proposal_loss": tm.get("proposal_loss"),
        "actual_training_seconds": tm.get("actual_training_seconds"),
        "sum_epoch_seconds_recorded": elapsed,
        "test_samples": tm.get("samples"),
    }


# ---------------------------------------------------------------------------
# Third seed + three-seed matrices
# ---------------------------------------------------------------------------
def third_seed_outputs():
    out_dir = ROOT / "results/round11/water_three_seed"
    endpoints = []
    run_specs = [("base", "dsrt_round11_water_v1_seed20261218")] + [
        (m, f"round11_water_{m}_seed20261218_50k") for m in ("A", "B", "C")]
    for model, run in run_specs:
        info = selection_info(ROOT / "runs" / run)
        endpoints.append({"seed": "seed3_20261218", "model": model, "run": run,
                          "checkpoint": f"runs/{run}/best.pt", **info})
    # include existing seed1/2 endpoints for a combined table
    existing = [("seed1_20261204", "base", "dsrt_official_water_5fs_6A_mass"),
                ("seed1_20261204", "A", "dsrt_c_v2_water_A_50k"),
                ("seed1_20261204", "B", "dsrt_c_v2_water_B_50k"),
                ("seed1_20261204", "C", "dsrt_c_v2_water_C_50k"),
                ("seed2_20261214", "base", "dsrt_independent_water_v1_seed20261214"),
                ("seed2_20261214", "A", "dsrt_independent_water_A_50k"),
                ("seed2_20261214", "B", "dsrt_independent_water_B_50k"),
                ("seed2_20261214", "C", "dsrt_independent_water_C_50k")]
    all_ep = []
    for seed, model, run in existing:
        all_ep.append({"seed": seed, "model": model, "run": run,
                       "checkpoint": f"runs/{run}/best.pt",
                       **selection_info(ROOT / "runs" / run)})
    all_ep += endpoints
    # official published endpoint
    pub = jload(ROOT / "results/endpoint_metrics_published.json")
    all_ep.append({"seed": "official_published", "model": "TrajCast pretrained",
                   "run": "published_checkpoint", "checkpoint": "published_checkpoint.pt",
                   "selected_epoch": None, "selected_optimizer_steps": None,
                   "test_position_RMSE_A": pub.get("position_RMSE_A"),
                   "test_velocity_RMSE_A_fs": pub.get("velocity_RMSE_A_fs"),
                   "test_position_MAE_A": pub.get("position_MAE_A"),
                   "test_velocity_MAE_A_fs": pub.get("velocity_MAE_A_fs"),
                   "test_selection_loss": None, "test_proposal_loss": None,
                   "actual_training_seconds": None, "sum_epoch_seconds_recorded": None,
                   "test_samples": pub.get("samples")})
    write_csv(out_dir / "three_seed_endpoint_metrics.csv", all_ep)

    # rollouts
    rollout_rows = []
    # seed1/2 500ps A/B/C and 2.5ns B/C
    for seed, base500, base25 in [
        ("seed1_20261204", ROOT / "results/round6_water_linear", ROOT / "results/round7_water_2p5ns"),
        ("seed2_20261214", ROOT / "results/round7_water_ind05", ROOT / "results/round9_water_ind_2p5ns"),
    ]:
        for m in ("A", "B", "C"):
            for v in (0, 600):
                d = base500 / f"{m}_val{v}_500ps"
                rec = summarize_run(d)
                rollout_rows.append({"seed": seed, "model": m, "val": v, "regime": "500ps",
                                     "source_dir": str(d.relative_to(ROOT)), **rec})
        for m in ("B", "C"):
            for v in (0, 600):
                d = base25 / f"{m}_val{v}_seed42_2p5ns"
                rec = summarize_run(d)
                rollout_rows.append({"seed": seed, "model": m, "val": v, "regime": "2.5ns",
                                     "source_dir": str(d.relative_to(ROOT)), **rec})
                norm = d / "normal_state"
                if (norm / "analysis_v2.json").exists():
                    rec_n = summarize_run(d, analysis_path=norm / "analysis_v2.json",
                                          vdos_dir=d, event_dir=d)
                    rollout_rows.append({"seed": seed, "model": m, "val": v,
                                         "regime": "2.5ns_normal_state",
                                         "source_dir": str(norm.relative_to(ROOT)), **rec_n})
    # seed3
    s3root = ROOT / "results/round11/water_three_seed/rollouts"
    for d in sorted(s3root.iterdir()):
        if not d.is_dir():
            continue
        m, valtok, len_tok = d.name.split("_")[:3]
        v = int(valtok.replace("val", ""))
        if len_tok == "500ps":
            rollouts = [("500ps", d, d, None)]
        else:
            rollouts = [("2.5ns", d, d, None),
                        ("2.5ns_nested500ps", d / "nested_500ps", d / "nested_500ps", None)]
        for regime, src_dir, local_analysis_dir, _ in rollouts:
            analysis_dir = src_dir
            # nested analysis dir contains analysis_v2, vdos; events; use it directly
            rec = summarize_run(analysis_dir, analysis_path=analysis_dir / "analysis_v2.json",
                                 vdos_dir=analysis_dir, event_dir=analysis_dir)
            rollout_rows.append({"seed": "seed3_20261218", "model": m, "val": v,
                                 "regime": regime, "source_dir": str(src_dir.relative_to(ROOT)), **rec})
    # D/E 500ps
    for d in sorted((ROOT / "results/round11/mechanism/rollouts/500ps").iterdir()):
        if not d.is_dir():
            continue
        m, seedtok, valtok = d.name.replace("_500ps", "").split("_")
        seed = {"seed20261204": "seed1_20261204", "seed20261214": "seed2_20261214"}[seedtok]
        v = int(valtok.replace("val", ""))
        rec = summarize_run(d)
        rollout_rows.append({"seed": seed, "model": m, "val": v, "regime": "500ps",
                             "source_dir": str(d.relative_to(ROOT)), **rec})
    write_csv(out_dir / "three_seed_rollout_summary.csv", rollout_rows)

    # paired differences (500ps and 2.5ns)
    by = {}
    for r in rollout_rows:
        by[(r["seed"], r["model"], int(r["val"]), r["regime"])] = r
    metrics = ["block_D_mean_A2_per_ps", "D_signed_error_vs_0.189463",
               "D_absolute_error_vs_0.189463", "KE_total_eV", "KE_internal_eV",
               "KE_translation_eV", "KE_rotation_eV", "RDF_rmse_O-O", "RDF_rmse_O-H",
               "RDF_rmse_H-H", "T_prod_mean_K", "vdos_H_vs_MD_window_mean",
               "vdos_O_vs_MD_window_mean"]
    def get_500(seed, model, val):
        # For third seed B/C, the formal long run is 2.5 ns; use its nested
        # first-500-ps window for the 500 ps comparison and label it explicitly.
        r = by.get((seed, model, val, "500ps"))
        if r is not None:
            return r, "500ps"
        r = by.get((seed, model, val, "2.5ns_nested500ps"))
        if r is not None:
            return r, "2.5ns_nested500ps"
        return None, None

    pairs500 = []
    for seed in ("seed1_20261204", "seed2_20261214", "seed3_20261218"):
        for v in (0, 600):
            for full, short in (("B", "A"), ("C", "A"), ("B", "C")):
                ra, reg_a = get_500(seed, full, v)
                rb, reg_b = get_500(seed, short, v)
                if not ra or not rb:
                    continue
                row = {"seed": seed, "val": v, "comparison": f"{full}_minus_{short}",
                       "regime": ("500ps" if reg_a == reg_b == "500ps"
                                  else "500ps_comparison_with_nested_first500ps"),
                       "full_regime": reg_a, "short_regime": reg_b,
                       "source_full": ra["source_dir"], "source_short": rb["source_dir"]}
                for m in metrics:
                    row[f"delta_{m}"] = (None if ra.get(m) is None or rb.get(m) is None
                                         else ra[m] - rb[m])
                pairs500.append(row)
    # add 2.5ns B-C paired rows separately with explicit regime
    pairs25 = []
    for seed in ("seed1_20261204", "seed2_20261214", "seed3_20261218"):
        for v in (0, 600):
            ra = by.get((seed, "B", v, "2.5ns"))
            rb = by.get((seed, "C", v, "2.5ns"))
            if not ra or not rb:
                continue
            row = {"seed": seed, "val": v, "comparison": "B_minus_C",
                   "regime": "2.5ns", "source_full": ra["source_dir"],
                   "source_short": rb["source_dir"]}
            for m in metrics:
                row[f"delta_{m}"] = (None if ra.get(m) is None or rb.get(m) is None
                                     else ra[m] - rb[m])
            pairs25.append(row)
    write_csv(out_dir / "three_seed_paired_differences_500ps.csv", pairs500)
    write_csv(out_dir / "three_seed_paired_differences_2p5ns.csv", pairs25)

    # updated third_seed_status.json
    base_status = selection_info(ROOT / "runs/dsrt_round11_water_v1_seed20261218")
    cont_status = {}
    for m in ("A", "B", "C"):
        d = ROOT / f"runs/round11_water_{m}_seed20261218_50k"
        cont_status[m] = {"run": str(d.relative_to(ROOT)),
                          "test_metrics_present": (d / "test_metrics.json").exists(),
                          **selection_info(d)}
    rollout_status = {}
    for d in sorted(s3root.iterdir()):
        if not d.is_dir():
            continue
        rollout_status[d.name] = {
            "completed": (d / "COMPLETED").exists(),
            "analysis_v2": (d / "analysis_v2.json").exists(),
            "events": (d / "events.json").exists(),
            "vdos_windows": (d / "vdos_windows.json").exists(),
            "nested_500ps_analysis": (d / "nested_500ps/analysis_v2.json").exists(),
            "state_500ps": (d / "state_500ps.extxyz").exists(),
            "rng_500ps": (d / "rng_500ps.pt").exists(),
        }
    status = {
        "pre_registered_seed": 20261218,
        "status": "completed_all_base_continuations_rollouts_analyzed",
        "base_run": "runs/dsrt_round11_water_v1_seed20261218",
        "base_test_metrics_present": (ROOT / "runs/dsrt_round11_water_v1_seed20261218/test_metrics.json").exists(),
        "base_selection": base_status,
        "continuations": cont_status,
        "rollouts": rollout_status,
        "watcher_log": "logs/round11_third_seed_watcher.log",
        "completed_at": "2026-12-20T13:25:21+0800 (rollouts complete); analyses through 2026-12-20T14:57:43+0800",
        "notes": "All third-seed base/A/B/C trainings and A 500 ps + B/C 2.5 ns (with nested 500 ps) rollouts completed and analyzed; no third-seed run remains queued.",
    }
    (out_dir / "third_seed_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return {"endpoint_rows": all_ep, "rollout_rows": rollout_rows,
            "pairs500": pairs500, "pairs25": pairs25, "status": status}


# ---------------------------------------------------------------------------
# D/E mechanism training + 500 ps factorial
# ---------------------------------------------------------------------------
def de_outputs():
    out_dir = ROOT / "results/round11/mechanism"
    # training endpoints for B/C/D/E per seed
    train_rows = []
    run_map = {
        ("seed1_20261204", "B"): "dsrt_c_v2_water_B_50k",
        ("seed1_20261204", "C"): "dsrt_c_v2_water_C_50k",
        ("seed1_20261204", "D"): "round11_water_D_seed20261204_50k",
        ("seed1_20261204", "E"): "round11_water_E_seed20261204_50k",
        ("seed2_20261214", "B"): "dsrt_independent_water_B_50k",
        ("seed2_20261214", "C"): "dsrt_independent_water_C_50k",
        ("seed2_20261214", "D"): "round11_water_D_seed20261214_50k",
        ("seed2_20261214", "E"): "round11_water_E_seed20261214_50k",
    }
    for (seed, model), run in run_map.items():
        info = selection_info(ROOT / "runs" / run)
        cfg = jload(ROOT / "runs" / run / "config.json")
        train_rows.append({"seed": seed, "model": model, "run": run,
                           "checkpoint": f"runs/{run}/best.pt",
                           "position_source": cfg.get("model", {}).get("collective_position_source", "proposed" if model == "B" else "current"),
                           "velocity_source": cfg.get("model", {}).get("collective_velocity_source", "proposed" if model == "B" else "current"),
                           **info})
    write_csv(out_dir / "de_training_endpoints.csv", train_rows)

    # 500 ps raw summaries: existing B/C + new D/E
    rows = []
    dirs = {}
    for seed, seedtok, base500 in [
        ("seed1_20261204", "seed20261204", ROOT / "results/round6_water_linear"),
        ("seed2_20261214", "seed20261214", ROOT / "results/round7_water_ind05"),
    ]:
        for m in ("B", "C"):
            for v in (0, 600):
                d = base500 / f"{m}_val{v}_500ps"
                rec = summarize_run(d)
                rows.append({"seed": seed, "model": m, "val": v, "source_dir": str(d.relative_to(ROOT)), **rec})
                dirs[(seed, m, v)] = rec
        for m in ("D", "E"):
            for v in (0, 600):
                d = ROOT / f"results/round11/mechanism/rollouts/500ps/{m}_{seedtok}_val{v}_500ps"
                rec = summarize_run(d)
                rows.append({"seed": seed, "model": m, "val": v, "source_dir": str(d.relative_to(ROOT)), **rec})
                dirs[(seed, m, v)] = rec
    write_csv(out_dir / "de_500ps_runs_summary.csv", rows)

    # endpoint factorial (seed-level; model endpoints repeated for both initial states)
    ep_by = {(r["seed"], r["model"]): r for r in train_rows}
    ep_metrics = ["test_position_RMSE_A", "test_velocity_RMSE_A_fs", "test_selection_loss"]
    ep_fac = []
    for metric in ep_metrics:
        vals = {(s, m): ep_by[(s, m)].get(metric) for s in ("seed1_20261204", "seed2_20261214")
                for m in "BCDE"}
        for s in ("seed1_20261204", "seed2_20261214"):
            row = {"seed": s, "metric": metric, "C": vals[(s, "C")], "D": vals[(s, "D")],
                   "E": vals[(s, "E")], "B": vals[(s, "B")]}
            row["position_effect"] = ((row["D"] - row["C"]) + (row["B"] - row["E"])) / 2.0
            row["velocity_effect"] = ((row["E"] - row["C"]) + (row["B"] - row["D"])) / 2.0
            row["interaction"] = row["B"] - row["D"] - row["E"] + row["C"]
            ep_fac.append(row)
    write_csv(out_dir / "de_endpoint_factorial.csv", ep_fac)

    # 500 ps factorial on metrics
    fac_metrics = ["block_D_mean_A2_per_ps", "D_signed_error_vs_0.189463",
                   "D_absolute_error_vs_0.189463", "KE_total_eV",
                   "KE_internal_eV", "KE_translation_eV", "KE_rotation_eV",
                   "KE_dev_internal_eV_vs_source", "KE_dev_translation_eV_vs_source",
                   "RDF_rmse_O-O", "RDF_rmse_O-H", "RDF_rmse_H-H",
                   "T_prod_mean_K", "vdos_H_vs_MD_window_mean",
                   "vdos_O_vs_MD_window_mean"]
    contrasts = []
    for seed in ("seed1_20261204", "seed2_20261214"):
        for v in (0, 600):
            C = dirs[(seed, "C", v)]
            D = dirs[(seed, "D", v)]
            E = dirs[(seed, "E", v)]
            B = dirs[(seed, "B", v)]
            for metric in fac_metrics:
                mc, md, me, mb = (x.get(metric) for x in (C, D, E, B))
                if None in (mc, md, me, mb):
                    continue
                contrasts.append({
                    "seed": seed, "val": v, "metric": metric,
                    "C_current_current": mc, "D_proposed_current": md,
                    "E_current_proposed": me, "B_proposed_proposed": mb,
                    "position_effect": ((md - mc) + (mb - me)) / 2.0,
                    "velocity_effect": ((me - mc) + (mb - md)) / 2.0,
                    "interaction": mb - md - me + mc,
                    "delta_D_minus_C": md - mc, "delta_E_minus_C": me - mc,
                    "delta_B_minus_C": mb - mc,
                })
    write_csv(out_dir / "de_500ps_factorial_contrasts.csv", contrasts)

    # aggregate effect summaries over 4 seed x val cells
    agg = {}
    for metric in fac_metrics:
        recs = [r for r in contrasts if r["metric"] == metric]
        if not recs:
            continue
        def stats(key):
            vals = [r[key] for r in recs]
            return {"mean": statistics.mean(vals), "median": statistics.median(vals),
                    "min": min(vals), "max": max(vals),
                    "n_negative": sum(1 for x in vals if x < 0),
                    "n_positive": sum(1 for x in vals if x > 0),
                    "n_zero": sum(1 for x in vals if x == 0)}
        agg[metric] = {k: stats(k) for k in
                       ("position_effect", "velocity_effect", "interaction")}
    # events table
    event_rows = [{k: r[k] for k in ("seed", "model", "val", "event_first_sustained_ps",
                                     "event_max_exchange_count", "event_max_assigned_OH_A")}
                  for r in rows]
    out = {
        "training_endpoints": train_rows,
        "runs_summary": rows,
        "factorial_contrasts": contrasts,
        "factorial_effect_aggregates_4cells": agg,
        "endpoint_factorial": ep_fac,
        "events": event_rows,
        "definitions": {
            "C": "current position / current velocity",
            "D": "proposed position / current velocity",
            "E": "current position / proposed velocity",
            "B": "proposed position / proposed velocity",
            "position_effect": "[(M_D-M_C)+(M_B-M_E)]/2",
            "velocity_effect": "[(M_E-M_C)+(M_B-M_D)]/2",
            "interaction": "M_B-M_D-M_E+M_C",
            "n_cells": "4 = 2 training seeds x 2 initial states (VAL0/VAL600); descriptive, not independent-replicate significance test",
        },
    }
    (out_dir / "de_factorial_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


# ---------------------------------------------------------------------------
# Official matched + unified comparison
# ---------------------------------------------------------------------------
def official_outputs(third=None, de=None):
    out_dir = ROOT / "results/round11/official_trajcast"
    dirs = {
        "native_val0_historical": ROOT / "results/long_published_val0_500ps",
        "native_val0_formal_reanalysis": ROOT / "results/round11/official_trajcast/native_val0_500ps_reanalysis",
        "matched_val0": ROOT / "results/round11/official_trajcast/traj_published_matched_val0_500ps",
        "matched_val600": ROOT / "results/round11/official_trajcast/traj_published_matched_val600_500ps",
    }
    rows = []
    for name, d in dirs.items():
        rec = summarize_run(d, analysis_path=d / "analysis_v2.json",
                            vdos_dir=d, event_dir=d)
        proto = jload(d / "trajectory.protocol.json") if (d / "trajectory.protocol.json").exists() else {}
        rec.update({"name": name, "source_dir": str(d.relative_to(ROOT)),
                    "zero_momentum_metadata": proto.get("zero_momentum")})
        rows.append(rec)
    # unified comparison table: official rows + all completed DSRT 500 ps rows
    # (seed1/2 A/B/C + seed3 A + seed3 B/C nested 500ps + D/E 500ps)
    unified = []
    for r in rows:
        unified.append({"model_group": "Official TrajCast", "name": r["name"],
                        "protocol": r["zero_momentum_metadata"],
                        "seed": "official", "model": "Official TrajCast pretrained",
                        "val": int(str(r["name"]).split("val")[-1].split("_")[0][:3]) if "val" in str(r["name"]) else None,
                        "regime": "500ps_native" if "native" in r["name"] else "500ps_matched",
                        **{k: r[k] for k in ("T_prod_mean_K", "T_prod_std_K",
                                              "RDF_rmse_O-O", "RDF_rmse_O-H", "RDF_rmse_H-H",
                                              "block_D_mean_A2_per_ps", "block_D_std_A2_per_ps",
                                              "D_signed_error_vs_0.189463", "D_absolute_error_vs_0.189463",
                                              "KE_translation_eV", "KE_rotation_eV", "KE_internal_eV",
                                              "KE_total_eV", "event_first_sustained_ps",
                                              "event_max_exchange_count", "event_max_assigned_OH_A",
                                              "vdos_H_vs_MD_window_mean", "vdos_O_vs_MD_window_mean")},
                        "source": r["analysis_path"]})
    # collect DSRT rows from third/de outputs if supplied, else reload CSV
    s3 = third or {}
    de = de or {}
    cand = []
    for r in s3.get("rollout_rows", []):
        # D/E and seed1/2 B/C 500 ps rows are added from de["runs_summary"]
        # below so that every (seed, model, val) appears exactly once.
        if r["model"] in ("D", "E"):
            continue
        if r["regime"] == "500ps":
            if (r["seed"].startswith("seed1") or r["seed"].startswith("seed2")) and r["model"] in ("B", "C"):
                continue
            cand.append(r)
        elif r["regime"] == "2.5ns_nested500ps":
            cand.append({**r, "regime": "500ps_nested"})
    for r in de.get("runs_summary", []):
        if r.get("regime", "500ps") == "500ps":
            cand.append({**r, "regime": "500ps"})
    for r in cand:
        unified.append({"model_group": "DSRT", "name": f"{r['seed']}_{r['model']}_val{r['val']}_{r['regime']}",
                        "protocol": "round6-com-v1", "seed": r["seed"], "model": r["model"],
                        "val": r["val"], "regime": r["regime"],
                        **{k: r.get(k) for k in ("T_prod_mean_K", "T_prod_std_K",
                                                 "RDF_rmse_O-O", "RDF_rmse_O-H", "RDF_rmse_H-H",
                                                 "block_D_mean_A2_per_ps", "block_D_std_A2_per_ps",
                                                 "D_signed_error_vs_0.189463", "D_absolute_error_vs_0.189463",
                                                 "KE_translation_eV", "KE_rotation_eV", "KE_internal_eV",
                                                 "KE_total_eV", "event_first_sustained_ps",
                                                 "event_max_exchange_count", "event_max_assigned_OH_A",
                                                 "vdos_H_vs_MD_window_mean", "vdos_O_vs_MD_window_mean")},
                        "source": r.get("source_dir", r.get("analysis_path"))})
    write_csv(out_dir / "matched_unified_comparison.csv", unified)
    # contrasts official matched vs native + matched val600 vs val0
    matched = {r["name"]: r for r in rows}
    contrasts = []
    metrics = ["T_prod_mean_K", "RDF_rmse_O-O", "RDF_rmse_O-H", "RDF_rmse_H-H",
               "block_D_mean_A2_per_ps", "D_signed_error_vs_0.189463",
               "D_absolute_error_vs_0.189463", "KE_internal_eV", "KE_total_eV",
               "vdos_H_vs_MD_window_mean", "vdos_O_vs_MD_window_mean"]
    for a, b, label in [("matched_val0", "native_val0_formal_reanalysis", "matched_val0_minus_native_val0"),
                        ("matched_val600", "native_val0_formal_reanalysis", "matched_val600_minus_native_val0"),
                        ("matched_val600", "matched_val0", "matched_val600_minus_matched_val0")]:
        for m in metrics:
            va, vb = matched[a].get(m), matched[b].get(m)
            contrasts.append({"contrast": label, "metric": m,
                              "mean_a": va, "mean_b": vb,
                              "diff_a_minus_b": None if va is None or vb is None else va - vb})
    write_csv(out_dir / "matched_contrasts.csv", contrasts)
    out = {"rows": rows, "contrasts": contrasts,
           "unified_comparison_csv": "results/round11/official_trajcast/matched_unified_comparison.csv",
           "notes": ["Same analysis_v2/com_coupling/events/vdos_windows scripts as DSRT formal rollouts.",
                     "Official native historical row is angular-only/100 (not matched); matched rows use linear every 1 / angular every 100.",
                     "Official FP64 pretrained checkpoint vs DSRT FP32 local-budget models: system/precision/budget differences retained."]}
    (out_dir / "matched_unified_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main():
    third = third_seed_outputs()
    de = de_outputs()
    official = official_outputs(third, de)
    print("third seed rows", len(third["rollout_rows"]), "pairs500", len(third["pairs500"]),
          "DE rows", len(de["runs_summary"]), "official rows", len(official["rows"]))
    # concise effect aggregates for quick inspection
    for metric in ["block_D_mean_A2_per_ps", "D_absolute_error_vs_0.189463",
                   "KE_internal_eV", "KE_total_eV", "RDF_rmse_O-O",
                   "T_prod_mean_K", "vdos_H_vs_MD_window_mean"]:
        a = de["factorial_effect_aggregates_4cells"].get(metric)
        if a:
            print(metric, {k: round(a[k]["mean"], 6) for k in ("position_effect", "velocity_effect", "interaction")},
                  "Dmean", round(a["position_effect"]["mean"], 6))


if __name__ == "__main__":
    main()
