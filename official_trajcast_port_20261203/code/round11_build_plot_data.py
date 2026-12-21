"""Round-11 figure-ready data package builder.

Reads only existing/new formal result JSONs (plus small arrays from analysis_v2)
and writes a self-contained, documented data package in
``results/round11/plot_data/``.  Missing/running experiments are never
fabricated: they are listed in ``MANIFEST.json`` with explicit status and only
available summary fields are saved.

Run from anywhere:
  python code/round11_build_plot_data.py
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round11/plot_data"
AUDIT_PLOT = ROOT / "results/paper_results_audit/plot_data"
D_REF = 0.189463  # formal 192-atom NVT 2.5 ns block-D reference (A^2/ps)
D_REF_STD = 0.029100
D_SUPER_REF = 0.2259082492196914  # Round-10 1536-atom 500 ps reference block D
D_SUPER_REF_STD = 0.01638301637085669
D_SOURCE_SHORT = 0.1844823715954398  # external 1-10 ps fig4c source MD, context only

FILES: dict[str, dict[str, Any]] = {}


def add_file(name: str, description: str, source: str, rows: int | None = None,
             status: str = "available", note: str = "") -> None:
    FILES[name] = {"description": description, "source": source,
                   "rows": rows, "status": status, "note": note}


def jload(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    if fieldnames is None:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def finite(x: Any) -> Any:
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return None
        return float(x)
    return x


def san(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def pct(v: float | None) -> float | None:
    return None if v is None else float(v)


# ---------------------------------------------------------------------------
# Water run extraction
# ---------------------------------------------------------------------------
water_runs: list[dict] = []
msd_arrays: dict[str, np.ndarray] = {}
ts_arrays: dict[str, np.ndarray] = {}
fit_rows: list[dict] = []
block_d_rows: list[dict] = []
ke_block_rows: list[dict] = []
rdf_rows: list[dict] = []
vdos_window_rows: list[dict] = []
vdos_spectra_rows: list[dict] = []
topology_series_rows: list[dict] = []
event_rows: list[dict] = []
com_rows: list[dict] = []


def first_or_none(x):
    return None if x is None else x


def extract_vdos_windows(run_id: str, path: Path, event_ps: float | None,
                         run_meta: dict) -> None:
    if not path.exists():
        return
    d = jload(path)
    windows = d.get("windows", [])
    vals_h, vals_o, vals_tc_h, vals_tc_o, vacf = [], [], [], [], []
    n_used = 0
    for i, w in enumerate(windows):
        start = float(w.get("start_ps", 0.0))
        stop = float(w.get("stop_ps", 0.0))
        pre_event = True if event_ps is None else (stop <= float(event_ps) + 1e-9)
        row = {"run_id": run_id, "window_index": i,
               "start_ps": start, "stop_ps": stop,
               "pre_event": pre_event,
               "event_first_sustained_ps": event_ps,
               "vacf_integral_fs": w.get("vacf_integral_fs"),
               "vdos_H_vs_md": w.get("vdos_H_vs_md"),
               "vdos_O_vs_md": w.get("vdos_O_vs_md"),
               "vdos_H_vs_tc": w.get("vdos_H_vs_tc"),
               "vdos_O_vs_tc": w.get("vdos_O_vs_tc"),
               "source": str(path)}
        vdos_window_rows.append(row)
        if pre_event:
            n_used += 1
            if w.get("vdos_H_vs_md") is not None: vals_h.append(float(w["vdos_H_vs_md"]))
            if w.get("vdos_O_vs_md") is not None: vals_o.append(float(w["vdos_O_vs_md"]))
            if w.get("vdos_H_vs_tc") is not None: vals_tc_h.append(float(w["vdos_H_vs_tc"]))
            if w.get("vdos_O_vs_tc") is not None: vals_tc_o.append(float(w["vdos_O_vs_tc"]))
            if w.get("vacf_integral_fs") is not None: vacf.append(float(w["vacf_integral_fs"]))
    if vals_h:
        run_meta["vdos_H_vs_MD_window_mean"] = float(np.mean(vals_h))
        run_meta["vdos_O_vs_MD_window_mean"] = float(np.mean(vals_o))
        run_meta["vdos_H_vs_MD_window_std"] = float(np.std(vals_h))
        run_meta["vdos_O_vs_MD_window_std"] = float(np.std(vals_o))
    if vals_tc_h:
        run_meta["vdos_H_vs_TC_window_mean"] = float(np.mean(vals_tc_h))
        run_meta["vdos_O_vs_TC_window_mean"] = float(np.mean(vals_tc_o))
    if vacf:
        run_meta["vacf_integral_fs_window_mean"] = float(np.mean(vacf))
    run_meta["vdos_n_windows_total"] = len(windows)
    run_meta["vdos_n_windows_pre_event_used"] = n_used
    run_meta["vdos_window_definition"] = "per-100ps-window cosine/area overlap vs source MD/TC; mean over pre-event windows (event=first sustained exchange)"


def add_water_run(run_id: str, seed: str, model: str, val: int | str,
                  regime: str, source_dir: Path, analysis_path: Path,
                  status: str = "completed", notes: str = "",
                  checkpoint_hint: str | None = None) -> None:
    meta: dict[str, Any] = {
        "run_id": run_id, "seed": seed, "model": model, "val": val,
        "regime": regime, "status": status, "notes": notes,
        "source_dir": str(source_dir.relative_to(ROOT)) if source_dir.is_relative_to(ROOT) else str(source_dir),
        "analysis_json": str(analysis_path.relative_to(ROOT)) if analysis_path.is_relative_to(ROOT) else str(analysis_path),
    }
    if not analysis_path.exists():
        meta["status"] = "not_available"
        water_runs.append(meta)
        return
    try:
        a = jload(analysis_path)
    except Exception as exc:
        meta["status"] = "unreadable"
        meta["error"] = str(exc)
        water_runs.append(meta)
        return
    # protocol/checkpoint metadata if present
    proto_candidates = [source_dir / "trajectory.protocol.json",
                        source_dir / "trajectory_part1.protocol.json"]
    proto = {}
    for pc in proto_candidates:
        if pc.exists():
            try:
                proto = jload(pc)
                break
            except Exception:
                pass
    meta["checkpoint"] = proto.get("checkpoint", checkpoint_hint)
    meta["selected_epoch"] = proto.get("selected_epoch")
    meta["selected_optimizer_steps"] = proto.get("selected_optimizer_steps")
    meta["initial_frame_protocol"] = proto.get("initial_frame", val)
    meta["initial_temperature_K_protocol"] = proto.get("initial_temperature_K")
    meta["zero_momentum_metadata"] = proto.get("zero_momentum")
    meta["n_frames"] = a.get("n_frames")
    meta["duration_ps"] = a.get("duration_ps")
    meta["production_duration_ps"] = a.get("production_duration_ps")
    meta["thermalization_frames"] = a.get("thermalization_frames")
    T = a.get("temperature_K", {})
    meta["T_prod_mean_K"] = T.get("production_mean")
    meta["T_prod_std_K"] = T.get("production_std")
    meta["T_prod_min_K"] = T.get("production_min")
    meta["T_prod_max_K"] = T.get("production_max")
    ke = a.get("kinetic_partition_eV", {})
    meta["KE_translation_eV"] = ke.get("translation_eV")
    meta["KE_rotation_eV"] = ke.get("rotation_eV")
    meta["KE_internal_eV"] = ke.get("internal_eV")
    meta["KE_total_eV"] = ke.get("total_KE_eV")
    rdf = a.get("rdf", {})
    for pair in ("O-O", "O-H", "H-H"):
        meta[f"rdf_rmse_{pair}"] = (rdf.get("rmse", {}) or {}).get(pair)
    msd = a.get("oxygen_msd", {})
    fits = msd.get("fits", []) or []
    for f in fits:
        fit_rows.append({
            "run_id": run_id, "seed": seed, "model": model, "val": val,
            "regime": regime, "start_ps": f.get("start_ps"),
            "stop_ps": f.get("stop_ps"), "n": f.get("n"),
            "slope_A2_per_ps": f.get("slope_A2_per_ps"),
            "intercept_A2": f.get("intercept_A2"),
            "D_A2_per_ps": f.get("D_A2_per_ps"), "r2": f.get("r2"),
            "source": meta["analysis_json"]})
    blocks = msd.get("blocks", {}) or {}
    meta["block_D_mean_A2_per_ps"] = blocks.get("D_mean_A2_per_ps")
    meta["block_D_std_A2_per_ps"] = blocks.get("D_std_A2_per_ps")
    meta["block_D_n_blocks"] = blocks.get("n_blocks")
    meta["block_D_block_ps"] = blocks.get("block_ps")
    meta["block_D_fit_start_ps"] = blocks.get("fit_start_ps")
    meta["block_D_fit_stop_ps"] = blocks.get("fit_stop_ps")
    meta["block_D_values"] = json.dumps(blocks.get("D_values_A2_per_ps"))
    meta["D_signed_error_vs_0.189463"] = (None if blocks.get("D_mean_A2_per_ps") is None
                                          else blocks["D_mean_A2_per_ps"] - D_REF)
    meta["D_absolute_error_vs_0.189463"] = (None if blocks.get("D_mean_A2_per_ps") is None
                                            else abs(blocks["D_mean_A2_per_ps"] - D_REF))
    if regime == "2.5ns_normal_state":
        meta["D_reference_used_for_error"] = D_REF
    for i, dv in enumerate(blocks.get("D_values_A2_per_ps") or []):
        block_d_rows.append({"run_id": run_id, "seed": seed, "model": model,
                             "val": val, "regime": regime, "block_index": i,
                             "block_ps": blocks.get("block_ps"),
                             "fit_start_ps": blocks.get("fit_start_ps"),
                             "fit_stop_ps": blocks.get("fit_stop_ps"),
                             "D_A2_per_ps": dv})
    # block KE
    for i, b in enumerate(a.get("blocks", []) or []):
        ke_block_rows.append({
            "run_id": run_id, "seed": seed, "model": model, "val": val,
            "regime": regime, "block_index": i,
            "start_ps": b.get("start_ps"), "stop_ps": b.get("stop_ps"),
            "temperature_K": b.get("temperature_K"),
            "temperature_std_K": b.get("temperature_std_K"),
            "translation_eV": b.get("translation_eV"),
            "rotation_eV": b.get("rotation_eV"),
            "internal_eV": b.get("internal_eV"),
            "total_KE_eV": b.get("total_KE_eV"),
            "bond_length_A": b.get("bond_length_A"),
            "angle_deg": b.get("angle_deg")})
    # RDF curves
    rprod = rdf.get("production", {}) or {}
    for pair, curve in rprod.items():
        rr = curve.get("r_A", []) or []
        gg = curve.get("g", []) or []
        for r, g in zip(rr, gg):
            rdf_rows.append({"run_id": run_id, "seed": seed, "model": model,
                             "val": val, "regime": regime, "pair": pair,
                             "r_A": r, "g": g})
    # events
    events_path = source_dir / "events.json"
    ev = {}
    if events_path.exists():
        try:
            ev = jload(events_path)
        except Exception:
            ev = {}
    ev_first = ev.get("first_sustained_exchange_ps")
    meta["event_first_sustained_exchange_ps"] = ev_first
    meta["event_max_exchange_count"] = ev.get("max_exchange_count")
    meta["event_final_exchange_count"] = ev.get("final_exchange_count")
    meta["event_max_assigned_OH_A"] = ev.get("max_assigned_OH_A")
    if ev:
        event_rows.append({
            "run_id": run_id, "seed": seed, "model": model, "val": val,
            "regime": regime,
            "first_sustained_exchange_ps": ev_first,
            "max_exchange_count": ev.get("max_exchange_count"),
            "final_exchange_count": ev.get("final_exchange_count"),
            "max_assigned_OH_A": ev.get("max_assigned_OH_A"),
            "stride": ev.get("stride"), "dt_ps": ev.get("dt_ps"),
            "frames": ev.get("frames"), "source": str(events_path.relative_to(ROOT))})
        for t, c in zip(ev.get("time_ps", []) or [], ev.get("exchange_count_series", []) or []):
            topology_series_rows.append({"run_id": run_id, "seed": seed,
                                         "model": model, "val": val,
                                         "regime": regime, "time_ps": t,
                                         "exchange_count": c})
    # COM coupling
    com_path = source_dir / "com_coupling.json"
    if com_path.exists():
        try:
            c = jload(com_path)
            s = c.get("summary", {}) or {}
            meta["com_K_com_mean_eV"] = s.get("K_com_mean")
            meta["com_K_com_max_eV"] = s.get("K_com_max")
            meta["com_K_com_fraction_max"] = s.get("K_com_fraction_max")
            meta["com_speed_max_A_fs"] = s.get("com_speed_max")
            meta["com_P_norm_max"] = s.get("P_norm_max")
            meta["com_T_total_mean_K"] = s.get("T_total_mean")
            com_rows.append({"run_id": run_id, "seed": seed, "model": model,
                             "val": val, "regime": regime,
                             "T_total_mean_K": s.get("T_total_mean"),
                             "T_internal_mean_K": s.get("T_internal_mean"),
                             "K_com_mean_eV": s.get("K_com_mean"),
                             "K_com_max_eV": s.get("K_com_max"),
                             "K_com_fraction_max": s.get("K_com_fraction_max"),
                             "com_speed_mean_A_fs": s.get("com_speed_mean"),
                             "com_speed_max_A_fs": s.get("com_speed_max"),
                             "P_norm_max": s.get("P_norm_max")})
            # save windows summary separately as JSON string in row
            meta["com_windows_json"] = json.dumps(c.get("windows", []))
        except Exception:
            pass
    # VDOS windows
    extract_vdos_windows(run_id, source_dir / "vdos_windows.json", ev_first, meta)
    # Raw VDOS spectra from analysis_v2 (available where not skipped)
    vdos = a.get("vdos")
    if isinstance(vdos, dict) and vdos:
        meta["vdos_spectra_available"] = True
        for species, spec in vdos.items():
            freq = np.asarray(spec.get("frequency_thz", []), dtype=float)
            inten = np.asarray(spec.get("intensity", []), dtype=float)
            if freq.size == 0 or inten.size == 0:
                continue
            pos = np.maximum(inten, 0.0)
            area = float(np.trapezoid(pos, freq)) if freq.size > 1 else 0.0
            norm = pos / area if area > 0 else pos
            for f, raw, nr in zip(freq, inten, norm):
                vdos_spectra_rows.append({
                    "run_id": run_id, "seed": seed, "model": model, "val": val,
                    "regime": regime, "species": species,
                    "frequency_thz": float(f), "intensity_raw": float(raw),
                    "intensity_area_normalized": float(nr),
                    "normalization": "area-normalized over stored frequency grid (trapezoid)",
                    "source": meta["analysis_json"]})
    else:
        meta["vdos_spectra_available"] = False
    # arrays: decimate exact frames to <=0.1-0.5 ps sampling, no interpolation
    step = 20 if (meta.get("n_frames") or 0) <= 120000 else 100
    idx = np.arange(0, len(T.get("series", [])), step, dtype=int)
    if idx.size:
        key = san(run_id)
        ts_arrays[f"{key}__time_ps"] = idx.astype(np.float64) * 0.005
        ts_arrays[f"{key}__T_K"] = np.asarray(T["series"], dtype=np.float64)[idx]
        ts_arrays[f"{key}__sampling_interval_ps"] = np.asarray(0.005 * step)
    msd_t = np.asarray(msd.get("time_ps", []), dtype=np.float64)
    msd_o = np.asarray(msd.get("msd_A2", []), dtype=np.float64)
    com_m = a.get("com_msd", {}) or {}
    com_t = np.asarray(com_m.get("time_ps", []), dtype=np.float64)
    com_o = np.asarray(com_m.get("msd_A2", []), dtype=np.float64)
    if msd_t.size:
        idx = np.arange(0, msd_t.size, step, dtype=int)
        key = san(run_id)
        msd_arrays[f"{key}__time_ps"] = msd_t[idx]
        msd_arrays[f"{key}__oxygen_msd_A2"] = msd_o[idx]
        if com_t.size == msd_t.size:
            msd_arrays[f"{key}__com_msd_A2"] = com_o[idx]
        msd_arrays[f"{key}__sampling_interval_ps"] = np.asarray(msd_t[1] - msd_t[0]) * step if msd_t.size > 1 else np.asarray(0.0)
    water_runs.append(meta)


# existing formal 0.5 ns and 2.5 ns matrices
for seed, base, model_dir_fmt in [
    ("seed1_20261204", ROOT / "results/round6_water_linear", "{m}_val{v}_500ps"),
    ("seed2_20261214", ROOT / "results/round7_water_ind05", "{m}_val{v}_500ps"),
]:
    for m in ("A", "B", "C"):
        for v in (0, 600):
            d = base / model_dir_fmt.format(m=m, v=v)
            ck = (f"runs/dsrt_c_v2_water_{m}_50k/best.pt" if seed.startswith("seed1")
                  else f"runs/dsrt_independent_water_{m}_50k/best.pt")
            add_water_run(f"{seed}_{m}_val{v}_500ps", seed, m, v, "500ps",
                          d, d / "analysis_v2.json", checkpoint_hint=ck)

for seed, base in [
    ("seed1_20261204", ROOT / "results/round7_water_2p5ns"),
    ("seed2_20261214", ROOT / "results/round9_water_ind_2p5ns"),
]:
    for m in ("B", "C"):
        for v in (0, 600):
            d = base / f"{m}_val{v}_seed42_2p5ns"
            ck = (f"runs/dsrt_c_v2_water_{m}_50k/best.pt" if seed.startswith("seed1")
                  else f"runs/dsrt_independent_water_{m}_50k/best.pt")
            add_water_run(f"{seed}_{m}_val{v}_2p5ns", seed, m, v, "2.5ns",
                          d, d / "analysis_v2.json", checkpoint_hint=ck)
            norm = d / "normal_state"
            if (norm / "analysis_v2.json").exists():
                add_water_run(f"{seed}_{m}_val{v}_2p5ns_normal_state", seed, m, v,
                              "2.5ns_normal_state", d, norm / "analysis_v2.json",
                              notes="pre-event normal-state window (20-800 ps) for C VAL0 original seed; distinct from full trajectory",
                              checkpoint_hint=ck)

# Round-10 cost-2 completed VAL300/VAL900 controls (analysis may still be running)
for m in ("B", "C"):
    for v in (300, 900):
        d = ROOT / f"results/round10_water_formal_bc/{m}_val{v}_seed42_2p5ns"
        completed = (d / "COMPLETED").exists()
        ck = f"runs/dsrt_c_v2_water_{m}_50k/best.pt"
        if (d / "analysis_v2.json").exists():
            add_water_run(f"seed1_20261204_{m}_val{v}_2p5ns", "seed1_20261204", m, v,
                          "2.5ns_val300_900_control", d, d / "analysis_v2.json",
                          checkpoint_hint=ck,
                          notes="Round-10 additional initial-state control; original training seed; not pooled with primary VAL0/VAL600")
        else:
            add_water_run(f"seed1_20261204_{m}_val{v}_2p5ns", "seed1_20261204", m, v,
                          "2.5ns_val300_900_control", d, d / "analysis_v2.json",
                          status=("analysis_running" if completed else "incomplete"),
                          checkpoint_hint=ck)

# third-seed rollouts (discovered when present)
third_root = ROOT / "results/round11/water_three_seed/rollouts"
if third_root.exists():
    for d in sorted(third_root.iterdir()):
        if not d.is_dir():
            continue
        # parse A_val0_500ps or B_val0_2p5ns
        parts = d.name.split("_")
        if len(parts) < 3:
            continue
        m, valtok, len_tok = parts[0], parts[1], parts[2]
        v = int(valtok.replace("val", "")) if valtok.startswith("val") else valtok
        regime = "500ps" if len_tok == "500ps" else "2.5ns"
        ck = f"runs/round11_water_{m}_seed20261218_50k/best.pt"
        if (d / "analysis_v2.json").exists():
            add_water_run(f"seed3_20261218_{m}_val{v}_{regime}", "seed3_20261218", m, v,
                          regime, d, d / "analysis_v2.json", checkpoint_hint=ck,
                          notes="Round-11 third independent seed")
        else:
            completed = (d / "COMPLETED").exists()
            add_water_run(f"seed3_20261218_{m}_val{v}_{regime}", "seed3_20261218", m, v,
                          regime, d, d / "analysis_v2.json",
                          status="completed_unanalyzed" if completed else "running_or_incomplete",
                          checkpoint_hint=ck)
        nested = d / "nested_500ps"
        if (nested / "analysis_v2.json").exists():
            add_water_run(f"seed3_20261218_{m}_val{v}_2p5ns_nested500ps", "seed3_20261218",
                          m, v, "2.5ns_nested500ps", nested, nested / "analysis_v2.json",
                          checkpoint_hint=ck,
                          notes="nested first-500-ps window of same 2.5 ns realization, not an independent replicate")

# D/E matched 500 ps rollouts (discovered when present)
de_root = ROOT / "results/round11/mechanism/rollouts/500ps"
if de_root.exists():
    for d in sorted(de_root.iterdir()):
        if not d.is_dir():
            continue
        # name like D_seed20261204_val0_500ps
        try:
            model, seedtok, valtok = d.name.replace("_500ps", "").split("_")
            seed_map = {"seed20261204": "seed1_20261204", "seed20261214": "seed2_20261214"}
            v = int(valtok.replace("val", ""))
        except Exception:
            continue
        ck = f"runs/round11_water_{model}_{seedtok}_50k/best.pt"
        if (d / "analysis_v2.json").exists():
            add_water_run(f"{seed_map.get(seedtok, seedtok)}_{model}_val{v}_500ps_D/E",
                          seed_map.get(seedtok, seedtok), model, v, "500ps_D/E",
                          d, d / "analysis_v2.json", checkpoint_hint=ck,
                          notes="Round-11 matched D/E mechanism rollout")
        else:
            add_water_run(f"{seed_map.get(seedtok, seedtok)}_{model}_val{v}_500ps_D/E",
                          seed_map.get(seedtok, seedtok), model, v, "500ps_D/E",
                          d, d / "analysis_v2.json", status="running_or_not_started",
                          checkpoint_hint=ck)

# Add formal VDOS summaries for original 0.5 ns full-production estimator (source MD overlap)
vdos_sum_path = ROOT / "WATER_VDOS_SUMMARY.json"
if vdos_sum_path.exists():
    vs = jload(vdos_sum_path)
    for r in water_runs:
        if r["seed"] == "seed1_20261204" and r["regime"] == "500ps" and r["status"] == "completed":
            key = f"r6_{r['model']}_val{r['val']}"
            if key in vs:
                for sp in ("H", "O"):
                    rec = vs[key].get(sp, {})
                    r[f"vdos_{sp}_vs_MD_full_production"] = rec.get("vs_md_mean")
                    r[f"vdos_{sp}_vs_TC_full_production"] = rec.get("vs_tc_mean")
                r["vdos_full_production_estimator"] = "single full-production 480 ps VDOS spectrum vs source MD/TC (WATER_VDOS_SUMMARY.json)"
                # also extract overlap for VDOS summary table
                vdos_window_rows.append({
                    "run_id": r["run_id"], "window_index": "full_production",
                    "start_ps": 20.0, "stop_ps": 500.0, "pre_event": True,
                    "event_first_sustained_ps": r.get("event_first_sustained_exchange_ps"),
                    "vacf_integral_fs": None,
                    "vdos_H_vs_md": vs[key].get("H", {}).get("vs_md_mean"),
                    "vdos_O_vs_md": vs[key].get("O", {}).get("vs_md_mean"),
                    "vdos_H_vs_tc": vs[key].get("H", {}).get("vs_tc_mean"),
                    "vdos_O_vs_tc": vs[key].get("O", {}).get("vs_tc_mean"),
                    "source": "WATER_VDOS_SUMMARY.json:" + key})

write_csv(OUT / "water_runs_summary.csv", water_runs)
add_file("water_runs_summary.csv",
         "Per-trajectory Water summary: seed/model/VAL/regime, protocol, checkpoint, T, KE partition, RDF RMSE, D fits/block D, signed/absolute D error vs 0.189463, VDOS definition/scalars, event summary, COM diagnostics. Includes running/unavailable entries with status only (numeric fields blank).",
         "results/round6_water_linear, round7_water_ind05, round7_water_2p5ns, round9_water_ind_2p5ns, round10_water_formal_bc, round11/* analysis JSONs",
         len(water_runs), note="Block D std is within-trajectory temporal block spread (not SE or across-seed).")
write_csv(OUT / "water_msd_fits.csv", fit_rows)
add_file("water_msd_fits.csv", "Oxygen MSD linear fits (interval, slope, D=slope/6, R2) per run from analysis_v2.oxygen_msd.fits.",
         "analysis_v2.json oxygen_msd.fits", len(fit_rows))
write_csv(OUT / "water_block_D_values.csv", block_d_rows)
add_file("water_block_D_values.csv", "Per-100ps temporal-block diffusion coefficients for each run; blocks are within-trajectory temporal blocks, not independent training replicates.",
         "analysis_v2.json oxygen_msd.blocks", len(block_d_rows))
write_csv(OUT / "water_ke_blocks.csv", ke_block_rows)
add_file("water_ke_blocks.csv", "Per-block kinetic energy partition means (translation/rotation/internal/total), temperature, geometry per run from analysis_v2.blocks.",
         "analysis_v2.json blocks", len(ke_block_rows))
write_csv(OUT / "water_rdf_curves.csv", rdf_rows)
add_file("water_rdf_curves.csv", "Production RDF curves g(r) by pair (O-O, O-H, H-H) per run from analysis_v2.rdf.production (reference = official Water TEST snapshot ensemble).",
         "analysis_v2.json rdf.production", len(rdf_rows))
write_csv(OUT / "water_vdos_windows.csv", vdos_window_rows)
add_file("water_vdos_windows.csv", "VDOS window diagnostics: per-100ps window overlaps vs source MD/Tight-binding TC curves and VACF integrals, with pre_event flag; includes full-production estimator rows where stored. Different VDOS definitions kept separate via source/row semantics.",
         "vdos_windows.json and WATER_VDOS_SUMMARY.json", len(vdos_window_rows))
write_csv(OUT / "water_vdos_spectra.csv", vdos_spectra_rows)
add_file("water_vdos_spectra.csv", "Raw and area-normalized VDOS spectra stored in analysis_v2.vdos (only available where full VACF/VDOS was computed; independent-seed 0.5 ns and 2.5 ns analysis_v2 have vdos=null -> marked unavailable in summary).",
         "analysis_v2.json vdos", len(vdos_spectra_rows),
         status=("available_partial" if vdos_spectra_rows else "unavailable"),
         note="Normalization = nonnegative intensity divided by trapezoid area over stored frequency grid. Missing spectra are not interpolated or substituted.")
write_csv(OUT / "water_events_summary.csv", event_rows)
add_file("water_events_summary.csv", "Topology event summary per run using frozen detect_water_events definition (stride 20 frames=0.1 ps, assigned O-H>1.3 A and nearest alternative O<1.3 A, sustained two consecutive samples; first time t[i-1]).",
         "events.json", len(event_rows))
write_csv(OUT / "water_topology_series.csv", topology_series_rows)
add_file("water_topology_series.csv", "Topology event count time series per run (same sampling as events.json).",
         "events.json", len(topology_series_rows))
write_csv(OUT / "water_com_diagnostics.csv", com_rows)
add_file("water_com_diagnostics.csv", "COM/momentum coupling diagnostics summary per run from com_coupling.json (K_com mean/max/fraction, COM speed, P_norm, T_total/internal).",
         "com_coupling.json summary", len(com_rows))
np.savez_compressed(OUT / "water_msd_arrays.npz", **msd_arrays)
add_file("water_msd_arrays.npz",
         "Oxygen and COM MSD arrays and time grids per run, decimated by exact frame stride (0.1 ps for <=500 ps, 0.5 ps for 2.5 ns; sampling interval stored per run key). No interpolation; full-resolution source arrays in analysis_v2.json.",
         "analysis_v2.json oxygen_msd/com_msd", len(msd_arrays), note="Exact decimation; source full arrays preserved in analysis_v2.json.")
np.savez_compressed(OUT / "water_temperature_series.npz", **ts_arrays)
add_file("water_temperature_series.npz",
         "Temperature series per run (exact decimation at 0.1 ps for <=500 ps runs and 0.5 ps for 2.5 ns runs; interval stored per key); full series in analysis_v2.json.",
         "analysis_v2.json temperature_K.series", len(ts_arrays),
         note="Exact decimation, no interpolation; production-window filtering is applied downstream.")

# ---------------------------------------------------------------------------
# Endpoint metrics
# ---------------------------------------------------------------------------
endpoint_rows: list[dict] = []
endpoint_specs = [
    ("official_water_published", "official", "published checkpoint (official TEST, 1000 samples)", "results/endpoint_metrics_published.json", None),
    ("official_water_published_comfix", "official", "published checkpoint (comfix TEST)", "results/endpoint_metrics_published_comfix.json", None),
    ("dsrt_water_base_seed1_20261204", "dsrt", "seed1 250k base", "runs/dsrt_official_water_5fs_6A_mass/test_metrics.json", "runs/dsrt_official_water_5fs_6A_mass"),
    ("dsrt_water_A_seed1_20261204", "dsrt", "seed1 A 50k", "runs/dsrt_c_v2_water_A_50k/test_metrics.json", "runs/dsrt_c_v2_water_A_50k"),
    ("dsrt_water_B_seed1_20261204", "dsrt", "seed1 B 50k", "runs/dsrt_c_v2_water_B_50k/test_metrics.json", "runs/dsrt_c_v2_water_B_50k"),
    ("dsrt_water_C_seed1_20261204", "dsrt", "seed1 C 50k", "runs/dsrt_c_v2_water_C_50k/test_metrics.json", "runs/dsrt_c_v2_water_C_50k"),
    ("dsrt_water_base_seed2_20261214", "dsrt", "seed2 250k base", "runs/dsrt_independent_water_v1_seed20261214/test_metrics.json", "runs/dsrt_independent_water_v1_seed20261214"),
    ("dsrt_water_A_seed2_20261214", "dsrt", "seed2 A 50k", "runs/dsrt_independent_water_A_50k/test_metrics.json", "runs/dsrt_independent_water_A_50k"),
    ("dsrt_water_B_seed2_20261214", "dsrt", "seed2 B 50k", "runs/dsrt_independent_water_B_50k/test_metrics.json", "runs/dsrt_independent_water_B_50k"),
    ("dsrt_water_C_seed2_20261214", "dsrt", "seed2 C 50k", "runs/dsrt_independent_water_C_50k/test_metrics.json", "runs/dsrt_independent_water_C_50k"),
]
for name, kind, desc, path, run in endpoint_specs:
    p = ROOT / path
    row = {"model_id": name, "kind": kind, "description": desc,
           "source": path, "status": "available"}
    if p.exists():
        d = jload(p)
        for k in ("samples", "position_RMSE_A", "position_MAE_A",
                  "velocity_RMSE_A_fs", "velocity_MAE_A_fs",
                  "mass_weighted_position_RMSE", "mass_weighted_velocity_RMSE",
                  "mass_weighted_normalized_position_MSE",
                  "mass_weighted_normalized_velocity_MSE",
                  "selection_loss", "proposal_loss",
                  "normalized_position_MSE", "normalized_velocity_MSE",
                  "proposal_normalized_position_MSE",
                  "proposal_normalized_velocity_MSE"):
            row[k] = d.get(k)
        prop = d.get("proposal")
        if isinstance(prop, dict):
            row["proposal_position_RMSE_A"] = prop.get("position_RMSE_A")
            row["proposal_velocity_RMSE_A_fs"] = prop.get("velocity_RMSE_A_fs")
        row["checkpoint"] = d.get("checkpoint", run)
        row["selected_epoch"] = d.get("selected_epoch")
        row["selected_optimizer_steps"] = d.get("selected_optimizer_steps")
        row["actual_training_seconds"] = d.get("actual_training_seconds")
    else:
        row["status"] = "unavailable"
    endpoint_rows.append(row)
# New checkpoints (seed3/D/E) present when trained
for label, globpat in [
    ("seed3_base", "runs/dsrt_round11_water_v1_seed20261218"),
    ("seed3_A", "runs/round11_water_A_seed20261218_50k"),
    ("seed3_B", "runs/round11_water_B_seed20261218_50k"),
    ("seed3_C", "runs/round11_water_C_seed20261218_50k"),
    ("D_seed1", "runs/round11_water_D_seed20261204_50k"),
    ("E_seed1", "runs/round11_water_E_seed20261204_50k"),
    ("D_seed2", "runs/round11_water_D_seed20261214_50k"),
    ("E_seed2", "runs/round11_water_E_seed20261214_50k"),
]:
    p = ROOT / globpat / "test_metrics.json"
    row = {"model_id": f"dsrt_water_{label}", "kind": "dsrt",
           "description": f"Round-11 {label}", "source": str((ROOT / globpat / "test_metrics.json").relative_to(ROOT)),
           "status": "available" if p.exists() else "training_or_not_available"}
    if p.exists():
        d = jload(p)
        for k in ("samples", "position_RMSE_A", "velocity_RMSE_A_fs",
                  "selection_loss", "proposal_loss",
                  "normalized_position_MSE", "normalized_velocity_MSE",
                  "proposal_normalized_position_MSE",
                  "proposal_normalized_velocity_MSE"):
            row[k] = d.get(k)
        row["checkpoint"] = globpat + "/best.pt"
        row["selected_epoch"] = d.get("selected_epoch")
        row["selected_optimizer_steps"] = d.get("selected_optimizer_steps")
        row["actual_training_seconds"] = d.get("actual_training_seconds")
    endpoint_rows.append(row)
# Round-10 single-step VAL stage diagnostics (long format
for seed_label, fname in [("seed1_original", "ROUND10_TRAINING_SEED_SINGLE_STEP_original.json"),
                          ("seed2_independent", "ROUND10_TRAINING_SEED_SINGLE_STEP_independent.json")]:
    p = ROOT / fname
    if p.exists():
        d = jload(p)
        for stage, rec in d.items():
            if not isinstance(rec, dict):
                continue
            endpoint_rows.append({
                "model_id": f"dsrt_water_B_{seed_label}_{stage}", "kind": "dsrt_val_stage",
                "description": f"Round-10 B continuation {seed_label} {stage} (VAL 1250 samples)",
                "source": fname, "status": "available",
                "samples": rec.get("samples"),
                "position_RMSE_A": rec.get("position_RMSE_A"),
                "velocity_RMSE_A_fs": rec.get("velocity_RMSE_A_fs"),
                "selection_loss": rec.get("selection_loss_unweighted", rec.get("mass_weighted_selection_loss")),
                "proposal_loss": rec.get("proposal_loss"),
                "proposal_position_RMSE_A": ((rec.get("proposal") or {}).get("position_RMSE_A")
                                              if isinstance(rec.get("proposal"), dict)
                                              else rec.get("proposal_position_RMSE_A")),
                "proposal_velocity_RMSE_A_fs": ((rec.get("proposal") or {}).get("velocity_RMSE_A_fs")
                                                 if isinstance(rec.get("proposal"), dict)
                                                 else rec.get("proposal_velocity_RMSE_A_fs")),
                "normalized_position_MSE": rec.get("normalized_position_MSE"),
                "normalized_velocity_MSE": rec.get("normalized_velocity_MSE"),
                "proposal_normalized_position_MSE": rec.get("proposal_normalized_position_MSE"),
                "proposal_normalized_velocity_MSE": rec.get("proposal_normalized_velocity_MSE"),
            })
write_csv(OUT / "endpoint_metrics.csv", endpoint_rows)
add_file("endpoint_metrics.csv", "Endpoint prediction errors for official published checkpoint and frozen DSRT Water checkpoints (TEST unless marked VAL stage), proposal/single-step fields, selected epoch/update and training seconds where stored; all Round-11 seed3/D/E checkpoints completed and available.",
         "endpoint_metrics*.json, runs/*/test_metrics.json, ROUND10_TRAINING_SEED_SINGLE_STEP_*.json", len(endpoint_rows))

# ---------------------------------------------------------------------------
# Collective dynamics curves and shells (existing Round-10 cache summary)
# ---------------------------------------------------------------------------
coll_path = ROOT / "ROUND10_COLLECTIVE_DYNAMICS.json"
coll_curve_rows: list[dict] = []
coll_shell_rows: list[dict] = []
if coll_path.exists():
    d = jload(coll_path)
    for system, shells in d.get("shells", {}).items():
        for sh in shells:
            coll_shell_rows.append({
                "system": system, "shell": sh.get("shell"),
                "k_norm_Ainv": sh.get("k_norm_Ainv"),
                "multiplicity": sh.get("multiplicity"),
                "ns": json.dumps(sh.get("ns")),
                "kvecs": json.dumps(sh.get("kvecs"))})
    for ds_name, ds in d.get("datasets", {}).items():
        for sh in ds.get("shells", []):
            shell = sh.get("shell")
            knorm = sh.get("k_norm_Ainv")
            mult = sh.get("multiplicity")
            for corr in ("F", "CL", "CT"):
                block = sh.get(f"{corr}_selected_lags", {}) or {}
                mean = block.get("mean", {}) or {}
                wstd = block.get("window_std", {}) or {}
                bstd = block.get("block_std", {}) or {}
                for lag, val in mean.items():
                    coll_curve_rows.append({
                        "dataset": ds_name, "system": ds.get("system"),
                        "role": ds.get("role"), "shell": shell,
                        "k_norm_Ainv": knorm, "multiplicity": mult,
                        "correlation": corr, "lag_ps": lag,
                        "mean": val, "window_std": wstd.get(lag),
                        "block_std": bstd.get(lag)})
    # spectra coarse + static summary rows
    coll_summary_rows = []
    for ds_name, ds in d.get("datasets", {}).items():
        for sh in ds.get("shells", []):
            row = {"dataset": ds_name, "system": ds.get("system"),
                   "shell": sh.get("shell"), "k_norm_Ainv": sh.get("k_norm_Ainv"),
                   "multiplicity": sh.get("multiplicity")}
            for key in ("static_S_connected", "static_S_full", "static_background",
                        "static_background_fraction", "spectrum_peak",
                        "spectrum_centroid"):
                v = sh.get(key, {}) or {}
                row[key + "_mean"] = v.get("mean")
                row[key + "_window_std"] = v.get("window_std")
            coll_summary_rows.append(row)
    write_csv(OUT / "collective_static_spectrum_summary.csv", coll_summary_rows)
    add_file("collective_static_spectrum_summary.csv",
             "Per-dataset/per-shell static structure and spectral peak/centroid summaries from existing Round-10 collective dynamics cache (connected density, background fraction, window std within trajectory windows).",
             "ROUND10_COLLECTIVE_DYNAMICS.json", len(coll_summary_rows))
    # coarse spectra arrays in NPZ
    spec_npz = {}
    for ds_name, ds in d.get("datasets", {}).items():
        for sh in ds.get("shells", []):
            key = san(f"{ds_name}_shell{sh.get('shell')}")
            if sh.get("spectrum_coarse_mean") is not None:
                spec_npz[key + "_mean"] = np.asarray(sh["spectrum_coarse_mean"], dtype=float)
                spec_npz[key + "_window_std"] = np.asarray(sh.get("spectrum_coarse_window_std", []), dtype=float)
    if spec_npz:
        np.savez_compressed(OUT / "collective_coarse_spectra.npz", **spec_npz)
        add_file("collective_coarse_spectra.npz",
                 "Coarse per-shell dynamic structure spectra mean and window std arrays from ROUND10_COLLECTIVE_DYNAMICS.json.",
                 "ROUND10_COLLECTIVE_DYNAMICS.json", len(spec_npz))
write_csv(OUT / "collective_correlations.csv", coll_curve_rows)
add_file("collective_correlations.csv", "Connected density F(k,tau), longitudinal CL and transverse CT current correlation curves per dataset/shell/lag, with within-trajectory window_std and block_std (temporal dispersion, not independent-seed error).",
         "ROUND10_COLLECTIVE_DYNAMICS.json", len(coll_curve_rows),
         status=("available" if coll_curve_rows else "unavailable"))
write_csv(OUT / "collective_shells.csv", coll_shell_rows)
add_file("collective_shells.csv", "Physical wavenumber shell metadata (shell index, |k|, multiplicity, reciprocal integer ns and k vectors) for Water and Quartz operators.",
         "ROUND10_COLLECTIVE_DYNAMICS.json shells", len(coll_shell_rows))

# ---------------------------------------------------------------------------
# Supercell summary
# ---------------------------------------------------------------------------
super_rows: list[dict] = []
super_sources = []


def add_super_entry(model: str, name: str, src: str, rec: dict, status: str = "completed") -> None:
    row = {"model": model, "run_label": name, "source": src, "status": status,
           "analysis_window_ps": json.dumps(rec.get("analysis_window_ps")),
           "duration_ps": rec.get("duration_ps"), "atoms": rec.get("atoms")}
    T = rec.get("T_K", {}) or {}
    row.update({"T_mean_K": T.get("mean"), "T_std_K": T.get("std"),
                "T_min_K": T.get("min"), "T_max_K": T.get("max")})
    ke = rec.get("kinetic_partition_eV", {}) or {}
    for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"):
        row[f"KE_{k}"] = ke.get(k)
    for pair in ("O-O", "O-H", "H-H"):
        row[f"RDF_RMSE_{pair}"] = (rec.get("RDF_RMSE_vs_reference", {}) or {}).get(pair)
    msd = rec.get("oxygen_msd", {}) or {}
    blocks = msd.get("blocks", {}) or {}
    row["block_D_mean_A2_per_ps"] = blocks.get("D_mean_A2_per_ps")
    row["block_D_std_A2_per_ps"] = blocks.get("D_std_A2_per_ps")
    row["block_D_n_blocks"] = blocks.get("n_blocks")
    row["D_signed_error_vs_1536ref"] = (None if blocks.get("D_mean_A2_per_ps") is None
                                        else blocks.get("D_mean_A2_per_ps") - D_SUPER_REF)
    row["D_absolute_error_vs_1536ref"] = (None if blocks.get("D_mean_A2_per_ps") is None
                                          else abs(blocks.get("D_mean_A2_per_ps") - D_SUPER_REF))
    fits = msd.get("fits", []) or []
    row["D_fits_json"] = json.dumps([{k: f.get(k) for k in ("start_ps", "stop_ps", "D_A2_per_ps", "r2")} for f in fits])
    ev = rec.get("topology_events", {}) or {}
    for k in ("first_sustained_exchange_ps", "max_exchange_count",
              "final_exchange_count", "max_assigned_OH_A"):
        row[f"event_{k}"] = ev.get(k)
    vacf = rec.get("molecular_com_VACF", {}) or {}
    row["COM_VACF_integral_0_1ps_ps"] = vacf.get("integral_0_1ps_ps")
    row["COM_VACF_first_zero_ps"] = vacf.get("first_zero_ps")
    row["RDF_peaks_json"] = json.dumps(rec.get("RDF_peaks"))
    bl = rec.get("bond_length_A")
    row["geometry_bond_mean_A"] = bl.get("mean") if isinstance(bl, dict) else bl
    ang = rec.get("angle_deg")
    row["geometry_angle_mean_deg"] = ang.get("mean") if isinstance(ang, dict) else ang
    super_rows.append(row)


sup = ROOT / "ROUND10_WATER_SUPER_500PS_ANALYSIS.json"
sup_data = jload(sup) if sup.exists() else {}
if sup.exists():
    super_sources.append(str(sup.relative_to(ROOT)))
    add_super_entry("reference_1536_MD_500ps", "reference_1536_MD_500ps", str(sup.relative_to(ROOT)), sup_data.get("reference", {}))
    for m, rec in sup_data.get("models", {}).items():
        add_super_entry(m, f"round10_{m}_500ps", str(sup.relative_to(ROOT)), rec)
# Round-11 single-run analysis JSONs
for p in sorted((ROOT / "results/round11/supercell/analysis").glob("*.json")):
    try:
        rec = jload(p)
    except Exception:
        continue
    name = p.stem
    if name == "fixed_B_frame250ps_500ps":
        model = "fixed_B_S2_state_frame250ps"
    else:
        model = name
    add_super_entry(model, name, str(p.relative_to(ROOT)), rec)
# New supercell runs without analysis yet
runs_dir = ROOT / "results/round11/supercell/runs"
if runs_dir.exists():
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and not any(r["run_label"] == d.name for r in super_rows):
            super_rows.append({"model": d.name, "run_label": d.name,
                               "source": str(d.relative_to(ROOT)),
                               "status": "completed_unanalyzed" if (d / "COMPLETED").exists() else "running_or_not_started"})
write_csv(OUT / "supercell_summary.csv", super_rows)
add_file("supercell_summary.csv",
         "Water 1536-atom supercell 500 ps results: Round-10 reference MD + A/orig_B(fixed-rel cutoff input label S1)/fixed_B(S2) state-0 500 ps, Round-10 frame250ps fixed_B 500 ps analysis, and any new Round-11 supercell analyses. Includes RDF RMSE, KE partition, block D relative to 1536-atom reference 0.225908 A^2/ps, topology events, COM VACF. Running/unanalyzed runs listed with status only.",
         "ROUND10_WATER_SUPER_500PS_ANALYSIS.json, results/round11/supercell/analysis/*.json", len(super_rows),
         note="Round-10 orig_B 500 ps corresponds to relative cutoff S1; fixed_B = fixed physical cutoff + training-cell normalization S2. Reference block-D standard is 1536-atom 500 ps Reference MD 0.225908 +/- 0.016383 (5x100ps blocks, 10-90ps fit), not 192-atom 0.189463.")
# copy existing reference supercell summary JSON? include provenance separately
add_file("supercell_reference_provenance.json",
         "Reference 1536-atom supercell diffusion and analysis provenance from Round-10 reference record.",
         "ROUND10_WATER_SUPER_500PS_ANALYSIS.json reference", status="available")

# ---------------------------------------------------------------------------
# Spectral replication audit
# ---------------------------------------------------------------------------
rep_src = ROOT / "results/round11/supercell/spectral_replication_audit.json"
if rep_src.exists():
    rep = jload(rep_src)
    (OUT / "spectral_replication_audit.json").write_text(json.dumps(rep, indent=2) + "\n")
    add_file("spectral_replication_audit.json", "Exact replication tests: mode counts, shared/new reciprocal modes, non-mapped coefficient cancellation, S2 vs S3 tiling residual ratios, FP32/FP64 full-model tiled consistency for Water and Quartz.",
             "results/round11/supercell/spectral_replication_audit.json", status="available")
    rows = []
    for system, mc in rep.get("mode_counts", {}).items():
        for k, v in mc.items():
            rows.append({"system": system, "metric": k, "value": v})
    for entry in rep.get("spectral_tiling", []):
        for prec, bysys in entry.items():
            for system, modes in bysys.items():
                for mode, rec in modes.items():
                    for k, v in rec.items():
                        rows.append({"system": system, "precision": prec,
                                     "normalization_mode": mode, "metric": k, "value": v})
    for entry in rep.get("full_model_tiling", []):
        if isinstance(entry, dict):
            for prec, bysys in entry.items():
                if not isinstance(bysys, dict):
                    continue
                for system, rec in bysys.items():
                    for k, v in rec.items():
                        rows.append({"system": system, "precision": prec, "metric": k, "value": v})
    write_csv(OUT / "spectral_replication_flat.csv", rows)
    add_file("spectral_replication_flat.csv", "Long-format flattened replication audit metrics.",
             "results/round11/supercell/spectral_replication_audit.json", len(rows))

# ---------------------------------------------------------------------------
# Efficiency
# ---------------------------------------------------------------------------
eff_src = ROOT / "results/round11/efficiency/efficiency_benchmark.json"
if eff_src.exists():
    d = jload(eff_src)
    rows = []
    for key, rec in d.get("models", {}).items():
        rows.append({
            "benchmark_key": key, "kind": rec.get("kind"), "system": rec.get("system"),
            "variant": rec.get("variant"), "precision": rec.get("precision"),
            "parameters": rec.get("parameters"),
            "spectral_parameters": rec.get("spectral_parameters"),
            "n_graph_atoms": rec.get("n_graph_atoms"),
            "n_graph_edges": rec.get("n_graph_edges"),
            "n_modes_training_cell": rec.get("n_modes_training_cell"),
            "n_modes_2x2x2_supercell_expected": rec.get("n_modes_2x2x2_supercell_expected"),
            "operator": rec.get("operator"),
            "normalization_mode": rec.get("normalization_mode"),
            "position_source": rec.get("position_source"),
            "velocity_source": rec.get("velocity_source"),
            "forward_median_ms": rec.get("forward_median_ms"),
            "forward_mean_ms": rec.get("forward_mean_ms"),
            "forward_std_ms": rec.get("forward_std_ms"),
            "forward_min_ms": rec.get("forward_min_ms"),
            "forward_max_ms": rec.get("forward_max_ms"),
            "repeats": rec.get("repeats"),
            "collective_median_ms": rec.get("collective_median_ms"),
            "peak_allocated_MB": rec.get("peak_allocated_MB"),
            "peak_reserved_MB": rec.get("peak_reserved_MB"),
            "device_name": d.get("device_name"),
            "shared_gpu_caveat": "shared cluster GPU under concurrent load; timings are latency observations not exclusive-hardware peak",
            "timestamp": d.get("benchmark_started"),
        })
    write_csv(OUT / "efficiency_models.csv", rows)
    add_file("efficiency_models.csv", "Model-only single-forward latency, parameters, modes, collective branch timing and peak GPU memory for official TrajCast and DSRT variants (Water 192/1536, Quartz 162/1296), FP32 DSRT vs native FP64 official; shared-GPU latency caveat recorded. Network-only forward excludes neighbor rebuild, thermostat, momentum and I/O.",
             "results/round11/efficiency/efficiency_benchmark.json", len(rows),
             note="Measured on shared NVIDIA L40S GPU2 at 2026-12-18 16:20 under concurrent cluster load; not clean exclusive hardware.")
    # metadata JSON copy (small)
    (OUT / "efficiency_benchmark_metadata.json").write_text(json.dumps({
        "device_name": d.get("device_name"), "torch_version": d.get("torch_version"),
        "benchmark_started": d.get("benchmark_started"),
        "benchmark_finished": d.get("benchmark_finished"),
        "gpu_state_before": d.get("gpu_state_before"),
        "gpu_state_after": d.get("gpu_state_after"),
        "caveat": "Shared GPU load; timings are shared-load latencies, see report."
    }, indent=2) + "\n")
    add_file("efficiency_benchmark_metadata.json", "GPU identity, timestamps and nvidia-smi shared-load snapshots for model-only efficiency benchmark.",
             "results/round11/efficiency/efficiency_benchmark.json")
prop_src = ROOT / "results/round11/efficiency/efficiency_propagation.json"
if prop_src.exists():
    d = jload(prop_src)
    rows = []
    for key, rec in d.get("propagation", {}).items():
        rows.append({"benchmark_key": key, **rec})
    write_csv(OUT / "efficiency_propagation.csv", rows)
    add_file("efficiency_propagation.csv", "End-to-end short propagation timing through pinned Forecast engine (includes graph rebuild, thermostat, momentum, extxyz write to /dev/shm; excludes import/model load), plus neighbor-list timing in JSON.",
             "results/round11/efficiency/efficiency_propagation.json", len(rows))
    nb = d.get("neighbor_list", {})
    write_csv(OUT / "neighbor_list_timing.csv", [{"system": k, **v} for k, v in nb.items()])
    add_file("neighbor_list_timing.csv", "CPU neighbor-list graph construction timing per system from propagation benchmark.",
             "results/round11/efficiency/efficiency_propagation.json neighbor_list")

# ---------------------------------------------------------------------------
# Mechanism single-step, per-k, short rollouts
# ---------------------------------------------------------------------------
mech_csv = ROOT / "results/round11/mechanism/frozen_intervention_single_step.csv"
if mech_csv.exists():
    (OUT / "mechanism_single_step.csv").write_text(mech_csv.read_text())
    add_file("mechanism_single_step.csv", "Frozen B/C checkpoint single-step intervention diagnostics on 64 official VAL graphs for variants C/D/E/B (output deltas, collective residual changes, label errors, proposal identity diagnostics).",
             "results/round11/mechanism/frozen_intervention_single_step.csv")
perk_src = ROOT / "results/round11/mechanism/frozen_intervention_per_k.json"
if perk_src.exists():
    pk = jload(perk_src)
    rows = []
    for ck, rec in pk.items():
        n = len(rec.get("k_norm_Ainv", []))
        for i in range(n):
            row = {"checkpoint": ck, "k_index": i}
            for k, vals in rec.items():
                if isinstance(vals, list) and len(vals) == n:
                    row[k] = vals[i]
            rows.append(row)
    write_csv(OUT / "mechanism_per_k.csv", rows)
    add_file("mechanism_per_k.csv", "Per-wavenumber frozen intervention phase/coefficient differences relative to variant C for each B/C checkpoint.",
             "results/round11/mechanism/frozen_intervention_per_k.json", len(rows))
short_src = ROOT / "results/round11/mechanism/short_rollout_summary.csv"
if short_src.exists():
    (OUT / "mechanism_short_rollouts.csv").write_text(short_src.read_text())
    add_file("mechanism_short_rollouts.csv", "20 ps frozen intervention short-rollout metrics (T, KE partition, endpoint deviations vs C, COM, topology event status) for completed runs.",
             "results/round11/mechanism/short_rollout_summary.csv")
else:
    add_file("mechanism_short_rollouts.csv", "20 ps frozen intervention short-rollout metrics.", "results/round11/mechanism/rollouts", status="running_or_incomplete")

# ---------------------------------------------------------------------------
# Official TrajCast comparison table
# ---------------------------------------------------------------------------
official_rows: list[dict] = []
# native historical 500 ps
nat_dir = ROOT / "results/long_published_val0_500ps"
if (nat_dir / "analysis_v2.json").exists():
    a = jload(nat_dir / "analysis_v2.json")
    proto = jload(nat_dir / "trajectory.protocol.json")
    ev_path = nat_dir / "events.json"
    ev = jload(ev_path) if ev_path.exists() else {}
    blocks = a.get("oxygen_msd", {}).get("blocks", {})
    official_rows.append({
        "run_id": "official_native_val0_500ps",
        "protocol_class": "native_historical_angular_only_every_100",
        "model": "Official TrajCast pretrained",
        "val": 0, "duration_ps": a.get("duration_ps"),
        "T_prod_mean_K": a.get("temperature_K", {}).get("production_mean"),
        "T_prod_std_K": a.get("temperature_K", {}).get("production_std"),
        "RDF_rmse_O-O": a.get("rdf", {}).get("rmse", {}).get("O-O"),
        "RDF_rmse_O-H": a.get("rdf", {}).get("rmse", {}).get("O-H"),
        "RDF_rmse_H-H": a.get("rdf", {}).get("rmse", {}).get("H-H"),
        "block_D_mean_A2_per_ps": blocks.get("D_mean_A2_per_ps"),
        "block_D_std_A2_per_ps": blocks.get("D_std_A2_per_ps"),
        "D_signed_error_vs_0.189463": (None if blocks.get("D_mean_A2_per_ps") is None else blocks["D_mean_A2_per_ps"] - D_REF),
        "KE_translation_eV": a.get("kinetic_partition_eV", {}).get("translation_eV"),
        "KE_rotation_eV": a.get("kinetic_partition_eV", {}).get("rotation_eV"),
        "KE_internal_eV": a.get("kinetic_partition_eV", {}).get("internal_eV"),
        "event_first_sustained_ps": ev.get("first_sustained_exchange_ps"),
        "event_max_exchange_count": ev.get("max_exchange_count"),
        "zero_momentum_metadata": proto.get("zero_momentum"),
        "source": "results/long_published_val0_500ps/analysis_v2.json",
        "status": "completed_native_not_matched",
    })
# native historical formal reanalysis (same trajectory, 100 ps block/10-90 fit, not matched protocol)
natre = ROOT / "results/round11/official_trajcast/native_val0_500ps_reanalysis"
if (natre / "analysis_v2.json").exists():
    a = jload(natre / "analysis_v2.json")
    blocks = a.get("oxygen_msd", {}).get("blocks", {})
    ev = jload(natre / "events.json") if (natre / "events.json").exists() else {}
    official_rows.append({
        "run_id": "official_native_val0_500ps_formal_reanalysis",
        "protocol_class": "native_historical_angular_only_every_100_FORMAL_REANALYSIS",
        "model": "Official TrajCast pretrained",
        "val": 0, "duration_ps": a.get("duration_ps"),
        "T_prod_mean_K": a.get("temperature_K", {}).get("production_mean"),
        "T_prod_std_K": a.get("temperature_K", {}).get("production_std"),
        "RDF_rmse_O-O": a.get("rdf", {}).get("rmse", {}).get("O-O"),
        "RDF_rmse_O-H": a.get("rdf", {}).get("rmse", {}).get("O-H"),
        "RDF_rmse_H-H": a.get("rdf", {}).get("rmse", {}).get("H-H"),
        "block_D_mean_A2_per_ps": blocks.get("D_mean_A2_per_ps"),
        "block_D_std_A2_per_ps": blocks.get("D_std_A2_per_ps"),
        "D_signed_error_vs_0.189463": (None if blocks.get("D_mean_A2_per_ps") is None else blocks["D_mean_A2_per_ps"] - D_REF),
        "KE_translation_eV": a.get("kinetic_partition_eV", {}).get("translation_eV"),
        "KE_rotation_eV": a.get("kinetic_partition_eV", {}).get("rotation_eV"),
        "KE_internal_eV": a.get("kinetic_partition_eV", {}).get("internal_eV"),
        "event_first_sustained_ps": ev.get("first_sustained_exchange_ps"),
        "event_max_exchange_count": ev.get("max_exchange_count"),
        "event_max_assigned_OH_A": ev.get("max_assigned_OH_A"),
        "zero_momentum_metadata": "native historical angular-only every 100 (not matched)",
        "source": "results/round11/official_trajcast/native_val0_500ps_reanalysis/analysis_v2.json",
        "status": "completed_native_not_matched",
    })
# matched runs
for val in (0, 600):
    d = ROOT / f"results/round11/official_trajcast/traj_published_matched_val{val}_500ps"
    ap = d / "analysis_v2.json"
    completed = (d / "COMPLETED").exists()
    row = {"run_id": f"official_matched_val{val}_500ps",
           "protocol_class": "matched_round6_com_v1_linear_every_1_angular_every_100",
           "model": "Official TrajCast pretrained", "val": val,
           "duration_ps": 500.0,
           "source": str(ap.relative_to(ROOT)) if ap.exists() else str(d.relative_to(ROOT)),
           "status": "completed_analyzed" if ap.exists() else ("completed_unanalyzed" if completed else "running")
           }
    if ap.exists():
        try:
            a = jload(ap)
            proto = jload(d / "trajectory.protocol.json")
            blocks = a.get("oxygen_msd", {}).get("blocks", {})
            row.update({
                "T_prod_mean_K": a.get("temperature_K", {}).get("production_mean"),
                "T_prod_std_K": a.get("temperature_K", {}).get("production_std"),
                "RDF_rmse_O-O": a.get("rdf", {}).get("rmse", {}).get("O-O"),
                "RDF_rmse_O-H": a.get("rdf", {}).get("rmse", {}).get("O-H"),
                "RDF_rmse_H-H": a.get("rdf", {}).get("rmse", {}).get("H-H"),
                "block_D_mean_A2_per_ps": blocks.get("D_mean_A2_per_ps"),
                "block_D_std_A2_per_ps": blocks.get("D_std_A2_per_ps"),
                "D_signed_error_vs_0.189463": (None if blocks.get("D_mean_A2_per_ps") is None else blocks["D_mean_A2_per_ps"] - D_REF),
                "KE_translation_eV": a.get("kinetic_partition_eV", {}).get("translation_eV"),
                "KE_rotation_eV": a.get("kinetic_partition_eV", {}).get("rotation_eV"),
                "KE_internal_eV": a.get("kinetic_partition_eV", {}).get("internal_eV"),
                "zero_momentum_metadata": proto.get("zero_momentum"),
            })
            if (d / "events.json").exists():
                ev = jload(d / "events.json")
                row["event_first_sustained_ps"] = ev.get("first_sustained_exchange_ps")
                row["event_max_exchange_count"] = ev.get("max_exchange_count")
                row["event_max_assigned_OH_A"] = ev.get("max_assigned_OH_A")
        except Exception as exc:
            row["status"] = "completed_unreadable"
            row["error"] = str(exc)
    official_rows.append(row)
# add DSRT reference rows at 500 ps (existing two seeds, third seed A, nested 500 ps windows, D/E)
for r in water_runs:
    if r["regime"] in ("500ps", "500ps_D/E", "2.5ns_nested500ps") and r["status"] == "completed":
        official_rows.append({
            "run_id": r["run_id"], "protocol_class": "round6_com_v1_linear_every_1_angular_every_100",
            "model": f"DSRT {r['seed']} {r['model']}", "val": r["val"],
            "duration_ps": r["duration_ps"],
            "T_prod_mean_K": r["T_prod_mean_K"], "T_prod_std_K": r["T_prod_std_K"],
            "RDF_rmse_O-O": r["rdf_rmse_O-O"], "RDF_rmse_O-H": r["rdf_rmse_O-H"],
            "RDF_rmse_H-H": r["rdf_rmse_H-H"],
            "block_D_mean_A2_per_ps": r["block_D_mean_A2_per_ps"],
            "block_D_std_A2_per_ps": r["block_D_std_A2_per_ps"],
            "D_signed_error_vs_0.189463": r["D_signed_error_vs_0.189463"],
            "KE_translation_eV": r["KE_translation_eV"],
            "KE_rotation_eV": r["KE_rotation_eV"],
            "KE_internal_eV": r["KE_internal_eV"],
            "event_first_sustained_ps": r.get("event_first_sustained_exchange_ps"),
            "event_max_exchange_count": r.get("event_max_exchange_count"),
            "regime": r["regime"],
            "source": r["analysis_json"], "status": "completed",
        })
write_csv(OUT / "official_comparison.csv", official_rows)
add_file("official_comparison.csv", "Official TrajCast vs DSRT common-window 500 ps comparison rows: historical native-protocol angular-only 500 ps kept separate from completed Round-11 matched-protocol runs (linear every 1, angular every 100); includes seed1/2 A/B/C, seed3 A and nested first-500 ps B/C windows, and D/E 500 ps mechanism rollouts.",
         "results/long_published_val0_500ps, results/round11/official_trajcast, water run analyses", len(official_rows),
         note="Official native FP64 vs DSRT FP32; pretrained published checkpoint comparison, not equal training-budget architecture ablation. Native-protocol official result must not be labeled matched.")
# copy unified matched comparison and post-snapshot completion tables into plot_data
for fname, desc, src in [
    ("matched_unified_comparison.csv", "Unified 500 ps matched-protocol comparison table: Official native/matched rows plus all completed DSRT 500 ps rows (seed1/2 A/B/C, seed3 A, nested B/C first 500 ps, D/E) with T/RDF/block-D/KE/event/VDOS metrics.", "results/round11/official_trajcast/matched_unified_comparison.csv"),
    ("de_500ps_runs_summary.csv", "Trained D/E mechanism 500 ps run summaries plus existing B/C columns for the same seeds/initial states.", "results/round11/mechanism/de_500ps_runs_summary.csv"),
    ("de_500ps_factorial_contrasts.csv", "Trained D/E factorial contrasts per seed/initial state (C/D/E/B values; position/velocity/interaction effects).", "results/round11/mechanism/de_500ps_factorial_contrasts.csv"),
    ("de_training_endpoints.csv", "Trained B/C/D/E endpoint metrics, selection epoch/update and training seconds per seed.", "results/round11/mechanism/de_training_endpoints.csv"),
    ("three_seed_endpoint_metrics.csv", "Endpoint metrics for all three Water training seeds (base + A/B/C) and official published checkpoint.", "results/round11/water_three_seed/three_seed_endpoint_metrics.csv"),
    ("three_seed_rollout_summary.csv", "All third-seed and existing seeded rollout summaries including nested 500 ps windows and D/E entries.", "results/round11/water_three_seed/three_seed_rollout_summary.csv"),
    ("three_seed_paired_differences_500ps.csv", "Paired 500 ps model differences within each seed/initial state, including seed3 B/C nested first-500 ps windows explicitly labeled.", "results/round11/water_three_seed/three_seed_paired_differences_500ps.csv"),
    ("three_seed_paired_differences_2p5ns.csv", "Paired 2.5 ns B-C differences within each seed/initial state (event-contaminated C rows kept).", "results/round11/water_three_seed/three_seed_paired_differences_2p5ns.csv"),
]:
    srcp = ROOT / src
    if srcp.exists():
        (OUT / fname).write_text(srcp.read_text())
        add_file(fname, desc, src)

# ---------------------------------------------------------------------------
# Quartz and reference/provenance copies (existing audited data)
# ---------------------------------------------------------------------------
inherited = OUT / "inherited_audit"
inherited.mkdir(parents=True, exist_ok=True)
inherit_specs = [
    ("quartz_15ns_summary.csv", "Quartz 15 ns summary table from pre-Round-11 audit, retaining full-production and first-1ns-block RDF columns separately."),
    ("quartz_15ns_rdf.csv", "Quartz 15 ns full-production RDF curves and reference/candidate arrays from audit."),
    ("quartz_15ns_vdos_spectra.csv", "Quartz 15 ns VDOS spectra from audit."),
    ("quartz_15ns_vdos_overlap_vs_first_windows.csv", "Quartz 15 ns VDOS window overlap relative to first window (temporal consistency, not external-reference accuracy)."),
    ("quartz_15ns_com_time_series.npz", "Quartz 15 ns COM/thermostat diagnostics time series."),
    ("quartz_15ns_msd_absolute_unwrapped.npz", "Quartz 15 ns MSD absolute unwrapped arrays from audit."),
    ("quartz_15ns_stability_metrics.csv", "Quartz 15 ns stability metrics from audit."),
    ("quartz_reference_rdf_official_snapshot.csv", "Official Quartz snapshot reference RDF (kept separate from candidate PPPM-BKS reference)."),
    ("quartz_reference_rdf_candidate_pppm_separate.csv", "Candidate PPPM-BKS Quartz reference RDF, separate from official snapshot."),
    ("water_reference_nvt_2p5ns_rdf.csv", "Corrected 192-atom NVT 2.5 ns reference MD RDF from audit."),
    ("water_reference_nvt_2p5ns_vdos.csv", "Corrected 192-atom NVT 2.5 ns reference MD VDOS from audit."),
    ("water_05ns_events.csv", "0.5 ns Water topology events summary from audit (kept for traceability; consolidated table also present)."),
    ("water_25ns_events.csv", "2.5 ns Water topology events summary from audit."),
]
for fname, desc in inherit_specs:
    src = AUDIT_PLOT / fname
    if src.exists():
        (inherited / fname).write_bytes(src.read_bytes())
        add_file(f"inherited_audit/{fname}", desc, f"results/paper_results_audit/plot_data/{fname}")
    else:
        # some summary files may live one directory up
        alt = ROOT / "results/paper_results_audit" / fname
        if alt.exists():
            (inherited / fname).write_bytes(alt.read_bytes())
            add_file(f"inherited_audit/{fname}", desc, f"results/paper_results_audit/{fname}")
        else:
            add_file(f"inherited_audit/{fname}", desc, "missing", status="unavailable")
# reference diffusion provenance
prov_src = ROOT / "results/paper_results_audit/reference_diffusion_provenance.csv"
if prov_src.exists():
    (OUT / "reference_diffusion_provenance.csv").write_bytes(prov_src.read_bytes())
    add_file("reference_diffusion_provenance.csv", "Diffusion reference provenance: 0.184482 (1-10 ps fig4c external source curve) vs formal 0.189463 +/- 0.029100 (corrected 192-atom NVT 2.5 ns, 25x100ps blocks, 10-90 ps fit).",
             "results/paper_results_audit/reference_diffusion_provenance.csv")
# supercell reference JSON subset
if sup.exists():
    (OUT / "supercell_reference_provenance.json").write_text(json.dumps({
        "reference": sup_data.get("reference", {}),
        "reference_D_mean_A2_per_ps": D_SUPER_REF,
        "reference_D_std_A2_per_ps": D_SUPER_REF_STD,
        "source": "ROUND10_WATER_SUPER_500PS_ANALYSIS.json reference oxygen_msd.blocks",
        "note": "512 O atoms (1536 atoms total) 500 ps Reference MD; 5x100ps blocks fit 10-90 ps; use size-matched 0.225908 for supercell comparisons, not 192-atom 0.189463."
    }, indent=2) + "\n")
    add_file("supercell_reference_provenance.json", "1536-atom Water supercell reference block-D provenance (0.225908 +/- 0.016383 A^2/ps) and reference summary metrics.",
             "ROUND10_WATER_SUPER_500PS_ANALYSIS.json reference")

# ---------------------------------------------------------------------------
# DATA_DICTIONARY.md and MANIFEST.json
# ---------------------------------------------------------------------------
dictionary = """# Round-11 plot-data dictionary

Root: `results/round11/plot_data/`.  Generated by `code/round11_build_plot_data.py`
(and `code/rebuild_round11_plot_data.sh`).  All files are rebuilt from existing
formal JSON analyses and structured summaries; no trajectory metric is
interpolated or fabricated. Running/unavailable entries are marked in
`MANIFEST.json` and by empty numeric fields/status columns in summary CSVs.

## Water simulation tables

- `water_runs_summary.csv`: one row per formal Water trajectory/regime (seed,
  model A/B/C and new D/E when available, VAL frame, regime, protocol,
  checkpoint, T, KE partition, RDF RMSE, diffusion fits/block-D, VDOS
  definition/scalars, topology events, COM diagnostics, status).
- `water_msd_fits.csv`: O-atom 3D MSD linear fit intervals, slopes, D=slope/6,
  R2 per run from `analysis_v2.oxygen_msd.fits`.
- `water_block_D_values.csv`: per-100ps temporal-block D values; these are
  within-trajectory temporal blocks and are NOT independent training repeats.
- `water_ke_blocks.csv`: per-block temperature and molecular KE decomposition
  (translation/rotation/internal/total) from `analysis_v2.blocks`.
- `water_msd_arrays.npz`: O and COM MSD curves per run, exact frame decimation
  (0.1 ps for <=500 ps regimes, 0.5 ps for 2.5 ns regimes; the sampling
  interval is stored per key as `<run>__sampling_interval_ps`). Full precision
  arrays remain in each run's `analysis_v2.json`.
- `water_temperature_series.npz`: temperature series per run with the same
  exact decimation (no interpolation; full series in `analysis_v2.json`).
- `water_rdf_curves.csv`: production RDF g(r) arrays for O-O, O-H, H-H.
- `water_vdos_spectra.csv`: raw and area-normalized VDOS (only where
  `analysis_v2.vdos` exists; missing spectra are not substituted).
- `water_vdos_windows.csv`: per-100ps-window VDOS overlaps vs source MD/TC and
  VACF integrals, including pre-event flag relative to first sustained event;
  includes full-production overlap rows where stored, with definition/source
  columns. Never mix the full-production and windowed estimators as one column.
- `water_events_summary.csv` and `water_topology_series.csv`: topology event
  summary and exchange-count time series (stride 20 frames = 0.1 ps; assigned
  O-H >1.3 A + nearest alternative O <1.3 A; sustained requires two consecutive
  samples >0; first time is first sample t[i-1]).
- `water_com_diagnostics.csv`: COM kinetic energy/speed/momentum diagnostics.

## Diffusion references

- `reference_diffusion_provenance.csv`: formal 192-atom long-run block-D
  `0.189463 +/- 0.029100 A^2/ps` (corrected NVT CSVR 2.5 ns, 25x100 ps blocks,
  3D O MSD fit 10-90 ps, D=slope/6) versus external source-MD Figure-4
  short-time value `0.184482 A^2/ps` (1-10 ps fit), kept separate.
- `supercell_reference_provenance.json`: size-matched 1536-atom 500 ps
  Reference MD block-D `0.225908 +/- 0.016383 A^2/ps` (5x100 ps blocks,
  10-90 ps fit); supercell model errors use this value, not 0.189463.
- `water_runs_summary.csv` diffusion error columns use absolute error
  `abs(D_model - 0.189463)` and signed error `D_model - 0.189463` separately.

## Multi-scale / spectral / mechanism / efficiency

- `supercell_summary.csv`: Water 1536-atom supercell model/reference summaries,
  RDF, KE, block D vs 1536 reference, events, COM VACF; includes Round-10
  state-0 500 ps and frame-250 ps fixed_B analysis.
- `spectral_replication_audit.json` and `spectral_replication_flat.csv`: exact
  replication mode counts, shared/new modes, non-mapped cancellation, S2 vs S3
  tiling ratios, FP32/FP64 full-model tiled consistency.
- `collective_correlations.csv`: F(k,tau), longitudinal CL and transverse CT
  curves per dataset/shell/lag with window_std and block_std (temporal
  dispersion; not independent-seed errors).
- `collective_shells.csv`: physical wavenumber shell metadata and multiplicities.
- `collective_static_spectrum_summary.csv` and `collective_coarse_spectra.npz`:
  static structure/background and coarse spectrum summaries.
- `mechanism_single_step.csv`, `mechanism_per_k.csv`: frozen B/C/D/E
  single-step interventions and per-k phase/coefficient changes.
- `mechanism_short_rollouts.csv`: 20 ps frozen intervention short rollouts when
  complete.
- `endpoint_metrics.csv`: endpoint prediction errors for official and DSRT
  checkpoints.
- `efficiency_models.csv`: model-only single-forward latency/params/modes/
  peak memory under recorded shared-GPU conditions; timings are latency
  observations, not exclusive-hardware peaks.
- `efficiency_propagation.csv`, `neighbor_list_timing.csv`: end-to-end
  propagation and neighbor-list timings when available.
- `official_comparison.csv`: official native-protocol vs completed matched-protocol
  rows and DSRT common-window rows; native historical protocol is kept separate.
- `matched_unified_comparison.csv`: unified 500 ps table across Official native/
  matched and all completed DSRT 500 ps rows (including nested third-seed B/C
  first-500 ps window and D/E mechanism rollouts).
- `de_*`, `three_seed_*`: post-snapshot trained D/E factorial and three-seed
  paired comparison tables copied from their canonical result directories.

## Inherited audited Quartz/reference assets

`inherited_audit/` copies pre-Round-11 audited plot data for Quartz 15 ns and
Water reference MD/VDOS/RDF; see `MANIFEST.json`. Quartz 15 ns full-production
RDF and first-1ns-block RDF remain separate columns. Quartz 15 ns PE is
unavailable and is not substituted from 1 ns runs.
"""
(OUT / "DATA_DICTIONARY.md").write_text(dictionary)
add_file("DATA_DICTIONARY.md", "Field definitions, estimator semantics, decimation/normalization rules, reference provenance and caveats.", "generated")
manifest = {
    "round": "Round 11",
    "generated_by": "code/round11_build_plot_data.py",
    "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
    "protocol_version": "round6-com-v1",
    "diffusion_reference_formal_192_A2_per_ps": {"mean": D_REF, "std": D_REF_STD},
    "diffusion_reference_external_short_A2_per_ps": D_SOURCE_SHORT,
    "supercell_reference_1536_A2_per_ps": {"mean": D_SUPER_REF, "std": D_SUPER_REF_STD},
    "files": FILES,
    "missing_or_running_noted_in": ["water_runs_summary.csv status column", "official_comparison.csv status column", "supercell_summary.csv status column", "endpoint_metrics.csv status column"],
}
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("wrote", OUT, "files", len(FILES))
