"""Assemble the formal 8-trace Water matrix and matched v1 controls.

Reads events.json, analysis_v2.json, vdos_windows.json and topology_v2.json
(where available) and writes a compact machine-readable summary plus a
Markdown table.  No trajectory data is re-read.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

B_TRACES = [
    ("B_val269_s42", 269, 42, "results/dsrt_c_v2_water_B/nvt_2p5ns_val0"),
    ("B_val0_s42_frame0", 0, 42,
     "results/water_B_formal/val0_seed42_frame0_2p5ns"),
    ("B_val0_s43", 0, 43, "results/water_B_formal/val0_seed43"),
    ("B_val300_s42", 300, 42, "results/water_B_formal/val300_seed42"),
    ("B_val300_s43", 300, 43, "results/water_B_formal/val300_seed43"),
    ("B_val600_s42", 600, 42, "results/water_B_formal/val600_seed42"),
    ("B_val600_s43", 600, 43, "results/dsrt_c_v2_water_B/nvt_2p5ns_val600"),
    ("B_val900_s42", 900, 42, "results/water_B_formal/val900_seed42"),
    ("B_val900_s43", 900, 43, "results/water_B_formal/val900_seed43"),
]

V1_TRACES = [
    ("v1_val0_s42", 0, 42,
     ["results/long_6A_mass_val0_2p5ns/trajectory.extxyz",
      "results/long_6A_mass_val0_2p5ns/continuation2.extxyz",
      "results/long_6A_mass_val0_2p5ns/continuation4.extxyz"]),
    ("v1_val300_s42", 300, 42,
     ["results/water_v1_formal/val300_seed42/trajectory.extxyz"]),
    ("v1_val600_s43", 600, 43,
     ["results/long_6A_mass_val600_2p5ns/trajectory.extxyz"]),
    ("v1_val900_s42", 900, 42,
     ["results/water_v1_formal/val900_seed42/trajectory.extxyz"]),
]


def load_json(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return None


def summarize(label, model, val, seed, directory):
    d = ROOT / directory
    out = {"label": label, "model": model, "val": val, "seed": seed,
           "directory": directory, "files_present": {}}

    ev = load_json(d / "events.json")
    an = load_json(d / "analysis_v2.json")
    vd = load_json(d / "vdos_windows.json")
    tp = load_json(d / "topology_v2.json")
    out["files_present"] = {
        "events": ev is not None, "analysis": an is not None,
        "vdos": vd is not None, "topology": tp is not None}

    if ev:
        out["duration_ps"] = ev["duration_ps"]
        out["first_sustained_exchange_ps"] = ev["first_sustained_exchange_ps"]
        out["max_assigned_OH_A"] = ev["max_assigned_OH_A"]
        out["final_exchange_count"] = ev["final_exchange_count"]
        out["event_temperature_K"] = ev["temperature_K"]
    if tp:
        out["refined_first_exchange"] = tp["refined_first_exchange"]
        out["max_abnormal_molecule_fraction"] = tp["max_abnormal_molecule_fraction"]
        out["max_broken_bonds"] = tp["max_broken_bonds"]
        out["n_transfer_events"] = tp["n_transfer_events"]
        out["transfer_events_head"] = tp["transfer_events"][:20]
    elif ev and ev["max_assigned_OH_A"] < 1.3:
        out["max_abnormal_molecule_fraction"] = 0.0
        out["max_broken_bonds"] = 0
        out["n_transfer_events"] = 0
    if an:
        out["duration_ps"] = max(out.get("duration_ps", 0.0), an["duration_ps"])
        out["temperature_K"] = {k: an["temperature_K"][k] for k in
                                ("production_mean", "production_std",
                                 "production_min", "production_max")}
        out["kinetic_partition_eV"] = an["kinetic_partition_eV"]
        out["geometry"] = an["geometry"]
        out["rdf_rmse"] = an["rdf"]["rmse"]
        out["oxygen_D_fits"] = an["oxygen_msd"]["fits"]
        out["oxygen_D_blocks"] = {k: an["oxygen_msd"]["blocks"][k] for k in
                                  ("block_ps", "fit_start_ps", "fit_stop_ps",
                                   "n_blocks", "D_mean_A2_per_ps",
                                   "D_std_A2_per_ps")}
        out["com_D_blocks"] = {k: an["com_msd"]["blocks"][k] for k in
                               ("D_mean_A2_per_ps", "D_std_A2_per_ps")}
        out["vdos_overlap_from_analysis"] = None
    if vd:
        out["vdos_overlap_H_vs_MD"] = vd["vdos_H_vs_md_summary"]
        out["vdos_overlap_O_vs_MD"] = vd["vdos_O_vs_md_summary"]
        out["vdos_overlap_H_vs_TC"] = vd["vdos_H_vs_tc_summary"]
        out["vdos_overlap_O_vs_TC"] = vd["vdos_O_vs_tc_summary"]
        out["vacf_integral_fs"] = vd["vacf_integral_fs_summary"]
    if not vd:
        summary_path = ROOT / "WATER_VDOS_SUMMARY.json"
        if summary_path.exists():
            summary = json.load(open(summary_path)).get(label)
            if summary:
                out["vdos_overlap_H_vs_MD"] = {"mean": summary["H"]["vs_md_mean"]}
                out["vdos_overlap_O_vs_MD"] = {"mean": summary["O"]["vs_md_mean"]}
    return out


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def main():
    traces = []
    for label, val, seed, directory in B_TRACES:
        traces.append(summarize(label, "B", val, seed, directory))
    for label, val, seed, files in V1_TRACES:
        directory = str(Path(files[0]).parent)
        traces.append(summarize(label, "v1", val, seed, directory))

    matched = [t for t in traces if t["model"] == "B"
               and "val269" not in t["label"]]
    exposed = sum(t.get("duration_ps", 0.0) for t in matched)
    extra_exposed = sum(t.get("duration_ps", 0.0) for t in traces
                        if t["model"] == "B" and "val269" in t["label"])
    b_with_event = [t for t in matched
                    if t.get("first_sustained_exchange_ps")]
    v1_with_event = [t for t in traces
                     if t["model"] == "v1" and t.get("first_sustained_exchange_ps")]
    summary = {
        "b_total_exposure_ps": exposed,
        "b_n_traces": len(matched),
        "b_matched_exposure_ps": exposed,
        "b_extra_val269_exposure_ps": extra_exposed,
        "b_traces_with_event": len(b_with_event),
        "b_first_event_times_ps": [t.get("first_sustained_exchange_ps")
                                   for t in matched],
        "b_event_rate_per_ns": (len(b_with_event) /
                                (exposed / 1000.0)) if exposed else None,
        "v1_n_traces": sum(1 for t in traces if t["model"] == "v1"),
        "v1_traces_with_event": len(v1_with_event),
        "v1_first_event_times_ps": [t.get("first_sustained_exchange_ps")
                                    for t in traces if t["model"] == "v1"],
    }

    payload = {"summary": summary, "traces": traces}
    (ROOT / "WATER_FORMAL_MATRIX.json").write_text(
        json.dumps(payload, indent=2) + "\n")

    lines = []
    lines.append("# Water formal 8-trace matrix\n")
    lines.append("Frozen Water B checkpoint, 5 fs / 50 fs CSVR, 2.5 ns per trace. "
                 "Matched v1 controls use the same states and seeds where available.\n")
    lines.append("| trace | model | VAL | seed | duration (ps) | first sustained "
                 "exchange (ps) | max broken O–H | max abnormal mol. frac. | "
                 "T mean±std (K) | D block (Å²/ps) | RDF RMSE O–O/O–H/H–H | "
                 "VDOS overlap H/O vs MD |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
    for t in traces:
        T = t.get("temperature_K")
        Tstr = f"{fmt(T['production_mean'],2)}±{fmt(T['production_std'],2)}" if T else "—"
        D = t.get("oxygen_D_blocks")
        Dstr = f"{fmt(D['D_mean_A2_per_ps'])}±{fmt(D['D_std_A2_per_ps'])}" if D else "—"
        r = t.get("rdf_rmse")
        rstr = "/".join(fmt(r[k]) for k in ("O-O", "O-H", "H-H")) if r else "—"
        h = t.get("vdos_overlap_H_vs_MD")
        o = t.get("vdos_overlap_O_vs_MD")
        vstr = f"{fmt(h['mean'],4)}/{fmt(o['mean'],4)}" if h and o else "—"
        lines.append(
            f"| {t['label']} | {t['model']} | {t['val']} | {t['seed']} | "
            f"{fmt(t.get('duration_ps'),1)} | "
            f"{fmt(t.get('first_sustained_exchange_ps'),3)} | "
            f"{t.get('max_broken_bonds','—')} | "
            f"{fmt(t.get('max_abnormal_molecule_fraction'),4)} | "
            f"{Tstr} | {Dstr} | {rstr} | {vstr} |")
    lines.append("")
    lines.append(f"B cumulative exposure: {exposed/1000:.2f} ns over "
                 f"{summary['b_n_traces']} traces; "
                 f"{summary['b_traces_with_event']} trace(s) with a sustained "
                 f"O–H topology event; event rate "
                 f"{summary['b_event_rate_per_ns']:.3f} ns⁻¹.")
    if b_with_event:
        lines.append("")
        lines.append("Events: " + "; ".join(
            f"{t['label']} at {t['first_sustained_exchange_ps']:.3f} ps"
            for t in b_with_event) + ".")
    (ROOT / "WATER_FORMAL_MATRIX.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
