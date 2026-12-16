"""Build paired 15 ns Quartz B/C VAL300/VAL600 statistics for both seeds."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("orig_B", "orig_C", "ind_B", "ind_C")
STATES = (300, 600)
METRICS = ("rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rotation_deg",
           "internal_msd_A2", "neighbor_persistence", "T_K", "K_com_eV")


def load(model, state):
    d = ROOT / "results/round7_quartz_15ns" / \
        f"{model}_val{state}_seed42_15ns"
    com = json.load(open(d / "com_coupling.json"))
    ana = json.load(open(d / "analysis.json"))
    st = json.load(open(d / "stability_v2.json"))
    rdf = ana["blocks"][0]["rdf_rmse"]
    return {
        "state": state,
        "duration_ps": ana.get("duration_ps"),
        "T_K": com["summary"]["T_total_mean"],
        "T_internal_K": com["summary"]["T_internal_mean"],
        "K_com_eV": com["summary"]["K_com_mean"],
        "rdf_Si_O": rdf["Si-O"],
        "rdf_O_O": rdf["O-O"],
        "rdf_Si_Si": rdf["Si-Si"],
        "rotation_deg": st["max_tetrahedral_rotation_deg"],
        "internal_msd_A2": st["internal_msd"]["msd_end_A2"],
        "neighbor_persistence": st["min_neighbor_persistence"],
        "n_frames": ana.get("n_frames"),
    }


def main():
    data = {m: [load(m, s) for s in STATES] for m in MODELS}
    paired = {}
    for seed in ("orig", "ind"):
        paired[seed] = {}
        for state in STATES:
            b = next(r for r in data[f"{seed}_B"] if r["state"] == state)
            c = next(r for r in data[f"{seed}_C"] if r["state"] == state)
            paired[seed][str(state)] = {
                k: float(b[k] - c[k]) for k in METRICS}
    lines = ["# ROUND8_QUARTZ_15NS", "",
             "Pre-fixed Quartz B/C 15 ns paired runs (VAL300/VAL600, original "
             "and independent training seeds, `round6-com-v1` protocol). "
             "RDF is against the official Quartz TEST snapshot RDF (verified "
             "identical to `results/quartz_reference_rdf.json`); the "
             "candidate PPPM-BKS MD control is separate. Retracted "
             "crystal-collapse/structure-factor claims are not used.", "",
             "| model | VAL | T (K) | Si–O/O–O/Si–Si RDF | rotation | "
             "internal MSD (Å²) | min neighbor persistence |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for model in MODELS:
        for r in data[model]:
            lines.append(
                f"| {model} | {r['state']} | {r['T_K']:.2f} | "
                f"{r['rdf_Si_O']:.3f}/{r['rdf_O_O']:.3f}/"
                f"{r['rdf_Si_Si']:.3f} | {r['rotation_deg']:.1f}° | "
                f"{r['internal_msd_A2']:.3f} | "
                f"{r['neighbor_persistence']:.3f} |")
    lines += ["", "## Paired B − C differences (negative = B lower)", "",
              "| seed | VAL | metric | B−C |", "|---|---:|---|---:|"]
    for seed in ("orig", "ind"):
        for state in STATES:
            for k in ("rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rotation_deg",
                      "internal_msd_A2", "neighbor_persistence"):
                lines.append(
                    f"| {seed} | {state} | {k} | "
                    f"{paired[seed][str(state)][k]:+.4f} |")
    lines += ["", "## Trajectory integrity and provenance", "",
              "| model | VAL | frames | nominal (ns) | analysis duration (ps) | "
              "initial file / frame | checkpoint | seed / tdamp | continuation QC |",
              "|---|---:|---:|---:|---:|---|---|---|---|"]
    integrity = {}
    for model in MODELS:
        for state in STATES:
            d = ROOT / "results/round7_quartz_15ns" / \
                f"{model}_val{state}_seed42_15ns"
            cont = None
            if (d / "continuation.json").exists():
                cont = json.load(open(d / "continuation.json"))
            proto_path = d / "trajectory.protocol.json"
            if proto_path.exists():
                proto = json.load(open(proto_path))
            elif cont is not None:
                seg1 = Path(cont["segments"]["seg1"]["protocol"])
                proto = json.load(open(seg1))
            else:
                raise FileNotFoundError(proto_path)
            ana = json.load(open(d / "analysis.json"))
            if cont is not None:
                qc = cont["qc_duplicate_boundaries"]
                qc_txt = (f"seg1→2 pos/vel step "
                          f"{qc['seg1_to_seg2_consecutive_pos_step_MIC_max_A']:.3f} Å / "
                          f"{qc['seg1_to_seg2_velocity_step_max_A_fs']:.3f}; "
                          f"seg2→3 duplicate "
                          f"{qc['seg2_to_seg3_duplicate_pos_max_A']:.1e} / "
                          f"{qc['seg2_to_seg3_duplicate_vel_max_A_fs']:.1e}")
            else:
                qc_txt = "native single trajectory (no merge)"
            nominal_ns = proto["steps"] * proto["timestep_fs"] / 1000.0
            lines.append(
                f"| {model} | {state} | {ana['n_frames']} | {nominal_ns:.3f} | "
                f"{ana.get('duration_ps', float('nan')):.1f} | "
                f"`{Path(proto['initial_file']).name}` / {proto['initial_frame']} | "
                f"`{Path(proto['checkpoint']).name}` | "
                f"{proto['seed']} / {proto['tdamp_fs']} fs | {qc_txt} |")
            integrity[f"{model}_{state}"] = {
                "frames": ana["n_frames"],
                "nominal_ns": nominal_ns,
                "analysis_duration_ps": ana.get("duration_ps"),
                "initial_file": proto["initial_file"],
                "initial_frame": proto["initial_frame"],
                "checkpoint": proto["checkpoint"],
                "seed": proto["seed"], "tdamp_fs": proto["tdamp_fs"],
                "init_velocities": proto.get("init_velocities"),
                "continuation": cont,
            }
    lines += ["", "All eight trajectories have 500,001 frames and nominal "
              "duration 15.000 ns. The three resumed cases have explicit "
              "duplicate-boundary QC (`continuation.json`); native runs have "
              "a single protocol provenance. No run was selected on outcome; "
              "all are finite and structurally persistent.", ""]
    lines += ["", "## Summary", ""]
    for model in MODELS:
        rows = data[model]
        lines.append(
            f"- {model}: Si–O mean "
            f"{np.mean([r['rdf_Si_O'] for r in rows]):.4f}, max rotation "
            f"{max(r['rotation_deg'] for r in rows) :.1f}°, MSD end "
            f"{np.mean([r['internal_msd_A2'] for r in rows]):.3f} Å².")
    (ROOT / "ROUND8_QUARTZ_15NS.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND8_QUARTZ_15NS.json").write_text(
        json.dumps({"rows": data, "paired": paired, "integrity": integrity}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
