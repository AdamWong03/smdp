"""Corrected-protocol Quartz 1 ns table and original-protocol comparison."""

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_corrected(tag, state):
    d = ROOT / "results/round6_quartz_linear" / f"{tag}_val{state}_1ns"
    com = json.load(open(d / "com_coupling.json"))
    ana = json.load(open(d / "analysis.json"))
    stab = json.load(open(d / "stability_v2.json"))
    rdf = ana["blocks"][0]["rdf_rmse"] if ana.get("blocks") else {}
    last = com["windows"][-1]
    return {
        "tag": tag, "state": state, "protocol": "linear-removed",
        "T_total": com["summary"]["T_total_mean"],
        "T_internal": com["summary"]["T_internal_mean"],
        "K_com_mean": com["summary"]["K_com_mean"],
        "K_com_max": com["summary"]["K_com_max"],
        "rdf_Si_O": rdf.get("Si-O"), "rdf_O_O": rdf.get("O-O"),
        "rdf_Si_Si": rdf.get("Si-Si"),
        "rotation": stab["max_tetrahedral_rotation_deg"],
        "S_Si": stab["min_structure_factor_Si"],
        "internal_msd": stab["internal_msd"]["msd_end_A2"],
        "vdos_Si": last.get("vdos_overlap_vs_first", {}).get("Si"),
        "vdos_O": last.get("vdos_overlap_vs_first", {}).get("O"),
    }


def main():
    rows = []
    for tag in ("orig_A", "orig_B", "orig_C", "ind_A", "ind_B", "ind_C"):
        for state in (300, 600):
            rows.append(load_corrected(tag, state))
    screen = json.load(open(ROOT / "QUARTZ_SCREEN_SUMMARY.json"))
    comp = []
    for name, states in screen.items():
        for state in ("300", "600"):
            if state not in states:
                continue
            r = states[state]
            comp.append({
                "model": name, "state": int(state), "protocol": "original",
                "T": r["temperature_K"], "rdf_Si_O": r["rdf_Si_O"],
                "rdf_O_O": r["rdf_O_O"], "rotation": r["rotation_deg"],
                "S_Si": r["S_Si"], "internal_msd": r["internal_msd_A2"],
                "com_velocity": r["com_velocity_A_per_fs"],
            })
    lines = ["# ROUND6_QUARTZ_TABLE", "",
             "Matched 1 ns NVT, 30 fs, 75 fs CSVR, VAL300/600, seed 42, "
             "Gaussian 300 K initial velocities. Corrected protocol removes "
             "linear momentum every step. RDF is RMSE against the official "
             "snapshot RDF; VDOS is internal-velocity overlap with the first "
             "100 ps window.", "",
             "| model | state | T total | T internal | K_COM mean | RDF Si–O / "
             "O–O / Si–Si | rotation | S_Si | internal MSD | VDOS Si/O |",
             "|---|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for r in rows:
        lines.append(
            f"| {r['tag']} | {r['state']} | {r['T_total']:.2f} | "
            f"{r['T_internal']:.2f} | {r['K_com_mean']:.3f} | "
            f"{r['rdf_Si_O']:.3f}/{r['rdf_O_O']:.3f}/{r['rdf_Si_Si']:.3f} | "
            f"{r['rotation']:.1f}° | {r['S_Si']:.3f} | "
            f"{r['internal_msd']:.3f} | {r['vdos_Si']:.4f}/{r['vdos_O']:.4f} |")
    lines += ["", "## Original protocol (existing screens)", "",
              "| model | state | T | RDF Si–O/O–O | rotation | S_Si | "
              "internal MSD | COM velocity |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in comp:
        lines.append(
            f"| {r['model']} | {r['state']} | {r['T']:.2f} | "
            f"{r['rdf_Si_O']:.3f}/{r['rdf_O_O']:.3f} | "
            f"{r['rotation']:.1f}° | {r['S_Si']:.3f} | "
            f"{r['internal_msd']:.3f} | {r['com_velocity']:.1e} |")
    (ROOT / "ROUND6_QUARTZ_TABLE.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND6_QUARTZ_TABLE.json").write_text(
        json.dumps({"corrected": rows, "original": comp}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
