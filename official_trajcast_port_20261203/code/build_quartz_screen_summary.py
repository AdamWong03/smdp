"""Merge corrected Quartz stability metrics with endpoint/screen RDF and T."""

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect(pattern):
    rows = {}
    for path in sorted(glob.glob(str(ROOT / pattern))):
        match = re.search(r"val(\d+)_1ns", path)
        if not match:
            continue
        state = int(match.group(1))
        d = json.load(open(path))
        analysis = Path(path).parent / "analysis.json"
        rdf = {}
        if analysis.exists():
            a = json.load(open(analysis))
            blocks = a.get("blocks") or []
            rdf = blocks[0].get("rdf_rmse", {}) if blocks else {}
        rows[state] = {
            "temperature_K": d["temperature_K"]["mean"],
            "rdf_Si_O": rdf.get("Si-O"),
            "rdf_O_O": rdf.get("O-O"),
            "rotation_deg": d["max_tetrahedral_rotation_deg"],
            "S_Si": d["min_structure_factor_Si"],
            "internal_msd_A2": d["internal_msd"]["msd_end_A2"],
            "com_velocity_A_per_fs": d["max_com_velocity_A_per_fs"],
        }
    return rows


def main():
    families = {}
    for tag in ("A", "B", "C"):
        families[f"original {tag}"] = collect(
            f"results/quartz_v2_{tag}_val*_1ns/stability_v2.json")
    for tag in ("A", "B", "C"):
        families[f"independent {tag}"] = collect(
            f"results/quartz_independent_{tag}_val*_1ns/stability_v2.json")

    lines = ["# Quartz 1 ns screen summary (corrected)", "",
             "T and RDF are from `analysis.json`; rotation/S/MSD/COM from "
             "`stability_v2.json`. RDF RMSE is Si–O / O–O against the "
             "official snapshot RDF.", "",
             "| model | VAL | T (K) | RDF Si–O/O–O | rotation | S_Si | "
             "internal MSD (Å²) | COM velocity (Å/fs) |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    for name, rows in families.items():
        for state, r in sorted(rows.items()):
            lines.append(
                f"| {name} | {state} | {r['temperature_K']:.2f} | "
                f"{r['rdf_Si_O']:.3f}/{r['rdf_O_O']:.3f} | "
                f"{r['rotation_deg']:.1f}° | {r['S_Si']:.3f} | "
                f"{r['internal_msd_A2']:.3f} | "
                f"{r['com_velocity_A_per_fs']:.1e} |")
    (ROOT / "QUARTZ_SCREEN_SUMMARY.md").write_text("\n".join(lines) + "\n")
    (ROOT / "QUARTZ_SCREEN_SUMMARY.json").write_text(
        json.dumps(families, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
