"""Build the corrected Quartz 1 ns / 15 ns stability tables."""

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(pattern, value_re):
    rows = {}
    for path in sorted(glob.glob(str(ROOT / pattern))):
        match = re.search(value_re, path)
        if not match:
            continue
        rows[int(match.group(1))] = json.load(open(path))
    return rows


def analysis_for(stability_path):
    p = Path(stability_path).parent / "analysis.json"
    if p.exists():
        d = json.load(open(p))
        blocks = d.get("blocks") or []
        rdf = blocks[0].get("rdf_rmse", {}) if blocks else {}
        return rdf
    return {}


def main():
    screens = {}
    for tag in ("A", "B", "C"):
        screens[f"original {tag}"] = load(
            f"results/quartz_v2_{tag}_val*_1ns/stability_v2.json", r"val(\d+)_1ns")
    for tag in ("A", "B", "C"):
        screens[f"independent {tag}"] = load(
            f"results/quartz_independent_{tag}_val*_1ns/stability_v2.json",
            r"val(\d+)_1ns")

    lines = ["# QUARTZ_STABILITY_V2", "",
             "Corrected audit (`code/analyze_quartz_stability_v2.py`): "
             "MIC tetrahedral rotation, COM-subtracted internal MSD, and the "
             "structure factor on strong allowed reflections with the correct "
             "reciprocal vectors.", "",
             "## 1 ns, eight VAL states", "",
             "| model | stable | rotation range | S_Si range | internal MSD "
             "range (Å²) | max COM velocity (Å/fs) |",
             "|---|---:|---|---|---|---:|"]
    payload = {}
    for name, rows in screens.items():
        if not rows:
            continue
        rots = [d["max_tetrahedral_rotation_deg"] for d in rows.values()]
        ss = [d["min_structure_factor_Si"] for d in rows.values()]
        msd = [d["internal_msd"]["msd_end_A2"] for d in rows.values()]
        comv = [d["max_com_velocity_A_per_fs"] for d in rows.values()]
        npass = sum(1 for d in rows.values()
                    if d["max_tetrahedral_rotation_deg"] < 30
                    and d["min_structure_factor_Si"] > 0.2
                    and d["min_neighbor_persistence"] > 0.99)
        lines.append(
            f"| {name} | {npass}/{len(rows)} | {min(rots):.1f}–{max(rots):.1f}° | "
            f"{min(ss):.3f}–{max(ss):.3f} | {min(msd):.3f}–{max(msd):.3f} | "
            f"{max(comv):.1e} |")
        payload[name] = {
            "n": len(rows), "stable": npass,
            "rotation_max_deg": max(rots), "S_min": min(ss),
            "internal_msd_end_max": max(msd),
            "com_velocity_max": max(comv),
            "states": {str(k): v for k, v in rows.items()},
        }

    lines += ["", "## 15 ns", "",
              "| run | T (K) | rotation | S_Si | internal MSD end (Å²) | "
              "max COM velocity (Å/fs) |",
              "|---|---:|---|---|---:|---:|"]
    for pattern, label_re in [
            ("results/quartz_v2_B_val*_15ns/stability_v2.json", r"val(\d+)"),
            ("results/quartz_v2_C_val*_15ns/stability_v2.json", r"val(\d+)"),
            ("results/quartz_independent_B_val*_15ns/stability_v2.json", r"val(\d+)")]:
        for path in sorted(glob.glob(str(ROOT / pattern))):
            match = re.search(label_re, path)
            if not match:
                continue
            d = json.load(open(path))
            name = Path(path).parent.name.replace("quartz_", "")
            lines.append(
                f"| {name} | {d['temperature_K']['mean']:.2f} | "
                f"{d['max_tetrahedral_rotation_deg']:.1f}° | "
                f"{d['min_structure_factor_Si']:.3f} | "
                f"{d['internal_msd']['msd_end_A2']:.3f} | "
                f"{d['max_com_velocity_A_per_fs']:.1e} |")
            payload.setdefault("long", {})[name] = d

    lines += ["", "Interpretation: the corrected metrics show no structural "
              "collapse in any 1 ns screen. The earlier A/B/C stability "
              "difference was an artifact of the two analysis bugs documented "
              "in `QUARTZ_ANALYSIS_CORRECTION_V2.md`. Raw absolute-position "
              "MSD and raw tetrahedral rotation are invalid in the presence "
              "of a COM drift; internal metrics are the structural criterion, "
              "and COM drift is reported separately as a momentum-conservation "
              "defect."]
    (ROOT / "QUARTZ_STABILITY_V2.md").write_text("\n".join(lines) + "\n")
    (ROOT / "QUARTZ_STABILITY_V2.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
