"""Collect Water VDOS overlap from stored window or full-trajectory spectra."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from analyze_vdos_windows import normalize, overlap, source_vdos  # noqa: E402

SRC_MD = source_vdos("md")
SRC_TC = source_vdos("tc")

TRACES = {
    "B_val0_s42": "results/dsrt_c_v2_water_B/nvt_2p5ns_val0",
    "B_val0_s42_frame0": "results/water_B_formal/val0_seed42_frame0_2p5ns",
    "B_val0_s43": "results/water_B_formal/val0_seed43",
    "B_val300_s42": "results/water_B_formal/val300_seed42",
    "B_val300_s43": "results/water_B_formal/val300_seed43",
    "B_val600_s42": "results/water_B_formal/val600_seed42",
    "B_val600_s43": "results/dsrt_c_v2_water_B/nvt_2p5ns_val600",
    "B_val900_s42": "results/water_B_formal/val900_seed42",
    "B_val900_s43": "results/water_B_formal/val900_seed43",
    "v1_val0_s42": "results/long_6A_mass_val0_2p5ns",
    "v1_val300_s42": "results/water_v1_formal/val300_seed42",
    "v1_val600_s43": "results/long_6A_mass_val600_2p5ns",
    "v1_val900_s42": "results/water_v1_formal/val900_seed42",
    "r6_A_val0": "results/round6_water_linear/A_val0_500ps",
    "r6_A_val600": "results/round6_water_linear/A_val600_500ps",
    "r6_B_val0": "results/round6_water_linear/B_val0_500ps",
    "r6_B_val600": "results/round6_water_linear/B_val600_500ps",
    "r6_C_val0": "results/round6_water_linear/C_val0_500ps",
    "r6_C_val600": "results/round6_water_linear/C_val600_500ps",
}


def full_vdos(path):
    d = json.load(open(path))
    v = d.get("vdos")
    if not v:
        return None
    return {name: (np.asarray(v[name]["frequency_thz"]),
                   np.asarray(v[name]["intensity"])) for name in ("H", "O")}


def main():
    out = {}
    for label, directory in TRACES.items():
        d = ROOT / directory
        entry = {}
        windows = d / "vdos_windows.json"
        if windows.exists():
            w = json.load(open(windows))
            for name in ("H", "O"):
                entry[name] = {
                    "vs_md_mean": w[f"vdos_{name}_vs_md_summary"]["mean"],
                    "vs_md_std": w[f"vdos_{name}_vs_md_summary"]["std"],
                    "vs_tc_mean": w[f"vdos_{name}_vs_tc_summary"]["mean"],
                    "source": "windows",
                }
        else:
            v = full_vdos(d / "analysis_v2.json")
            if v is None:
                continue
            for name in ("H", "O"):
                freq, intensity = v[name]
                grid, ref = SRC_MD[name]
                freq_cm = freq * 33.356
                entry[name] = {
                    "vs_md_mean": overlap(grid, ref,
                                          np.interp(grid, freq_cm, intensity)),
                    "vs_tc_mean": overlap(grid, SRC_TC[name][1],
                                          np.interp(grid, freq_cm, intensity)),
                    "source": "full",
                }
        out[label] = entry
    (ROOT / "WATER_VDOS_SUMMARY.json").write_text(
        json.dumps(out, indent=2) + "\n")
    lines = ["# Water VDOS overlap", "",
             "Cosine-like overlap of normalized VDOS with the published source "
             "curves (`fig4b_vdos.csv`). Full-trajectory and 100 ps-window "
             "estimators are marked.", "",
             "| trace | H vs MD | O vs MD | H vs TC | O vs TC | source |",
             "|---|---:|---:|---:|---:|---|"]
    for label, entry in out.items():
        if "H" not in entry:
            continue
        lines.append(
            f"| {label} | {entry['H']['vs_md_mean']:.4f} | "
            f"{entry['O']['vs_md_mean']:.4f} | {entry['H']['vs_tc_mean']:.4f} | "
            f"{entry['O']['vs_tc_mean']:.4f} | {entry['H']['source']} |")
    (ROOT / "WATER_VDOS_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
