"""Audit the eight formal Water B protocol JSONs and frame counts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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
}
V1 = {
    "v1_val0_s42": "results/long_6A_mass_val0_2p5ns",
    "v1_val300_s42": "results/water_v1_formal/val300_seed42",
    "v1_val600_s43": "results/long_6A_mass_val600_2p5ns",
    "v1_val900_s42": "results/water_v1_formal/val900_seed42",
}


def frame_count(directory):
    for name in ("analysis_v2.json", "analysis_v2_normal.json"):
        path = directory / name
        if path.exists():
            d = json.load(open(path))
            return d.get("n_frames")
    path = directory / "events.json"
    if path.exists():
        d = json.load(open(path))
        return int(round(d["duration_ps"] * 1000 / 5.0)) + 1
    return None


def row(label, directory):
    d = ROOT / directory
    p = json.load(open(d / "trajectory.protocol.json"))
    frames = frame_count(d)
    return {
        "label": label,
        "directory": directory,
        "frames": frames,
        "duration_ps": (frames - 1) * p["timestep_fs"] / 1000.0 if frames else None,
        "steps": p.get("steps"),
        "timestep_fs": p.get("timestep_fs"),
        "seed": p.get("seed"),
        "initial_frame": p.get("initial_frame"),
        "init_velocities": p.get("init_velocities"),
        "initial_temperature_K": p.get("initial_temperature_K"),
        "zero_momentum": p.get("zero_momentum"),
        "extra_dof": p.get("extra_dof"),
        "checkpoint": p.get("checkpoint"),
        "device": p.get("device_name"),
    }


def main():
    rows = [row(k, v) for k, v in TRACES.items()]
    v1 = [row(k, v) for k, v in V1.items()]
    out = {"formal_B": rows, "matched_v1": v1,
           "equilibration_frames_used": 4000,
           "equilibration_ps": 20.0}
    (ROOT / "WATER_PROTOCOL_AUDIT_V3.json").write_text(
        json.dumps(out, indent=2) + "\n")
    lines = ["# WATER_PROTOCOL_AUDIT_V3", "",
             "Read directly from each `trajectory.protocol.json` and the "
             "actual frame count. Equilibration cut in the Round-5 analysis "
             "is 4,000 frames = 20 ps.", "",
             "| trace | frames | actual ps | steps | dt | seed | init frame | "
             "init velocities | T0 (K) | zero momentum | extra DOF |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|"]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['frames']} | {r['duration_ps']:.1f} | "
            f"{r['steps']} | {r['timestep_fs']} | {r['seed']} | "
            f"{r['initial_frame']} | {r['init_velocities']} | "
            f"{r['initial_temperature_K']:.2f} | {r['zero_momentum']} | "
            f"{r['extra_dof']} |")
    lines += ["", "## Matched v1", "",
              "| trace | frames | actual ps | seed | init frame | "
              "init velocities | T0 (K) | zero momentum |",
              "|---|---:|---:|---:|---:|---|---:|---|"]
    for r in v1:
        lines.append(
            f"| {r['label']} | {r['frames']} | {r['duration_ps']:.1f} | "
            f"{r['seed']} | {r['initial_frame']} | {r['init_velocities']} | "
            f"{r['initial_temperature_K']:.2f} | {r['zero_momentum']} |")
    (ROOT / "WATER_PROTOCOL_AUDIT_V3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
