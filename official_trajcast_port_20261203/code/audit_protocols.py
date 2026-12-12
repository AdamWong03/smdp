"""Audit simulation protocol JSONs against frame counts and timestep units."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "water_B_100ps": "results/dsrt_c_v2_water_B/nvt_100ps/trajectory",
    "water_B_500ps_val0": "results/dsrt_c_v2_water_B/nvt_500ps_val0/trajectory",
    "water_B_500ps_val600": "results/dsrt_c_v2_water_B/nvt_500ps_val600/trajectory",
    "water_B_2p5ns_val0": "results/dsrt_c_v2_water_B/nvt_2p5ns_val0/trajectory",
    "water_B_2p5ns_val600": "results/dsrt_c_v2_water_B/nvt_2p5ns_val600/trajectory",
    "water_B0": "results/water_B_controls/B0/trajectory",
    "water_B1a": "results/water_B_controls/B1a/trajectory",
    "water_B1b": "results/water_B_controls/B1b/trajectory",
    "water_B2": "results/water_B_controls/B2/trajectory",
    "water_B3": "results/water_B_controls/B3/trajectory",
    "water_B0late": "results/water_B_controls/B0late/trajectory",
    "quartz_B_val300_15ns": "results/quartz_v2_B_val300_15ns/trajectory",
    "quartz_B_val600_15ns": "results/quartz_v2_B_val600_15ns/trajectory",
    "quartz_C_val300_15ns": "results/quartz_v2_C_val300_15ns/trajectory",
    "quartz_C_val600_15ns": "results/quartz_v2_C_val600_15ns/trajectory",
    "quartz_B_val0_1ns": "results/quartz_v2_B_val0_1ns/trajectory",
    "quartz_C_val0_1ns": "results/quartz_v2_C_val0_1ns/trajectory",
    "quartz_A_val150_1ns": "results/quartz_v2_A_val150_1ns/trajectory_1ns_combined",
}


def main():
    rows = []
    for name, stem in FILES.items():
        traj = ROOT / f"{stem}.extxyz"
        protocol = ROOT / f"{stem}.protocol.json"
        if not traj.is_file():
            rows.append({"name": name, "error": "missing trajectory"})
            continue
        if not protocol.is_file():
            rows.append({"name": name, "error": "missing protocol"})
            continue
        data = json.loads(protocol.read_text())
        count = int(subprocess.check_output(
            ["grep", "-c", "^Lattice", str(traj)], text=True).strip())
        dt = float(data.get("timestep_fs", 0.0))
        steps = count - 1
        actual_ps = steps * dt / 1000.0
        expected_ps = float(data.get("duration_ps", actual_ps))
        rows.append({
            "name": name,
            "frames": count,
            "steps": steps,
            "timestep_fs": dt,
            "tdamp_fs": data.get("tdamp_fs"),
            "protocol_duration_ps": expected_ps,
            "frame_duration_ps": actual_ps,
            "duration_error_ps": actual_ps - expected_ps,
            "seed": data.get("seed"),
            "zero_momentum": data.get("zero_momentum"),
            "ensemble": data.get("ensemble"),
        })
    out = ROOT / "results/protocol_audit_v2.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
