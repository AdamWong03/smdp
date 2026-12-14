"""NVE total-energy drift from LAMMPS reruns of short neural NVE trajectories."""

import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference_md"


def parse(path):
    rows = []
    names = None
    for line in open(path):
        s = line.strip()
        if s.startswith("Step") and "PotEng" in s:
            names = s.split()
            continue
        if names and re.match(r"^-?\d+\s", s):
            vals = s.split()
            if len(vals) == len(names):
                rows.append({k: float(v) for k, v in zip(names, vals)})
    return rows


def main():
    out = {}
    lines = ["# NVE_ENERGY_DRIFT", "",
             "LAMMPS reruns of 10 ps neural NVE trajectories with the reference "
             "potentials. Drift is a linear fit of `Etot` versus physical time.", "",
             "| run | system | frames | T mean | Etot mean | Etot std | "
             "drift (eV/ps) | total drift (eV) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for path in sorted(glob.glob(str(REF / "out.rerun.nve_*"))):
        name = Path(path).name.replace("out.rerun.nve_", "")
        rows = parse(path)
        if not rows:
            continue
        system = "quartz" if name.startswith("quartz") else "water"
        dt_ps = 0.030 if system == "quartz" else 0.005
        step = np.array([r["Step"] for r in rows])
        t = step * dt_ps
        e = np.array([r["TotEng"] for r in rows])
        slope = float(np.polyfit(t, e, 1)[0])
        out[name] = {
            "system": system, "n_frames": len(rows),
            "T_mean": float(np.mean([r["Temp"] for r in rows])),
            "Etot_mean": float(e.mean()), "Etot_std": float(e.std()),
            "drift_eV_per_ps": slope,
            "total_drift_eV": float(e[-1] - e[0]),
            "PE_mean": float(np.mean([r["PotEng"] for r in rows])),
            "KE_mean": float(np.mean([r["KinEng"] for r in rows])),
        }
        r = out[name]
        lines.append(
            f"| {name} | {system} | {r['n_frames']} | {r['T_mean']:.2f} | "
            f"{r['Etot_mean']:.4f} | {r['Etot_std']:.4f} | "
            f"{r['drift_eV_per_ps']:+.5f} | {r['total_drift_eV']:+.5f} |")
    (ROOT / "NVE_ENERGY_DRIFT.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "NVE_ENERGY_DRIFT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
