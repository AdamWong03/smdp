"""Summarize LAMMPS rerun / reference thermo energy distributions."""

import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference_md"


def parse_thermo(path):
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


def summary(rows, production=0.8):
    if not rows:
        return None
    start = int(len(rows) * (1 - production))
    rows = rows[start:]
    out = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows])
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std()),
                    "min": float(vals.min()), "max": float(vals.max())}
    out["n_frames"] = len(rows)
    return out


def main():
    data = {}
    for path in sorted(glob.glob(str(REF / "out.rerun.*"))):
        name = Path(path).name.replace("out.rerun.", "")
        data[name] = {"kind": "neural-rerun",
                      "thermo": summary(parse_thermo(path))}
    for name, path in [("reference_water_short", REF / "out.water.short2"),
                       ("reference_quartz_short", REF / "out.quartz.short")]:
        data[name] = {"kind": "reference-short",
                      "thermo": summary(parse_thermo(path))}
    (ROOT / "ENERGY_ANALYSIS_V2.json").write_text(
        json.dumps(data, indent=2) + "\n")

    lines = ["# ENERGY_ANALYSIS_V2", "",
             "Potential energies from LAMMPS reruns of sampled neural frames "
             "with the reference potentials. Production statistics use the "
             "last 80% of frames. NVT energy **distributions** are not NVE "
             "energy conservation.", "",
             "| run | kind | PE mean | PE std | KE mean | Etot mean | T mean |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, d in data.items():
        t = d["thermo"]
        if not t:
            continue
        lines.append(
            f"| {name} | {d['kind']} | {t['PotEng']['mean']:.3f} | "
            f"{t['PotEng']['std']:.3f} | {t['KinEng']['mean']:.3f} | "
            f"{t['TotEng']['mean']:.3f} | {t['Temp']['mean']:.2f} |")
    (ROOT / "ENERGY_ANALYSIS_V2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
