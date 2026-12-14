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
        if name.startswith("nve_"):
            continue
        data[name] = {"kind": "neural-rerun",
                      "thermo": summary(parse_thermo(path))}
    for name, path in [("reference_water_nve_50ps", REF / "out.water.ref_short"),
                       ("reference_quartz_pppm_20ps", REF / "out.quartz.short")]:
        data[name] = {"kind": "reference-short",
                      "thermo": summary(parse_thermo(path))}
    (ROOT / "ENERGY_ANALYSIS_V2.json").write_text(
        json.dumps(data, indent=2) + "\n")

    lines = ["# ENERGY_ANALYSIS_V2", "",
             "Potential energies from LAMMPS reruns of sampled neural frames "
             "with the reference potentials. Production statistics use the "
             "last 80% of frames. NVT energy **distributions** are not NVE "
             "energy conservation.", "",
             "| run | kind | PE mean (eV) | PE std (eV) | KE mean (eV) | "
             "Etot mean (eV) | T mean (K) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, d in data.items():
        t = d["thermo"]
        if not t:
            continue
        # LAMMPS real units report kcal/mol; convert Water to eV.
        factor = 1.0 / 23.060548 if "water" in name else 1.0
        for key in ("PotEng", "KinEng", "TotEng"):
            for stat in ("mean", "std", "min", "max"):
                t[key][stat] *= factor
        lines.append(
            f"| {name} | {d['kind']} | {t['PotEng']['mean']:.3f} | "
            f"{t['PotEng']['std']:.3f} | {t['KinEng']['mean']:.3f} | "
            f"{t['TotEng']['mean']:.3f} | {t['Temp']['mean']:.2f} |")
    (ROOT / "ENERGY_ANALYSIS_V2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
