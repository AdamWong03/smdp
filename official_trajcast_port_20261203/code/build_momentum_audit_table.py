"""Build the stage-by-stage momentum audit table."""

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for path in sorted(glob.glob(str(ROOT / "results/round6_momentum_audit/*.json"))):
        d = json.load(open(path))
        name = Path(path).stem
        rows.append((name, d))
    lines = ["# MOMENTUM_AUDIT_V2", "",
             "Stage-by-stage mass-weighted total linear momentum `P` for the "
             "six Quartz checkpoints on VAL300. `inject` is an added COM speed "
             "(Å/fs) along x; 200 NVE/NVT steps at 30 fs.", "",
             "| run | ensemble | inject | P input | P proposal | P final | "
             "P decoded | P thermostat | P written | P drift final | T final (K) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in rows:
        s = d["stages"]
        def f(x):
            return "—" if x is None else f"{x:.3e}"
        lines.append(
            f"| {name} | {d['ensemble']} | {d['inject_com_A_per_fs']:.0e} | "
            f"{f(s['input'])} | {f(s['proposal'])} | {f(s['final'])} | "
            f"{f(s['decoded'])} | {f(s['thermostat'])} | {f(s['written'])} | "
            f"{f(d['drift_final_P'])} | {d['drift_series'][-1]['T_reported']:.2f} |")
    lines += ["", "## Centering precision (NVT, zero injection)", "",
              "| checkpoint | P input | center residual float32 | center residual "
              "float64 | max center difference | dtype |",
              "|---|---:|---:|---:|---:|---|"]
    for name, d in rows:
        if d["ensemble"] == "nvt" and d["inject_com_A_per_fs"] == 0.0:
            c = d["centering"]
            lines.append(
                f"| {name} | {c['input_P']:.3e} | "
                f"{c['center_residual_P_float32']:.3e} | "
                f"{c['center_residual_P_float64']:.3e} | "
                f"{c['center_difference_max']:.3e} | {c['dtype']} |")
    (ROOT / "MOMENTUM_AUDIT_V2.md").write_text("\n".join(lines) + "\n")
    (ROOT / "MOMENTUM_AUDIT_V2.json").write_text(
        json.dumps({name: d for name, d in rows}, indent=2) + "\n")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
