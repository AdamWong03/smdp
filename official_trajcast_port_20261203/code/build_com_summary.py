"""Summarize COM / internal-temperature coupling across existing runs."""

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for path in sorted(glob.glob(str(ROOT / "results/round6_com_existing/*.json"))):
        d = json.load(open(path))
        s = d["summary"]
        w0, w1 = d["windows"][0], d["windows"][-1]
        rdf_key = "Si-O" if d["system"] == "quartz" else "O-O"
        rows.append({
            "name": Path(path).stem,
            "system": d["system"],
            "duration_ps": d["duration_ps"],
            "T_total": s["T_total_mean"],
            "T_internal": s["T_internal_mean"],
            "K_com_mean": s["K_com_mean"],
            "K_com_max": s["K_com_max"],
            "K_com_fraction_max": s["K_com_fraction_max"],
            "com_speed_max": s["com_speed_max"],
            "rdf_peak_first": w0["rdf"][rdf_key]["peak_g"],
            "rdf_peak_last": w1["rdf"][rdf_key]["peak_g"],
            "rdf_rmse_last": w1["rdf"][rdf_key]["rmse_vs_first_window"],
            "vdos_last": w1.get("vdos_overlap_vs_first", {}),
        })
    lines = ["# COM_COUPLING_SUMMARY", "",
             "Existing original-protocol trajectories. `T_total` uses the "
             "official total-KE definition; `T_internal` subtracts K_COM. "
             "RDF peak is the first Si–O peak for Quartz and O–O peak for "
             "Water; `vdos_last` is the internal-velocity VDOS overlap with "
             "the first 100 ps window.", "",
             "| run | ps | T total | T internal | K_COM mean | K_COM max | "
             "K_COM frac max | V_COM max | RDF peak first→last | RDF RMSE | "
             "VDOS H/O |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in rows:
        v = r["vdos_last"]
        vstr = ("—" if (r["duration_ps"] > 2000 or not v)
                else "/".join(f"{v[k]:.3f}" for k in v))
        lines.append(
            f"| {r['name']} | {r['duration_ps']:.0f} | {r['T_total']:.1f} | "
            f"{r['T_internal']:.1f} | {r['K_com_mean']:.3f} | "
            f"{r['K_com_max']:.3f} | {r['K_com_fraction_max']:.2f} | "
            f"{r['com_speed_max']:.4f} | "
            f"{r['rdf_peak_first']:.1f}→{r['rdf_peak_last']:.1f} | "
            f"{r['rdf_rmse_last']:.3f} | {vstr} |")
    (ROOT / "COM_COUPLING_SUMMARY.md").write_text("\n".join(lines) + "\n")
    (ROOT / "COM_COUPLING_SUMMARY.json").write_text(
        json.dumps(rows, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
