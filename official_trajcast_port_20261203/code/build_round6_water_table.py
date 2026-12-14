"""Water corrected-protocol table and original-protocol comparison."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_corrected(tag, state):
    d = ROOT / "results/round6_water_linear" / f"{tag}_val{state}_500ps"
    com = json.load(open(d / "com_coupling.json"))
    ana = json.load(open(d / "analysis_v2.json"))
    b = ana["oxygen_msd"]["blocks"]
    return {
        "tag": tag, "state": state, "protocol": "linear-removed",
        "T_total": com["summary"]["T_total_mean"],
        "T_internal": com["summary"]["T_internal_mean"],
        "K_com_mean": com["summary"]["K_com_mean"],
        "K_com_max": com["summary"]["K_com_max"],
        "rdf_O_O": ana["rdf"]["rmse"]["O-O"],
        "rdf_O_H": ana["rdf"]["rmse"]["O-H"],
        "rdf_H_H": ana["rdf"]["rmse"]["H-H"],
        "D_fits": [f["D_A2_per_ps"] for f in ana["oxygen_msd"]["fits"]],
        "D_block": b["D_mean_A2_per_ps"],
        "D_block_std": b["D_std_A2_per_ps"],
        "KE": ana["kinetic_partition_eV"],
        "vdos_H": com["windows"][-1]["vdos_overlap_vs_first"].get("H"),
        "vdos_O": com["windows"][-1]["vdos_overlap_vs_first"].get("O"),
    }


def main():
    rows = [load_corrected(t, s) for t in ("A", "B", "C") for s in (0, 600)]
    lines = ["# ROUND6_WATER_TABLE", "",
             "Matched 0.5 ns NVT, 5 fs, 50 fs CSVR, stored initial velocities, "
             "thermostat seed 42. Corrected protocol removes linear momentum "
             "every step; angular momentum every 100 steps.", "",
             "| model | state | T total | T internal | K_COM mean | RDF O–O / "
             "O–H / H–H | D 50–400 / 100–400 / 200–500 | block D | "
             "trans/rot/int KE | VDOS H/O |",
             "|---|---:|---:|---:|---:|---|---|---:|---|---|"]
    for r in rows:
        fits = "/".join(f"{x:.3f}" for x in r["D_fits"])
        ke = "/".join(f"{r['KE'][k]:.3f}" for k in
                      ("translation_eV", "rotation_eV", "internal_eV"))
        lines.append(
            f"| {r['tag']} | {r['state']} | {r['T_total']:.2f} | "
            f"{r['T_internal']:.2f} | {r['K_com_mean']:.4f} | "
            f"{r['rdf_O_O']:.4f}/{r['rdf_O_H']:.4f}/{r['rdf_H_H']:.4f} | "
            f"{fits} | {r['D_block']:.4f} ± {r['D_block_std']:.4f} | "
            f"{ke} | {r['vdos_H']:.4f}/{r['vdos_O']:.4f} |")
    (ROOT / "ROUND6_WATER_TABLE.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND6_WATER_TABLE.json").write_text(
        json.dumps(rows, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
