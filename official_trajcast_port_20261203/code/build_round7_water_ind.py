"""Independent-seed Water A/B/C 0.5 ns table."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENDPOINTS = {
    "A": (4.2513663601667005e-4, 1.5042346241240292e-4),
    "B": (4.1997832949569516e-4, 1.4811039371049266e-4),
    "C": (4.3202859127032165e-4, 1.5238897095325600e-4),
}


def main():
    rows = []
    for tag in ("A", "B", "C"):
        for f in (0, 600):
            d = ROOT / f"results/round7_water_ind05/{tag}_val{f}_500ps"
            com = json.load(open(d / "com_coupling.json"))
            ana = json.load(open(d / "analysis_v2.json"))
            ev = json.load(open(d / "events.json"))
            vd = json.load(open(d / "vdos_windows.json"))
            b = ana["oxygen_msd"]["blocks"]
            rows.append({
                "model": tag, "val": f,
                "T": com["summary"]["T_total_mean"],
                "K_com": com["summary"]["K_com_mean"],
                "rdf": ana["rdf"]["rmse"],
                "D_fits": [x["D_A2_per_ps"] for x in ana["oxygen_msd"]["fits"]],
                "D_block": b["D_mean_A2_per_ps"],
                "D_block_std": b["D_std_A2_per_ps"],
                "KE": ana["kinetic_partition_eV"],
                "vdos_H": vd["vdos_H_vs_md_summary"]["mean"],
                "vdos_O": vd["vdos_O_vs_md_summary"]["mean"],
                "event": ev["first_sustained_exchange_ps"],
                "duration": ev["duration_ps"],
            })
    lines = ["# ROUND7_WATER_INDEPENDENT", "",
             "Independent Water training seed 20261214, matched 0.5 ns under "
             "the unified COM protocol (VAL0/VAL600, stored velocities, seed 42). "
             "Endpoints: A 4.2514e-4/1.5042e-4, B 4.1998e-4/1.4811e-4, "
             "C 4.3203e-4/1.5239e-4.", "",
             "| model | VAL | T (K) | O–O/O–H/H–H RDF | D 50–400 | block D | "
             "trans/rot/int KE | VDOS H/O vs MD | H event |",
             "|---|---:|---:|---|---:|---:|---|---:|---|"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['val']} | {r['T']:.1f} | "
            f"{r['rdf']['O-O']:.4f}/{r['rdf']['O-H']:.4f}/{r['rdf']['H-H']:.4f} | "
            f"{r['D_fits'][0]:.3f} | {r['D_block']:.3f} ± {r['D_block_std']:.3f} | "
            f"{r['KE']['translation_eV']:.3f}/{r['KE']['rotation_eV']:.3f}/"
            f"{r['KE']['internal_eV']:.3f} | {r['vdos_H']:.3f}/{r['vdos_O']:.3f} | "
            f"{'—' if r['event'] is None else f'{r[chr(101)+chr(118)+chr(101)+chr(110)+chr(116)]:.1f} ps'} |")
    lines += ["", "## Interpretation", "",
              "- B is the only independent-seed model with reference-like "
              "transport and kinetic partition: block D `0.115–0.116`, O–O RDF "
              "`0.056–0.065`, internal KE `2.72–2.75 eV`.",
              "- A and C collapse to low diffusion and wrong partition: A block "
              "D `0.014–0.020`, O–O RDF `0.210–0.217`, internal KE `3.25`; "
              "C block D `0.019–0.031`, O–O RDF `0.174–0.218`, internal KE "
              "`3.19–3.27`.",
              "- B > A and B > C long-time advantages **reproduce on the "
              "independent Water training seed**, stronger than on the "
              "original seed where C VAL0 was initially competitive.",
              "- Absolute-magnitude caveat: B's `0.115–0.116 Å²/ps` is "
              "~37% below the official source MD `0.1845 Å²/ps` (and ~39% "
              "below the corrected 192-atom NVT reference "
              "`0.1895 ± 0.0291 Å²/ps`). It is NOT consistent with `0.1845`; "
              "only the relative ranking B >> A/C reproduces across seeds.",
              "- Endpoint and long-time ranking agree on this seed: B is best "
              "on both; C is worst on both."]
    (ROOT / "ROUND7_WATER_INDEPENDENT.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND7_WATER_INDEPENDENT.json").write_text(
        json.dumps({"endpoints": ENDPOINTS, "rows": rows}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
