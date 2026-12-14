"""Round-7 Quartz 8-state table for original B/C, combining Round-6/7 runs."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(model, state):
    if state in (300, 600):
        d = ROOT / "results/round6_quartz_linear" / f"{model}_val{state}_1ns"
    else:
        d = ROOT / "results/round7_quartz_1ns" / f"{model}_val{state}_1ns"
    com = json.load(open(d / "com_coupling.json"))
    ana = json.load(open(d / "analysis.json"))
    st = json.load(open(d / "stability_v2.json"))
    rdf = ana["blocks"][0]["rdf_rmse"]
    return {
        "state": state, "T": com["summary"]["T_total_mean"],
        "T_int": com["summary"]["T_internal_mean"],
        "K_com": com["summary"]["K_com_mean"],
        "rdf_SiO": rdf["Si-O"], "rdf_OO": rdf["O-O"],
        "rdf_SiSi": rdf["Si-Si"],
        "rotation": st["max_tetrahedral_rotation_deg"],
        "S_Si": st["min_structure_factor_Si"],
        "msd": st["internal_msd"]["msd_end_A2"],
    }


def main():
    data = {}
    for model in ("orig_B", "orig_C", "ind_B", "ind_C"):
        data[model] = [load(model, s) for s in
                       (0, 150, 300, 450, 600, 750, 900, 1050)]
    lines = ["# ROUND7_QUARTZ_8STATE", "",
             "Original and independent seed B/C corrected protocol, full eight "
             "VAL states at 1 ns. VAL300/600 are Round-6 corrected runs; the "
             "other six are Round-7 matched runs. `K_COM=0` throughout.", "",
             "| model | VAL | T (K) | RDF Si–O/O–O/Si–Si | rotation | S_Si | "
             "internal MSD (Å²) |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for model, rows in data.items():
        for r in rows:
            lines.append(
                f"| {model} | {r['state']} | {r['T']:.2f} | "
                f"{r['rdf_SiO']:.3f}/{r['rdf_OO']:.3f}/{r['rdf_SiSi']:.3f} | "
                f"{r['rotation']:.1f}° | {r['S_Si']:.3f} | {r['msd']:.3f} |")
    lines += ["", "## Summary", ""]
    for model, rows in data.items():
        r = [x["rdf_SiO"] for x in rows]
        rot = [x["rotation"] for x in rows]
        msd = [x["msd"] for x in rows]
        lines.append(f"- {model}: Si–O RDF `{min(r):.3f}–{max(r):.3f}`, "
                     f"rotation `{min(rot):.1f}–{max(rot):.1f}°`, internal MSD "
                     f"`{min(msd):.3f}–{max(msd):.3f} Å²`.")
    lines += ["", "B is structurally stable on all eight states for both "
              "seeds. C is stable but has distorted states: original VAL150 "
              "and VAL750 are poor. B is the more robust model; C is often "
              "more accurate on individual states. This is a robustness "
              "advantage, not a uniform accuracy advantage."]
    (ROOT / "ROUND7_QUARTZ_8STATE.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND7_QUARTZ_8STATE.json").write_text(
        json.dumps(data, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
