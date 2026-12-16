"""Full A/B/C Quartz eight-state 1 ns table and paired statistics."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATES = (0, 150, 300, 450, 600, 750, 900, 1050)
MODELS = ("orig_A", "orig_B", "orig_C", "ind_A", "ind_B", "ind_C")


def result_dir(model, state):
    if state in (300, 600):
        return ROOT / "results/round6_quartz_linear" / f"{model}_val{state}_1ns"
    return ROOT / "results/round7_quartz_1ns" / f"{model}_val{state}_1ns"


def load(model, state):
    d = result_dir(model, state)
    com = json.load(open(d / "com_coupling.json"))
    ana = json.load(open(d / "analysis.json"))
    st = json.load(open(d / "stability_v2.json"))
    rdf = ana["blocks"][0]["rdf_rmse"]
    return {
        "state": state,
        "T_total_K": com["summary"]["T_total_mean"],
        "T_internal_K": com["summary"]["T_internal_mean"],
        "K_com_eV": com["summary"]["K_com_mean"],
        "rdf_Si_O": rdf["Si-O"],
        "rdf_O_O": rdf["O-O"],
        "rdf_Si_Si": rdf["Si-Si"],
        "rdf_mean": float(np.mean([rdf["Si-O"], rdf["O-O"], rdf["Si-Si"]])),
        "rotation_deg": st["max_tetrahedral_rotation_deg"],
        "internal_msd_A2": st["internal_msd"]["msd_end_A2"],
    }


def stats(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std(ddof=0)), "max": float(a.max()),
            "min": float(a.min())}


def main():
    data = {m: [load(m, s) for s in STATES] for m in MODELS}
    metrics = ["rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rdf_mean",
               "rotation_deg", "internal_msd_A2", "T_total_K", "K_com_eV"]
    summary = {m: {k: stats([r[k] for r in rows]) for k in metrics}
               for m, rows in data.items()}
    paired = {}
    for seed in ("orig", "ind"):
        paired[seed] = {}
        for pair_name, b, c in (("B-C", f"{seed}_B", f"{seed}_C"),
                                ("B-A", f"{seed}_B", f"{seed}_A"),
                                ("C-A", f"{seed}_C", f"{seed}_A")):
            d = {}
            for k in metrics:
                diff = [rb[k] - rc[k] for rb, rc in zip(data[b], data[c])]
                d[k] = {
                    "mean": float(np.mean(diff)),
                    "median": float(np.median(diff)),
                    "std": float(np.std(diff)),
                    "max_abs": float(np.max(np.abs(diff))),
                    "n_first_better": int(np.sum(np.asarray(diff) < 0)),
                    "n": len(diff),
                }
            paired[seed][pair_name] = d

    lines = ["# QUARTZ_ABC_8STATE", "",
             "Complete eight-state 1 ns Quartz matrix under `round6-com-v1` "
             "for original and independent A/B/C seeds. A VAL300/600 and "
             "B/C VAL300/600 are the Round-6 corrected runs; the remaining "
             "states are Round-7 matched runs. RDF is RMSE against the "
             "official Quartz TEST snapshot RDF; candidate PPPM-BKS MD "
             "control is in `QUARTZ_RDF_REFERENCE_AUDIT.md`. Retracted "
             "crystal-collapse / structure-factor claims are not used.", "",
             "## Per-state metrics", "",
             "| model | VAL | T (K) | Si–O/O–O/Si–Si RDF | rotation | "
             "internal MSD (Å²) |", "|---|---:|---:|---|---:|---:|"]
    for model in MODELS:
        for r in data[model]:
            lines.append(
                f"| {model} | {r['state']} | {r['T_total_K']:.2f} | "
                f"{r['rdf_Si_O']:.3f}/{r['rdf_O_O']:.3f}/{r['rdf_Si_Si']:.3f} | "
                f"{r['rotation_deg']:.1f}° | {r['internal_msd_A2']:.3f} |")
    lines += ["", "## Summary (mean / median / std / max)", "",
              "| model | metric | mean | median | std | max |",
              "|---|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for k in ("rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rdf_mean",
                  "rotation_deg", "internal_msd_A2"):
            s = summary[model][k]
            lines.append(
                f"| {model} | {k} | {s['mean']:.4f} | {s['median']:.4f} | "
                f"{s['std']:.4f} | {s['max']:.4f} |")
    lines += ["", "## Paired differences (negative = first model lower)", "",
              "| seed | pair | metric | mean | median | max abs | first better |",
              "|---|---|---|---:|---:|---:|---:|"]
    for seed in ("orig", "ind"):
        for pair_name in ("B-A", "C-A", "B-C"):
            for k in ("rdf_Si_O", "rdf_mean", "rotation_deg",
                      "internal_msd_A2"):
                d = paired[seed][pair_name][k]
                lines.append(
                    f"| {seed} | {pair_name} | {k} | {d['mean']:+.4f} | "
                    f"{d['median']:+.4f} | {d['max_abs']:.4f} | "
                    f"{d['n_first_better']}/{d['n']} |")
    lines += [
        "", "## Interpretation", "",
        "- B reduces Si–O RDF relative to A on 7/8 states for both seeds "
        "(mean paired B−A Si–O: orig −0.0889 Å, ind −0.0249 Å). C also "
        "reduces Si–O vs A on 7/8 states both seeds (orig −0.1148, ind "
        "−0.0253), but C−A rdf_mean is not consistently better on the "
        "independent seed (+0.0238, C better 1/8) because O–O/Si–Si trade off.",
        "- B vs C remains state/seed-dependent: original C has lower typical "
        "Si–O RDF (mean 0.0645 vs B 0.0904) but distorted VAL150/VAL750; "
        "independent B/C are comparable (Si–O mean 0.1076 vs 0.1071; B "
        "rdf_mean 0.0941 vs 0.1018); pooled Si–O paired B−C +0.0132 Å, no "
        "uniform ordering.",
        "- A has the largest mean Si–O error (orig 0.1793, ind 0.1324) and an "
        "independent-seed VAL150 distortion (rotation 27.5°, MSD 0.407 Å²); "
        "all 1 ns runs remain finite; no crystal-collapse claim is made.",
        ""]
    (ROOT / "QUARTZ_ABC_8STATE.md").write_text("\n".join(lines))
    (ROOT / "QUARTZ_ABC_8STATE.json").write_text(json.dumps(
        {"rows": data, "summary": summary, "paired": paired}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
