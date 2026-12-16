"""Uniform summary statistics and paired differences for Quartz B/C 8 states."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATES = (0, 150, 300, 450, 600, 750, 900, 1050)
MODELS = ("orig_B", "orig_C", "ind_B", "ind_C")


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


def stats(values):
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "n": int(len(arr)),
    }


def main():
    data = {m: [load(m, s) for s in STATES] for m in MODELS}
    metrics = ["rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rdf_mean",
               "rotation_deg", "internal_msd_A2", "T_total_K", "K_com_eV"]
    summary = {}
    for model, rows in data.items():
        summary[model] = {k: stats([r[k] for r in rows]) for k in metrics}

    # Paired B-C differences for each seed (B minus C; keep sign explicit).
    paired = {}
    for seed, b, c in (("orig", "orig_B", "orig_C"),
                       ("ind", "ind_B", "ind_C")):
        diffs = {}
        for k in metrics:
            diff = [rb[k] - rc[k] for rb, rc in zip(data[b], data[c])]
            diffs[k] = {
                "per_state": diff,
                "mean": float(np.mean(diff)),
                "median": float(np.median(diff)),
                "std": float(np.std(diff)),
                "max_abs": float(np.max(np.abs(diff))),
                "n_B_better": int(np.sum(np.asarray(diff) < 0)),
                "n": len(diff),
            }
        paired[seed] = diffs
    # Pooled paired across both seeds (16 pairs).
    pooled = {}
    for k in metrics:
        diff = []
        for seed, b, c in (("orig", "orig_B", "orig_C"),
                           ("ind", "ind_B", "ind_C")):
            diff += [rb[k] - rc[k] for rb, rc in zip(data[b], data[c])]
        pooled[k] = {
            "mean": float(np.mean(diff)),
            "median": float(np.median(diff)),
            "std": float(np.std(diff)),
            "max_abs": float(np.max(np.abs(diff))),
            "n_B_better": int(np.sum(np.asarray(diff) < 0)),
            "n": len(diff),
        }

    lines = [
        "# QUARTZ_FORMAL_STATS", "",
        "Uniform statistics over the eight pre-fixed VAL states (0,150,300,450,"
        "600,750,900,1050) for original and independent B/C seeds. "
        "Errors are against the official Quartz TEST snapshot RDF "
        "(`results/quartz_reference_rdf_official_snapshot.json`); candidate "
        "PPPM-BKS MD control is in `QUARTZ_RDF_REFERENCE_AUDIT.md`. Retracted crystal-collapse and "
        "structure-factor claims are not used.", "",
        "## Per-model summary (mean / median / std / max)", "",
        "| model | metric | mean | median | std | max |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        for k in metrics[:6]:
            s = summary[model][k]
            lines.append(
                f"| {model} | {k} | {s['mean']:.4f} | {s['median']:.4f} | "
                f"{s['std']:.4f} | {s['max']:.4f} |")

    lines += ["", "## Paired B − C differences (negative = B lower/better for "
              "error metrics)", "",
              "| seed | metric | mean | median | std | max abs | B better |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for seed, diffs in paired.items():
        for k in ("rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rdf_mean",
                  "rotation_deg", "internal_msd_A2"):
            d = diffs[k]
            lines.append(
                f"| {seed} | {k} | {d['mean']:+.4f} | {d['median']:+.4f} | "
                f"{d['std']:.4f} | {d['max_abs']:.4f} | "
                f"{d['n_B_better']}/{d['n']} |")
    lines += ["", "## Pooled paired B − C over 16 state pairs", "",
              "| metric | mean | median | std | max abs | B better |",
              "|---|---:|---:|---:|---:|---:|"]
    for k in ("rdf_Si_O", "rdf_O_O", "rdf_Si_Si", "rdf_mean",
              "rotation_deg", "internal_msd_A2"):
        d = pooled[k]
        lines.append(
            f"| {k} | {d['mean']:+.4f} | {d['median']:+.4f} | "
            f"{d['std']:.4f} | {d['max_abs']:.4f} | "
            f"{d['n_B_better']}/{d['n']} |")
    lines += [
        "", "## Interpretation", "",
        "- B and C have no consistent average accuracy ordering. Pooled over "
        "16 state pairs, the paired B−C Si–O RDF mean is `+0.0132 Å` "
        "(median `+0.0175`, B better on 5/16); original seed favors C "
        "(`+0.0259`) while the independent seed is near zero (`+0.0004`). "
        "O–O/Si–Si paired means are near zero.",
        "- B has lower worst-case distortion metrics (`max` Si–O `0.129` vs "
        "C `0.188`; max rotation `12.9°` vs `26.7°`; max MSD `0.186` vs "
        "`0.377 Å²`). This is preliminary robustness evidence from 16 state "
        "pairs, not a fully validated robustness claim.",
        "- The original-seed C VAL150/VAL750 distortions drive the C worst-case "
        "metrics. On the independent seed both models are stable and "
        "comparable, with B slightly lower mean RDF (`0.094` vs `0.102`).", ""]
    out_md = ROOT / "QUARTZ_FORMAL_STATS.md"
    out_json = ROOT / "QUARTZ_FORMAL_STATS.json"
    out_md.write_text("\n".join(lines))
    out_json.write_text(json.dumps(
        {"summary": summary, "paired": paired, "pooled": pooled,
         "rows": data}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
