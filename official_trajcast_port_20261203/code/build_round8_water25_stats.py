"""Build Round-8 Water B/C 2.5 ns VAL0/VAL600 full and normal-state table."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAGS = ("B_val0", "B_val600", "C_val0", "C_val600")


def summarize(tag):
    out = ROOT / f"results/round7_water_2p5ns/{tag}_seed42_2p5ns"
    com = json.load(open(out / "com_coupling.json"))
    ana = json.load(open(out / "analysis_v2.json"))
    ev = json.load(open(out / "events.json"))
    vd = json.load(open(out / "vdos_windows.json"))
    normal_path = out / "normal_state/analysis_v2.json"
    normal = json.load(open(normal_path)) if normal_path.exists() else None
    event_time = ev.get("first_sustained_exchange_ps")
    # VDOS windows in the normal-state interval.
    wins = vd["windows"]
    normal_wins = [w for w in wins
                   if event_time is None or w["stop_ps"] <= event_time]
    vdos_H = float(np.mean([w["vdos_H_vs_md"] for w in normal_wins]))
    vdos_O = float(np.mean([w["vdos_O_vs_md"] for w in normal_wins]))
    return {
        "tag": tag,
        "duration_ps": ana["duration_ps"],
        "T_full": ana["temperature_K"]["production_mean"],
        "T_full_std": ana["temperature_K"]["production_std"],
        "T_min": ana["temperature_K"]["production_min"],
        "T_max": ana["temperature_K"]["production_max"],
        "K_com_mean": com["summary"]["K_com_mean"],
        "rdf_full": ana["rdf"]["rmse"],
        "D_fits_full": [(f["start_ps"], f["stop_ps"],
                         f.get("D_A2_per_ps")) for f in ana["oxygen_msd"]["fits"]],
        "D_block_full": ana["oxygen_msd"]["blocks"]["D_mean_A2_per_ps"],
        "D_block_std_full": ana["oxygen_msd"]["blocks"]["D_std_A2_per_ps"],
        "KE_full": ana["kinetic_partition_eV"],
        "event_ps": event_time,
        "max_assigned_OH_A": ev["max_assigned_OH_A"],
        "max_exchange_count": ev["max_exchange_count"],
        "vdos_H": vdos_H,
        "vdos_O": vdos_O,
        "normal": None if normal is None else {
            "duration_ps": normal["duration_ps"],
            "T": normal["temperature_K"]["production_mean"],
            "T_std": normal["temperature_K"]["production_std"],
            "rdf": normal["rdf"]["rmse"],
            "D_fits": [(f["start_ps"], f["stop_ps"],
                        f.get("D_A2_per_ps"))
                       for f in normal["oxygen_msd"]["fits"]],
            "D_block": normal["oxygen_msd"]["blocks"]["D_mean_A2_per_ps"],
            "D_block_std": normal["oxygen_msd"]["blocks"]["D_std_A2_per_ps"],
            "KE": normal["kinetic_partition_eV"],
        },
    }


def main():
    rows = [summarize(t) for t in TAGS]
    lines = ["# ROUND8_WATER_2P5NS", "",
             "Water B/C VAL0/VAL600 2.5 ns under `round6-com-v1` (resumed "
             "from verified 300k states; 500,001 frames; 5 fs). Full "
             "trajectory metrics and normal-state conditioned metrics are "
             "reported separately. RDF is against the official endpoint test "
             "ensemble; VDOS overlap is against source MD windows before the "
             "first event.", "",
             "## Full 2.5 ns trajectory", "",
             "| tag | T (K) mean ± std [min,max] | K_COM | O–O/O–H/H–H RDF | "
             "D fits 50–400/100–400/200–2000 | block D | trans/rot/int KE | "
             "H event |",
             "|---|---:|---:|---|---:|---:|---|---|"]
    for r in rows:
        fits = "/".join("NA" if x[2] is None else f"{x[2]:.3f}"
                        for x in r["D_fits_full"])
        ke = r["KE_full"]
        evstr = ("—" if r["event_ps"] is None
                 else f"{r['event_ps']:.1f} ps")
        lines.append(
            f"| {r['tag']} | {r['T_full']:.1f} ± {r['T_full_std']:.1f} "
            f"[{r['T_min']:.1f},{r['T_max']:.1f}] | {r['K_com_mean']:.2e} | "
            f"{r['rdf_full']['O-O']:.4f}/{r['rdf_full']['O-H']:.4f}/"
            f"{r['rdf_full']['H-H']:.4f} | {fits} | "
            f"{r['D_block_full']:.3f} ± {r['D_block_std_full']:.3f} | "
            f"{ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
            f"{ke['internal_eV']:.3f} | {evstr} "
            f"(max exch {r['max_exchange_count']}) |")
    lines += ["", "## Normal-state conditioned statistics", "",
              "For C VAL0 the window is 20–800 ps (before the 865 ps sustained "
              "exchange; `normal_state/analysis_v2.json`). VDOS columns use "
              "only windows ending before the first event.", "",
              "| tag | normal duration (ps) | T (K) | RDF O–O/O–H/H–H | "
              "D fits | block D | trans/rot/int KE | VDOS H/O vs MD |",
              "|---|---:|---:|---|---:|---:|---|---:|"]
    for r in rows:
        n = r["normal"]
        if n is None:
            # Stable runs: normal = full production (20 ps cut).
            fits = "/".join("NA" if x[2] is None else f"{x[2]:.3f}"
                            for x in r["D_fits_full"])
            ke = r["KE_full"]
            dur = r["duration_ps"] - 20.0
            lines.append(
                f"| {r['tag']} | {dur:.0f} | {r['T_full']:.1f} | "
                f"{r['rdf_full']['O-O']:.4f}/{r['rdf_full']['O-H']:.4f}/"
                f"{r['rdf_full']['H-H']:.4f} | {fits} | "
                f"{r['D_block_full']:.3f} ± {r['D_block_std_full']:.3f} | "
                f"{ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
                f"{ke['internal_eV']:.3f} | {r['vdos_H']:.4f}/{r['vdos_O']:.4f} |")
            continue
        fits = "/".join("NA" if x[2] is None else f"{x[2]:.3f}"
                        for x in n["D_fits"])
        ke = n["KE"]
        lines.append(
            f"| {r['tag']} | {n['duration_ps']-20:.0f} | {n['T']:.1f} | "
            f"{n['rdf']['O-O']:.4f}/{n['rdf']['O-H']:.4f}/"
            f"{n['rdf']['H-H']:.4f} | {fits} | "
            f"{n['D_block']:.3f} ± {n['D_block_std']:.3f} | "
            f"{ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
            f"{ke['internal_eV']:.3f} | {r['vdos_H']:.4f}/{r['vdos_O']:.4f} |")
    lines += [
        "", "## Interpretation", "",
        "- B VAL0/VAL600 are stable for the full 2.5 ns (no H exchange; "
        "T ~300.6 K; O–O RDF 0.014–0.016; block D 0.195/0.179 Å²/ps, close "
        "to the corrected 192-atom NVT reference 0.190 ± 0.029 Å²/ps; "
        "kinetic partition near equipartition 2.44/2.45/2.46 eV).",
        "- C VAL0 has a genuine long-time topology collapse: first sustained "
        "exchange at 865 ps, full-trajectory T mean 476 K and fails "
        "normal-state conditioning; before 800 ps its normal-state metrics "
        "are still reference-like (O–O RDF 0.0153, block D 0.204, KE "
        "partition equal). Reporting only full or only normal state would "
        "misrepresent it; both are required.",
        "- C VAL600 stability in this 2.5 ns realization must be read together "
        "with the earlier 0.5 ns realization failure at 309.5 ps: long-time "
        "outcome is realization-sensitive under GPU FP32 nondeterminism.",
        "- Corrected 192-atom Water NVT reference: `D = 0.1895 ± 0.0291 "
        "Å²/ps`; 1536-atom supercell reference `D = 0.2249 ± 0.0163 Å²/ps` "
        "(finite-size effect).", ""]
    (ROOT / "ROUND8_WATER_2P5NS.md").write_text("\n".join(lines))
    (ROOT / "ROUND8_WATER_2P5NS.json").write_text(
        json.dumps({"rows": rows}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
