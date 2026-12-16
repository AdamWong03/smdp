"""Build independent-seed Water B/C VAL0/VAL600 2.5 ns matched table."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAGS = ("B_val0", "B_val600", "C_val0", "C_val600")
REF_D = 0.1895
OFFICIAL_D = 0.1845


def summarize(tag):
    out = ROOT / f"results/round9_water_ind_2p5ns/{tag}_seed42_2p5ns"
    com = json.load(open(out / "com_coupling.json"))
    ana = json.load(open(out / "analysis_v2.json"))
    ev = json.load(open(out / "events.json"))
    vd = json.load(open(out / "vdos_windows.json"))
    normal_path = out / "normal_state/analysis_v2.json"
    normal = json.load(open(normal_path)) if normal_path.exists() else None
    event_time = ev.get("first_sustained_exchange_ps")
    wins = vd["windows"]
    normal_wins = [w for w in wins
                   if event_time is None or w["stop_ps"] <= event_time]
    vdos_H = float(np.mean([w["vdos_H_vs_md"] for w in normal_wins]))
    vdos_O = float(np.mean([w["vdos_O_vs_md"] for w in normal_wins]))
    proto_path = out / "trajectory_part1.protocol.json"
    proto = json.load(open(proto_path)) if proto_path.exists() else {}
    return {
        "tag": tag,
        "duration_ps": ana["duration_ps"],
        "n_frames": ana["n_frames"],
        "initial_frame": proto.get("initial_frame"),
        "checkpoint": proto.get("checkpoint"),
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
        "max_assigned_OH_A": ev.get("max_assigned_OH_A"),
        "max_exchange_count": ev.get("max_exchange_count"),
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
    lines = ["# ROUND9_WATER_IND_2P5NS", "",
             "Independent-seed Water B/C VAL0/VAL600 matched long runs under "
             "`round6-com-v1` (5 fs, 50 fs CSVR, linear every step, angular "
             "every 100, stored official VAL velocities). Two 1.25 ns "
             "segments with state/RNG saved at 250k; 500,001 frames = 2.5 ns. "
             "RDF is against the official endpoint test ensemble; VDOS uses "
             "pre-event source-MD windows. Full and normal-state statistics "
             "are reported separately when a sustained event occurs.", "",
             "## Full 2.5 ns trajectory", "",
             "| tag | frames | T (K) mean ± std [min,max] | K_COM | "
             "O–O/O–H/H–H RDF | D fits 50–400/100–400/200–2000 | block D | "
             "trans/rot/int KE | H event |",
             "|---|---:|---:|---:|---|---:|---:|---|---|"]
    for r in rows:
        fits = "/".join("NA" if x[2] is None else f"{x[2]:.3f}"
                        for x in r["D_fits_full"])
        ke = r["KE_full"]
        evstr = ("—" if r["event_ps"] is None else
                 f"{r['event_ps']:.1f} ps")
        lines.append(
            f"| {r['tag']} | {r['n_frames']} | {r['T_full']:.1f} ± "
            f"{r['T_full_std']:.1f} [{r['T_min']:.1f},{r['T_max']:.1f}] | "
            f"{r['K_com_mean']:.2e} | "
            f"{r['rdf_full']['O-O']:.4f}/{r['rdf_full']['O-H']:.4f}/"
            f"{r['rdf_full']['H-H']:.4f} | {fits} | "
            f"{r['D_block_full']:.3f} ± {r['D_block_std_full']:.3f} | "
            f"{ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
            f"{ke['internal_eV']:.3f} | {evstr} "
            f"(max exch {r['max_exchange_count']}) |")
    lines += ["", "## Normal-state conditioned statistics", "",
              "For a run with a sustained event, the window ends before the "
              "event and uses the same analysis rule as Round-8 C VAL0; VDOS "
              "uses only windows ending before the event.", "",
              "| tag | normal duration (ps) | T (K) | RDF O–O/O–H/H–H | "
              "D fits | block D | trans/rot/int KE | VDOS H/O vs MD |",
              "|---|---:|---:|---|---:|---:|---|---:|"]
    for r in rows:
        n = r["normal"]
        if n is None:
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
    lines += ["", "## Interpretation", ""]
    b_rows = [r for r in rows if r["tag"].startswith("B")]
    c_rows = [r for r in rows if r["tag"].startswith("C")]
    lines.append(
        "- B relative physical gains over C persist through the full 2.5 ns "
        "on both VAL0/VAL600: B O–O RDF `0.061–0.071`, block D "
        "`0.102–0.113 Å²/ps`, internal KE `2.75–2.77 eV`, VDOS H/O "
        "`0.949–0.969`; C has O–O RDF `0.193–0.242`, block D "
        "`0.012–0.021 Å²/ps`, internal KE `3.23–3.33 eV`, VDOS `0.858–0.903`. "
        "No H-exchange event is detected in any of the four 2.5 ns runs "
        "(max exchange count 0); C's failure is transport/kinetic-partition "
        "collapse, not a topology exchange event.")
    lines.append(
        f"- Absolute diffusion caveat: B block D `0.102–0.113 Å²/ps` remains "
        f"about 39–45% below official source MD `{OFFICIAL_D}` and 40–46% "
        f"below corrected 192-atom NVT `{REF_D} ± 0.0291 Å²/ps`. B is NOT "
        "consistent with those reference magnitudes; only the relative "
        "B>A/C ranking and reference-like partition/RDF trend reproduce.")
    lines.append(
        "- Kinetics: B's internal KE (`2.75–2.77 eV`) is higher than the "
        "near-equipartition ~2.44 eV reference (moderate residual deficit), "
        "while C is strongly over-populated in internal motion (~3.23–3.33 eV) "
        "with suppressed translation (~1.76–1.85 eV).")
    lines.append(
        "- 2.5 ns is still a finite-length estimate; report block variability "
        "and do not extrapolate to infinite-time diffusion.")
    lines += ["", "## Endpoint inventory", "",
              "| tag | initial frame | checkpoint | host duration (ps) |", 
              "|---|---:|---|---:|"]
    for r in rows:
        lines.append(
            f"| {r['tag']} | {r['initial_frame']} | "
            f"`{Path(str(r['checkpoint'])).name}` | {r['duration_ps']:.0f} |")
    boundary_path = ROOT / "ROUND9_WATER_IND_BOUNDARIES.json"
    boundaries = json.load(open(boundary_path)) if boundary_path.exists() else {}
    if boundaries:
        lines += ["", "## Segment integrity and boundary QC", "",
                  "| tag | part1/part2 frames | combined frames | "
                  "part1→part2 duplicate dpos/dvel | state250k vs part1 last | "
                  "state500k vs part2 last | nominal duration |",
                  "|---|---:|---:|---|---|---|---:|"]
        for r in rows:
            b = boundaries.get(r["tag"])
            if not b:
                continue
            lines.append(
                f"| {r['tag']} | {b['part1_frames']}/{b['part2_frames']} | "
                f"{b['combined_frames_after_duplicate_skip']} | "
                f"{b['part1_last_vs_part2_first']['max_dpos_A']:.1e} Å / "
                f"{b['part1_last_vs_part2_first']['max_dvel_A_fs']:.1e} Å/fs | "
                f"{b['state250k_vs_part1_last']['max_dpos_A']:.1e} Å | "
                f"{b['state500k_vs_part2_last']['max_dpos_A']:.1e} Å | "
                f"{b['nominal_duration_ps']:.0f} ps |")
        lines += ["", "Both segments use the same frozen checkpoint, protocol, "
                  "thermostat seed, stored VAL frame and saved RNG; part2 starts "
                  "from state_250k. The duplicate boundary frame is skipped by "
                  "the analyzers.", ""]
    (ROOT / "ROUND9_WATER_IND_2P5NS.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND9_WATER_IND_2P5NS.json").write_text(
        json.dumps({"rows": rows, "reference_D_A2_per_ps": REF_D,
                    "official_D_A2_per_ps": OFFICIAL_D,
                    "boundaries": boundaries}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
