"""Build Round-10 task-1 500 ps Water supercell report."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def fmt(x, n=4):
    return "NA" if x is None else f"{x:.{n}f}"


def main():
    p = ROOT / "ROUND10_WATER_SUPER_500PS_ANALYSIS.json"
    if not p.exists():
        raise SystemExit("missing analysis json")
    data = json.load(open(p))
    ref = data["reference"]
    models = data["models"]
    res = json.load(open(ROOT / "size_generalization/spectral_residual_strength.json"))
    bench = json.load(open(ROOT / "size_generalization/spectral_operator_benchmark.json"))
    cfg = json.load(open(ROOT / "configs/spectral_fixed_physical.json"))
    coll = None
    cpath = ROOT / "ROUND10_COLLECTIVE_DYNAMICS_SUMMARY.json"
    if cpath.exists():
        coll = json.load(open(cpath)).get("comparisons", {})

    lines = ["# ROUND10_WATER_SUPER_500PS", "",
             "Round-10 task 1: matched 500 ps zero-shot rollouts on the "
             "independently equilibrated 1536-atom Water supercell. Same "
             "initial state (`size_generalization/water_super_initial.extxyz`), "
             "round6-com-v1 Water protocol (5 fs, 50 fs CSVR, linear every "
             "step, angular every 100), seed 42. A/off, orig_B (relative "
             "cutoff), fixed_B (`spectral_fixed_physical`); frozen checkpoints, "
             "no retraining. Reference is the length-matched 1536-atom "
             "Reference MD (500 ps), not the 192-atom diffusion.", "",
             "## Reference MD (1536 atoms, 500 ps)", "",
             f"- T = {ref['T_K']['mean']:.2f} ± {ref['T_K']['std']:.2f} K; "
             f"KE trans/rot/int = {ref['kinetic_partition_eV']['translation_eV']:.2f}/"
             f"{ref['kinetic_partition_eV']['rotation_eV']:.2f}/"
             f"{ref['kinetic_partition_eV']['internal_eV']:.2f} eV.",
             f"- Oxygen block D (5 x 100 ps blocks, 10–90 ps fits) = "
             f"{ref['oxygen_msd']['blocks']['D_mean_A2_per_ps']:.4f} ± "
             f"{ref['oxygen_msd']['blocks']['D_std_A2_per_ps']:.4f} Å²/ps; "
             f"full fit 50–400 ps = "
             f"{[f for f in ref['oxygen_msd']['fits'] if abs(f['start_ps']-50)<1e-6][0].get('D_A2_per_ps', float('nan')):.4f} Å²/ps.",
             f"- Molecular-COM VACF integral 0–1 ps = "
             f"{ref['molecular_com_VACF']['integral_0_1ps_ps']:.4f} ps; "
             f"first zero = {ref['molecular_com_VACF']['first_zero_ps']} ps.",
             "", "## Matched 500 ps rollouts", "",
             "| config | T (K) | O–O/O–H/H–H RDF RMSE | KE trans/rot/int (eV) | "
             "block D ± std (Å²/ps) | fit D 50–400 ps | MSD 1/10/100/end ps (Å²) | "
             "VACF int 0–1 ps / zero (ps) | H events | step (s) |",
             "|---|---:|---|---:|---|---:|---|---:|---|---:|"]
    entries = [("reference", ref)] + list(models.items())
    for name, r in entries:
        rm = r["RDF_RMSE_vs_reference"]
        ke = r["kinetic_partition_eV"]
        b = r["oxygen_msd"]["blocks"]
        fit = [f for f in r["oxygen_msd"]["fits"]
               if abs(f["start_ps"] - 50) < 1e-6]
        fd = fit[0].get("D_A2_per_ps") if fit else None
        t = r.get("timing") or {}
        st = t.get("seconds_per_step")
        ev = r["topology_events"]
        lines.append(
            f"| {name} | {r['T_K']['mean']:.2f} ± {r['T_K']['std']:.2f} | "
            f"{rm['O-O']:.4f}/{rm['O-H']:.4f}/{rm['H-H']:.4f} | "
            f"{ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
            f"{ke['internal_eV']:.3f} | "
            f"{b['D_mean_A2_per_ps']:.4f} ± {b['D_std_A2_per_ps']:.4f} | "
            f"{fmt(fd,4)} | {r['oxygen_msd']['msd_1ps_A2']:.3f}/"
            f"{r['oxygen_msd']['msd_10ps_A2']:.3f}/"
            f"{r['oxygen_msd']['msd_100ps_A2']:.2f}/"
            f"{r['oxygen_msd']['msd_end_A2']:.2f} | "
            f"{r['molecular_com_VACF']['integral_0_1ps_ps']:.4f}/"
            f"{fmt(r['molecular_com_VACF']['first_zero_ps'],2)} | "
            f"{'none' if ev['first_sustained_exchange_ps'] is None else ev['first_sustained_exchange_ps']} "
            f"(max {ev['max_exchange_count']}) | {fmt(st,4)} |")
    lines += ["", "## Geometry / Maxwell check and topology", "",
              "| config | bond (Å) | angle (deg) | O/H velocity std ratio | "
              "max assigned O–H (Å) |", "|---|---:|---:|---|---:|"]
    for name, r in entries:
        vd = r["velocity_distribution"]
        lines.append(
            f"| {name} | {r['bond_length_A']:.4f} | {r['angle_deg']:.2f} | "
            f"{vd['O']['ratio']:.3f}/{vd['H']['ratio']:.3f} | "
            f"{r['topology_events']['max_assigned_OH_A']:.3f} |")
    if coll:
        lines += ["", "## Shared-k density/velocity collective dynamics", "",
                  "| dataset | F RMSE (0.1–2 ps) | CL RMSE | CT RMSE | spectrum RMSE |",
                  "|---|---:|---:|---:|---:|"]
        for name in ("A", "orig_B", "fixed_B"):
            key = f"water_super_{name}_500ps"
            if key in coll:
                c = coll[key]
                lines.append(
                    f"| {key} | {c['F_RMSE_all_shells_lags']:.3f} | "
                    f"{c['CL_RMSE_all_shells_lags']:.3f} | "
                    f"{c['CT_RMSE_all_shells_lags']:.3f} | "
                    f"{fmt(c.get('spectrum_coarse_RMSE'),3)} |")
        lines += ["", "Details by shell, lag, direction, block and reference "
                  "window variation are in `ROUND10_COLLECTIVE_DYNAMICS.md`."]
    lines += ["", "## Spectral operator mode coverage and cost", "",
              "| variant | operator | Water 2x2x2 modes | k cutoff (Å⁻¹) | "
              "residual scalar relative | forward ms median (GPU) | peak MB |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key, label in (("A", "A"), ("orig_B", "orig_B"),
                       ("fixed_B", "fixed_B")):
        rr = res["water"][key]
        bb = bench["water"][key]
        lines.append(
            f"| {label} | {rr['operator']} | {rr['n_modes']} | "
            f"{rr.get('k_max_Ainv',0):.4f} | "
            f"{rr.get('relative_scalar_residual',0):.4f} | "
            f"{bb['forward_ms_median']:.2f} | "
            f"{bb['cuda_peak_allocated_MB']:.1f} |")
    lines += ["",
              "Fixed physical cutoff/K_train values are explicit in "
              "`configs/spectral_fixed_physical.json` (Water cutoff "
              f"{cfg['water']['physical_cutoff_Ainv']:.6f} Å⁻¹, K_train "
              f"{cfg['water']['training_mode_count_K_train']}, 2x2x2 modes "
              f"{cfg['water']['supercell_2x2x2_mode_count']}). Full step time "
              "from the 500 ps logs is reported when available; it is affected "
              "by shared-GPU contention. Parameter count is unchanged by the "
              "candidate; modes grow 32→256 and the theoretical Fourier cost "
              "scales with K and directions, so two-size timings are not a "
              "proof of linear complexity scaling.", ""]
    (ROOT / "ROUND10_WATER_SUPER_500PS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
