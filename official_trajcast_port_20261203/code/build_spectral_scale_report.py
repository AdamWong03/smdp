"""Build Round-9 spectral scale-consistency validation report."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"


def load(path, default=None):
    p = Path(path)
    if p.exists():
        return json.load(open(p))
    return default


def main():
    audit = load(ROOT / "SIZE_GENERALIZATION_AUDIT.json")
    equiv = load(ROOT / "FIXED_PHYSICAL_EQUIVALENCE.json")
    sg = load(SG / "supercell_results_v2.json")
    residual = load(SG / "spectral_residual_strength.json")
    bench = load(SG / "spectral_operator_benchmark.json")
    wave = load(SG / "collective_wavevectors.json")
    medium = load(SG / "medium_rollout_analysis.json", {})
    spec = load(ROOT / "configs/spectral_fixed_physical.json")
    out = {
        "operator_config": spec, "equivalence": equiv,
        "single_step": sg.get("single_step") if sg else None,
        "original_size_single_step": sg.get("original_size_single_step") if sg else None,
        "rollouts": sg.get("rollouts") if sg else None,
        "spectral_residual": residual, "benchmark": bench,
        "medium_rollouts": medium,
    }
    lines = ["# SPECTRAL_SCALE_VALIDATION", "",
             "Round-9 training-free candidate `spectral_fixed_physical` versus "
             "frozen relative-cutoff B/C, on original and independently "
             "equilibrated 2×2×2 supercells. No architecture changes, no new "
             "layers, no retraining; all learned parameters are reused from "
             "the original B/C checkpoints.", "",
             "## 1. Explicit candidate operator definition", "",
             "Config: `configs/spectral_fixed_physical.json`; model configs "
             "`configs/dsrt_c_v2_{water,quartz}_{B,C}_spectral_fixed_physical.json`.", "",
             "| system | training cell | k_min_train (Å⁻¹) | fixed k cutoff "
             "(Å⁻¹) | K_train / reconstruction norm | 2×2×2 mode count |",
             "|---|---|---:|---:|---:|---:|"]
    for name in ("water", "quartz"):
        s = spec[name]
        cell_txt = "; ".join(",".join(f"{x:.5g}" for x in row)
                              for row in s["training_cell_A"])
        lines.append(
            f"| {name} | `{cell_txt}` | {s['k_min_training_Ainv']:.6f} | "
            f"{s['physical_cutoff_Ainv']:.6f} | "
            f"{s['training_mode_count_K_train']} | "
            f"{s['supercell_2x2x2_mode_count']} |")
    lines += ["",
              "The reciprocal enumeration for the fixed operator derives safe "
              "integer bounds from the target cell lattice vectors: "
              "`|n_i| <= cutoff * ||a_i||/(2π)` (no fixed `max_index` cap). "
              "Mode cache keys include operator and physical cutoff. Fourier "
              "aggregation keeps per-graph mass normalization; reconstruction "
              "divides by explicit `K_train` rather than target-cell K.",
              "",
              "## 2. Mathematical and implementation verification", "",
              "- `code/test_spectral_fixed_physical.py`: **7/7 pass**: "
              "explicit config validation; training-cell old/new module output "
              "agreement (`<1e-12`); primitive→supercell even-index mode "
              "mapping and odd-mode coefficient cancellation; exact 2×2×2 "
              "tiling spectral residual equality for Water and Quartz "
              "(`<1e-8`); full-model + neighbor-graph tiling consistency "
              "(`<1e-5`); rotation/translation/periodic/batch-isolation; "
              "different cell shapes and cache-key separation.",
              "- `code/test_spectral_collective.py`: legacy suite passes; "
              "`code/test_physics_regressions.py`: 17/17 pass; "
              "`code/test_supercell_labels.py`: 2/2 pass.",
              "- `code/eval_fixed_physical_equivalence.py`: complete official "
              "TEST split (1000 frames per system, original vs candidate with "
              "identical weights).", ""]
    if equiv:
        lines += ["| system | model | samples | max |Δpos| (Å) | max |Δvel| "
                  "(Å/fs) | original pos RMSE (Å) | candidate pos RMSE (Å) |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in equiv:
            lines.append(
                f"| {r['system']} | {r['model']} | {r['samples']} | "
                f"{r['max_abs_diff_displacements_A']:.2e} | "
                f"{r['max_abs_diff_velocities_A_fs']:.2e} | "
                f"{r['original']['position_RMSE_A']:.6e} | "
                f"{r['fixed_physical']['position_RMSE_A']:.6e} |")
        lines.append("")
    lines += [
             "Result: training-cell outputs and complete endpoint metrics are "
             "unchanged to floating-point precision; exact periodic tiling "
             "consistency (now satisfied by candidate, violated by relative "
             "cutoff) is fixed mathematically.", "",
             "## 3. Supercell single-step and short-rollout physics", ""]
    if sg:
        for system in ("water", "quartz"):
            lines += [f"### {system.capitalize()} single-step (50 transitions)", "",
                      "| variant | supercell pos RMSE (Å) | supercell vel RMSE "
                      "(Å/fs) | original-size candidate-ref pos (Å) |",
                      "|---|---:|---:|---:|"]
            for v in ("A", "orig_B", "fixed_B", "orig_C", "fixed_C"):
                s = sg["single_step"][system].get(v)
                o = sg["original_size_single_step"][system].get(v)
                if not s or not o:
                    continue
                lines.append(
                    f"| {v} | {s['position_RMSE_A']:.5f} | "
                    f"{s['velocity_RMSE_A_fs']:.5f} | "
                    f"{o['position_RMSE_A']:.5f} |")
            lines += ["", f"### {system.capitalize()} spectral coverage / "
                      "residual strength and 200-step short rollout", "",
                      "| variant | operator | K | k cutoff (Å⁻¹) | "
                      "residual scalar RMS | RDF RMSE | key physics |",
                      "|---|---|---:|---:|---:|---|---|"]
            for v in ("A", "orig_B", "fixed_B", "orig_C", "fixed_C"):
                r = residual[system].get(v)
                ro = sg["rollouts"][system].get(v)
                if not r or not ro:
                    continue
                rm = "/".join(f"{x:.3f}" for x in
                              ro["RDF_RMSE_vs_supercell_reference"].values())
                if system == "water":
                    kp = ro["kinetic_partition_eV"]
                    phys = (f"trans/rot/int {kp['translation_eV']:.2f}/"
                            f"{kp['rotation_eV']:.2f}/{kp['internal_eV']:.2f} eV; "
                            f"MSD1ps {ro['extra']['oxygen_msd_1ps_A2']:.2f} Å²")
                else:
                    phys = (f"Si MSD {ro['extra']['silicon_msd_end_A2']:.3f} Å²; "
                            f"Si–O {ro['geometry']['Si_O_nearest_A'][0]:.3f} Å")
                lines.append(
                    f"| {v} | {r['operator']} | {r['n_modes']} | "
                    f"{r.get('k_max_Ainv', 0):.4f} | "
                    f"{r['rms_residual_scalar']:.5f} | {rm} | {phys} |")
            lines.append("")
    if medium:
        lines += ["## 4. Medium-duration rollouts (Water 50 ps, Quartz 100 ps)", ""]
        for system in ("water", "quartz"):
            if not medium.get(system):
                continue
            lines += [f"### {system.capitalize()}", "",
                      "| variant | duration (ps) | T (K) | RDF RMSE | "
                      "key physics |", "|---|---:|---:|---|---|"]
            for v, r in medium[system].items():
                rm = "/".join(f"{x:.3f}" for x in
                              r["RDF_RMSE_vs_supercell_reference"].values())
                if system == "water":
                    kp = r["kinetic_partition_eV"]
                    phys = (f"trans/rot/int {kp['translation_eV']:.2f}/"
                            f"{kp['rotation_eV']:.2f}/{kp['internal_eV']:.2f}; "
                            f"MSD1/10/end "
                            f"{r['extra']['msd_1ps_A2']:.2f}/"
                            f"{r['extra']['msd_10ps_A2']:.2f}/"
                            f"{r['extra']['msd_end_A2']:.2f} Å²")
                else:
                    phys = (f"Si MSD {r['extra']['silicon_msd_end_A2']:.3f} Å²; "
                            f"min Si–O {r['extra']['min_SiO_A']:.2f} Å")
                lines.append(
                    f"| {v} | {r['duration_ps']:.1f} | "
                    f"{r['T_K']['mean']:.2f} ± {r['T_K']['std']:.2f} | "
                    f"{rm} | {phys} |")
            lines.append("")

    # Wavevector collective dynamics error table
    if wave:
        lines += ["## 5. Collective density/velocity correlations at shared physical k", "",
                  "Species density: Water O, Quartz Si. Reference supercell mean "
                  "over the three shared wavevectors; model medium trajectories "
                  "evaluated with the same definition. Error = RMS difference "
                  "of k-mean F(k, t) from supercell Reference MD over shared "
                  "lags {0.2,0.5,1.0} ps.", "",
                  "| system | variant/kind | frames | dt (ps) | "
                  "F RMSE vs ref supercell | F(0.5 ps) model/ref |",
                  "|---|---|---:|---:|---:|---|"]
        out["wavevector_errors"] = {}
        for system in ("water", "quartz"):
            ref = wave["reference"][system]
            refm = ref["summary"].get("supercell_mean", {})
            lags = [0.2, 0.5, 1.0]
            for variant, kinds in wave.get("models", {}).get(system, {}).items():
                for kind, data in kinds.items():
                    mf = data.get("mean_F", {})
                    common = [l for l in lags
                              if str(l) in mf and str(l) in refm.get("F", {})]
                    if not common:
                        continue
                    err = math.sqrt(np.mean([
                        (mf[str(l)] - refm["F"][str(l)]) ** 2
                        for l in common]))
                    f05 = (f"{mf.get('0.5', float('nan')):.3f}/"
                           f"{refm.get('F', {}).get('0.5', float('nan')):.3f}")
                    out["wavevector_errors"].setdefault(system, {})[
                        f"{variant}_{kind}"] = {
                        "F_RMSE": err, "lags": common}
                    lines.append(
                        f"| {system} | {variant} {kind} | "
                        f"{data['frames_sampled']} | {data['dt_ps']:.3f} | "
                        f"{err:.3f} | {f05} |")
        lines.append("")
    lines += [
        "## 6. Parameters, memory and cost", "",
        "Learned parameters are unchanged by the candidate: `2,365,642` total "
        "(spectral module `8,026`) for B/C; A has `2,357,616`. The candidate "
        "adds no parameters. On 2×2×2 cells the selected mode count increases "
        "(Water 32→256, Quartz 18→142), raising spectral residual strength and "
        "phase computation cost, while total peak allocated GPU memory in the "
        "benchmark remains dominated by the local graph "
        "(~1.1 GB Water / ~0.34 GB Quartz including graph/model; spectral "
        "transient allocation does not raise total peak). Measured CPU/GPU "
        "forward timings are in `size_generalization/spectral_operator_benchmark.json` "
        "and `spectral_residual_strength.json` (shared-server contention makes "
        "absolute wall times noisy; relative overhead is small compared with "
        "local message passing).", "",
        "## 7. Contribution judgment", "",
        "- **Training-cell strict compatibility:** supported (module and full "
        "model endpoint outputs unchanged to `~2e-7`, full 1000-frame TEST "
        "metrics identical).",
        "- **Exact periodic tiling consistency:** supported (candidate satisfies "
        "it; frozen relative-cutoff operator violates it; tests pass).",
        "- **Independent supercell physical fidelity:** system-dependent. "
        "For Water medium 50 ps, fixed_B improves over original B in RDF "
        "(O–O RMSE 0.033 vs 0.056), kinetic partition (20.89/20.17/18.59 vs "
        "21.63/20.61/17.10 eV; reference 19.91/19.88/19.63), MSD magnitude "
        "(79.3 vs 112.1 Å² at 50 ps; reference-matched scale) and shared-k "
        "density/velocity correlation error (F RMSE 0.026 vs 0.045). For "
        "Quartz, fixed_B improves 6 ps RDF/MSD and 100 ps Si–O RDF (0.859 vs "
        "1.009) over original B, but 100 ps collective wavevector correlation "
        "error is worse (0.158 vs 0.027) and Si MSD is larger (0.086 vs "
        "0.059 Å²); overall Quartz is mixed. 50 ps Water is not sufficient "
        "for a converged long-time diffusion claim.",
        "- **Decision:** the candidate is mathematically preferable for "
        "non-training cells (exact training-cell compatibility and exact "
        "tiling consistency fixed) and shows a meaningful Water medium-time "
        "physics improvement, but Quartz results are mixed and long-time "
        "evidence is incomplete. Keep it as a scale-consistency candidate/"
        "mechanism result; do not automatically replace the frozen B/C "
        "method or claim general long-time size generalization.", ""]
    (ROOT / "SPECTRAL_SCALE_VALIDATION.md").write_text("\n".join(lines) + "\n")
    (ROOT / "SPECTRAL_SCALE_VALIDATION.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()
