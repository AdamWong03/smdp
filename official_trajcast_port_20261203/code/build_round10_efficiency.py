"""Build Round-10 efficiency accounting for fixed physical operator."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg = json.load(open(ROOT / "configs/spectral_fixed_physical.json"))
    res = json.load(open(ROOT / "size_generalization/spectral_residual_strength.json"))
    bench = json.load(open(ROOT / "size_generalization/spectral_operator_benchmark.json"))
    sup = ROOT / "ROUND10_WATER_SUPER_500PS_ANALYSIS.json"
    supdata = json.load(open(sup)) if sup.exists() else {"models": {}}
    lines = ["# ROUND10_EFFICIENCY", "",
             "Round-10 section 6 efficiency accounting for the fixed physical "
             "wavevector operator and matched protocol controls.", "",
             "## Mode counts and explicit physical cutoff", "",
             "| system | primitive cell modes (relative / fixed) | "
             "2x2x2 supercell modes (relative / fixed) | fixed cutoff (Å⁻¹) | "
             "K_train (fixed normalization) |",
             "|---|---:|---:|---:|---:|"]
    for system, label in (("water", "Water"), ("quartz", "Quartz")):
        s = cfg[system]
        # primitive relative count is equal to K_train for the training cell
        rel_count = 32 if system == "water" else 18
        lines.append(
            f"| {label} | {s['training_mode_count_K_train']} / "
            f"{s['training_mode_count_K_train']} | {rel_count} / "
            f"{s['supercell_2x2x2_mode_count']} | "
            f"{s['physical_cutoff_Ainv']:.6f} | "
            f"{s['training_mode_count_K_train']} |")
    lines += ["",
              "Water supercell mode growth is exactly 8× (32→256); Quartz is "
              "7.89× (18→142). The fixed cutoff is determined once from the "
              "training cell; target-cell reciprocal integer enumeration uses "
              "`|n_i| <= cutoff ||a_i||/(2π)` with no fixed max-index cap. "
              "Relative-cutoff B keeps K=32/18 while halving physical k_max on "
              "a 2×2×2 cell.", "",
              "## Residual strength and forward-step benchmark", "",
              "| system | variant | operator | modes | residual scalar RMS | "
              "relative scalar residual | GPU forward median (ms) | "
              "peak allocated (MB) |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for system in ("water", "quartz"):
        for v in ("A", "orig_B", "fixed_B"):
            r = res[system][v]
            b = bench[system][v]
            lines.append(
                f"| {system} | {v} | {r['operator']} | {r['n_modes']} | "
                f"{r['rms_residual_scalar']:.5f} | "
                f"{r.get('relative_scalar_residual', 0):.4f} | "
                f"{b['forward_ms_median']:.2f} | "
                f"{b['cuda_peak_allocated_MB']:.1f} |")
    lines += ["",
              "The candidate adds no learned parameters: B/C has 2,365,642 "
              "total (spectral module 8,026, 0.34%); A has 2,357,616. The "
              "spectral Fourier phase/aggregation cost grows with the number of "
              "selected modes K (and target atom count N): phase construction "
              "is O(NK), coefficient aggregation/reconstruction O(NKC) for "
              "channel dimension C. With a fixed physical cutoff, K grows with "
              "cell volume (∝ 8× for 2×2×2 in 3D in the continuum limit; "
              "actual counts above are 8× / 7.89×), so the asymptotic step cost "
              "is not linear in N. Keeping parameters constant or reporting "
              "only two sizes does not prove linear computational scaling.",
              "", "## Full rollout timing (shared GPU, noisy)", "",
              "| config | 500 ps complete | full-step seconds (from log) |",
              "|---|---|---:|"]
    found = False
    for name in ("A", "orig_B", "fixed_B"):
        if name in supdata.get("models", {}):
            t = supdata["models"][name].get("timing") or {}
            st = t.get("seconds_per_step")
            found = True
            lines.append(f"| {name} | yes | "
                         f"{'NA' if st is None else f'{st:.4f}'} |")
    if not found:
        lines.append("| A/orig_B/fixed_B | pending | pending |")
    lines += ["",
              "Full-step timings come from the 500 ps launch logs and include "
              "thermostat, graph construction, model and output I/O; they are "
              "affected by shared-GPU contention and must not be used as a "
              "clean scaling law. The forward benchmark above is the matched "
              "operator comparison.",
              "", "## Formal Water VAL300/VAL900 matched controls", "",
              "B/C VAL300 and VAL900 2.5 ns controls were launched under the "
              "same `round6-com-v1` protocol and pre-fixed initial states "
              "(seed 42). They are additional initial-state controls, not "
              "independent training seeds or independent thermostat seeds; "
              "within-trajectory time blocks are not independent replicates. "
              "If not complete at report time they are labeled running/partial "
              "and are not mixed into the completed VAL0/VAL600 statistics.",
              ""]
    (ROOT / "ROUND10_EFFICIENCY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
