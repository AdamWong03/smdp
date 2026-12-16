"""Build Round-10 collective-dynamics report from cached analysis JSON."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAG_KEYS = ("0.1", "0.2", "0.3", "0.5", "0.7", "1.0", "1.5", "2.0")


def load():
    return json.load(open(ROOT / "ROUND10_COLLECTIVE_DYNAMICS.json"))


def compare_model(ref, mod):
    """Shell-averaged RMSE at shared lags for F, CL, CT and spectra."""
    out = {}
    nshell = min(len(ref["shells"]), len(mod["shells"]))
    for field, label in (("F_selected_lags", "F"),
                         ("CL_selected_lags", "CL"),
                         ("CT_selected_lags", "CT")):
        errs_by_lag = {}
        per_shell = []
        for l in LAG_KEYS:
            errs = []
            for si in range(nshell):
                r = ref["shells"][si][field]["mean"].get(l)
                m = mod["shells"][si][field]["mean"].get(l)
                if r is not None and m is not None:
                    errs.append(m - r)
            if errs:
                errs_by_lag[l] = float(np.sqrt(np.mean(np.square(errs))))
        for si in range(nshell):
            r = ref["shells"][si][field]["mean"]
            m = mod["shells"][si][field]["mean"]
            d = [m[l] - r[l] for l in LAG_KEYS if l in r and l in m]
            if d:
                per_shell.append(float(np.sqrt(np.mean(np.square(d)))))
        out[f"{label}_RMSE_all_shells_lags"] = float(
            np.sqrt(np.mean([v ** 2 for v in errs_by_lag.values()]))) if errs_by_lag else None
        out[f"{label}_RMSE_by_lag"] = errs_by_lag
        out[f"{label}_RMSE_by_shell"] = per_shell
    # reference natural window variability at shared lags (mean window_std)
    F_win = []
    for l in LAG_KEYS:
        vals = [s["F_selected_lags"]["window_std"].get(l)
                for s in ref["shells"]]
        vals = [v for v in vals if v is not None]
        if vals:
            F_win.append(float(np.mean(vals)))
    out["reference_F_window_std_mean"] = float(np.mean(F_win)) if F_win else 0.0
    out["reference_n_windows"] = ref["n_windows"]
    out["model_n_windows"] = mod["n_windows"]
    # spectrum coarse RMSE if available
    sref = [s.get("spectrum_coarse_mean") for s in ref["shells"]]
    smod = [s.get("spectrum_coarse_mean") for s in mod["shells"]]
    if all(x is not None for x in sref + smod) and len(sref) == len(smod):
        out["spectrum_coarse_RMSE"] = float(np.sqrt(np.mean(
            np.square(np.asarray(smod) - np.asarray(sref)))))
    else:
        out["spectrum_coarse_RMSE"] = None
    return out


def main():
    data = load()
    ds = data["datasets"]
    comparisons = {}
    # reference keys
    refs = {
        "water_super": "water_super_reference_500ps",
        "water_prim": "water_prim_reference_2p5ns",
        "quartz_super": "quartz_super_reference_200ps",
    }
    for family, refname in refs.items():
        if refname not in ds:
            continue
        ref = ds[refname]
        for name, mod in ds.items():
            if name == refname or not name.startswith(family + "_"):
                continue
            if mod["system"] != ref["system"]:
                continue
            comparisons[name] = compare_model(ref, mod)
    # Quartz primitive no reference: compare correlation shape to supercell ref
    if "quartz_super_reference_200ps" in ds:
        qref = ds["quartz_super_reference_200ps"]
        for name, mod in ds.items():
            if name.startswith("quartz_prim_"):
                comparisons[name] = compare_model(qref, mod)
    lines = ["# ROUND10_COLLECTIVE_DYNAMICS", "",
             "Round-10 task 2: collective density/velocity dynamics across "
             "wavevector shells, directions, time windows and independent "
             "trajectories. Species density: Water O, Quartz Si. F is the "
             "connected normalized intermediate scattering function "
             "`F_conn(k,tau)=Re<drho_k(t+tau)drho_k*(t)>/<|drho_k|^2>`; "
             "CL/CT are normalized longitudinal/transverse velocity-current "
             "correlations. Shell averages include all reciprocal directions "
             "in each shell. Spectrum is a normalized Hann-windowed FFT of "
             "drho_k(t); it is a collective density spectrum and is not "
             "interpreted as a phonon mode decomposition.", "",
             "## Reciprocal shells", ""]
    for system in ("water", "quartz"):
        shells = data["shells"].get(system, [])
        lines.append(f"- {system}: " + ", ".join(
            f"|k|={s['k_norm_Ainv']:.4f} Å⁻¹ (mult {s['multiplicity']})"
            for s in shells))
    lines += ["", "## Per-dataset window-averaged summary", "",
              "`F0.5/F1` are connected density correlations at 0.5/1 ps; "
              "`CL0.5/CT0.5` velocity correlations; `Sconn` static connected "
              "structure factor per species atom; `bgfrac` coherent static "
              "background fraction; `dir_std` directional spread of F(0.5); "
              "`peak` density-spectrum peak (ps⁻¹). `wstd` is reference-"
              "window variation (zero for a single 50/500 ps model window); "
              "`bstd` is within-trajectory block variation.", ""]
    for name, v in sorted(ds.items()):
        lines += [f"### {name}", "",
                  f"{v['system']} {v['role']}; sampled frames {v['n_frames_sampled']}, "
                  f"duration {v['duration_ps']:.1f} ps, dt {v['dt_ps']:.3f} ps, "
                  f"windows {v['n_windows']} × {v['window_ps']:.0f} ps "
                  f"(blocks {v['block_ps']:.0f} ps).", "",
                  "| shell | mult | Sconn | bgfrac | F0.5 (wstd/bstd) | "
                  "F1 | CL0.5 | CT0.5 | dir_std F0.5 | peak (ps⁻¹) |",
                  "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
        for s in v["shells"]:
            def fval(field, lag):
                x = s[field]
                return x["mean"].get(lag)
            dir_std = s["directional_spread_F"].get("0.5", 0.0)
            peak = s["spectrum_peak"].get("mean")
            lines.append(
                f"| {s['k_norm_Ainv']:.4f} | {s['multiplicity']} | "
                f"{s['static_S_connected']['mean']:.4f} | "
                f"{s['static_background_fraction']['mean']:.4f} | "
                f"{fval('F_selected_lags','0.5'):.3f} "
                f"({s['F_selected_lags']['window_std'].get('0.5',0):.3f}/"
                f"{s['F_selected_lags']['block_std'].get('0.5',0):.3f}) | "
                f"{fval('F_selected_lags','1.0'):.3f} | "
                f"{fval('CL_selected_lags','0.5'):.3f} | "
                f"{fval('CT_selected_lags','0.5'):.3f} | "
                f"{dir_std:.3f} | {peak if peak is None else round(peak,2)} |")
        lines.append("")
    lines += ["## Model vs reference comparison", "",
              "RMSE is shell- and lag-averaged (lags 0.1–2 ps); `by shell` "
              "shows shell-resolved F RMSE; `ref win std` is the mean natural "
              "F window-to-window standard deviation of the same-length "
              "Reference MD windows.", "",
              "| dataset | F RMSE (0.1–2 ps) | F by shell | CL RMSE | CT RMSE | "
              "spectrum RMSE | ref window std | model/ref windows |",
              "|---|---:|---|---:|---:|---:|---:|---|"]
    for name, c in comparisons.items():
        by_shell = "/".join(f"{x:.3f}" for x in c["F_RMSE_by_shell"])
        lines.append(
            f"| {name} | {c['F_RMSE_all_shells_lags']:.3f} | {by_shell} | "
            f"{c['CL_RMSE_all_shells_lags']:.3f} | "
            f"{c['CT_RMSE_all_shells_lags']:.3f} | "
            f"{c['spectrum_coarse_RMSE']:.3f} | "
            f"{c['reference_F_window_std_mean']:.3f} | "
            f"{c['model_n_windows']}/{c['reference_n_windows']} |")
    lines += ["", "## Interpretation boundaries", "",
              "- Water supercell 500 ps (10 equal 50 ps windows): fixed_B has "
              "the lowest shell-averaged F RMSE (0.036) versus orig_B (0.083) "
              "and A (0.104); fixed_B is lower than orig_B and A in all four "
              "shells, and also lowest for CL (0.014 vs 0.017/0.046), CT "
              "(0.011 vs 0.039/0.102) and density-spectrum RMSE (0.005 vs "
              "0.008/0.009). The same-length Reference MD 50 ps windows have "
              "natural F window std 0.027, so fixed_B residual is ~1.3× "
              "natural window fluctuation versus ~3.1× (orig_B) and ~3.8× (A). "
              "The earlier 50 ps runs show the same ordering (F 0.049 vs "
              "0.088/0.078) with fixed_B lower in 3/4 shells.",
              "- Water primitive (independent 500 ps windows/states): original "
              "B tracks the primitive Reference MD (F RMSE 0.019), A is slow "
              "(0.116), independent B is slow (0.089 at both VAL0/VAL600), and "
              "independent C is much slower (0.233), matching the diffusion/"
              "kinetic-partition ordering across independent trajectories and "
              "initial states.",
              "- Quartz: the triclinic cell representation has anisotropic "
              "reciprocal shells (multiplicities 2 or 4), so anisotropy is "
              "explicitly captured by per-shell values and direction-resolved "
              "entries (identical ±k pairs have zero intra-shell spread); "
              "connected density correlation subtracts the static density "
              "background, whose fraction is reported per shell (up to ~0.20 "
              "for one supercell fixed_B shell). Supercell model F RMSE vs "
              "200 ps Reference MD is 0.30–0.35 with 2 model / 4 reference "
              "windows; primitive-model comparisons are descriptive only "
              "(no matched primitive long Reference MD). No claim is made that "
              "spectrum features are phonon modes.",
              "- Block std describes within-trajectory time-block variation; "
              "window std across equal-length Reference MD windows describes "
              "natural finite-window fluctuation. Time blocks are not "
              "independent training or simulation replicates.",
              ""]
    (ROOT / "ROUND10_COLLECTIVE_DYNAMICS.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND10_COLLECTIVE_DYNAMICS_SUMMARY.json").write_text(
        json.dumps({"comparisons": comparisons,
                    "shells": data["shells"]}, indent=2) + "\n")
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()
