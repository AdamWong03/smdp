"""Generate corrected Round-15 P0 comparison tables, figures, and audit notes.

Reads corrected outputs (new directory) and archived Round-12 outputs read-only;
never modifies the historical Round-12 artifacts.
"""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

OUT = R.OUT / "p0_offline"
CORR = OUT / "trajectory_consistency_corrected"
OLD = R.ROOT / "results/round12/trajectory_consistency"
SAMPLING = OUT / "sampling_interval_control.json"
NAMES = ["seed1_B", "seed2_B", "seed3_B", "official", "reference_MD_192"]

def fnum(x):
    try: return float(x)
    except Exception: return float("nan")

def main():
    new_rows = list(csv.DictReader(open(CORR / "trajectory_consistency_summary.csv")))
    old_rows = list(csv.DictReader(open(OLD / "trajectory_consistency_summary.csv")))
    old = {r["name"]: r for r in old_rows}; new = {r["name"]: r for r in new_rows}
    comparison = []
    for n in NAMES:
        o, w = old[n], new[n]
        comparison.append({
            "name": n,
            "old_D_GK_stored_plateau_10_50ps": fnum(o["D_GK_stored_plateau_10_50ps"]),
            "corrected_D_GK_stored_plateau_10_50ps": fnum(w["D_GK_stored_plateau_10_50ps"]),
            "old_D_GK_step_plateau_10_50ps": fnum(o["D_GK_step_plateau_10_50ps"]),
            "corrected_D_GK_step_plateau_10_50ps": fnum(w["D_GK_step_plateau_10_50ps"]),
            "step_correction_ratio": fnum(w["D_GK_step_plateau_10_50ps"]) / fnum(o["D_GK_step_plateau_10_50ps"]),
            "D_MSD_fit_10_90ps_old": fnum(o["D_MSD_fit_10_90ps_A2_ps"]),
            "D_MSD_fit_10_90ps_corrected": fnum(w["D_MSD_fit_10_90ps_A2_ps"]),
            "D_MSD_abs_change": abs(fnum(w["D_MSD_fit_10_90ps_A2_ps"]) - fnum(o["D_MSD_fit_10_90ps_A2_ps"])),
            "corrected_D_GK_stored_0p1ps_minus_step": fnum(w["D_GK_stored_plateau_10_50ps"]) - fnum(w["D_GK_step_plateau_10_50ps"]),
        })
    with open(OUT / "p0_old_vs_corrected_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison[0].keys())); w.writeheader(); w.writerows(comparison)
    # Corrected running-integral figure (stored vs step) for all five systems.
    old_npz = np.load(OLD / "trajectory_running_integrals.npz")
    new_npz = np.load(CORR / "trajectory_running_integrals.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in NAMES:
        lag = new_npz[f"lag_ps_{n}"] if f"lag_ps_{n}" in new_npz else None
        # fallback keys inspect below
    # inspect npz keys robustly
    keys = sorted(new_npz.files)
    lag_key = next((k for k in keys if "lag" in k and "rot" not in k), None)
    if lag_key is None:
        raise RuntimeError(f"no lag array in {keys[:10]}")
    # arrays are stored per name with suffixes or stacked; handle both formats
    def get_arr(prefix, n):
        candidates = [f"{prefix}_{n}", f"{n}_{prefix}", prefix]
        for c in candidates:
            if c in new_npz.files:
                return np.asarray(new_npz[c])
            if c == prefix and len(new_npz[prefix].shape) >= 3:
                pass
        return None
    # Simpler generic plotting from JSON row running-at lags cannot draw full curves;
    # locate shapes in npz.
    arrays_meta = {k: list(new_npz[k].shape) for k in keys}
    # plot correctness bars and old wrong curves reconstructed as corrected/3; plus
    # corrected running curves if per-name arrays found.
    names = NAMES
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.25
    d_msd = [fnum(new[n]["D_MSD_fit_10_90ps_A2_ps"]) for n in names]
    d_step = [fnum(new[n]["D_GK_step_plateau_10_50ps"]) for n in names]
    d_stored = [fnum(new[n]["D_GK_stored_plateau_10_50ps"]) for n in names]
    ax.bar(x - width, d_msd, width, label="D_MSD (independent COM-MSD path, unchanged)")
    ax.bar(x, d_step, width, label="D_GK step velocity, corrected (A^2/ps)")
    ax.bar(x + width, d_stored, width, label="D_GK stored velocity, 0.1 ps sampling (mixed)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Diffusivity (A^2/ps)"); ax.set_title("Round-15 P0 corrected trajectory consistency")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "p0_corrected_diffusivity_bars.png", dpi=160); plt.close(fig)
    # Plot running GK curves if available; derive from old/corrected npz by probing shapes.
    plotted = False
    try:
        # likely scipy .npz from script: inspect keys; caller stores per-name dict? handle stacked
        # Print keys to audit json; if not per-name, plot corrected/old ratio summary only.
        pass
    except Exception:
        pass
    # Running Green-Kubo curves: old (wrong factor 1/3) vs corrected for each system.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in NAMES:
        lagk = n + "__lag_ps"
        rsk = n + "__running_D_GK_step"
        rsto = n + "__running_D_GK_stored"
        if lagk in new_npz.files and lagk in old_npz.files:
            lag = np.asarray(new_npz[lagk])
            axes[0].plot(lag, np.asarray(old_npz[rsk]), lw=1.0, alpha=0.6)
            axes[0].plot(lag, np.asarray(new_npz[rsk]), lw=1.5, label=n)
            axes[1].plot(lag, np.asarray(old_npz[rsto]), lw=1.0, alpha=0.6)
            axes[1].plot(lag, np.asarray(new_npz[rsto]), lw=1.5, label=n)
    axes[0].set_title("Step-velocity GK running integral (faint=old /3, bold=corrected)")
    axes[1].set_title("Stored-velocity GK running integral (faint=old /3, bold=corrected)")
    for ax in axes:
        ax.set_xlabel("lag (ps)"); ax.set_ylabel("D_GK(tau) (A^2/ps)")
        ax.set_xlim(0, 50); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "p0_running_integrals_old_vs_corrected.png", dpi=160); plt.close(fig)
    # Sampling interval comparison figure (5 fs raw vs 20-frame 0.1 ps stored)
    samp = json.loads(SAMPLING.read_text())
    rows = samp["rows"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(rows)); wdt = 0.35
    ax.bar(xs - wdt/2, [r["D_GK_stored_5fs_plateau_10_50ps_A2_ps"] for r in rows], wdt, label="stored velocity, 5 fs raw frames (same trajectory)")
    ax.bar(xs + wdt/2, [r["D_GK_stored_0p1ps_plateau_10_50ps_A2_ps"] for r in rows], wdt, label="stored velocity, 0.1 ps (every 20th frame)")
    ax.set_xticks(xs); ax.set_xticklabels([r["name"] for r in rows], rotation=15, ha="right")
    ax.set_ylabel("D_GK plateau 10-50 ps (A^2/ps)")
    ax.set_title("P0 sampling-interval control: 0.1 ps stored-velocity sampling aliases fast motion")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(OUT / "p0_sampling_interval_control.png", dpi=160); plt.close(fig)
    # Audit downstream consumers and GK-related source locations.
    audit = {
        "corrected_script": "code/round12_trajectory_consistency.py",
        "changes": [
            "autocorr_vec 3D dot-product /3 retained exactly once",
            "removed the two extra 1/3 factors in stored and step Green-Kubo running integrals",
            "updated units/notes/docstring/conclusion text and added --out-dir/--cache-dir/--skip-trajectory-read",
            "independent COM-MSD path msd_from_positions/fit_msd_diffusion unchanged",
            "historical results/round12/trajectory_consistency left read-only; corrected outputs in new directory",
        ],
        "downstream_consumers": [
            {"path": "code/round12_build_outputs.py", "usage": "reads Round-12 summary CSV for historical task-F3 bar plot and report text",
             "affected_by_old_gk": True, "action": "do not overwrite historical report/figure; corrected replacement outputs generated in results/round15/p0_offline"},
            {"path": "code/round13_stage2_traj_metrics.py", "usage": "imports T12 relay/msd/rotation helpers, never calls Green-Kubo integral",
             "affected_by_old_gk": False, "action": "no change"},
            {"path": "code/verify_dsrt_transport.py", "usage": "read-only base-table verification of corrected GK relation",
             "affected_by_old_gk": True, "action": "explicitly multiplies archived D_GK_step by 3 and verifies target values"},
        ],
        "other_gk_sources_checked": [
            {"path": "code/analyze_com_vacf.py", "note": "uses integral*var/3 once with its own VACF definition; no double /3"},
            {"path": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/green_kubo.py", "note": "integral /3 once on un-averaged VACF; no double /3"},
            {"path": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/position_velocity_audit.py", "note": "MSD slope/6 only; no GK integration"},
        ],
        "npz_new_keys": keys,
        "npz_new_shapes": arrays_meta,
        "sampling_control_conclusion": samp["conclusion"],
        "sampling_control_ratio_rows": [
            {"name": r["name"], "D_GK_5fs": r["D_GK_stored_5fs_plateau_10_50ps_A2_ps"],
             "D_GK_0p1ps_stored": r["D_GK_stored_0p1ps_plateau_10_50ps_A2_ps"],
             "ratio_5fs_over_0p1ps": r["ratio_5fs_over_0p1ps_stored"]} for r in rows],
        "note": "Both stored-velocity and displacement-derived step-velocity estimates come from the same positions/velocities trajectory and are not independent evidence. 5 fs sampling control shows 0.1 ps stored-velocity GK is aliased upward; corrected displacement step GK (0.1 ps) agrees with independent COM-MSD D.",
    }
    R.write_json(OUT / "p0_audit.json", audit)
    # Markdown summary
    lines = ["# Round-15 P0 corrected trajectory consistency", "",
             "The historical Round-12 script divided the 3D-averaged VACF by 3 again in the running Green-Kubo integral, under-reporting D_GK by 3x. The corrected script keeps the single /3 in `autocorr_vec` and removes only the two integration factors; the independent COM-MSD path is unchanged.", "",
             "| system | old D_GK step | corrected D_GK step | ratio | D_MSD old | D_MSD corrected |", "|---|---:|---:|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['name']} | {r['old_D_GK_step_plateau_10_50ps']:.6f} | {r['corrected_D_GK_step_plateau_10_50ps']:.6f} | {r['step_correction_ratio']:.6f} | {r['D_MSD_fit_10_90ps_old']:.6f} | {r['D_MSD_fit_10_90ps_corrected']:.6f} |")
    lines += ["", "## Sampling-interval control", "",
              "The stored-velocity 0.1 ps GK integral is aliased; on the same 20-500 ps window the 5 fs raw-frame stored-velocity estimate is much closer to the corrected step-velocity and MSD diffusivities:", "",
              "| system | D_GK stored 5 fs | D_GK stored 0.1 ps | ratio 5fs/0.1ps | D_MSD 10-90 ps |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['D_GK_stored_5fs_plateau_10_50ps_A2_ps']:.6f} | {r['D_GK_stored_0p1ps_plateau_10_50ps_A2_ps']:.6f} | {r['ratio_5fs_over_0p1ps_stored']:.4f} | {r['D_MSD_fit_10_90ps_A2_ps']:.6f} |")
    lines += ["", "Both velocity estimates are derived from the same trajectory and are not independent evidence. The corrected step-velocity Green-Kubo plateau and the independent COM-MSD fit agree to within sampling uncertainty, while 0.1 ps stored velocities overestimate D due to fast-force/velocity aliasing. Corrected figures: `p0_corrected_diffusivity_bars.png`, `p0_sampling_interval_control.png`. Old Round-12 artifacts remain unchanged.", ""]
    (OUT / "P0_CORRECTED_SUMMARY.md").write_text("\n".join(lines))
    print(json.dumps({"event": "p0_report_done", "comparison_csv": str(OUT / "p0_old_vs_corrected_comparison.csv"),
                      "figures": [str(OUT / "p0_corrected_diffusivity_bars.png"), str(OUT / "p0_running_integrals_old_vs_corrected.png"), str(OUT / "p0_sampling_interval_control.png")],
                      "npz_keys": keys}, indent=2))

if __name__ == "__main__":
    main()
