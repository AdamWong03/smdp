"""Build Round-10 task-3 training-seed sensitivity report."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = ("original", "independent")
RUNS = {
    "original": "runs/dsrt_c_v2_water_B_50k",
    "independent": "runs/dsrt_independent_water_B_50k",
}
STAGE_FILES = {
    "epoch_0020": "checkpoints/epoch_0020.pt",
    "epoch_0040": "checkpoints/epoch_0040.pt",
    "epoch_0060": "checkpoints/epoch_0060.pt",
    "best": "best.pt",
    "last": "last.pt",
}
NVT_STAGES = ("epoch20", "epoch40", "epoch60", "best")
SS_KEY = {"epoch20": "epoch_0020", "epoch40": "epoch_0040",
          "epoch60": "epoch_0060", "best": "best"}


def load_history():
    out = {}
    for seed in SEEDS:
        hs = [json.loads(l) for l in open(ROOT / RUNS[seed] / "history.jsonl")]
        best = min(hs, key=lambda h: h["validation"]["selection_loss"])
        out[seed] = {
            "best_epoch": int(best["epoch"]),
            "best_steps": int(best.get("optimizer_steps", 0)),
            "best_val_loss": float(best["validation"]["selection_loss"]),
            "by_epoch": {int(h["epoch"]): h for h in hs},
        }
    return out


def nvt_summary(seed, stage):
    d = ROOT / f"results/round10_training_seed_nvt/{seed}_{stage}_val0_50ps"
    if not (d / "analysis_v2.json").exists():
        return None
    a = json.load(open(d / "analysis_v2.json"))
    c = json.load(open(d / "com_coupling.json"))
    e = json.load(open(d / "events.json"))
    b = a["oxygen_msd"]["blocks"]
    vacf = a.get("vacf")
    if vacf:
        lag = np.asarray(vacf["lag_fs"], dtype=float)
        val = np.asarray(vacf["value"], dtype=float)
        if val[0] != 0 and np.isfinite(val[0]):
            val = val / val[0]
        mask = lag <= 1000.0
        integ = float(np.trapezoid(val[mask], lag[mask]) * 1e-3)
        neg = np.where(val[1:] < 0)[0]
        zero = float(lag[neg[0] + 1]) if len(neg) else None
    else:
        integ = zero = None
    return {
        "n_frames": a["n_frames"], "duration_ps": a["duration_ps"],
        "T_K": a["temperature_K"]["production_mean"],
        "T_std_K": a["temperature_K"]["production_std"],
        "RDF_RMSE": a["rdf"]["rmse"],
        "KE_eV": a["kinetic_partition_eV"],
        "translation_KE_eV": a["kinetic_partition_eV"]["translation_eV"],
        "rotation_KE_eV": a["kinetic_partition_eV"]["rotation_eV"],
        "internal_KE_eV": a["kinetic_partition_eV"]["internal_eV"],
        "block_D_A2_per_ps": b["D_mean_A2_per_ps"],
        "block_D_std_A2_per_ps": b["D_std_A2_per_ps"],
        "D_fits": [{"interval": f"{f['start_ps']}-{f['stop_ps']}",
                     "D_A2_per_ps": f.get("D_A2_per_ps")}
                    for f in a["oxygen_msd"]["fits"]],
        "vacf_integral_0_1ps_fs": integ,
        "vacf_first_zero_fs": zero,
        "K_com_mean_eV": c["summary"]["K_com_mean"],
        "first_event_ps": e.get("first_sustained_exchange_ps"),
        "max_exchange_count": e.get("max_exchange_count"),
    }


def main():
    hist = load_history()
    ss = {}
    for seed in SEEDS:
        p = ROOT / f"ROUND10_TRAINING_SEED_SINGLE_STEP_{seed}.json"
        ss[seed] = json.load(open(p)) if p.exists() else {}
    nvt = {seed: {st: nvt_summary(seed, st) for st in NVT_STAGES}
           for seed in SEEDS}
    vpath = ROOT / "ROUND10_NVT_VACF.json"
    vacf_extra = json.load(open(vpath)) if vpath.exists() else {}
    for seed in SEEDS:
        for st in NVT_STAGES:
            if nvt[seed][st] is None:
                continue
            ex = vacf_extra.get(f"{seed}_{st}", {})
            nvt[seed][st]["com_vacf"] = ex.get("com_vacf")
            nvt[seed][st]["oxygen_vacf"] = ex.get("oxygen_vacf")
    # validation curve rows at stages
    stage_epoch = {
        "epoch_0020": 20, "epoch_0040": 40, "epoch_0060": 60,
        "last": 80,
    }
    rows_ss = []
    for seed in SEEDS:
        for stage, rec in ss[seed].items():
            if stage == "best":
                ep = hist[seed]["best_epoch"]
            else:
                ep = stage_epoch.get(stage)
            v = hist[seed]["by_epoch"].get(ep, {}).get("validation", {})
            r = dict(rec)
            r["seed"] = seed
            r["selected_epoch_from_val"] = hist[seed]["best_epoch"]
            r["validation_epoch"] = ep
            r["validation_selection_loss"] = v.get("selection_loss")
            r["validation_position_RMSE_A"] = v.get("position_RMSE_A")
            r["validation_velocity_RMSE_A_fs"] = v.get("velocity_RMSE_A_fs")
            rows_ss.append(r)
    # NVT joins
    nvt_rows = []
    for seed in SEEDS:
        for st in NVT_STAGES:
            r = nvt[seed][st]
            if r is None:
                continue
            sub = next((x for x in rows_ss
                        if x["seed"] == seed and x["stage"] == SS_KEY[st]), {})
            nvt_rows.append({"seed": seed, "stage": st, **r,
                             "single_step_position_RMSE_A":
                                 sub.get("position_RMSE_A"),
                             "single_step_velocity_RMSE_A_fs":
                                 sub.get("velocity_RMSE_A_fs"),
                             "mass_weighted_selection_loss":
                                 sub.get("mass_weighted_selection_loss"),
                             "spectral_relative_scalar":
                                 (sub.get("spectral_residual") or {}).get(
                                     "relative_scalar_residual"),
                             })
    # correlations across stages/seeds (not independent seeds)
    def corr(key1, key2, rows=None):
        xs, ys = [], []
        for r in (rows if rows is not None else nvt_rows):
            x = r.get(key1)
            y = r.get(key2)
            if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                xs.append(x); ys.append(y)
        if len(xs) < 3 or np.std(xs) == 0 or np.std(ys) == 0:
            return None
        return {"pearson_r": float(np.corrcoef(xs, ys)[0, 1]), "n": len(xs)}

    # internal KE bias vs NVT internal KE
    for r in nvt_rows:
        sub = next((x for x in rows_ss
                    if x["seed"] == r["seed"] and x["stage"] == SS_KEY[r["stage"]]), {})
        kp = (sub.get("kinetic_partition_eV") or {})
        r["single_step_internal_KE_bias_eV"] = (
            kp.get("internal", {}).get("bias_pred_minus_ref"))
        r["single_step_translation_KE_bias_eV"] = (
            kp.get("translation", {}).get("bias_pred_minus_ref"))

    # Add validation loss into NVT rows for correlation
    for r in nvt_rows:
        sub = next((x for x in rows_ss
                    if x["seed"] == r["seed"] and x["stage"] == SS_KEY[r["stage"]]), {})
        r["validation_selection_loss"] = sub.get("validation_selection_loss")
    pair_defs = [
        ("mass_weighted_loss_vs_nvt_block_D",
         "mass_weighted_selection_loss", "block_D_A2_per_ps"),
        ("single_step_vel_RMSE_vs_nvt_block_D",
         "single_step_velocity_RMSE_A_fs", "block_D_A2_per_ps"),
        ("single_step_pos_RMSE_vs_nvt_internal_KE",
         "single_step_position_RMSE_A", "internal_KE_eV"),
        ("single_step_internal_KE_bias_vs_nvt_internal_KE",
         "single_step_internal_KE_bias_eV", "internal_KE_eV"),
        ("validation_loss_vs_nvt_block_D",
         "validation_selection_loss", "block_D_A2_per_ps"),
    ]
    late_rows = [r for r in nvt_rows if r["stage"] != "epoch20"]
    corr_rows = {name: corr(a, b) for name, a, b in pair_defs}
    corr_late = {name: corr(a, b, late_rows) for name, a, b in pair_defs}

    lines = ["# ROUND10_TRAINING_SEED_REPORT", "",
             "Round-10 task 3: original vs independent Water B checkpoints, "
             "preselected training stages. Single-step diagnostics use the "
             "official 1250-frame VAL split only (no TEST selection); NVT "
             "stage runs are matched 50 ps trajectories from official VAL "
             "frame 0 with stored velocities under `round6-com-v1` "
             "(20 ps equilibration, 30 ps production).", "",
             "## Validation selection and curves", "",
             "| seed | selected best epoch (VAL) | steps | VAL selection loss | "
             "epoch 20 | epoch 40 | epoch 60 | epoch 80 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        h = hist[seed]
        def vl(ep):
            return h["by_epoch"].get(ep, {}).get("validation", {}).get(
                "selection_loss")
        lines.append(
            f"| {seed} | {h['best_epoch']} | {h['best_steps']} | "
            f"{h['best_val_loss']:.6e} | {vl(20):.6e} | {vl(40):.6e} | "
            f"{vl(60):.6e} | {vl(80):.6e} |")
    lines += ["", "The `best.pt` selection is the minimum official-VAL endpoint "
              "selection loss; TEST was read once per checkpoint and was not "
              "used to choose stages or checkpoints.", "",
              "## Single-step VAL diagnostics by stage", "",
              "| seed | stage | val loss | pos RMSE (Å) | vel RMSE (Å/fs) | "
              "H pos/vel | O pos/vel | trans/rot/int vel RMSE (Å/fs) | "
              "KE bias trans/rot/int (eV) | spectral rel scalar/vector | "
              "refinement corr RMS (Å, Å/fs) | refinement gain pos/vel |",
              "|---|---|---:|---:|---:|---|---|---|---|---|---|---|"]
    for r in rows_ss:
        per = r["per_species"]
        modes = r["molecular_mode_velocity_RMSE_A_fs"]
        kp = r["kinetic_partition_eV"]
        sp = r.get("spectral_residual") or {}
        ref = r["refinement"]
        lines.append(
            f"| {r['seed']} | {r['stage']} | "
            f"{r.get('validation_selection_loss') or 0:.6e} | "
            f"{r['position_RMSE_A']:.6e} | {r['velocity_RMSE_A_fs']:.6e} | "
            f"{per['H']['position_RMSE_A']:.3e}/{per['H']['velocity_RMSE_A_fs']:.3e} | "
            f"{per['O']['position_RMSE_A']:.3e}/{per['O']['velocity_RMSE_A_fs']:.3e} | "
            f"{modes['translation']:.3e}/{modes['rotation']:.3e}/{modes['internal']:.3e} | "
            f"{kp['translation']['bias_pred_minus_ref']:+.3e}/"
            f"{kp['rotation']['bias_pred_minus_ref']:+.3e}/"
            f"{kp['internal']['bias_pred_minus_ref']:+.3e} | "
            f"{sp.get('relative_scalar_residual', 0):.4f}/"
            f"{sp.get('relative_vector_residual', 0):.5f} | "
            f"{ref['correction_position_RMSE_A']:.3e}, "
            f"{ref['correction_velocity_RMSE_A_fs']:.3e} | "
            f"{ref['position_gain_fraction']:.3f}/{ref['velocity_gain_fraction']:.3f} |")
    lines += ["", "Proposal/refinement summary:", "",
              "| seed | stage | proposal pos/vel RMSE | final pos/vel RMSE | "
              "refinement position/velocity gain | mass-weighted sel loss |",
              "|---|---|---|---|---:|---:|"]
    for r in rows_ss:
        p = r["proposal"]; ref = r["refinement"]
        lines.append(
            f"| {r['seed']} | {r['stage']} | "
            f"{p['position_RMSE_A']:.3e}/{p['velocity_RMSE_A_fs']:.3e} | "
            f"{r['position_RMSE_A']:.3e}/{r['velocity_RMSE_A_fs']:.3e} | "
            f"{ref['position_gain_fraction']:.3f}/"
            f"{ref['velocity_gain_fraction']:.3f} | "
            f"{r['mass_weighted_selection_loss']:.6e} |")
    lines += ["", "## Matched 50 ps NVT stage evaluation", "",
              "| seed | stage | T (K) | O–O/O–H/H–H RDF | block D (Å²/ps) | "
              "D fits | trans/rot/int KE (eV) | COM VACF int 0–1 ps (ps) | "
              "COM VACF zero (ps) | event |",
              "|---|---|---:|---|---:|---|---:|---:|---:|---|"]
    for r in nvt_rows:
        rm = r["RDF_RMSE"]
        ke = r["KE_eV"]
        fits = "/".join("NA" if x["D_A2_per_ps"] is None else
                        f"{x['D_A2_per_ps']:.3f}" for x in r["D_fits"])
        lines.append(
            f"| {r['seed']} | {r['stage']} | {r['T_K']:.2f} ± {r['T_std_K']:.2f} | "
            f"{rm['O-O']:.4f}/{rm['O-H']:.4f}/{rm['H-H']:.4f} | "
            f"{r['block_D_A2_per_ps']:.4f} ± {r['block_D_std_A2_per_ps']:.4f} | "
            f"{fits} | {ke['translation_eV']:.3f}/{ke['rotation_eV']:.3f}/"
            f"{ke['internal_eV']:.3f} | "
            f"{(r.get('com_vacf') or {}).get('integral_0_1ps_ps', float('nan')):.4f} | "
            f"{(r.get('com_vacf') or {}).get('first_zero_ps', float('nan')) if (r.get('com_vacf') or {}).get('first_zero_ps') is not None else float('nan'):.2f} | "
            f"{'none' if r['first_event_ps'] is None else r['first_event_ps']} |")
    lines += ["", "## Stage-level correlations (descriptive; stages within two "
              "training seeds, not independent seeds)", "",
              "| pair | all 4 stages r (n) | late stages epoch40/60/best r (n) |",
              "|---|---:|---:|"]
    for k, v in corr_rows.items():
        vl = corr_late[k]
        lines.append(
            f"| {k} | {v['pearson_r']:+.3f} ({v['n']}) | " +
            (f"{vl['pearson_r']:+.3f} ({vl['n']})" if vl else "NA"))
    lines += ["", "## Interpretation", "",
              "- **Validation/selection:** both seeds converge to nearly the "
              "same official-VAL minimum (best loss original 9.57e-5 at epoch 76, "
              "independent 9.20e-5 at epoch 79); early transient curves differ "
              "but late-stage checkpoints are not distinguishable by VAL loss.",
              "- **Single-step VAL (late stages):** independent best has "
              "slightly lower unweighted position/velocity RMSE and mass-weighted "
              "loss than original best, while original has slightly higher "
              "refinement gain (position/velocity gain 0.767/0.773 vs "
              "0.737/0.755) and larger spectral residual strength (relative "
              "scalar 0.0183 vs 0.0072). Differences of a few percent in "
              "one-step accuracy do not track the long-time transport gap.",
              "- **Molecular decomposition:** one-step translation error is "
              "~4–5× smaller than rotation/internal errors; predicted kinetic "
              "energy biases are tiny (<0.003 eV per mode at late stages), with "
              "translation/rotation/internal biases varying in sign and not "
              "showing a monotone improvement from epoch 40 to best.",
              "- **Matched 50 ps NVT:** early epoch 20 is not physically "
              "converged (original collapses to low D/high internal KE; "
              "independent has anomalous high D/translation KE). From epoch 40 "
              "onward original reaches reference-like O–O RDF (~0.023–0.027) "
              "and block D ~0.194–0.215 Å²/ps, while independent best has "
              "higher RDF error (~0.072) and lower block D (~0.135 ± 0.088) "
              "under the same initial state/protocol, consistent in direction "
              "with the 2.5 ns seed difference. 50 ps block errors are large; "
              "this is diagnostic, not a replacement for the 2.5 ns result.",
              "- **One-step bias vs long-time partition:** single-step internal "
              "KE bias correlates with NVT internal KE across all stages "
              "(r≈+0.82, n=8) but not within late stages (r≈+0.19, n=6); "
              "endpoint error correlations with NVT D/KE are weak and noisy. "
              "The ~0.2–0.3 eV NVT internal-KE gap between seeds is therefore "
              "not explained by a static one-step kinetic-energy bias; it "
              "emerges through rollout dynamics. Molecular COM VACF integrals "
              "are 0.023–0.030 ps at late stages, with no clear original/"
              "independent separation at 50 ps.",
              "- **Spectral residual and refinement:** original retains roughly "
              "2.5× larger relative spectral scalar residual than independent "
              "at matched late stages, yet independent has lower diffusion; "
              "spectral residual strength is not a monotonic proxy for "
              "transport accuracy. The local refinement correction is a large "
              "fraction of final error reduction in both seeds.",
              "- No checkpoint was selected using TEST or formal long-run "
              "outcomes; no production checkpoint was replaced or added, and no "
              "new loss/architecture was introduced.",
              ""]
    (ROOT / "ROUND10_TRAINING_SEED_REPORT.md").write_text("\n".join(lines) + "\n")
    (ROOT / "ROUND10_TRAINING_SEED_REPORT.json").write_text(json.dumps({
        "validation_history": {s: {
            "best_epoch": hist[s]["best_epoch"],
            "best_steps": hist[s]["best_steps"],
            "best_val_loss": hist[s]["best_val_loss"]} for s in SEEDS},
        "single_step_rows": rows_ss,
        "nvt_rows": nvt_rows,
        "correlations_all_stages": corr_rows,
        "correlations_late_stages": corr_late,
    }, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
