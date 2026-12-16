"""Analyze short zero-shot supercell rollouts and spectral-operator variants."""

import json
import re
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_com_coupling import pair_rdf  # noqa: E402
from analysis_v2 import minimum_image, unwrap_trajectory, msd_3d  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
VARIANTS = {
    "A": {"folder": "A", "single": "single_step_{s}_A.json",
          "orig": "original_reference_single_step_{s}_A.json"},
    "orig_B": {"folder": "B", "single": "single_step_{s}_B.json",
               "orig": "original_reference_single_step_{s}_B.json"},
    "fixed_B": {"folder": "fixed_B",
                "single": "fixed_physical_supercell_{s}_B.json",
                "orig": "fixed_physical_original_{s}_B.json"},
    "orig_C": {"folder": "C", "single": "single_step_{s}_C.json",
               "orig": "original_reference_single_step_{s}_C.json"},
    "fixed_C": {"folder": "fixed_C",
                "single": "fixed_physical_supercell_{s}_C.json",
                "orig": "fixed_physical_original_{s}_C.json"},
}


def rdf_rmse(a, b):
    out = {}
    for pair in a:
        r = np.asarray(a[pair]["r_A"])
        g = np.asarray(a[pair]["g"])
        rr = np.asarray(b[pair]["r_A"])
        rg = np.asarray(b[pair]["g"])
        mask = (r > 1.2) & (r <= r[-1])
        out[pair] = float(np.sqrt(np.mean(
            (g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return out


def parse_log_seconds(path):
    if not path.exists():
        return None
    text = path.read_text().replace("\r", "\n")
    matches = re.findall(r"200/200 \[([0-9:]+)<00:00", text)
    if not matches:
        return None
    parts = [int(x) for x in matches[-1].split(":")]
    sec = 0
    for p in parts:
        sec = sec * 60 + p
    return float(sec)


def analyze_rollout(system, variant, folder):
    path = SG / f"rollout_{system}_{folder}/trajectory.extxyz"
    atoms = list(ase.io.iread(str(path), index=":", format="extxyz"))
    z = atoms[0].get_atomic_numbers()
    cell = np.asarray(atoms[0].cell, dtype=float)
    masses = np.where(z == 8, 15.9994, np.where(z == 1, 1.008, 28.0855))
    extra_dof = 6 if system == "water" else 3
    q = np.stack([a.positions for a in atoms]).astype(float)
    v = np.stack([a.arrays["velocities"] for a in atoms]).astype(float)
    dof = 3 * len(z) - extra_dof
    ke = 0.5 * KINETIC_TO_EV * np.sum(
        masses[None, :, None] * v ** 2, axis=(1, 2))
    T = 2 * ke / (dof * KB)
    P = np.einsum("i,tij->tj", masses, v)
    vcom_speed = np.linalg.norm(P / masses.sum(), axis=1)
    if system == "water":
        pairs = [("O-O", z == 8, z == 8, True),
                 ("O-H", z == 8, z == 1, False),
                 ("H-H", z == 1, z == 1, True)]
        rmax, bins = 6.2, 155
        mol = np.repeat(np.arange(len(z) // 3), 3)
        motions = {k: [] for k in
                   ["translation_eV", "rotation_eV", "internal_eV",
                    "total_KE_eV"]}
        bonds, angles = [], []
        for i in range(0, len(atoms), 10):
            out = motion_partition(q[i][None], v[i][None], cell, z,
                                   masses, mol)
            for k in motions:
                motions[k].append(float(out[k][0]))
            bonds.append(float(np.mean(out["bond_lengths_A"])))
            angles.append(float(np.mean(out["angles_deg"])))
        kin = {k: float(np.mean(val)) for k, val in motions.items()}
        geom = {"bond_A_mean_of_frames": float(np.mean(bonds)),
                "bond_A_std_between_frames": float(np.std(bonds)),
                "angle_deg_mean_of_frames": float(np.mean(angles)),
                "angle_deg_std_between_frames": float(np.std(angles))}
        o = z == 8
        o_msd = msd_3d(unwrap_trajectory(q[:, o, :], cell))
        extra = {"oxygen_msd_1ps_A2": float(o_msd[-1]),
                 "oxygen_msd_0p5ps_A2": float(o_msd[len(o_msd) // 2])}
        min_oo = 99.0
        for i in range(0, len(atoms), 10):
            oo = q[i][o]
            d = np.linalg.norm(minimum_image(
                (oo[:, None, :] - oo[None, :, :]).reshape(-1, 3),
                cell).reshape(len(oo), len(oo), 3), axis=-1)
            np.fill_diagonal(d, 99)
            min_oo = min(min_oo, float(d.min()))
        extra["min_OO_A"] = min_oo
    else:
        pairs = [("Si-O", z == 14, z == 8, False),
                 ("O-O", z == 8, z == 8, True),
                 ("Si-Si", z == 14, z == 14, True)]
        rmax, bins = 4.2, 84
        kin = {"total_KE_eV": float(np.mean(ke))}
        si, ox = z == 14, z == 8
        near, min_sio = [], 99.0
        for i in range(0, len(atoms), 10):
            d = np.linalg.norm(minimum_image(
                (q[i][si][:, None, :] - q[i][ox][None, :, :]).reshape(-1, 3),
                cell).reshape(int(si.sum()), int(ox.sum()), 3), axis=-1)
            near += d.min(1).tolist()
            min_sio = min(min_sio, float(d.min()))
        geom = {"Si_O_nearest_A": [float(np.mean(near)),
                                   float(np.std(near))]}
        extra = {"min_SiO_A": min_sio}
        # Continuously unwrap Si positions across periodic boundaries before
        # computing internal MSD.
        u = unwrap_trajectory(q[:, si, :], cell)
        disp = u - u[0:1]
        disp -= disp.mean(axis=1, keepdims=True)
        extra["silicon_msd_end_A2"] = float(np.mean(
            np.sum(disp[-1] ** 2, axis=-1)))

    sample = q[::5]
    rdf = {}
    for name, m1, m2, same in pairs:
        r, g = pair_rdf(sample, cell, np.where(m1)[0], np.where(m2)[0],
                        rmax, bins, same)
        rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
    ref = json.load(open(SG / f"{system}_super_reference.json"))
    rmse = rdf_rmse(rdf, ref["rdf"])
    peaks = {}
    for name in rdf:
        r = np.asarray(rdf[name]["r_A"])
        g = np.asarray(rdf[name]["g"])
        k = int(g.argmax())
        peaks[name] = {"r_peak_A": float(r[k]), "g_peak": float(g[k])}
    vel = {}
    for name, mask in (([("O", z == 8), ("H", z == 1)] if system == "water"
                        else [("Si", z == 14), ("O", z == 8)])):
        comps = v[:, mask, :].reshape(-1)
        m = float(np.mean(masses[mask]))
        expected = float(np.sqrt(KB * float(T.mean()) /
                                 (m * KINETIC_TO_EV)))
        vel[name] = {
            "std_A_fs": float(comps.std()),
            "expected_maxwell_std_A_fs": expected,
            "std_ratio_to_expected": float(comps.std() / max(expected, 1e-12)),
        }
    return {
        "system": system, "variant": variant, "frames": len(atoms),
        "atoms": int(len(z)),
        "duration_ps": 1.0 if system == "water" else 6.0,
        "T_K": {"mean": float(T.mean()), "std": float(T.std()),
                "min": float(T.min()), "max": float(T.max())},
        "KE_eV": {"mean": float(ke.mean()), "std": float(ke.std())},
        "max_com_speed_A_fs": float(vcom_speed.max()),
        "kinetic_partition_eV": kin,
        "geometry": geom,
        "extra": extra,
        "RDF_RMSE_vs_supercell_reference": rmse,
        "RDF_peaks": peaks,
        "velocity_distribution": vel,
    }


def main():
    residual = json.load(open(SG / "spectral_residual_strength.json"))
    results = {"single_step": {}, "original_size_single_step": {},
               "rollouts": {}, "spectral_residual": residual,
               "timings": {}, "references": {}}
    for system in ("water", "quartz"):
        results["references"][system] = json.load(
            open(SG / f"{system}_super_reference.json"))
        results["single_step"][system] = {}
        results["original_size_single_step"][system] = {}
        results["rollouts"][system] = {}
        results["timings"][system] = {}
        for variant, meta in VARIANTS.items():
            sp = SG / meta["single"].format(s=system)
            op = SG / meta["orig"].format(s=system)
            if sp.exists():
                results["single_step"][system][variant] = json.load(open(sp))
            if op.exists():
                results["original_size_single_step"][system][variant] = \
                    json.load(open(op))
            folder = meta["folder"]
            traj = SG / f"rollout_{system}_{folder}/trajectory.extxyz"
            if traj.exists():
                results["rollouts"][system][variant] = analyze_rollout(
                    system, variant, folder)
                log = ROOT / f"logs/supercell_rollout_{system}_{folder}.log"
                sec = parse_log_seconds(log)
                results["timings"][system][variant] = sec

    lines = ["# SIZE_GENERALIZATION_RESULTS", "",
             "Frozen DSRT-C v2 checkpoints and the training-free "
             "`spectral_fixed_physical` candidate on independently "
             "equilibrated 2x2x2 supercells. Water: 1536 atoms, 1 ps "
             "zero-shot rollout (200 x 5 fs). Quartz: 1296 atoms, 6 ps "
             "zero-shot rollout (200 x 30 fs). Labels use the verified "
             "TrajCast contract (`displacements=q(t+h)-q(t)`, "
             "`update_velocities=absolute v(t+h)`). Reference potentials: "
             "corrected flexible SPC candidate (Water) and candidate "
             "PPPM-BKS (Quartz; not exact truncated Coulomb).", ""]
    for system in ("water", "quartz"):
        ref = results["references"][system]
        lines += [f"## {system.capitalize()} 2x2x2 reference", "",
                  f"- T = {ref['temperature_K']['mean']:.2f} K, "
                  f"KE = {ref['kinetic_eV']['mean']:.3f} eV, "
                  f"duration {ref['duration_ps']:.0f} ps.",
                  f"- Velocity std / Maxwell ratio: " + ", ".join(
                      f"{k} {v['std_ratio_to_expected']:.3f}"
                      for k, v in ref["velocity_distribution"].items()) + "."]
        if system == "water":
            mp = ref["motion_partition_eV"]
            lines.append(
                f"- Size-matched oxygen diffusion: D = "
                f"{ref['oxygen_msd']['D_finite_size_A2_per_ps']:.4f} ± "
                f"{ref['oxygen_msd']['blocks']['D_std_A2_per_ps']:.4f} Å²/ps "
                f"(5 x 100 ps blocks over full 0.5 ns); corrected 192-atom "
                f"NVT reference D = 0.1895 ± 0.0291 Å²/ps.")
            lines.append(
                f"- Reference kinetic partition (mean eV): translation "
                f"{mp['translation_eV']:.2f}, rotation {mp['rotation_eV']:.2f}, "
                f"internal {mp['internal_eV']:.2f}.")
        else:
            lines.append(
                f"- Si internal MSD over 200 ps: "
                f"{ref['silicon_internal_msd_end_A2']:.3f} Å².")

        lines += ["", "### Single-step zero-shot (50 transitions each)", "",
                  "| variant | supercell pos RMSE (Å) | supercell vel RMSE "
                  "(Å/fs) | original-size candidate-ref pos (Å) | orig vel "
                  "(Å/fs) | supercell/orig pos ratio |",
                  "|---|---:|---:|---:|---:|---:|"]
        for variant in VARIANTS:
            s = results["single_step"][system].get(variant)
            o = results["original_size_single_step"][system].get(variant)
            if s is None or o is None:
                continue
            lines.append(
                f"| {variant} | {s['position_RMSE_A']:.5f} | "
                f"{s['velocity_RMSE_A_fs']:.5f} | "
                f"{o['position_RMSE_A']:.5f} | "
                f"{o['velocity_RMSE_A_fs']:.5f} | "
                f"{s['position_RMSE_A']/o['position_RMSE_A']:.3f} |")

        lines += ["", "### Spectral operator coverage and residual strength "
                  "(supercell initial frame)", "",
                  "| variant | operator | modes K | k cutoff (Å⁻¹) | "
                  "λ range (Å) | residual scalar RMS | residual vector RMS |",
                  "|---|---|---:|---:|---|---:|---:|"]
        for variant in VARIANTS:
            r = residual[system].get(variant)
            if r is None:
                continue
            lam = (f"{r.get('wavelength_min_A', 0):.2f}–"
                   f"{r.get('wavelength_max_A', 0):.2f}"
                   if r["n_modes"] else "—")
            lines.append(
                f"| {variant} | {r['operator']} | {r['n_modes']} | "
                f"{r.get('k_max_Ainv', 0):.4f} | {lam} | "
                f"{r['rms_residual_scalar']:.5f} | "
                f"{r['rms_residual_vector']:.6f} |")

        lines += ["", "### Short zero-shot rollout", "",
                  "| variant | T (K) | vel std/expected | max COM speed "
                  "(Å/fs) | KE partition (eV) | RDF RMSE | extra physics | "
                  "s/step |",
                  "|---|---:|---|---:|---|---|---|---:|"]
        for variant in VARIANTS:
            r = results["rollouts"][system].get(variant)
            if r is None:
                continue
            rm = r["RDF_RMSE_vs_supercell_reference"]
            rmstr = "/".join(f"{v:.3f}" for v in rm.values())
            if system == "water":
                extra = (f"bond {r['geometry']['bond_A_mean_of_frames']:.3f} Å, "
                         f"angle {r['geometry']['angle_deg_mean_of_frames']:.1f}°, "
                         f"MSD(1 ps) {r['extra']['oxygen_msd_1ps_A2']:.3f} Å², "
                         f"min O–O {r['extra']['min_OO_A']:.2f} Å")
                kp = r["kinetic_partition_eV"]
                kpstr = (f"trans/rot/int {kp['translation_eV']:.2f}/"
                         f"{kp['rotation_eV']:.2f}/{kp['internal_eV']:.2f}")
            else:
                extra = (f"Si–O {r['geometry']['Si_O_nearest_A'][0]:.3f} Å, "
                         f"Si MSD {r['extra']['silicon_msd_end_A2']:.3f} Å², "
                         f"min Si–O {r['extra']['min_SiO_A']:.2f} Å")
                kpstr = f"atomic total {r['KE_eV']['mean']:.2f}"
            vr = ", ".join(
                f"{k} {v['std_ratio_to_expected']:.3f}"
                for k, v in r["velocity_distribution"].items())
            sec = results["timings"][system].get(variant)
            sstr = f"{sec/200:.3f}" if sec else "—"
            lines.append(
                f"| {variant} | {r['T_K']['mean']:.1f} ± "
                f"{r['T_K']['std']:.1f} | {vr} | "
                f"{r['max_com_speed_A_fs']:.2e} | {kpstr} | {rmstr} | "
                f"{extra} | {sstr} |")
        lines.append("")

    lines += [
        "## Scope and interpretation", "",
        "- Verified label semantics: `update_velocities` is the absolute "
        "endpoint velocity v(t+h), not a velocity increment; old supercell "
        "velocity-RMSE files are preserved in "
        "`size_generalization/legacy_wrong_velocity_labels/` and retracted.",
        "- Original-size candidate-reference single-step errors are very "
        "close to the supercell candidate-reference errors (Water +5%, Quartz "
        "+0–1%), showing the earlier large gap versus in-distribution errors "
        "is dominated by candidate-potential mismatch, not by cell size alone.",
        "- `spectral_fixed_physical` uses the explicit training-cell cutoff "
        "and K_train normalization from `configs/spectral_fixed_physical.json` "
        "with all learned B/C parameters unchanged. On the training cell it "
        "matches the original operator and full-model endpoints; under exact "
        "2x2x2 tiling its spectral residuals and full-model per-atom outputs "
        "match the primitive cell (tests in "
        "`code/test_spectral_fixed_physical.py`).",
        "- The candidate increases the selected mode count on 2x2x2 cells "
        "(Water 32→256, Quartz 18→142) and therefore spectral residual "
        "strength and compute cost; short 1 ps Water / 6 ps Quartz rollouts "
        "are stability/physics sanity checks, not long-time diffusion claims.",
        "- Quartz rollout Si–O RDF RMSE is dominated by the reference "
        "ensemble peak-height difference, not a peak shift or collapse.",
        "- The independently equilibrated 1536-atom Water reference gives "
        "D = 0.2249 ± 0.0163 Å²/ps versus the corrected 192-atom reference "
        "0.1895 ± 0.0291 Å²/ps, demonstrating the finite-size effect; any "
        "future diffusion claim must use a size-matched reference.", ""]
    (ROOT / "SIZE_GENERALIZATION_RESULTS.md").write_text("\n".join(lines))
    (SG / "supercell_results_v2.json").write_text(
        json.dumps(results, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
