"""Analyze medium-duration supercell rollouts (Water 50 ps, Quartz 100 ps)."""

import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_com_coupling import pair_rdf  # noqa: E402
from analysis_v2 import minimum_image, unwrap_trajectory, msd_3d, fit_diffusion  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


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


def analyze(system, variant):
    path = Path(f"/dev/shm/medium_{system}_{variant}/trajectory.extxyz")
    if not path.exists():
        path = SG / f"medium_rollout_{system}_{variant}/trajectory.extxyz"
    if not path.exists():
        return None
    atoms = list(ase.io.iread(str(path), index=":", format="extxyz"))
    expected_frames = 10001 if system == "water" else 3334
    if len(atoms) < expected_frames:
        print(f"incomplete {system} {variant}: {len(atoms)}/{expected_frames}",
              flush=True)
        return None
    z = atoms[0].get_atomic_numbers()
    cell = np.asarray(atoms[0].cell, dtype=float)
    masses = np.where(z == 8, 15.9994, np.where(z == 1, 1.008, 28.0855))
    extra_dof = 6 if system == "water" else 3
    q = np.stack([a.positions for a in atoms]).astype(float)
    v = np.stack([a.arrays["velocities"] for a in atoms]).astype(float)
    dof = 3 * len(z) - extra_dof
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2,
                                      axis=(1, 2))
    T = 2 * ke / (dof * KB)
    P = np.einsum("i,tij->tj", masses, v)
    vcom = np.linalg.norm(P / masses.sum(), axis=1)
    dt_fs = 5.0 if system == "water" else 30.0
    dur_ps = (len(atoms) - 1) * dt_fs / 1000.0
    if system == "water":
        pairs = [("O-O", z == 8, z == 8, True),
                 ("O-H", z == 8, z == 1, False),
                 ("H-H", z == 1, z == 1, True)]
        rmax, bins = 6.2, 155
        mol = np.repeat(np.arange(len(z) // 3), 3)
        motions = {k: [] for k in ["translation_eV", "rotation_eV",
                                   "internal_eV", "total_KE_eV"]}
        bonds, angles = [], []
        stride_m = max(1, len(atoms) // 100)
        for i in range(0, len(atoms), stride_m):
            out = motion_partition(q[i][None], v[i][None], cell, z,
                                   masses, mol)
            for k in motions:
                motions[k].append(float(out[k][0]))
            bonds.append(float(np.mean(out["bond_lengths_A"])))
            angles.append(float(np.mean(out["angles_deg"])))
        kin = {k: float(np.mean(val)) for k, val in motions.items()}
        geom = {"bond_A": float(np.mean(bonds)),
                "angle_deg": float(np.mean(angles))}
        o = z == 8
        unwrapped = unwrap_trajectory(q[:, o, :], cell)
        msd = msd_3d(unwrapped)
        time_ps = np.arange(len(msd)) * dt_fs / 1000.0
        fits = fit_diffusion(msd, dt_fs, [(5, 20), (10, 25)])
        extra = {
            "msd_1ps_A2": float(np.interp(1.0, time_ps, msd)),
            "msd_10ps_A2": float(np.interp(10.0, time_ps, msd)),
            "msd_end_A2": float(msd[-1]),
            "naive_D_fits_A2_per_ps": fits,
            "note": "50 ps trajectory; naive finite-time D estimate only, not "
                    "a converged long-time diffusion claim",
        }
    else:
        pairs = [("Si-O", z == 14, z == 8, False),
                 ("O-O", z == 8, z == 8, True),
                 ("Si-Si", z == 14, z == 14, True)]
        rmax, bins = 4.2, 84
        kin = {"total_KE_eV": float(np.mean(ke))}
        si, ox = z == 14, z == 8
        near = []
        stride_m = max(1, len(atoms) // 100)
        min_sio = 99.0
        for i in range(0, len(atoms), stride_m):
            d = np.linalg.norm(minimum_image(
                (q[i][si][:, None, :] - q[i][ox][None, :, :]).reshape(-1, 3),
                cell).reshape(int(si.sum()), int(ox.sum()), 3), axis=-1)
            near += d.min(1).tolist()
            min_sio = min(min_sio, float(d.min()))
        geom = {"Si_O_nearest_A": [float(np.mean(near)),
                                   float(np.std(near))]}
        u = unwrap_trajectory(q[:, si, :], cell)
        disp = u - u[0:1]
        disp -= disp.mean(axis=1, keepdims=True)
        si_msd = np.mean(np.sum(disp ** 2, axis=-1), axis=1)
        extra = {
            "silicon_msd_end_A2": float(np.mean(np.sum(disp[-1] ** 2, axis=-1))),
            "min_SiO_A": min_sio,
            "silicon_msd_curve_end_A2": float(si_msd[-1]),
        }
    sample_stride = max(1, len(atoms) // 100)
    sample = q[::sample_stride]
    rdf = {}
    for name, m1, m2, same in pairs:
        r, g = pair_rdf(sample, cell, np.where(m1)[0], np.where(m2)[0],
                        rmax, bins, same)
        rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
    ref = json.load(open(SG / f"{system}_super_reference.json"))
    rmse = rdf_rmse(rdf, ref["rdf"])
    vel = {}
    for name, mask in (([("O", z == 8), ("H", z == 1)]
                        if system == "water"
                        else [("Si", z == 14), ("O", z == 8)])):
        comps = v[:, mask, :].reshape(-1)
        m = float(np.mean(masses[mask]))
        expected = float(np.sqrt(KB * float(T.mean()) /
                                 (m * KINETIC_TO_EV)))
        vel[name] = {
            "std_A_fs": float(comps.std()),
            "std_ratio_to_expected": float(comps.std() /
                                           max(expected, 1e-12)),
        }
    return {
        "system": system, "variant": variant, "frames": len(atoms),
        "atoms": int(len(z)), "duration_ps": float(dur_ps),
        "T_K": {"mean": float(T.mean()), "std": float(T.std()),
                "min": float(T.min()), "max": float(T.max())},
        "KE_eV": {"mean": float(ke.mean()), "std": float(ke.std())},
        "max_com_speed_A_fs": float(vcom.max()),
        "kinetic_partition_eV": kin,
        "geometry": geom,
        "extra": extra,
        "RDF_RMSE_vs_supercell_reference": rmse,
        "velocity_distribution": vel,
    }


def main():
    out = {}
    for system in ("water", "quartz"):
        out[system] = {}
        for variant in ("A", "orig_B", "fixed_B"):
            r = analyze(system, variant)
            if r is not None:
                out[system][variant] = r
                print(system, variant, r["frames"], r["duration_ps"],
                      round(r["T_K"]["mean"], 2),
                      r["RDF_RMSE_vs_supercell_reference"], flush=True)
    (SG / "medium_rollout_analysis.json").write_text(
        json.dumps(out, indent=2) + "\n")
    lines = ["# MEDIUM_ROLLOUT_RESULTS", "",
             "Supercell medium-duration zero-shot rollouts: Water 50 ps "
             "(10,000 x 5 fs), Quartz 100 ps (3,333 x 30 fs), same initial "
             "state/thermostat/seed/reference potential as short tests. "
             "Water 50 ps is still far below diffusion-convergence duration; "
             "no long-time diffusion claim is made.", ""]
    for system in ("water", "quartz"):
        if not out[system]:
            continue
        lines += [f"## {system.capitalize()}", "",
                  "| variant | duration (ps) | T (K) | RDF RMSE | "
                  "kinetic partition / MSD | velocity std ratio |",
                  "|---|---:|---:|---|---|---|"]
        for variant, r in out[system].items():
            rm = "/".join(f"{v:.3f}" for v in
                          r["RDF_RMSE_vs_supercell_reference"].values())
            if system == "water":
                kp = r["kinetic_partition_eV"]
                tail = (f"trans/rot/int {kp['translation_eV']:.2f}/"
                        f"{kp['rotation_eV']:.2f}/{kp['internal_eV']:.2f} eV; "
                        f"MSD(1,10,end ps) "
                        f"{r['extra']['msd_1ps_A2']:.2f}/"
                        f"{r['extra']['msd_10ps_A2']:.2f}/"
                        f"{r['extra']['msd_end_A2']:.2f} Å²")
            else:
                tail = (f"atomic KE {r['KE_eV']['mean']:.2f} eV; "
                        f"Si MSD {r['extra']['silicon_msd_end_A2']:.3f} Å²; "
                        f"min Si–O {r['extra']['min_SiO_A']:.2f} Å")
            vr = ", ".join(f"{k} {v['std_ratio_to_expected']:.3f}"
                           for k, v in r["velocity_distribution"].items())
            lines.append(
                f"| {variant} | {r['duration_ps']:.1f} | "
                f"{r['T_K']['mean']:.2f} ± {r['T_K']['std']:.2f} | {rm} | "
                f"{tail} | {vr} |")
        lines.append("")
    (ROOT / "MEDIUM_ROLLOUT_RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
