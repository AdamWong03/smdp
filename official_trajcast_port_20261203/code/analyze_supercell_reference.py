"""Analyze independently equilibrated 2x2x2 Reference-MD supercells."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream  # noqa: E402
from analyze_com_coupling import pair_rdf  # noqa: E402
from analysis_v2 import fit_diffusion, block_diffusion, msd_3d  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def wrap(pos, cell):
    frac = pos @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def analyze(system, dump, integration_fs):
    frames = read_dump_stream(dump)
    first = next(frames)
    z = np.array([{1: 8, 2: 1, 3: 28.0855} if False else 1 for _ in
                  first["type"]], dtype=int)
    if system == "water":
        z = np.where(first["type"] == 1, 8, 1)
        masses = np.where(z == 8, 15.9994, 1.008)
        pairs = [("O-O", z == 8, z == 8, True),
                 ("O-H", z == 8, z == 1, False),
                 ("H-H", z == 1, z == 1, True)]
        rmax, bins = 6.2, 155
    else:
        z = np.where(first["type"] == 1, 14, 8)
        masses = np.where(z == 14, 28.0855, 15.9994)
        pairs = [("Si-O", z == 14, z == 8, False),
                 ("O-O", z == 8, z == 8, True),
                 ("Si-Si", z == 14, z == 14, True)]
        rmax, bins = 4.2, 84
    cell = first["cell"]
    vscale = 1.0 if system == "water" else 1.0e-3
    dt_fs = (None)
    steps = []
    T_series, KE_series = [], []
    ke_species = {"first": [], "second": []}
    vel_samples = []
    rdf_samples = []
    motion_samples = []
    unwrapped_o = []
    unwrapped_si = []
    n_frames = 0
    for frame in [first] + list(frames):
        if n_frames == 0:
            first_step = frame["step"]
        else:
            steps.append(frame["step"])
        if n_frames == 1:
            dt_steps = frame["step"] - first_step
            dt_fs = dt_steps * integration_fs
        v = frame["vel"] * vscale
        ke = 0.5 * KINETIC_TO_EV * np.sum(masses[:, None] * v ** 2)
        KE_series.append(ke)
        T_series.append(2 * ke / ((3 * len(z) - 3) * KB))
        if system == "water":
            o = z == 8
            h = z == 1
            ke_species["first"].append(0.5 * KINETIC_TO_EV *
                                       np.sum(masses[o, None] * v[o] ** 2))
            ke_species["second"].append(0.5 * KINETIC_TO_EV *
                                        np.sum(masses[h, None] * v[h] ** 2))
            unwrapped_o.append(frame["pos_unwrapped"][o].copy())
        else:
            si = z == 14
            o = z == 8
            ke_species["first"].append(0.5 * KINETIC_TO_EV *
                                       np.sum(masses[si, None] * v[si] ** 2))
            ke_species["second"].append(0.5 * KINETIC_TO_EV *
                                        np.sum(masses[o, None] * v[o] ** 2))
            unwrapped_si.append(frame["pos_unwrapped"][si].copy())
        q_wrap = wrap(frame["pos_unwrapped"], cell)
        if n_frames % 50 == 0:
            rdf_samples.append(q_wrap)
        if n_frames % 10 == 0:
            vel_samples.append(v.copy())
        if system == "water" and n_frames % 20 == 0:
            raw = frame["pos_unwrapped"]
            # Use raw positions for geometry; MIC handles images.
            mol = np.repeat(np.arange(len(raw) // 3), 3)
            motion_samples.append(
                (raw.copy(), v.copy(), mol))
        n_frames += 1

    n_frames_out = n_frames
    v_arr = np.stack(vel_samples, 0)
    # Velocity distribution (treat x/y/z samples as independent components).
    vel_stats = {}
    species_masks = ({"O": z == 8, "H": z == 1} if system == "water"
                     else {"Si": z == 14, "O": z == 8})
    T_mean = float(np.mean(T_series))
    for name, mask in species_masks.items():
        comps = v_arr[:, mask, :].reshape(-1)
        m = float(np.mean(masses[mask]))
        expected = float(np.sqrt(KB * T_mean / (m * KINETIC_TO_EV)))
        vel_stats[name] = {
            "n_samples": int(comps.size),
            "mean_A_fs": float(comps.mean()),
            "std_A_fs": float(comps.std()),
            "expected_maxwell_std_A_fs": expected,
            "std_ratio_to_expected": float(comps.std() / max(expected, 1e-12)),
            "quantiles_abs_A_fs": [float(x) for x in
                                   np.quantile(np.abs(comps),
                                               [0.5, 0.9, 0.99])],
            "kurtosis": float(((comps - comps.mean()) ** 4).mean() /
                              max(comps.var() ** 2, 1e-30) - 3.0),
        }

    rdf = {}
    for name, m1, m2, same in pairs:
        r, g = pair_rdf(rdf_samples, cell, np.where(m1)[0], np.where(m2)[0],
                        rmax, bins, same)
        rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}

    result = {
        "system": system,
        "atoms": int(len(z)),
        "frames": int(n_frames_out),
        "frame_dt_fs": float(dt_fs),
        "duration_ps": float((n_frames_out - 1) * dt_fs / 1000.0),
        "cell_A": cell.tolist(),
        "temperature_K": {"mean": T_mean, "std": float(np.std(T_series))},
        "kinetic_eV": {"mean": float(np.mean(KE_series)),
                       "std": float(np.std(KE_series))},
        "species_KE_eV": {
            ("O" if system == "water" else "Si"):
                float(np.mean(ke_species["first"])),
            ("H" if system == "water" else "O"):
                float(np.mean(ke_species["second"])),
        },
        "velocity_distribution": vel_stats,
        "rdf": rdf,
    }
    if system == "water":
        motions = {k: [] for k in
                   ["translation_eV", "rotation_eV", "internal_eV",
                    "total_KE_eV"]}
        bonds, angles = [], []
        for q, v, mol in motion_samples:
            out = motion_partition(q[None], v[None], cell, z, masses, mol)
            for k in motions:
                motions[k].append(float(out[k][0]))
            bonds.append(float(np.mean(out["bond_lengths_A"])))
            angles.append(float(np.mean(out["angles_deg"])))
        result["motion_partition_eV"] = {
            k: float(np.mean(v)) for k, v in motions.items()}
        result["bond_A"] = [float(np.mean(bonds)), float(np.std(bonds))]
        result["angle_deg"] = [float(np.mean(angles)),
                               float(np.std(angles))]
        o = z == 8
        # unwrapped oxygen and molecular COM MSD
        oxy = np.stack(unwrapped_o, 0)
        mol = np.repeat(np.arange(len(z) // 3), 3)
        # compute COM from unwrapped positions and masses
        mass_o, mass_h = 15.9994, 1.008
        qo = oxy
        # reconstruct H positions from raw frames is not stored; compute
        # molecular COM only for oxygen diffusion proxy? Use oxygen directly.
        msd = msd_3d(oxy)
        dt_ps = dt_fs / 1000.0
        intervals = [(1, 10), (10, 100), (50, 500), (100, 1000)]
        fits = fit_diffusion(msd, dt_fs, intervals)
        blocks = block_diffusion(oxy, cell, dt_fs, 100.0, 10, 80)
        result["oxygen_msd"] = {
            "time_ps": (np.arange(len(msd)) * dt_ps).tolist(),
            "msd_A2": msd.tolist(),
            "fits": fits,
            "blocks": blocks,
            "D_finite_size_A2_per_ps": float(blocks["D_mean_A2_per_ps"]),
        }
    else:
        si = z == 14
        qsi = np.stack(unwrapped_si, 0)
        # Displacement relative to each atom's initial position; remove
        # global translation using the all-Si mean displacement.
        disp = qsi - qsi[0:1]
        disp = disp - disp.mean(axis=1, keepdims=True)
        result["silicon_internal_msd_end_A2"] = float(
            np.mean(np.sum(disp[-1] ** 2, axis=-1)))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--integration-fs", type=float, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = analyze(args.system, args.dump, args.integration_fs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in result
                      if k not in ("rdf", "oxygen_msd")}, indent=2))


if __name__ == "__main__":
    main()
