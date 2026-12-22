"""Round-12 Task F2: fixed 16-configuration short autoregressive drift diagnosis.

Zero training.  NVE (no thermostat) primary for Official + Base/A/B/C across
three seeds; NVT CSVRThermostat (Tdamp=50 fs) control for the three B models.
All runs use formal round6-com-v1 momentum removal (linear every step, angular
every 100 steps) and 5 fs timestep.  K=0..128 steps (max 640 fs).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
OUT = ROOT / "results/round12/seed_sensitivity"
WORK = OUT / "_short_work"
WORK.mkdir(parents=True, exist_ok=True)
K_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128]
FRAMES = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750]
VAL_PATH = C.DATASET_DIR / "val.extxyz"
DT_FS = 5.0
KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def build_start_graphs():
    """Build exact Forecast-style AtomicGraphs from raw VAL frames."""
    import ase.io
    from trajcast.data.atomic_graph import AtomicGraph
    from trajcast.utils.misc import convert_ase_atoms_to_dictionary, format_values_in_dictionary
    wanted = {f: None for f in FRAMES}
    max_f = max(FRAMES)
    for i, atoms in enumerate(ase.io.iread(str(VAL_PATH), index=f":{max_f+1}", format="extxyz")):
        if i in wanted:
            wanted[i] = atoms
        if i >= max_f:
            break
    graphs = []
    for f in FRAMES:
        atoms = wanted[f]
        d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
        # auto atom_type_mapper as in Forecast (H=0,O=1 for [1,8])
        g = AtomicGraph.from_atoms_dict(d, r_cut=6.0, atom_type_mapper=None)
        # strip target labels so model NormalizationLayer cannot mutate them
        for k in ("displacements", "update_velocities"):
            if hasattr(g, k):
                delattr(g, k)
        g.timestep = torch.tensor([DT_FS], dtype=torch.float32)
        g.batch = torch.zeros(g.pos.shape[0], dtype=torch.long)
        g.cutoff_radius = torch.tensor([6.0], dtype=torch.float32)
        graphs.append((f, g))
    return graphs


def make_momentum(device):
    from trajcast.model.forecast_tools._momentum import ZeroMomentum
    linear = ZeroMomentum({"every": 1, "linear": True, "angular": False}).to(device)
    angular = ZeroMomentum({"every": 1, "linear": False, "angular": True}).to(device)
    return linear, angular


def make_thermostat(device, n_steps):
    from trajcast.model.forecast_tools import CSVRThermostat, Temperature
    from trajcast.utils.misc import GLOBAL_DEVICE
    GLOBAL_DEVICE.device = str(device)
    temp = Temperature(units="real", n_atoms=192, n_extra_dofs=6).to(device)
    thermo = CSVRThermostat(target_temp=300.0, timestep=DT_FS, damping=50.0,
                            temperature_handler=temp, n_steps=n_steps).to(device)
    return thermo, temp


def geometry_from_pos(pos, cell):
    return C.water_geometry(pos, cell)


def frame_diagnostics(pos, vel, masses, cell, init_pos, init_vel, orig_o_idx, n_extra_dof=6):
    pos = np.asarray(pos, dtype=np.float64); vel = np.asarray(vel, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64).reshape(-1)
    q = pos.reshape(-1, 3); v = vel.reshape(-1, 3)
    # KE decomposition using current geometry
    dt = C.decompose_velocity_fixed_geometry(q, v, masses, cell)
    mass = dt["mass"]
    trans = 0.5 * KINETIC_TO_EV * mass * np.sum(dt["vcom"] ** 2, axis=1)
    L = np.einsum("mab,mb->ma", dt["inertia"], dt["omega"])
    rot = 0.5 * KINETIC_TO_EV * np.einsum("ma,ma->m", dt["omega"], L)
    total = 0.5 * KINETIC_TO_EV * np.einsum("mi,mia->m", masses.reshape(-1, 3), dt["vm"] ** 2)
    internal = total - trans - rot
    ke_total = float(total.sum()); ke_t = float(trans.sum()); ke_r = float(rot.sum()); ke_i = float(internal.sum())
    T = 2.0 * ke_total / ((3 * len(q) - n_extra_dof) * KB)
    # geometry
    geom = geometry_from_pos(pos, cell)
    # original O-H distances
    q3 = pos.reshape(64, 3, 3)
    oh_d = []
    max_oh = 0.0
    n_broken = 0
    for hcol in (1, 2):
        vec = q3[:, hcol, :] - q3[:, 0, :]
        vec = C.minimum_image_vec(vec, cell)
        d = np.linalg.norm(vec, axis=1)
        oh_d.append(d)
        max_oh = max(max_oh, float(np.max(d)))
        n_broken += int(np.sum(d > 1.3))
    all_oh = np.concatenate(oh_d)
    # nearest O for each H (topology proxy)
    o_pos = q3[:, 0, :]  # [64,3]
    h_pos = np.concatenate([q3[:, 1, :], q3[:, 2, :]], axis=0)  # [128,3]
    # vectorized distances via PBC
    diff = h_pos[:, None, :] - o_pos[None, :, :]
    diff = C.minimum_image_vec(diff, cell)
    dist = np.linalg.norm(diff, axis=-1)
    nearest = np.argmin(dist, axis=1)
    orig_o = np.concatenate([np.arange(64), np.arange(64)])
    changed = int(np.sum(nearest != orig_o))
    max_nearest = float(np.max(np.min(dist, axis=1)))
    # system COM velocity / molecular COM velocity
    sys_vcom = np.sum(masses[:, None] * v, axis=0) / masses.sum()
    mol_vcom_norm = np.linalg.norm(dt["vcom"], axis=1)
    # velocity cosine with initial velocities (mass-weighted)
    v0 = np.asarray(init_vel, dtype=np.float64).reshape(-1, 3)
    cos_v0 = float(np.sum(masses[:, None] * v0 * v) /
                   max(math.sqrt(float(np.sum(masses[:, None] * v0 ** 2) * np.sum(masses[:, None] * v ** 2))), 1e-30))
    finite = bool(np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and math.isfinite(T) and ke_total < 1e4)
    return dict(
        T_K=float(T), KE_total_eV=ke_total, KE_translation_eV=ke_t,
        KE_rotation_eV=ke_r, KE_internal_eV=ke_i,
        COM_speed_system_A_fs=float(np.linalg.norm(sys_vcom)),
        mol_COM_speed_RMS_A_fs=float(np.sqrt(np.mean(mol_vcom_norm ** 2))),
        OH_bond_mean_A=float(np.mean(all_oh)), OH_bond_std_A=float(np.std(all_oh)),
        OH_bond_min_A=float(np.min(all_oh)), OH_bond_max_A=float(max_oh),
        HOH_angle_mean_deg=float(np.mean(geom["angle_deg"])),
        HOH_angle_std_deg=float(np.std(geom["angle_deg"])),
        max_original_OH_A=max_oh, n_original_OH_gt1p3=n_broken,
        max_nearest_OH_A=max_nearest, n_nearest_O_changed=changed,
        velocity_cos_v0_vt=cos_v0,
        finite=finite,
    )


def run_one(model, kind, base_graph, frame, masses, init_pos, init_vel, orig_o_idx,
            ensemble, device, steps=128, dtype="fp32"):
    from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch
    td = torch.float64 if dtype == "fp64" else torch.float32
    with C.default_dtype_context(dtype):
        g = C.cast_graph(base_graph.clone(), td).to(device)
        # ensure fresh attributes
        g.batch = torch.zeros(g.pos.shape[0], dtype=torch.long, device=device)
        g.timestep = torch.tensor([DT_FS], dtype=td, device=device)
        if ensemble == "nvt":
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            thermo, temp = make_thermostat(device, steps)
        else:
            thermo = None
        linear, angular = make_momentum(device)
        cell_np = g.cell.detach().cpu().numpy().astype(np.float64)
        rows = []
        init_pos_np = init_pos.copy(); init_vel_np = init_vel.copy()
        def record(step):
            pos = g.pos.detach().cpu().numpy().astype(np.float64)
            vel = g.velocities.detach().cpu().numpy().astype(np.float64)
            d = frame_diagnostics(pos, vel, masses, cell_np, init_pos_np, init_vel_np, orig_o_idx,
                                  n_extra_dof=6)
            d.update(dict(step=step, time_fs=step * DT_FS))
            rows.append(d)
        record(0)
        failed_step = None
        with torch.no_grad():
            for step in range(1, steps + 1):
                if kind == "official":
                    out = model(g)
                    dq = out.target[:, :3] * model.rms_targets[0]
                    vn = out.target[:, 3:6] * model.rms_targets[1]
                else:
                    out = model(g)
                    dq = out["displacements"]
                    vn = out["velocities"]
                g.pos = wrap_positions_back_to_box_torch(g.pos + dq, g.cell)
                g.velocities = vn
                if thermo is not None:
                    g = thermo(g, step)
                g = linear(g)
                if step % 100 == 0:
                    g = angular(g)
                g.update_edge_index()
                if step in K_STEPS:
                    record(step)
                pos_np = g.pos.detach().cpu().numpy()
                if not np.all(np.isfinite(pos_np)) or not np.all(np.isfinite(g.velocities.detach().cpu().numpy())):
                    failed_step = step
                    break
    return rows, failed_step


def summarize_values(rows):
    if not rows:
        return {}
    r0 = rows[0]
    keys = ["T_K", "KE_total_eV", "KE_translation_eV", "KE_rotation_eV", "KE_internal_eV",
            "COM_speed_system_A_fs", "mol_COM_speed_RMS_A_fs", "OH_bond_mean_A", "OH_bond_std_A",
            "OH_bond_max_A", "HOH_angle_mean_deg", "HOH_angle_std_deg",
            "max_original_OH_A", "n_original_OH_gt1p3", "max_nearest_OH_A",
            "n_nearest_O_changed", "velocity_cos_v0_vt"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[f"final_{k}"] = float(vals[-1])
        out[f"max_abs_drift_{k}_vs_K0"] = float(max(abs(vals[i] - r0[k]) for i in range(len(vals))))
    out["finite_all"] = bool(all(r["finite"] for r in rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all",
                    help="comma list of checkpoint keys (e.g. official,seed1_B) or all")
    ap.add_argument("--ensembles", default="nve",
                    help="comma list: nve,nvt; nvt only applies to B models")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=128)
    args = ap.parse_args()
    C.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    models = list(C.DSRT_KEYS); models.insert(0, "official")
    if args.models != "all":
        models = [m for m in args.models.split(",") if m]
    ensembles = args.ensembles.split(",")
    # build start graphs once
    base_graphs = build_start_graphs()
    masses = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
    z = np.where(np.arange(192) % 3 == 0, 8, 1)
    for key in models:
        row_info = C.CKPT_BY_KEY[key]
        seed, model_name, path = row_info[1], row_info[2], row_info[3]
        kind = "official" if key == "official" else "dsrt"
        if kind == "official":
            model, payload, cfg = C.load_official_model(device=device, dtype="fp64")
            dtype = "fp64"
        else:
            model, payload, cfg = C.load_dsrt_model(path, device=device, dtype="fp32")
            dtype = "fp32"
        for ensemble in ensembles:
            if ensemble == "nvt" and key not in ("seed1_B", "seed2_B", "seed3_B"):
                continue
            fname = WORK / f"{key}_{ensemble}_rows.json"
            sname = WORK / f"{key}_{ensemble}_summary.json"
            if fname.exists() and sname.exists():
                print(f"[short] skip existing {key} {ensemble}", flush=True)
                continue
            all_rows = []; summaries = []
            t0 = time.time()
            for ci, (frame, g0) in enumerate(base_graphs):
                init_pos = g0.pos.numpy().astype(np.float64).copy()
                init_vel = g0.velocities.numpy().astype(np.float64).copy()
                orig_o_idx = np.arange(0, 192, 3)
                rows, failed_step = run_one(model, kind, g0, frame, masses, init_pos, init_vel,
                                            orig_o_idx, ensemble, device, steps=args.steps, dtype=dtype)
                for r in rows:
                    all_rows.append(dict(checkpoint=key, seed=seed, model=model_name,
                                         ensemble=ensemble, config_index=ci, frame=frame,
                                         failed_step=failed_step if failed_step is not None else -1,
                                         **r))
                sv = summarize_values(rows)
                summaries.append(dict(checkpoint=key, seed=seed, model=model_name,
                                      ensemble=ensemble, config_index=ci, frame=frame,
                                      failed_step=failed_step if failed_step is not None else -1,
                                      n_K_points=len(rows), **sv))
                print(f"[short] {key} {ensemble} config {ci} frame {frame} done t={time.time()-t0:.1f}s", flush=True)
            C.write_json(fname, all_rows)
            C.write_json(sname, summaries)
            print(f"[short] FINISHED {key} {ensemble} elapsed={time.time()-t0:.1f}s", flush=True)
        del model, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("SHORT RUN DONE", models, ensembles, flush=True)


if __name__ == "__main__":
    main()
