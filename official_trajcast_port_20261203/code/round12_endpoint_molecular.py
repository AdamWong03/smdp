"""Round-12 P0/P1: endpoint reproduction (TEST) and molecular error decomposition (VAL).

Zero training; inference-only.  Evaluates Official + all 12 frozen DSRT
checkpoints on full TEST (1000) for registered endpoint reproduction and on
full VAL (1250) for per-sample molecular geometry / motion / energy
decomposition.  Saves per-sample rows and per-molecule distribution arrays.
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
OUT = ROOT / "results/round12"


def stored_test_metrics(key):
    if key == "official":
        p = ROOT / "results/endpoint_metrics_published.json"
        d = json.load(open(p))
        return {"pos_RMSE": d["position_RMSE_A"], "vel_RMSE": d["velocity_RMSE_A_fs"],
                "pos_MAE": d["position_MAE_A"], "vel_MAE": d["velocity_MAE_A_fs"],
                "source": str(p)}
    run_dir = Path(C.CKPT_BY_KEY[key][3]).parent
    p = run_dir / "test_metrics.json"
    d = json.load(open(p))
    return {"pos_RMSE": d["position_RMSE_A"], "vel_RMSE": d["velocity_RMSE_A_fs"],
            "pos_MAE": d["position_MAE_A"], "vel_MAE": d["velocity_MAE_A_fs"],
            "source": str(p)}


def load_graph_list(split, indices=None, dtype=torch.float64):
    ds = C.load_validation_graphs(split, dtype=dtype)
    if indices is None:
        indices = list(range(len(ds)))
    return [ds[i].clone() for i in indices], indices


def model_forward(model, kind, batch):
    if kind == "official":
        out = model(batch)
        return out.target[:, :3] * model.rms_targets[0], out.target[:, 3:6] * model.rms_targets[1], None, None
    out = model(batch)
    return out["displacements"], out["velocities"], out.get("proposal_displacements"), out.get("proposal_velocities")


def iter_predictions(model, kind, graphs, batch_size, device, dtype):
    """Yield (global_indices, q, v, dq_ref, vn_ref, dq_pred, vn_pred, dq_prop, vn_prop) numpy arrays."""
    from torch_geometric.loader import DataLoader
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    start = 0
    with torch.no_grad(), C.default_dtype_context(dtype):
        for batch in loader:
            n_graphs = batch.num_graphs
            ptr = batch.ptr.cpu().numpy() if hasattr(batch, "ptr") and batch.ptr is not None else None
            # references must be copied before official model mutates target
            ref_dq = batch.displacements.clone().detach().cpu().numpy()
            ref_vn = batch.update_velocities.clone().detach().cpu().numpy()
            q_np = batch.pos.detach().cpu().numpy()
            v_np = batch.velocities.detach().cpu().numpy()
            b = C.cast_batch(batch.to(device), torch.float64 if dtype == "fp64" else torch.float32)
            dq_p, vn_p, dq_prop, vn_prop = model_forward(model, kind, b)
            dq_p = dq_p.detach().cpu().numpy()
            vn_p = vn_p.detach().cpu().numpy()
            dqp = dq_prop.detach().cpu().numpy() if dq_prop is not None else None
            vnp = vn_prop.detach().cpu().numpy() if vn_prop is not None else None
            # split by ptr or equal sizes
            if ptr is None:
                ptr = np.arange(0, (n_graphs + 1) * (len(q_np) // n_graphs), len(q_np) // n_graphs)
            for gi in range(n_graphs):
                a, e = ptr[gi], ptr[gi + 1]
                yield (start + gi, q_np[a:e], v_np[a:e], ref_dq[a:e], ref_vn[a:e],
                       dq_p[a:e], vn_p[a:e],
                       dqp[a:e] if dqp is not None else None,
                       vnp[a:e] if vnp is not None else None)
            start += n_graphs


def test_metrics_for_model(model, kind, graphs, batch_size, device, dtype, key):
    n_atoms = 0; n_H = 0; n_O = 0
    sums = {k: 0.0 for k in ["dq2", "dq_abs", "dv2", "dv_abs", "dq2_H", "dv2_H", "dq_abs_H", "dv_abs_H",
                             "dq2_O", "dv2_O", "dq_abs_O", "dv_abs_O",
                             "m_dq2", "m_dv2", "m_dq_abs", "m_dv_abs"]}
    for idx, q, v, dq_ref, vn_ref, dq_p, vn_p, _, _ in iter_predictions(model, kind, graphs, batch_size, device, dtype):
        er = dq_p - dq_ref; ev = vn_p - vn_ref
        z = np.where(np.arange(len(q)) % 3 == 0, 8, 1)
        H = z == 1; O = z == 8
        m = np.where(z == 1, 1.008, 15.999)[:, None]
        sums["dq2"] += float(np.sum(er ** 2)); sums["dq_abs"] += float(np.sum(np.abs(er)))
        sums["dv2"] += float(np.sum(ev ** 2)); sums["dv_abs"] += float(np.sum(np.abs(ev)))
        sums["dq2_H"] += float(np.sum(er[H] ** 2)); sums["dv2_H"] += float(np.sum(ev[H] ** 2))
        sums["dq_abs_H"] += float(np.sum(np.abs(er[H]))); sums["dv_abs_H"] += float(np.sum(np.abs(ev[H])))
        sums["dq2_O"] += float(np.sum(er[O] ** 2)); sums["dv2_O"] += float(np.sum(ev[O] ** 2))
        sums["dq_abs_O"] += float(np.sum(np.abs(er[O]))); sums["dv_abs_O"] += float(np.sum(np.abs(ev[O])))
        sums["m_dq2"] += float(np.sum(m * er ** 2)); sums["m_dv2"] += float(np.sum(m * ev ** 2))
        sums["m_dq_abs"] += float(np.sum(np.sqrt(m) * np.abs(er)))
        sums["m_dv_abs"] += float(np.sum(np.sqrt(m) * np.abs(ev)))
        n_atoms += er.size; n_H += int(H.sum()) * 3; n_O += int(O.sum()) * 3
    out = dict(
        samples=len(graphs), n_atoms=n_atoms,
        position_RMSE_A=math.sqrt(sums["dq2"] / n_atoms),
        position_MAE_A=sums["dq_abs"] / n_atoms,
        velocity_RMSE_A_fs=math.sqrt(sums["dv2"] / n_atoms),
        velocity_MAE_A_fs=sums["dv_abs"] / n_atoms,
        H_position_RMSE_A=math.sqrt(sums["dq2_H"] / n_H),
        H_position_MAE_A=sums["dq_abs_H"] / n_H,
        H_velocity_RMSE_A_fs=math.sqrt(sums["dv2_H"] / n_H),
        H_velocity_MAE_A_fs=sums["dv_abs_H"] / n_H,
        O_position_RMSE_A=math.sqrt(sums["dq2_O"] / n_O),
        O_position_MAE_A=sums["dq_abs_O"] / n_O,
        O_velocity_RMSE_A_fs=math.sqrt(sums["dv2_O"] / n_O),
        O_velocity_MAE_A_fs=sums["dv_abs_O"] / n_O,
        mass_weighted_position_RMSE=math.sqrt(sums["m_dq2"] / (15.999 * 64 + 1.008 * 128) / 3),
        mass_weighted_velocity_RMSE=math.sqrt(sums["m_dv2"] / (15.999 * 64 + 1.008 * 128) / 3),
    )
    return out


def frame_metrics(q, v, dq_ref, vn_ref, dq_pred, vn_pred, masses, cell, z):
    """All Task-D metrics for one molecular configuration (192 atoms, 64 waters)."""
    q = np.asarray(q, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    dq_ref = np.asarray(dq_ref, dtype=np.float64); vn_ref = np.asarray(vn_ref, dtype=np.float64)
    dq_pred = np.asarray(dq_pred, dtype=np.float64); vn_pred = np.asarray(vn_pred, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64).reshape(-1)
    z = np.asarray(z)
    H = z == 1; O = z == 8
    nm = len(q) // 3
    mm = masses.reshape(nm, 3)
    m_mol = mm.sum(1)
    er = dq_pred - dq_ref
    ev = vn_pred - vn_ref
    # basic species / overall
    d = {}
    d["pos_MSE_A2"] = float(np.mean(er ** 2))
    d["vel_MSE_A2_fs2"] = float(np.mean(ev ** 2))
    d["pos_RMSE_A"] = math.sqrt(d["pos_MSE_A2"])
    d["vel_RMSE_A_fs"] = math.sqrt(d["vel_MSE_A2_fs2"])
    d["pos_MAE_A"] = float(np.mean(np.abs(er)))
    d["vel_MAE_A_fs"] = float(np.mean(np.abs(ev)))
    for nm_s, mask in [("H", H), ("O", O)]:
        d[f"pos_MSE_{nm_s}_A2"] = float(np.mean(er[mask] ** 2))
        d[f"vel_MSE_{nm_s}_A2_fs2"] = float(np.mean(ev[mask] ** 2))
        d[f"pos_RMSE_{nm_s}_A"] = math.sqrt(d[f"pos_MSE_{nm_s}_A2"])
        d[f"vel_RMSE_{nm_s}_A_fs"] = math.sqrt(d[f"vel_MSE_{nm_s}_A2_fs2"])
    m_ext = masses[:, None]
    d["mass_weighted_pos_MSE"] = float(np.sum(m_ext * er ** 2) / (masses.sum() * 3))
    d["mass_weighted_vel_MSE"] = float(np.sum(m_ext * ev ** 2) / (masses.sum() * 3))
    # D1 geometry of next configuration
    q_next_ref = q + dq_ref
    q_next_pred = q + dq_pred
    g_ref = C.water_geometry(q_next_ref, cell)
    g_pred = C.water_geometry(q_next_pred, cell)
    bond_err_pred = np.stack([g_pred["b1"] - g_ref["b1"], g_pred["b2"] - g_ref["b2"]], axis=1)
    d["bond_length_RMSE_A"] = float(np.sqrt(np.mean(bond_err_pred ** 2)))
    d["bond_length_bias_A"] = float(np.mean(bond_err_pred))
    d["bond_length_MAE_A"] = float(np.mean(np.abs(bond_err_pred)))
    ang_err = g_pred["angle_deg"] - g_ref["angle_deg"]
    d["angle_RMSE_deg"] = float(np.sqrt(np.mean(ang_err ** 2)))
    d["angle_bias_deg"] = float(np.mean(ang_err))
    d["angle_MAE_deg"] = float(np.mean(np.abs(ang_err)))
    hh_err = g_pred["b12"] - g_ref["b12"]
    d["HH_RMSE_A"] = float(np.sqrt(np.mean(hh_err ** 2)))
    # COM displacement (mass-weighted, use molecular coordinates directly; small step)
    dqm_ref = dq_ref.reshape(nm, 3, 3); dqm_pred = dq_pred.reshape(nm, 3, 3)
    d2_ref = dq_ref.reshape(nm, 3, 3); d2_pred = dq_pred.reshape(nm, 3, 3)
    dcom_ref = np.einsum("mi,mia->ma", mm, d2_ref) / m_mol[:, None]
    dcom_pred = np.einsum("mi,mia->ma", mm, d2_pred) / m_mol[:, None]
    dcom_err = dcom_pred - dcom_ref
    d["com_displacement_RMSE_A"] = float(np.sqrt(np.mean(np.sum(dcom_err ** 2, axis=1))))
    d["com_displacement_MAE_A"] = float(np.mean(np.linalg.norm(dcom_err, axis=1)))
    # D1 orientation via Kabsch on current -> next molecular geometry (PBC-safe rrel)
    dtv_ref = C.decompose_velocity_fixed_geometry(q, np.zeros_like(q), masses, cell)
    rrel_cur = dtv_ref["rrel"]  # [M,3atoms,3]
    rcom_cur = dtv_ref["rcom"]
    com_next_ref = np.einsum("mi,mia->ma", mm, q_next_ref.reshape(nm, 3, 3)) / m_mol[:, None]
    com_next_pred = np.einsum("mi,mia->ma", mm, q_next_pred.reshape(nm, 3, 3)) / m_mol[:, None]
    # PBC-safe relative next positions around next COM (use current image + dq - dcom)
    rnext_ref = rrel_cur + (dq_ref.reshape(nm, 3, 3) - dcom_ref[:, None, :])
    rnext_pred = rrel_cur + (dq_pred.reshape(nm, 3, 3) - dcom_pred[:, None, :])
    def kabsch_batch(A, B, w):
        H = np.einsum("mi,mia,mib->mab", w, A, B)
        U, S, Vt = np.linalg.svd(H)
        det = np.sign(np.linalg.det(np.einsum("mba,mbc->mac", Vt, U)))
        D = np.zeros_like(H); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = det
        return np.einsum("mba,mbc,mcd->mad", Vt, D, U)
    R_ref = kabsch_batch(rrel_cur, rnext_ref, mm)
    R_pred = kabsch_batch(rrel_cur, rnext_pred, mm)
    Rerr = np.einsum("mab,mcb->mac", R_pred, R_ref)
    tr = np.trace(Rerr, axis1=1, axis2=2)
    orient_err = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    d["orientation_error_deg_mean"] = float(np.mean(orient_err))
    # displacement error rigid/internal decomposition (linearized about current geometry)
    err_m = er.reshape(nm, 3, 3)
    e_trans = np.einsum("mi,mia->ma", mm, err_m) / m_mol[:, None]
    e_rel = err_m - e_trans[:, None, :]
    ang = np.einsum("mi,mic->mc", mm, np.cross(rrel_cur, e_rel))
    eye = np.eye(3); r2 = np.sum(rrel_cur ** 2, axis=-1)
    inertia = np.einsum("mi,miab->mab", mm, r2[:, :, None, None] * eye[None, None] - rrel_cur[:, :, :, None] * rrel_cur[:, :, None, :])
    omega_err = np.einsum("mab,mb->ma", np.linalg.pinv(inertia), ang)
    e_rot = np.cross(omega_err[:, None, :], rrel_cur)
    e_int = e_rel - e_rot
    # displacement decomposition atom-wise RMS metrics
    d["disp_error_trans_RMS_A"] = float(np.sqrt(np.mean(np.sum(e_trans ** 2, axis=1))))
    d["disp_error_rot_RMS_A"] = float(np.sqrt(np.mean(np.sum(e_rot ** 2, axis=2))))
    d["disp_error_internal_RMS_A"] = float(np.sqrt(np.mean(np.sum(e_int ** 2, axis=2))))
    # D2 fixed-reference-geometry velocity decomposition
    dv_ref = C.decompose_velocity_fixed_geometry(q, vn_ref, masses, cell)
    dv_pred = C.decompose_velocity_fixed_geometry(q, vn_pred, masses, cell)
    vel_com_err = dv_pred["trans"] - dv_ref["trans"]
    ang_vel_err = dv_pred["rot"] - dv_ref["rot"]
    vel_int_err = (dv_pred["internal_atom"] - dv_ref["internal_atom"]).reshape(nm, 3, 3)
    d["vel_trans_RMS_A_fs"] = float(np.sqrt(np.mean(np.sum(vel_com_err ** 2, axis=1))))
    d["vel_rot_angular_freq_RMS_rad_fs"] = float(np.sqrt(np.mean(np.sum(ang_vel_err ** 2, axis=1))))
    # tangential rotational velocity error (atom-level)
    vrot_ref_a = dv_ref["rotation_atom"]; vrot_pred_a = dv_pred["rotation_atom"]
    d["vel_rot_tangential_RMS_A_fs"] = float(np.sqrt(np.mean(np.sum((vrot_pred_a - vrot_ref_a) ** 2, axis=-1))))
    d["vel_internal_RMS_A_fs"] = float(np.sqrt(np.mean(np.sum(vel_int_err ** 2, axis=2))))
    d["vel_total_error_RMS_A_fs"] = float(np.sqrt(np.mean(np.sum(ev ** 2, axis=-1))))
    # velocity decomposition bias (drift of mode errors)
    d["vel_trans_bias_vec_mean_A_fs"] = float(np.mean(np.linalg.norm(vel_com_err, axis=1)))
    # OH stretch/bend relative velocity errors
    oi = np.arange(0, 192, 3)
    stretch_errs = []; bend_errs = []
    for hidx in (np.arange(1, 192, 3), np.arange(2, 192, 3)):
        r = C.minimum_image_vec(q[hidx] - q[oi], cell)
        n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        vrel_ref = vn_ref[hidx] - vn_ref[oi]; vrel_pred = vn_pred[hidx] - vn_pred[oi]
        stretch_errs.append((np.sum(vrel_pred * n, 1) - np.sum(vrel_ref * n, 1)) ** 2)
        bend_ref = vrel_ref - np.sum(vrel_ref * n, 1, keepdims=True) * n
        bend_pred = vrel_pred - np.sum(vrel_pred * n, 1, keepdims=True) * n
        bend_errs.append(np.sum((bend_pred - bend_ref) ** 2, axis=1))
    d["vel_OH_stretch_RMS_A_fs"] = float(np.sqrt(np.mean(np.concatenate(stretch_errs))))
    d["vel_bend_RMS_A_fs"] = float(np.sqrt(np.mean(np.concatenate(bend_errs))))
    # D3 mode kinetic energies per molecule (fixed reference geometry)
    def mol_ke(dv):
        mass = dv["mass"]
        trans = 0.5 * C.KINETIC_TO_EV * mass * np.sum(dv["vcom"] ** 2, axis=1)
        # use I*omega (=angular momentum) for numerical stability
        L = np.einsum("mab,mb->ma", dv["inertia"], dv["omega"])
        rot = 0.5 * C.KINETIC_TO_EV * np.einsum("ma,ma->m", dv["omega"], L)
        total = 0.5 * C.KINETIC_TO_EV * np.einsum("mi,mia->m", mm, dv["vm"] ** 2)
        internal = total - trans - rot
        return trans, rot, internal, total
    tref, rref, iref, toref = mol_ke(dv_ref)
    tpred, rpred, ipred, topred = mol_ke(dv_pred)
    d["KE_trans_pred_eV"] = float(np.sum(tpred)); d["KE_trans_ref_eV"] = float(np.sum(tref))
    d["KE_rot_pred_eV"] = float(np.sum(rpred)); d["KE_rot_ref_eV"] = float(np.sum(rref))
    d["KE_internal_pred_eV"] = float(np.sum(ipred)); d["KE_internal_ref_eV"] = float(np.sum(iref))
    d["KE_total_pred_eV"] = float(np.sum(topred)); d["KE_total_ref_eV"] = float(np.sum(toref))
    d["KE_trans_error_eV"] = float(np.sum(tpred - tref))
    d["KE_rot_error_eV"] = float(np.sum(rpred - rref))
    d["KE_internal_error_eV"] = float(np.sum(ipred - iref))
    d["KE_total_error_eV"] = float(np.sum(topred - toref))
    # molecule-level arrays for distributions / covariance
    mol = dict(
        bond_abs=0.5 * (np.abs(g_pred["b1"] - g_ref["b1"]) + np.abs(g_pred["b2"] - g_ref["b2"])),
        angle_abs=np.abs(ang_err), hh_abs=np.abs(hh_err),
        com_err=np.linalg.norm(dcom_err, axis=1), orient_err=orient_err,
        disp_trans=np.linalg.norm(e_trans, axis=1),
        disp_rot=np.sqrt(np.mean(np.sum(e_rot ** 2, axis=2), axis=1)),
        disp_int=np.sqrt(np.mean(np.sum(e_int ** 2, axis=2), axis=1)),
        vel_trans=np.linalg.norm(vel_com_err, axis=1),
        vel_rot_ang=np.linalg.norm(ang_vel_err, axis=1),
        vel_int=np.sqrt(np.mean(np.sum(vel_int_err ** 2, axis=2), axis=1)),
        ke_trans_err=tpred - tref, ke_rot_err=rpred - rref,
        ke_int_err=ipred - iref, ke_total_err=topred - toref,
        ke_trans_ref=tref, ke_rot_ref=rref, ke_int_ref=iref,
    )
    return d, mol


def summarize_distribution(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return dict(n=int(arr.size), mean=float(np.mean(arr)), std=float(np.std(arr)),
                median=float(np.median(arr)), p05=float(np.percentile(arr, 5)),
                p25=float(np.percentile(arr, 25)), p75=float(np.percentile(arr, 75)),
                p95=float(np.percentile(arr, 95)), p99=float(np.percentile(arr, 99)),
                min=float(np.min(arr)), max=float(np.max(arr)))


def evaluate_val_model(model, kind, graphs, batch_size, device, dtype, key, seed, model_name):
    per_sample = []
    mol_acc = {k: [] for k in ["bond_abs", "angle_abs", "hh_abs", "com_err", "orient_err",
                               "disp_trans", "disp_rot", "disp_int", "vel_trans", "vel_rot_ang",
                               "vel_int", "ke_trans_err", "ke_rot_err", "ke_int_err", "ke_total_err"]}
    for idx, q, v, dq_ref, vn_ref, dq_p, vn_p, dqp, vnp in iter_predictions(model, kind, graphs, batch_size, device, dtype):
        z = np.where(np.arange(len(q)) % 3 == 0, 8, 1)
        masses = np.where(z == 1, 1.008, 15.999)
        cell = np.array([[12.4172, 0, 0], [0, 12.4172, 0], [0, 0, 12.4172]])
        # VAL graphs all share the official cubic cell; read from graph if needed by caller
        d, mol = frame_metrics(q, v, dq_ref, vn_ref, dq_p, vn_p, masses, cell, z)
        # carry proposal metrics for DSRT
        if kind != "official" and dqp is not None:
            dp = dqp - dq_ref; vp = vnp - vn_ref
            fp = dq_p - dq_ref; fv = vn_p - vn_ref
            d["proposal_pos_RMSE_A"] = float(np.sqrt(np.mean(dp ** 2)))
            d["proposal_vel_RMSE_A_fs"] = float(np.sqrt(np.mean(vp ** 2)))
            d["proposal_pos_MAE_A"] = float(np.mean(np.abs(dp)))
            d["proposal_vel_MAE_A_fs"] = float(np.mean(np.abs(vp)))
            d["refinement_pos_gain_fraction"] = float(1.0 - d["pos_MSE_A2"] / max(d["proposal_pos_RMSE_A"] ** 2, 1e-30))
            d["refinement_vel_gain_fraction"] = float(1.0 - d["vel_MSE_A2_fs2"] / max(d["proposal_vel_RMSE_A_fs"] ** 2, 1e-30))
            d["refinement_pos_corr_RMS_A"] = float(np.sqrt(np.mean((dq_p - dqp) ** 2)))
            d["refinement_vel_corr_RMS_A_fs"] = float(np.sqrt(np.mean((vn_p - vnp) ** 2)))
        row = {"checkpoint": key, "seed": seed, "model": model_name, "sample_id": int(idx), **d}
        per_sample.append(row)
        for k in mol_acc:
            mol_acc[k].append(mol[k])
    mol_arrays = {k: np.concatenate(v) for k, v in mol_acc.items()}
    # distribution summary
    dist = {k: summarize_distribution(v) for k, v in mol_arrays.items()}
    # covariances between mode errors across molecules
    def corr(a, b):
        if np.std(a) < 1e-30 or np.std(b) < 1e-30:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    cov = {
        "corr_ke_trans_vs_internal_error": corr(mol_arrays["ke_trans_err"], mol_arrays["ke_int_err"]),
        "corr_ke_rot_vs_internal_error": corr(mol_arrays["ke_rot_err"], mol_arrays["ke_int_err"]),
        "corr_vel_trans_vs_internal_error": corr(mol_arrays["vel_trans"], mol_arrays["vel_int"]),
        "corr_disp_trans_vs_internal_error": corr(mol_arrays["disp_trans"], mol_arrays["disp_int"]),
        "corr_orient_vs_bond_error": corr(mol_arrays["orient_err"], mol_arrays["bond_abs"]),
    }
    # aggregate summary row
    keys_avg = [k for k in per_sample[0].keys() if k not in ("checkpoint", "seed", "model", "sample_id")]
    summary = {"checkpoint": key, "seed": seed, "model": model_name,
               "n_frames": len(per_sample), "n_molecules": int(len(mol_arrays["bond_abs"]))}
    rmse_from_mse = {
        "pos_MSE_A2": "pos_RMSE_A", "vel_MSE_A2_fs2": "vel_RMSE_A_fs",
        "pos_MSE_H_A2": "pos_RMSE_H_A", "pos_MSE_O_A2": "pos_RMSE_O_A",
        "vel_MSE_H_A2_fs2": "vel_RMSE_H_A_fs", "vel_MSE_O_A2_fs2": "vel_RMSE_O_A_fs",
    }
    for k in keys_avg:
        vals = [float(r[k]) for r in per_sample]
        if k in rmse_from_mse.values():
            summary[f"mean_frame_{k}"] = float(np.mean(vals))
        else:
            summary[k] = float(np.mean(vals))
    for mkey, rkey in rmse_from_mse.items():
        summary[rkey] = float(np.sqrt(max(summary[mkey], 0.0)))
    summary["rmse_definition"] = "global sqrt(mean atom-component MSE); mean_frame_* = mean of per-frame RMSE"
    summary["molecule_distributions"] = dist
    summary["error_covariances"] = cov
    return per_sample, summary, mol_arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--official-batch-size", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    C.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    work = OUT / "_work"
    work.mkdir(parents=True, exist_ok=True)
    val_graphs_d64, _ = load_graph_list("val", None, torch.float64)
    test_graphs_d64, _ = load_graph_list("test", None, torch.float64)
    only = set(args.only.split(",")) if args.only else None
    repro_rows = []
    val_rows_all = []; val_summary_all = []; mol_arrays_all = {}
    for key, seed, model_name, path, role in C.CKPTS:
        if only and key not in only:
            continue
        test_cache = work / f"{key}_test.json"
        val_summary_cache = work / f"{key}_val_summary.json"
        val_rows_cache = work / f"{key}_val_samples.csv"
        val_mol_cache = work / f"{key}_val_mol.npz"
        t0 = time.time()
        kind = "official" if key == "official" else "dsrt"
        need_test = not (args.resume and test_cache.exists())
        need_val = not (args.resume and val_summary_cache.exists() and val_rows_cache.exists() and val_mol_cache.exists())
        if not need_test and not need_val:
            repro_rows.append(json.load(open(test_cache)))
            val_summary_all.append(json.load(open(val_summary_cache)))
            val_rows_all.extend(list(csv.DictReader(open(val_rows_cache))))
            for k in ["bond_abs"]:
                pass
            mol_arrays_all[key] = dict(np.load(val_mol_cache))
            print(f"[{key}] resumed from cache", flush=True)
            continue
        if kind == "official":
            model, payload, cfg = C.load_official_model(device=device, dtype="fp64")
            dtype = "fp64"
            bs = args.official_batch_size
            rms = [float(x) for x in payload["rms_targets"]]
        else:
            model, payload, cfg = C.load_dsrt_model(path, device=device, dtype="fp32")
            dtype = "fp32"
            bs = args.batch_size
            rms = [float(x) for x in cfg["normalization"]["rms_targets"]]
            if hasattr(model, "set_diagnostics"):
                model.set_diagnostics(False)
        if need_test:
            print(f"[{key}] start test eval ({len(test_graphs_d64)} frames) device={device}", flush=True)
            test_graphs = [C.cast_graph(g.clone(), torch.float64 if dtype == "fp64" else torch.float32)
                           for g in test_graphs_d64]
            test_m = test_metrics_for_model(model, kind, test_graphs, bs, device, dtype, key)
            stored = stored_test_metrics(key)
            diffs = {}
            for k_out, k_st in [("position_RMSE_A", "pos_RMSE"), ("velocity_RMSE_A_fs", "vel_RMSE"),
                                ("position_MAE_A", "pos_MAE"), ("velocity_MAE_A_fs", "vel_MAE")]:
                diffs[k_out] = abs(test_m[k_out] - stored[k_st]) / max(abs(stored[k_st]), 1e-30)
            max_rel = max(diffs.values())
            row = {"checkpoint": key, "seed": seed, "model": model_name,
                   "stored_source": stored["source"],
                   "stored_position_RMSE_A": stored["pos_RMSE"],
                   "stored_velocity_RMSE_A_fs": stored["vel_RMSE"],
                   "stored_position_MAE_A": stored["pos_MAE"],
                   "stored_velocity_MAE_A_fs": stored["vel_MAE"],
                   **test_m, "max_relative_diff_vs_stored": max_rel,
                   "reproduced_within_1e-5_rel": bool(max_rel < 1e-5)}
            C.write_json(test_cache, row)
            print(f"[{key}] TEST pos={test_m['position_RMSE_A']:.8e} vel={test_m['velocity_RMSE_A_fs']:.8e} max_rel_diff={max_rel:.2e}", flush=True)
            del test_graphs
        else:
            row = json.load(open(test_cache))
            print(f"[{key}] TEST resumed from cache", flush=True)
        repro_rows.append(row)
        if need_val:
            val_graphs = [C.cast_graph(g.clone(), torch.float64 if dtype == "fp64" else torch.float32)
                          for g in val_graphs_d64]
            rows, summary, mol_arr = evaluate_val_model(model, kind, val_graphs, bs, device, dtype, key, seed, model_name)
            C.write_json(val_summary_cache, summary)
            fields = list(rows[0].keys())
            with open(val_rows_cache, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
            np.savez_compressed(val_mol_cache, **{k: v.astype(np.float32) for k, v in mol_arr.items()})
            val_rows_all.extend(rows); val_summary_all.append(summary); mol_arrays_all[key] = mol_arr
            print(f"[{key}] VAL done pos={summary['pos_RMSE_A']:.8e} vel={summary['vel_RMSE_A_fs']:.8e} elapsed={time.time()-t0:.1f}s", flush=True)
            del val_graphs
        else:
            summary = json.load(open(val_summary_cache)); val_summary_all.append(summary)
            val_rows_all.extend(list(csv.DictReader(open(val_rows_cache))))
            mol_arrays_all[key] = dict(np.load(val_mol_cache))
            print(f"[{key}] VAL resumed from cache", flush=True)
        del model, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # write outputs
    def write_csv(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    if only:
        C.write_json(work / "subset_run_meta.json", {"done": [r["checkpoint"] for r in val_summary_all]})
        print("SUBSET DONE", [r["checkpoint"] for r in val_summary_all], flush=True)
        return
    write_csv(OUT / "endpoint_reproduction.csv", repro_rows)
    write_csv(OUT / "molecular_errors/val_molecular_per_sample.csv", val_rows_all)
    sum_rows = [{k: v for k, v in r.items() if k not in ("molecule_distributions", "error_covariances")}
                for r in val_summary_all]
    write_csv(OUT / "molecular_errors/val_molecular_summary.csv", sum_rows)
    C.write_json(OUT / "molecular_errors/molecular_summary.json", val_summary_all)
    # species attribution relative to official
    official = next((r for r in val_summary_all if r["checkpoint"] == "official"), None)
    species_rows = []
    if official is not None:
        for r in val_summary_all:
            extra_pos = r["pos_MSE_A2"] - official["pos_MSE_A2"]
            extra_vel = r["vel_MSE_A2_fs2"] - official["vel_MSE_A2_fs2"]
            nH, nO = 128.0, 64.0
            # unweighted total MSE = (nH/n)*MSE_H + (nO/n)*MSE_O
            contrib_H_pos = (nH / 192.0) * (r["pos_MSE_H_A2"] - official["pos_MSE_H_A2"]) / extra_pos if abs(extra_pos) > 1e-30 else None
            contrib_O_pos = (nO / 192.0) * (r["pos_MSE_O_A2"] - official["pos_MSE_O_A2"]) / extra_pos if abs(extra_pos) > 1e-30 else None
            contrib_H_vel = (nH / 192.0) * (r["vel_MSE_H_A2_fs2"] - official["vel_MSE_H_A2_fs2"]) / extra_vel if abs(extra_vel) > 1e-30 else None
            contrib_O_vel = (nO / 192.0) * (r["vel_MSE_O_A2_fs2"] - official["vel_MSE_O_A2_fs2"]) / extra_vel if abs(extra_vel) > 1e-30 else None
            species_rows.append({
                "checkpoint": r["checkpoint"], "seed": r["seed"], "model": r["model"],
                "pos_RMSE_A": r["pos_RMSE_A"], "vel_RMSE_A_fs": r["vel_RMSE_A_fs"],
                "H_pos_RMSE_A": r["pos_RMSE_H_A"], "O_pos_RMSE_A": r["pos_RMSE_O_A"],
                "H_vel_RMSE_A_fs": r["vel_RMSE_H_A_fs"], "O_vel_RMSE_A_fs": r["vel_RMSE_O_A_fs"],
                "H_pos_over_O_pos_RMSE": r["pos_RMSE_H_A"] / max(r["pos_RMSE_O_A"], 1e-30),
                "H_vel_over_O_vel_RMSE": r["vel_RMSE_H_A_fs"] / max(r["vel_RMSE_O_A_fs"], 1e-30),
                "H_pos_target_normalized_RMSE": r["pos_RMSE_H_A"] / (0.05754248797893524 * 0.5),
                "O_pos_target_normalized_RMSE": r["pos_RMSE_O_A"] / (0.05754248797893524 * 0.5),
                "H_vel_target_normalized_RMSE": r["vel_RMSE_H_A_fs"] / (0.013043714687228203 * 0.5),
                "O_vel_target_normalized_RMSE": r["vel_RMSE_O_A_fs"] / (0.013043714687228203 * 0.5),
                "mass_weighted_pos_MSE": r["mass_weighted_pos_MSE"],
                "mass_weighted_vel_MSE": r["mass_weighted_vel_MSE"],
                "official_own_H_pos_MSE_fraction": ((nH / 192.0) * r["pos_MSE_H_A2"]) / r["pos_MSE_A2"] if r["checkpoint"] == "official" else None,
                "official_own_O_pos_MSE_fraction": ((nO / 192.0) * r["pos_MSE_O_A2"]) / r["pos_MSE_A2"] if r["checkpoint"] == "official" else None,
                "H_extra_pos_MSE_fraction_vs_official": contrib_H_pos,
                "O_extra_pos_MSE_fraction_vs_official": contrib_O_pos,
                "H_extra_vel_MSE_fraction_vs_official": contrib_H_vel,
                "O_extra_vel_MSE_fraction_vs_official": contrib_O_vel,
                "pos_extra_MSE_vs_official": extra_pos,
                "vel_extra_MSE_vs_official": extra_vel,
            })
    write_csv(OUT / "molecular_errors/val_species_attribution.csv", species_rows)
    # compact per-molecule arrays for plotting (NPZ)
    npz = {}
    for key, d in mol_arrays_all.items():
        for k, v in d.items():
            npz[f"{key}__{k}"] = v.astype(np.float32)
    if npz:
        np.savez_compressed(OUT / "molecular_errors/val_molecule_metric_arrays.npz", **npz)
    C.write_json(OUT / "molecular_errors/endpoint_molecular_run_meta.json", {
        "device": str(device), "batch_size_dsrt": args.batch_size,
        "batch_size_official": args.official_batch_size,
        "checkpoints_done": [r["checkpoint"] for r in val_summary_all],
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print("DONE", len(val_summary_all), flush=True)


if __name__ == "__main__":
    main()
