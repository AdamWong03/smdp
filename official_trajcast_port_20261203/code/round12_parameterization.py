"""Round-12 Task E: direct vs ballistic target parameterization & optimal linear diagnostics.

Zero training. All coefficients estimated by closed-form least squares on the
5000-frame TRAIN split and evaluated on the 1250-frame VAL split.  Bootstrap
uncertainty resamples independent molecular configurations (frames).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
DATA = ROOT / "runs/round12_data"
OUT = ROOT / "results/round12/parameterization"
H_FS = 5.0
N_BOOT = 200
BOOT_SEED = 20261222


def load_split(split):
    d = np.load(DATA / f"targets_{split}.npz")
    return {k: d[k] for k in d.files}


def decompose_vel_frame(q, v, masses, cell, mol_ids):
    """Vectorized over 64 molecules for one frame. q,v [N,3]."""
    q = q.astype(np.float64); v = v.astype(np.float64)
    m = masses.astype(np.float64)
    nm = len(q) // 3
    qm = q.reshape(nm, 3, 3); vm = v.reshape(nm, 3, 3); mm = m.reshape(nm, 3)
    mass = mm.sum(1)
    rcom = np.einsum("mi,mia->ma", mm, qm) / mass[:, None]
    rrel = C.minimum_image_vec(qm - rcom[:, None, :], cell)
    vcom = np.einsum("mi,mia->ma", mm, vm) / mass[:, None]
    vrel = vm - vcom[:, None, :]
    ang = np.einsum("mi,mic->mc", mm, np.cross(rrel, vrel))
    eye = np.eye(3)
    r2 = np.sum(rrel * rrel, axis=-1)
    inertia = np.einsum("mi,miab->mab", mm,
                        r2[:, :, None, None] * eye[None, None] -
                        rrel[:, :, :, None] * rrel[:, :, None, :])
    omega = np.einsum("mab,mb->ma", np.linalg.pinv(inertia), ang)
    vrot = np.cross(omega[:, None, :], rrel)
    vint = vrel - vrot
    return dict(qm=qm, vm=vm, rrel=rrel, rcom=rcom, vcom=vcom, omega=omega,
                vtrans_atom=np.broadcast_to(vcom[:, None, :], vm.shape),
                vrot_atom=vrot, vint_atom=vint, mass=mass, inertia=inertia)


def decompose_displacement_frame(q, dq, masses, cell):
    dt = decompose_vel_frame(q, np.zeros_like(dq), masses, cell, None)
    qm = dt["qm"]; rrel = dt["rrel"]; mm = masses.reshape(-1, 3)
    dqm = dq.astype(np.float64).reshape(-1, 3, 3)
    mass = mm.sum(1)
    # unwrap next positions relative to current geometry (small 5 fs step)
    qnext = qm + dqm
    rcom = dt["rcom"]
    rcom_next = rcom + np.einsum("mi,mia->ma", mm, dqm) / mass[:, None]
    dcom = rcom_next - rcom
    rnext = qnext - rcom_next[:, None, :]
    # Use current minimum-image relative vectors to keep molecule frame consistent;
    # next geometry differs by <<1 A so no image crossing.
    rnext_rel = dt["rrel"] + (dqm - dcom[:, None, :])
    # mass-weighted Kabsch per molecule
    M = len(mm)
    R = np.zeros((M, 3, 3))
    for i in range(M):
        H = (rrel[i] * mm[i][:, None]).T @ rnext_rel[i]
        U, S, Vt = np.linalg.svd(H)
        dd = np.sign(np.linalg.det(Vt.T @ U.T))
        R[i] = Vt.T @ np.diag([1.0, 1.0, dd]) @ U.T
    drot = np.einsum("mab,mib->mia", R, rrel) - rrel
    dint = dqm - dcom[:, None, :] - drot
    return dict(R=R, dtrans_atom=np.broadcast_to(dcom[:, None, :], dqm.shape),
                drot_atom=drot, dint_atom=dint, dcom=dcom, drel=dqm)


GROUP_A = ["global", "H", "O", "mode_translation", "mode_rotation", "mode_internal",
           "oh_stretch", "oh_bend", "dir_abs_parallel", "dir_abs_perp",
           "dir_comrel_parallel", "dir_comrel_perp",
           "dir_relOH_parallel", "dir_relOH_perp"]
GROUP_B = list(GROUP_A)


def frame_stats(d, frame):
    """Return sufficient stats for alpha (pos) and beta (vel) per group for one frame.

    num_alpha_g = sum_atoms(target_disp_g * source_vel_g)
    den_alpha_g = sum_atoms(source_vel_g^2)
    num_beta_g = sum_atoms(target_vel_g * source_vel_g)
    den_beta_g = sum_atoms(source_vel_g^2)
    """
    q = d["q"][frame].astype(np.float64); v = d["v"][frame].astype(np.float64)
    dq = d["dq"][frame].astype(np.float64); vn = d["vn"][frame].astype(np.float64)
    masses = d["masses"]; cell = d["cell"]; z = d["z"]
    dt_v = decompose_vel_frame(q, v, masses, cell, None)
    dt_vn = decompose_vel_frame(q, vn, masses, cell, None)
    dt_d = decompose_displacement_frame(q, dq, masses, cell)
    m = masses
    H = z == 1; O = z == 8
    na = {g: np.zeros(1) for g in GROUP_A}
    da = {g: np.zeros(1) for g in GROUP_A}
    nb = {g: np.zeros(1) for g in GROUP_B}
    db = {g: np.zeros(1) for g in GROUP_B}

    def add(g, tdisp, svel, tvel=None):
        # inputs are flattened vectors; sum over components
        na[g] += np.sum(tdisp * svel)
        da[g] += np.sum(svel * svel)
        if tvel is None:
            tvel = vn if tdisp is dq else (d["vn"][frame].astype(np.float64))
        nb[g] += np.sum(tvel * svel)
        db[g] += np.sum(svel * svel)

    # global and species (direct atomic vectors)
    for g, mask in [("global", np.ones(len(z), bool)), ("H", H), ("O", O)]:
        add(g, dq[mask], v[mask], vn[mask])
    # mode components (atom-wise vectors)
    for g, keyd, keyv, keyvn in [
        ("mode_translation", "dtrans_atom", "vtrans_atom", "vtrans_atom"),
        ("mode_rotation", "drot_atom", "vrot_atom", "vrot_atom"),
        ("mode_internal", "dint_atom", "vint_atom", "vint_atom"),
    ]:
        # displacement decomposition keys are dtrans_atom/drot_atom/dint_atom
        tdisp = dt_d[keyd]
        svel = dt_v[keyv]
        tvel = dt_vn[keyvn]
        add(g, tdisp, svel, tvel)
    # O-H stretch / bend relative H-O
    o_idx = np.arange(0, len(z), 3)
    h_indices = [np.arange(1, len(z), 3), np.arange(2, len(z), 3)]
    for hidx in h_indices:
        rel = dt_d["drel"].reshape(-1, 3, 3)  # [M,3,H1/H2/O]
        # easier: use atomic vectors and molecule broadcast
        q = d["q"][frame].astype(np.float64)
        r = q[hidx] - q[o_idx]
        r = C.minimum_image_vec(r, cell)
        n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        d_rel = dq[hidx] - dq[o_idx]
        v_rel = v[hidx] - v[o_idx]
        vn_rel = vn[hidx] - vn[o_idx]
        d_par = np.sum(d_rel * n, axis=1, keepdims=True) * n
        d_perp = d_rel - d_par
        v_par = np.sum(v_rel * n, axis=1, keepdims=True) * n
        v_perp = v_rel - v_par
        vn_par = np.sum(vn_rel * n, axis=1, keepdims=True) * n
        vn_perp = vn_rel - vn_par
        add("oh_stretch", d_par, v_par, vn_par)
        add("oh_bend", d_perp, v_perp, vn_perp)
    # directional H analyses; axis n = initial O->H unit vector
    q = d["q"][frame].astype(np.float64)
    for label, hidx in zip(("H1", "H2"), h_indices):
        r = C.minimum_image_vec(q[hidx] - q[o_idx], cell)
        n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        dq_H = dq[hidx]; v_H = v[hidx]; vn_H = vn[hidx]
        # absolute
        for part, axis in [("parallel", 1), ("perp", 0)]:
            def proj(x):
                if axis == 1:
                    return np.sum(x * n, axis=1, keepdims=True) * n
                return x - np.sum(x * n, axis=1, keepdims=True) * n
            add(f"dir_abs_{part}", proj(dq_H), proj(v_H), proj(vn_H))
            # molecular COM-relative
            dcom_b = dt_d["dcom"]  # [M,3]
            vcom_b = dt_v["vcom"]
            vncom_b = dt_vn["vcom"]
            mol_i = np.arange(len(o_idx))
            add(f"dir_comrel_{part}", proj(dq_H - dcom_b[mol_i]),
                proj(v_H - vcom_b[mol_i]), proj(vn_H - vncom_b[mol_i]))
            # relative H-O
            add(f"dir_relOH_{part}", proj(dq_H - dq[o_idx]),
                proj(v_H - v[o_idx]), proj(vn_H - vn[o_idx]))
    return (np.array([na[g].item() for g in GROUP_A]),
            np.array([da[g].item() for g in GROUP_A]),
            np.array([nb[g].item() for g in GROUP_B]),
            np.array([db[g].item() for g in GROUP_B]))


def accumulate(d, indices=None):
    F = len(d["q"]) if indices is None else len(indices)
    indices = range(F) if indices is None else indices
    NA = np.zeros((F, len(GROUP_A))); DA = np.zeros_like(NA)
    NB = np.zeros((F, len(GROUP_B))); DB = np.zeros_like(NB)
    for j, fi in enumerate(indices):
        a, b, c, e = frame_stats(d, fi)
        NA[j] = a; DA[j] = b; NB[j] = c; DB[j] = e
    return NA, DA, NB, DB


def coeff_from_stats(num, den, h=H_FS):
    alpha = np.sum(num, 0) / (h * np.maximum(np.sum(den, 0), 1e-30))
    beta = np.sum(num, 0) / np.maximum(np.sum(den, 0), 1e-30)
    return alpha, beta


def bootstrap_ab(num_a, num_b, den, h=H_FS, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    F = len(num_a)
    out_a, out_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, F, size=F)
        den_sum = np.maximum(np.sum(den[idx], 0), 1e-30)
        out_a.append(np.sum(num_a[idx], 0) / (h * den_sum))
        out_b.append(np.sum(num_b[idx], 0) / den_sum)
    return np.array(out_a), np.array(out_b)


def direct_ballistic_stats(d, split_name):
    q = d["q"].astype(np.float64); v = d["v"].astype(np.float64)
    dq = d["dq"].astype(np.float64); vn = d["vn"].astype(np.float64)
    z = d["z"]; H = z == 1; O = z == 8
    h = H_FS
    rq = dq - h * v
    rv = vn - v
    def rms(x):
        return float(np.sqrt(np.mean(x * x)))
    def cos(a, b):
        num = np.sum(a * b); den = np.sqrt(np.sum(a * a) * np.sum(b * b))
        return float(num / max(den, 1e-30))
    out = {}
    for name, mask in [("global", np.ones(len(z), bool)), ("H", H), ("O", O)]:
        out[name] = dict(
            frames=int(len(dq)),
            rms_dq=rms(dq[:, mask]), rms_hv=rms(h * v[:, mask]),
            rms_rq=rms(rq[:, mask]), R_q=rms(rq[:, mask]) / rms(dq[:, mask]),
            cos_dq_hv=cos(dq[:, mask], h * v[:, mask]),
            cos_rq_hv=cos(rq[:, mask], h * v[:, mask]),
            rms_vn=rms(vn[:, mask]), rms_rv=rms(rv[:, mask]),
            R_v=rms(rv[:, mask]) / rms(vn[:, mask]),
            cos_vn_v=cos(vn[:, mask], v[:, mask]),
            cos_rv_v=cos(rv[:, mask], v[:, mask]),
        )
    # per-molecule mode velocity/position residual ratios for whole split
    # (stream over frames; sum squares only)
    sums = {m: {"v": 0.0, "vn": 0.0, "rv": 0.0, "dq": 0.0, "rq": 0.0,
                "hv": 0.0, "rq_res": 0.0} for m in
            ("translation", "rotation", "internal")}
    n_atoms = 0
    for f in range(len(dq)):
        dtv = decompose_vel_frame(d["q"][f], v[f], d["masses"], d["cell"], None)
        dtvn = decompose_vel_frame(d["q"][f], vn[f], d["masses"], d["cell"], None)
        dtd = decompose_displacement_frame(d["q"][f], dq[f], d["masses"], d["cell"])
        for name, vk, vnk, dk in [
            ("translation", "vtrans_atom", "vtrans_atom", "dtrans_atom"),
            ("rotation", "vrot_atom", "vrot_atom", "drot_atom"),
            ("internal", "vint_atom", "vint_atom", "dint_atom"),
        ]:
            va = dtv[vk]; vna = dtvn[vnk]; da = dtd[dk]
            s = sums[name]
            s["v"] += float(np.sum(va * va)); s["vn"] += float(np.sum(vna * vna))
            s["rv"] += float(np.sum((vna - va) ** 2))
            s["dq"] += float(np.sum(da * da))
            s["rq"] += float(np.sum((da - h * va) ** 2))
            s["hv"] += float(np.sum((h * va) ** 2))
        n_atoms += dq.shape[1]
    out["modes"] = {}
    for name, s in sums.items():
        out["modes"][name] = dict(
            rms_dq=math.sqrt(s["dq"] / n_atoms), rms_hv=math.sqrt(s["hv"] / n_atoms),
            rms_rq=math.sqrt(s["rq"] / n_atoms),
            R_q=math.sqrt(s["rq"] / max(s["dq"], 1e-30)),
            rms_vn=math.sqrt(s["vn"] / n_atoms), rms_rv=math.sqrt(s["rv"] / n_atoms),
            R_v=math.sqrt(s["rv"] / max(s["vn"], 1e-30)),
        )
    # Quantiles of targets and residuals
    qlist = {}
    for name, mask in [("global", np.ones(len(z), bool)), ("H", H), ("O", O)]:
        qlist[name] = {}
        for lab, arr in [("dq", dq[:, mask]), ("rq", rq[:, mask]),
                         ("vn", vn[:, mask]), ("rv", rv[:, mask]),
                         ("hv", h * v[:, mask]), ("v", v[:, mask])]:
            norms = np.linalg.norm(arr, axis=-1).ravel()
            qlist[name][lab] = {f"p{p}": float(np.percentile(norms, p))
                                for p in (0, 1, 5, 25, 50, 75, 95, 99, 100)}
            qlist[name][f"{lab}_rms"] = float(np.sqrt(np.mean(arr ** 2)))
    out["quantiles"] = qlist
    return out


def evaluate_parameterizations(val, coeffs_alpha, coeffs_beta, dir_coeffs):
    """Evaluate direct/ballistic/optimal scalar/optimal directional baselines on VAL.

    Values are target residual RMS after subtracting the named baseline; lower
    residual RMS only means smaller remaining target variance under that fixed
    baseline, not proven easier optimization or long-time accuracy.
    """
    dq = val["dq"].astype(np.float64); v = val["v"].astype(np.float64)
    vn = val["vn"].astype(np.float64); z = val["z"]
    H = z == 1; O = z == 8; h = H_FS
    rows = []
    # scalar optimal per group/species: alpha/beta fitted on TRAIN for global/H/O/modes
    idx_a = {g: i for i, g in enumerate(GROUP_A)}
    idx_b = {g: i for i, g in enumerate(GROUP_B)}
    # direct residual = target itself (baseline 0); ballistic baseline = h*v / v
    def rms(x):
        return float(np.sqrt(np.mean(x * x)))
    for g, mask in [("global", np.ones(len(z), bool)), ("H", H), ("O", O)]:
        a = coeffs_alpha[idx_a[g]]; b = coeffs_beta[idx_b[g]]
        groups = [
            ("direct", dq[:, mask], vn[:, mask]),
            ("current_ballistic", dq[:, mask] - h * v[:, mask], vn[:, mask] - v[:, mask]),
            ("optimal_scalar_linear", dq[:, mask] - a * h * v[:, mask], vn[:, mask] - b * v[:, mask]),
        ]
        for pname, rq, rv in groups:
            rows.append(dict(parameterization=pname, metric_group=g,
                             alpha=float(a), beta=float(b),
                             n_frames=int(len(dq)), n_atoms=int(mask.sum()),
                             position_residual_RMSE_A=rms(rq),
                             velocity_residual_RMSE_A_fs=rms(rv),
                             position_RMS_target_A=rms(dq[:, mask]),
                             velocity_RMS_target_A_fs=rms(vn[:, mask]),
                             position_explained_fraction=1.0 - (rms(rq) / rms(dq[:, mask])) ** 2,
                             velocity_explained_fraction=1.0 - (rms(rv) / rms(vn[:, mask])) ** 2))
    # Direct per-frame mode residual vector norms for modes/directional
    # Compute with exact data arrays in a fast loop (VAL 1250 frames).
    mode_acc = {m: {"dq": 0.0, "hv": 0.0, "vn": 0.0, "v": 0.0,
                    "direct_p": 0.0, "ballistic_p": 0.0, "opt_p": 0.0,
                    "direct_v": 0.0, "ballistic_v": 0.0, "opt_v": 0.0,
                    "n": 0} for m in
                ["mode_translation", "mode_rotation", "mode_internal", "oh_stretch", "oh_bend"]}
    # mapping mode -> keys
    for f in range(len(dq)):
        q = val["q"][f].astype(np.float64); vf = v[f]; vnf = vn[f]; dqf = dq[f]
        dtv = decompose_vel_frame(q, vf, val["masses"], val["cell"], None)
        dtvn = decompose_vel_frame(q, vnf, val["masses"], val["cell"], None)
        dtd = decompose_displacement_frame(q, dqf, val["masses"], val["cell"])
        for m, dk, vk in [("mode_translation", "dtrans_atom", "vtrans_atom"),
                          ("mode_rotation", "drot_atom", "vrot_atom"),
                          ("mode_internal", "dint_atom", "vint_atom")]:
            da = dtd[dk]; va = dtv[vk]; vna = dtvn[vk]
            acc = mode_acc[m]
            a = coeffs_alpha[idx_a[m]]; b = coeffs_beta[idx_b[m]]
            acc["dq"] += np.sum(da ** 2); acc["hv"] += np.sum((h * va) ** 2)
            acc["vn"] += np.sum(vna ** 2); acc["v"] += np.sum(va ** 2)
            acc["direct_p"] += np.sum(da ** 2)
            acc["ballistic_p"] += np.sum((da - h * va) ** 2)
            acc["opt_p"] += np.sum((da - a * h * va) ** 2)
            acc["direct_v"] += np.sum(vna ** 2)
            acc["ballistic_v"] += np.sum((vna - va) ** 2)
            acc["opt_v"] += np.sum((vna - b * va) ** 2)
            acc["n"] += da.size
        # OH stretch/bend
        o_idx = np.arange(0, 192, 3)
        for hidx in (np.arange(1, 192, 3), np.arange(2, 192, 3)):
            r = C.minimum_image_vec(q[hidx] - q[o_idx], val["cell"])
            n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
            d_rel = dqf[hidx] - dqf[o_idx]; v_rel = vf[hidx] - vf[o_idx]; vn_rel = vnf[hidx] - vnf[o_idx]
            dpar = np.sum(d_rel * n, 1, keepdims=True) * n; dperp = d_rel - dpar
            vpar = np.sum(v_rel * n, 1, keepdims=True) * n; vperp = v_rel - vpar
            vnpar = np.sum(vn_rel * n, 1, keepdims=True) * n; vnperp = vn_rel - vnpar
            for m, da, va, vna in [("oh_stretch", dpar, vpar, vnpar), ("oh_bend", dperp, vperp, vnperp)]:
                acc = mode_acc[m]
                a = coeffs_alpha[idx_a[m]]; b = coeffs_beta[idx_b[m]]
                acc["dq"] += np.sum(da ** 2); acc["hv"] += np.sum((h * va) ** 2)
                acc["vn"] += np.sum(vna ** 2); acc["v"] += np.sum(va ** 2)
                acc["direct_p"] += np.sum(da ** 2)
                acc["ballistic_p"] += np.sum((da - h * va) ** 2)
                acc["opt_p"] += np.sum((da - a * h * va) ** 2)
                acc["direct_v"] += np.sum(vna ** 2)
                acc["ballistic_v"] += np.sum((vna - va) ** 2)
                acc["opt_v"] += np.sum((vna - b * va) ** 2)
                acc["n"] += da.size
    for m, acc in mode_acc.items():
        a = coeffs_alpha[idx_a[m]]; b = coeffs_beta[idx_b[m]]
        n = acc["n"]
        rms0p = math.sqrt(acc["dq"] / n); rmsbp = math.sqrt(acc["ballistic_p"] / n)
        rmsop = math.sqrt(acc["opt_p"] / n); rms0v = math.sqrt(acc["vn"] / n)
        rmsbv = math.sqrt(acc["ballistic_v"] / n); rmsov = math.sqrt(acc["opt_v"] / n)
        for pname, rp, rv in [("direct", rms0p, rms0v),
                              ("current_ballistic", rmsbp, rmsbv),
                              ("optimal_scalar_linear", rmsop, rmsov)]:
            rows.append(dict(parameterization=pname, metric_group=m, alpha=float(a), beta=float(b),
                             n_frames=int(len(dq)), n_atoms=int(n // 3),
                             position_residual_RMSE_A=rp, velocity_residual_RMSE_A_fs=rv,
                             position_RMS_target_A=rms0p, velocity_RMS_target_A_fs=rms0v,
                             position_explained_fraction=1 - (rp / rms0p) ** 2 if rms0p else 0.0,
                             velocity_explained_fraction=1 - (rv / rms0v) ** 2 if rms0v else 0.0))
    # directional optimal H baselines applied on VAL (fit train dir coefficients)
    dir_keys = ["dir_abs_parallel", "dir_abs_perp", "dir_comrel_parallel", "dir_comrel_perp",
                "dir_relOH_parallel", "dir_relOH_perp"]
    dsum = {k: {"dq2": 0.0, "direct_p": 0.0, "ball_p": 0.0, "opt_p": 0.0,
                "vn2": 0.0, "direct_v": 0.0, "ball_v": 0.0, "opt_v": 0.0, "n": 0}
            for k in dir_keys}
    for f in range(len(dq)):
        q = val["q"][f].astype(np.float64); vf = v[f]; vnf = vn[f]; dqf = dq[f]
        dtv = decompose_vel_frame(q, vf, val["masses"], val["cell"], None)
        dtvn = decompose_vel_frame(q, vnf, val["masses"], val["cell"], None)
        dtd = decompose_displacement_frame(q, dqf, val["masses"], val["cell"])
        o_idx = np.arange(0, 192, 3)
        for hidx in (np.arange(1, 192, 3), np.arange(2, 192, 3)):
            r = C.minimum_image_vec(q[hidx] - q[o_idx], val["cell"])
            n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
            dq_H = dqf[hidx]; v_H = vf[hidx]; vn_H = vnf[hidx]
            mol_i = np.arange(len(o_idx))
            for label, dvec, vvec, vnvec in [
                ("abs", dq_H, v_H, vn_H),
                ("comrel", dq_H - dtd["dcom"][mol_i], v_H - dtv["vcom"][mol_i], vn_H - dtvn["vcom"][mol_i]),
                ("relOH", dq_H - dqf[o_idx], v_H - vf[o_idx], vn_H - vnf[o_idx]),
            ]:
                for part, par in [("parallel", True), ("perp", False)]:
                    def proj(x):
                        dot = np.sum(x * n, 1, keepdims=True) * n
                        return dot if par else x - dot
                    da = proj(dvec); va = proj(vvec); vna = proj(vnvec)
                    k = f"dir_{label}_{part}"
                    a = dir_coeffs["alpha"][k]; b = dir_coeffs["beta"][k]
                    acc = dsum[k]
                    acc["dq2"] += np.sum(da ** 2); acc["vn2"] += np.sum(vna ** 2)
                    acc["direct_p"] += np.sum(da ** 2); acc["ball_p"] += np.sum((da - h * va) ** 2)
                    acc["opt_p"] += np.sum((da - a * h * va) ** 2)
                    acc["direct_v"] += np.sum(vna ** 2); acc["ball_v"] += np.sum((vna - va) ** 2)
                    acc["opt_v"] += np.sum((vna - b * va) ** 2); acc["n"] += da.size
    for k, acc in dsum.items():
        a = dir_coeffs["alpha"][k]; b = dir_coeffs["beta"][k]; n = acc["n"]
        rms0p = math.sqrt(acc["dq2"] / n); rmsbp = math.sqrt(acc["ball_p"] / n); rmsop = math.sqrt(acc["opt_p"] / n)
        rms0v = math.sqrt(acc["vn2"] / n); rmsbv = math.sqrt(acc["ball_v"] / n); rmsov = math.sqrt(acc["opt_v"] / n)
        for pname, rp, rv in [("direct", rms0p, rms0v), ("current_ballistic", rmsbp, rmsbv),
                              ("optimal_directional_linear", rmsop, rmsov)]:
            rows.append(dict(parameterization=pname, metric_group=k, alpha=float(a), beta=float(b),
                             n_frames=int(len(dq)), n_atoms=int(n // 3),
                             position_residual_RMSE_A=rp, velocity_residual_RMSE_A_fs=rv,
                             position_RMS_target_A=rms0p, velocity_RMS_target_A_fs=rms0v,
                             position_explained_fraction=1 - (rp / rms0p) ** 2 if rms0p else 0.0,
                             velocity_explained_fraction=1 - (rv / rms0v) ** 2 if rms0v else 0.0))
    return rows, None


def accumulate_image_indices(val, indices):
    return accumulate(val, indices)


def harmonic_unit_test():
    # analytic harmonic oscillator with omega*h = pi, uniform phase
    h = 1.0
    omega = math.pi / h
    theta = np.linspace(0, 2 * math.pi, 20000, endpoint=False)
    q = np.cos(theta); v = -omega * np.sin(theta)
    qn = np.cos(theta + omega * h); vn = -omega * np.sin(theta + omega * h)
    dq = qn - q
    R_q = np.sqrt(np.mean((dq - h * v) ** 2)) / np.sqrt(np.mean(dq ** 2))
    R_v = np.sqrt(np.mean((vn - v) ** 2)) / np.sqrt(np.mean(vn ** 2))
    alpha = np.mean(dq * v) / (h * np.mean(v ** 2))
    beta = np.mean(vn * v) / np.mean(v ** 2)
    expected = {"R_q": math.sqrt(1 + math.pi ** 2 / 4), "R_v": 2.0,
                "alpha": 0.0, "beta": -1.0}
    got = {"R_q": float(R_q), "R_v": float(R_v), "alpha": float(alpha), "beta": float(beta)}
    ok = all(abs(got[k] - expected[k]) < 2e-3 for k in expected)
    return {"h": h, "omega_h": omega * h, "n_phases": len(theta),
            "expected": expected, "computed": got, "tolerance": 2e-3, "pass": bool(ok)}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_split("train"); val = load_split("val")
    print("loaded train/val", len(train["q"]), len(val["q"]), flush=True)
    # target distribution stats (E1)
    e1 = {
        "train": direct_ballistic_stats(train, "train"),
        "val": direct_ballistic_stats(val, "val"),
    }
    C.write_json(OUT / "target_parameterization_stats.json", e1)
    print("E1 done", time.time() - t0, flush=True)
    # sufficient stats on train for optimal linear coefficients
    NA, DA, NB, DB = accumulate(train)
    np.savez_compressed(OUT / "train_frame_sufficient_stats.npz",
                        alpha_num=NA, alpha_den=DA, beta_num=NB, beta_den=DB,
                        groups_a=np.array(GROUP_A), groups_b=np.array(GROUP_B))
    print("TRAIN sufficient stats done", time.time() - t0, flush=True)
    alpha = np.sum(NA, 0) / (H_FS * np.maximum(np.sum(DA, 0), 1e-30))
    beta = np.sum(NB, 0) / np.maximum(np.sum(DB, 0), 1e-30)
    boot_a, boot_b = bootstrap_ab(NA, NB, DA)
    coef_rows = []
    for i, g in enumerate(GROUP_A):
        coef_rows.append({
            "group": g,
            "alpha_position": float(alpha[i]),
            "alpha_ci95_low": float(np.percentile(boot_a[:, i], 2.5)),
            "alpha_ci95_high": float(np.percentile(boot_a[:, i], 97.5)),
            "alpha_boot_std": float(np.std(boot_a[:, i], ddof=1)),
            "beta_velocity": float(beta[i]),
            "beta_ci95_low": float(np.percentile(boot_b[:, i], 2.5)),
            "beta_ci95_high": float(np.percentile(boot_b[:, i], 97.5)),
            "beta_boot_std": float(np.std(boot_b[:, i], ddof=1)),
            "train_alpha_num": float(np.sum(NA[:, i])),
            "train_alpha_den": float(np.sum(DA[:, i])),
            "train_beta_num": float(np.sum(NB[:, i])),
            "train_beta_den": float(np.sum(DB[:, i])),
            "n_frames_train": int(len(NA)),
            "bootstrap_unit": "independent configuration (frame)",
            "bootstrap_replicates": N_BOOT,
        })
    fields = list(coef_rows[0].keys())
    with open(OUT / "optimal_linear_coefficients.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(coef_rows)
    C.write_json(OUT / "optimal_linear_coefficients.json", {"groups": GROUP_A, "rows": coef_rows,
                                                          "h_fs": H_FS, "bootstrap_replicates": N_BOOT})
    print("coefficients done", time.time() - t0, flush=True)
    dir_coeffs = {"alpha": {g: float(alpha[GROUP_A.index(g)]) for g in GROUP_A if g.startswith("dir_")},
                  "beta": {g: float(beta[GROUP_B.index(g)]) for g in GROUP_B if g.startswith("dir_")}}
    eval_rows, val_stats = evaluate_parameterizations(val, alpha, beta, dir_coeffs)
    with open(OUT / "parameterization_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys())); w.writeheader(); w.writerows(eval_rows)
    C.write_json(OUT / "parameterization_comparison.json", eval_rows)
    print("VAL evaluation done", time.time() - t0, flush=True)
    harmonic = harmonic_unit_test()
    C.write_json(OUT / "harmonic_unit_test.json", harmonic)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "horizon_fs": H_FS,
        "train_frames": int(len(train["q"])), "val_frames": int(len(val["q"])),
        "alpha_beta": {g: {"alpha": float(alpha[i]), "beta": float(beta[i])} for i, g in enumerate(GROUP_A)},
        "harmonic_sanity": harmonic,
        "key_train_val": {
            "train_global": e1["train"]["global"], "val_global": e1["val"]["global"],
            "train_H": e1["train"]["H"], "val_H": e1["val"]["H"],
            "train_O": e1["train"]["O"], "val_O": e1["val"]["O"],
            "train_modes": e1["train"]["modes"], "val_modes": e1["val"]["modes"],
        },
        "files": ["target_parameterization_stats.json", "optimal_linear_coefficients.csv",
                  "parameterization_comparison.csv", "harmonic_unit_test.json",
                  "train_frame_sufficient_stats.npz"],
    }
    C.write_json(OUT / "parameterization_summary.json", summary)
    print("harmonic", harmonic)
    print("elapsed", time.time() - t0)
    print("global coefficients", {g: (round(float(alpha[i]), 5), round(float(beta[i]), 5))
                                  for i, g in enumerate(GROUP_A) if g in ("global", "H", "O", "mode_translation", "mode_rotation", "mode_internal", "oh_stretch", "oh_bend")})


if __name__ == "__main__":
    main()
