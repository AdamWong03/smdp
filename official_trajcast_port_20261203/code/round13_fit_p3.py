"""Fit P3 (alpha_COM*, beta_COM*) strictly on the TRAIN 5000 frames.

No VAL/TEST information enters any coefficient. VAL is evaluated only afterward
for the required TRAIN/VAL target-RMS comparison table.

u_i = v_i - V_COM, V_COM = sum_i m_i v_i / sum_i m_i (per 192-atom frame)
alpha* = E[(dq_i - h V_COM) . u_i] / (h E[||u_i||^2])
beta*  = E[(v_i' - V_COM) . u_i] / E[||u_i||^2]
Expectations are unweighted means over all atoms and Cartesian components.
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C12
import round13_common as R13

HORIZON_FS = 5.0


def iter_split(split: str):
    """Yield float64 graphs from the frozen P:64 official Water cache."""
    ds = C12.load_validation_graphs(split, dtype=torch.float64)
    for i in range(len(ds)):
        yield ds[i]


def pass_split(split: str, collect_coeff: bool = False):
    t0 = time.time()
    n_frames = 0
    n_atoms = 0
    n_components = 0
    num_q = 0.0
    num_v = 0.0
    den_q = 0.0
    den_v = 0.0
    # baseline residual squared sums for target-RMS table
    base_sums = {
        "absolute_zero_baseline": [0.0, 0.0],
        "P0_alpha1_beta1": [0.0, 0.0],
        "P1_alpha0_beta0": [0.0, 0.0],
        "P2_alpha1_beta0": [0.0, 0.0],
    }
    # for P3, defer baseline until coefficients known? Compute sufficient stats:
    # E[(dq - hV)^2], E[(v'-V)^2], E[(dq-hV).u], E[(v'-V).u], E[u^2]
    p3_stats = {
        "res_q_sq": 0.0, "res_v_sq": 0.0,
        "res_q_dot_u": 0.0, "res_v_dot_u": 0.0,
        "u_sq": 0.0,
    }
    target_sq = {"dq": 0.0, "vn": 0.0}
    for g in iter_split(split):
        q = g.pos.to(torch.float64)
        v = g.velocities.to(torch.float64)
        dq = g.displacements.to(torch.float64)
        vn = g.update_velocities.to(torch.float64)
        m = g.atomic_masses.to(torch.float64).reshape(-1)
        if not (torch.isfinite(q).all() and torch.isfinite(v).all()
                and torch.isfinite(dq).all() and torch.isfinite(vn).all()):
            raise ValueError(f"non-finite data in {split} frame {n_frames}")
        vcom = (m[:, None] * v).sum(0) / m.sum()
        u = v - vcom
        # each atom contributes 3 Cartesian components; mean is over atoms*3.
        def ss(x):
            return float(x.square().sum())
        target_sq["dq"] += ss(dq)
        target_sq["vn"] += ss(vn)
        zero_q = ss(dq)
        zero_v = ss(vn)
        base_sums["absolute_zero_baseline"][0] += zero_q
        base_sums["absolute_zero_baseline"][1] += zero_v
        # P0: base_q = h*v (h*vcom + h*u), base_v = v
        r_q0 = dq - (HORIZON_FS * v)
        r_v0 = vn - v
        base_sums["P0_alpha1_beta1"][0] += ss(r_q0)
        base_sums["P0_alpha1_beta1"][1] += ss(r_v0)
        # P1: base_q = h*Vcom, base_v = Vcom
        r_q1 = dq - (HORIZON_FS * vcom)
        r_v1 = vn - vcom
        base_sums["P1_alpha0_beta0"][0] += ss(r_q1)
        base_sums["P1_alpha0_beta0"][1] += ss(r_v1)
        # P2: base_q = h*v, base_v = Vcom
        base_sums["P2_alpha1_beta0"][0] += ss(r_q0)
        base_sums["P2_alpha1_beta0"][1] += ss(r_v1)
        if collect_coeff:
            num_q += float(((dq - HORIZON_FS * vcom) * u).sum())
            num_v += float(((vn - vcom) * u).sum())
            den_q += float(HORIZON_FS * u.square().sum())
            den_v += float(u.square().sum())
        p3_stats["res_q_sq"] += ss(r_q1)
        p3_stats["res_v_sq"] += ss(r_v1)
        p3_stats["res_q_dot_u"] += float((r_q1 * u).sum())
        p3_stats["res_v_dot_u"] += float((r_v1 * u).sum())
        p3_stats["u_sq"] += float(u.square().sum())
        n_frames += 1
        n_atoms += int(q.shape[0])
        n_components += int(q.numel())
    out = {
        "split": split, "n_frames": n_frames, "n_atoms": n_atoms,
        "n_components": n_components,
        "seconds": time.time() - t0,
        "target_RMS_dq_A": math.sqrt(target_sq["dq"] / n_components),
        "target_RMS_vn_A_fs": math.sqrt(target_sq["vn"] / n_components),
        "base_sums_sq": base_sums,
        "p3_stats": p3_stats,
    }
    if collect_coeff:
        if n_frames != 5000:
            raise ValueError(f"TRAIN count mismatch: {n_frames}")
        alpha = num_q / den_q
        beta = num_v / den_v
        out.update({
            "numerator_alpha": num_q, "denominator_alpha": den_q,
            "numerator_beta": num_v, "denominator_beta": den_v,
            "alpha_com_optimal": alpha, "beta_com_optimal": beta,
        })
    return out


def rms_from_sum(ss, n_components):
    return math.sqrt(ss / n_components)


def main():
    OUT = R13.OUT
    OUT.mkdir(parents=True, exist_ok=True)
    print("[fit_p3] loading TRAIN 5000 (P:64, float64) ...", flush=True)
    tr = pass_split("train", collect_coeff=True)
    alpha, beta = tr["alpha_com_optimal"], tr["beta_com_optimal"]
    print(f"[fit_p3] TRAIN fit alpha={alpha:.12f} beta={beta:.12f} seconds={tr['seconds']:.1f}", flush=True)
    print("[fit_p3] loading VAL 1250 only for target-RMS comparison table ...", flush=True)
    va = pass_split("val", collect_coeff=False)
    print(f"[fit_p3] VAL evaluated seconds={va['seconds']:.1f}", flush=True)

    def p3_residual_ss(rec):
        # residual after subtracting alpha/beta*u: compute from sufficient stats
        # sum((r - c*u)^2) = sum(r^2) - 2 c sum(r.u) + c^2 sum(u^2)
        d = rec["p3_stats"]
        a = alpha if rec["split"] == "train" else alpha
        b = beta if rec["split"] == "train" else beta
        sq_q = d["res_q_sq"] - 2.0 * (HORIZON_FS * a) * d["res_q_dot_u"] + (HORIZON_FS * a) ** 2 * d["u_sq"]
        sq_v = d["res_v_sq"] - 2.0 * b * d["res_v_dot_u"] + b ** 2 * d["u_sq"]
        return max(sq_q, 0.0), max(sq_v, 0.0)

    rows = []
    for rec in (tr, va):
        split = rec["split"]
        ncomp = rec["n_components"]
        # target direct (no baseline)
        rows.append({
            "split": split, "frames": rec["n_frames"],
            "baseline": "absolute_zero_baseline",
            "residual_position_RMS_A": rms_from_sum(rec["base_sums_sq"]["absolute_zero_baseline"][0], ncomp),
            "residual_velocity_RMS_A_fs": rms_from_sum(rec["base_sums_sq"]["absolute_zero_baseline"][1], ncomp),
            "ratio_to_direct_position": 1.0, "ratio_to_direct_velocity": 1.0,
            "target_direct_position_RMS_A": rec["target_RMS_dq_A"],
            "target_direct_velocity_RMS_A_fs": rec["target_RMS_vn_A_fs"],
        })
        for bname in ("P0_alpha1_beta1", "P1_alpha0_beta0", "P2_alpha1_beta0"):
            ssq, ssv = rec["base_sums_sq"][bname]
            rq = rms_from_sum(ssq, ncomp); rv = rms_from_sum(ssv, ncomp)
            rows.append({
                "split": split, "frames": rec["n_frames"], "baseline": bname,
                "residual_position_RMS_A": rq,
                "residual_velocity_RMS_A_fs": rv,
                "ratio_to_direct_position": rq / rec["target_RMS_dq_A"],
                "ratio_to_direct_velocity": rv / rec["target_RMS_vn_A_fs"],
                "target_direct_position_RMS_A": rec["target_RMS_dq_A"],
                "target_direct_velocity_RMS_A_fs": rec["target_RMS_vn_A_fs"],
            })
        ssq, ssv = p3_residual_ss(rec)
        rq = rms_from_sum(ssq, ncomp)
        rv = rms_from_sum(ssv, ncomp)
        rows.append({
            "split": split, "frames": rec["n_frames"],
            "baseline": "P3_TRAIN_only_COM_optimal",
            "residual_position_RMS_A": rq,
            "residual_velocity_RMS_A_fs": rv,
            "ratio_to_direct_position": rq / rec["target_RMS_dq_A"],
            "ratio_to_direct_velocity": rv / rec["target_RMS_vn_A_fs"],
            "target_direct_position_RMS_A": rec["target_RMS_dq_A"],
            "target_direct_velocity_RMS_A_fs": rec["target_RMS_vn_A_fs"],
        })

    coeff = {
        "fit_split": "train",
        "n_fit_frames": tr["n_frames"],
        "must_equal_5000": 5000,
        "fit_data": "Official Water P:64 cache TRAIN 5000 frames (float64)",
        "u_definition": "u_i = v_i - V_COM; V_COM = sum_i m_i v_i / sum_i m_i per 192-atom frame; unweighted mean over atoms and Cartesian components",
        "targets": {"position": "batch.displacements = q_{t+h} - q_t [A]", "velocity": "batch.update_velocities = v_{t+h} [A/fs]"},
        "horizon_fs": HORIZON_FS,
        "n_fit_atoms": tr["n_atoms"],
        "n_fit_components": tr["n_components"],
        "numerator_alpha": tr["numerator_alpha"],
        "denominator_alpha": tr["denominator_alpha"],
        "numerator_beta": tr["numerator_beta"],
        "denominator_beta": tr["denominator_beta"],
        "alpha_com_optimal": alpha,
        "beta_com_optimal": beta,
        "alpha_formula": "E[(dq_i - h V_COM).u_i] / (h E[||u_i||^2])",
        "beta_formula": "E[(v'_i - V_COM).u_i] / E[||u_i||^2]",
        "p3_coefficients_source": str(OUT / "p3_coefficients.json"),
        "train_target_RMS_dq_A": tr["target_RMS_dq_A"],
        "train_target_RMS_vn_A_fs": tr["target_RMS_vn_A_fs"],
        "val_target_RMS_dq_A": va["target_RMS_dq_A"],
        "val_target_RMS_vn_A_fs": va["target_RMS_vn_A_fs"],
        "seeds_using_fixed_coefficients": list(R13.SEEDS.keys()),
        "note": "Coefficients are computed once on TRAIN 5000 only and frozen identically for P3 seed1/seed2; VAL/TEST never used for fitting.",
    }
    R13.write_json(OUT / "p3_coefficients.json", coeff)
    fields = list(rows[0].keys())
    with open(OUT / "p3_target_rms.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    # compact provenance record separately (not input to any fit)
    R13.write_json(OUT / "p3_fit_pass_diagnostics.json", {
        "train_seconds": tr["seconds"], "val_seconds": va["seconds"],
        "train_n_frames": tr["n_frames"], "val_n_frames": va["n_frames"],
        "train_n_atoms": tr["n_atoms"], "val_n_atoms": va["n_atoms"],
        "alpha_com_optimal": alpha, "beta_com_optimal": beta,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print("[fit_p3] saved", OUT / "p3_coefficients.json", flush=True)
    for r in rows:
        print(f"{r['split']:5s} {r['baseline']:28s} qRMS={r['residual_position_RMS_A']:.8f} vRMS={r['residual_velocity_RMS_A_fs']:.8f} ratios={r['ratio_to_direct_position']:.4f}/{r['ratio_to_direct_velocity']:.4f}", flush=True)


if __name__ == "__main__":
    main()
