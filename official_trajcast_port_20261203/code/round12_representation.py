"""Round-12 Task C: DSRT internal representation diagnostics (zero training).

All 12 DSRT checkpoints on fixed VAL indices (first 128 frames, batch 8).
Sections:
  C1 proposal -> refinement error/correction statistics (all 12 + Official final context)
  C2 layer-wise scalar/vector/gate and effective-rank statistics (all 12)
  C3 collective branch utilization & leave-collective-out output change (B/C x 3 seeds)
  C4 radial/velocity encoding and real-edge message statistics
Inference only; no optimizer/gradient updates.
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
import relational_transition as RT

ROOT = C.ROOT
OUT = ROOT / "results/round12/representation"
VAL_N = 128


def tensor_stats(x):
    x = x.detach().float().cpu().numpy().astype(np.float64)
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    return dict(mean=float(np.mean(x)), std=float(np.std(x)), p01=float(q[0]), p05=float(q[1]),
                p25=float(q[2]), p50=float(q[3]), p75=float(q[4]), p95=float(q[5]), p99=float(q[6]),
                min=float(np.min(x)), max=float(np.max(x)))


def rms_t(x):
    return float(torch.sqrt(torch.mean(x.float() ** 2)).detach().cpu())


def spectra_stats(v_feat_np):
    """v_feat_np [F, N, Dv, 3] -> effective rank / top singular fraction per frame mean."""
    # matrix per frame [N, 3*Dv]
    F, N, Dv, _ = v_feat_np.shape
    eranks = []; top1 = []; top5 = []; top10 = []; specs = []
    for f in range(F):
        M = v_feat_np[f].reshape(N, 3 * Dv)
        s = np.linalg.svd(M, compute_uv=False)
        e = s ** 2
        tot = e.sum() + 1e-30
        p = e / tot
        pr = float(1.0 / np.sum(p ** 2))
        eranks.append(pr)
        top1.append(float(p[0]))
        top5.append(float(p[:5].sum()))
        top10.append(float(p[:10].sum()))
        if f < 4:
            specs.append(s[:16].tolist())
    return dict(effective_rank_participation_mean=float(np.mean(eranks)),
                effective_rank_participation_std=float(np.std(eranks)),
                top1_energy_fraction_mean=float(np.mean(top1)),
                top5_energy_fraction_mean=float(np.mean(top5)),
                top10_energy_fraction_mean=float(np.mean(top10)),
                top16_singular_values_frame0=specs[0] if specs else [])


def collective_math_stats(col, scalar, vector, q_pred, vel_pred, q_current, vel_current,
                          masses, batch, cell):
    """Replicate collective internals on equal-size batch to measure modes/phase."""
    n_graph = int(batch.max()) + 1
    n = scalar.shape[0] // n_graph
    celln = col._normalize_cell(cell, n_graph)
    kvec = col._cached_modes(celln)
    if kvec is None:
        return None
    domain = kvec.shape[-2]
    s_feat = col.s_proj(scalar)
    v_feat = col._mix_vector(col.v_proj, vector)
    q_use = q_pred if col.position_source == "proposed" else q_current
    vel_use = vel_pred if col.velocity_source == "proposed" else vel_current
    vc = vel_use - RT.mass_mean(vel_use, masses, batch)[batch]
    gate = col.vel_gate(s_feat)
    v_feat = v_feat + vc[:, None, :] * gate[:, :, None]
    s_b = s_feat.reshape(n_graph, n, col.cs)
    v_b = v_feat.reshape(n_graph, n, col.cv, 3)
    q_b = q_use.reshape(n_graph, n, 3)
    w = masses.reshape(n_graph, n).to(q_use.dtype)
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    phase = torch.bmm(q_b, kvec.transpose(1, 2))
    cos = torch.cos(phase); sin = torch.sin(phase)
    basis = torch.cat([cos, sin], dim=-1).transpose(1, 2)
    feature = torch.cat([s_b, v_b.reshape(n_graph, n, 3 * col.cv)], dim=-1)
    coeff = torch.bmm(basis * w[:, None, :], feature)
    fs, fv = col._filters(kvec)
    filter_all = torch.cat([fs[..., None].expand(n_graph, domain, col.cs),
                            fv[..., None].expand(n_graph, domain, 3 * col.cv)], dim=-1)
    coeff_f = coeff * torch.cat([filter_all, filter_all], dim=1)
    recon = torch.bmm(basis.transpose(1, 2), coeff_f)
    norm = col._normalization(kvec)
    recon_s = recon[..., :col.cs] / norm
    recon_v = recon[..., col.cs:].reshape(n_graph, n, col.cv, 3) / norm
    # phase circular variation over atoms per mode (weighted by mass weight)
    mean_cos = (cos * w[:, :, None]).sum(dim=1, keepdim=True)  # [G,1,K]
    mean_sin = (sin * w[:, :, None]).sum(dim=1, keepdim=True)
    resultant = torch.sqrt(mean_cos ** 2 + mean_sin ** 2).clamp(0, 1)
    circ_std = torch.sqrt((-2.0 * torch.log(resultant.clamp_min(1e-8))).clamp_min(0))
    # coeff energy before/after filter
    coeff_scalar = coeff[..., :col.cs]
    coeff_vector = coeff[..., col.cs:]
    stats = {
        "mode_count": int(domain),
        "phase_circular_std_mean_rad": float(circ_std.mean().detach().cpu()),
        "phase_circular_std_max_rad": float(circ_std.max().detach().cpu()),
        "phase_resultant_mean": float(resultant.mean().detach().cpu()),
        "coeff_scalar_RMS_mean": float(torch.sqrt(torch.mean(coeff_scalar ** 2)).detach().cpu()),
        "coeff_vector_RMS_mean": float(torch.sqrt(torch.mean(coeff_vector ** 2)).detach().cpu()),
        "filtered_coeff_scalar_RMS_mean": float(torch.sqrt(torch.mean(coeff_f[..., :col.cs] ** 2)).detach().cpu()),
        "filtered_coeff_vector_RMS_mean": float(torch.sqrt(torch.mean(coeff_f[..., col.cs:] ** 2)).detach().cpu()),
        "recon_scalar_RMS": float(torch.sqrt(torch.mean(recon_s ** 2)).detach().cpu()),
        "recon_vector_RMS": float(torch.sqrt(torch.mean(recon_v ** 2)).detach().cpu()),
        "s_filter_mean": float(fs.mean().detach().cpu()), "s_filter_std": float(fs.std().detach().cpu()),
        "v_filter_mean": float(fv.mean().detach().cpu()), "v_filter_std": float(fv.std().detach().cpu()),
        "vel_gate_RMS": float(torch.sqrt(torch.mean(gate ** 2)).detach().cpu()),
    }
    return stats


def run_instrumented(model, batch, collect_layer=True, use_collective=True,
                     collect_first_block_bins=False, collect_svd_frames=None):
    """Exact replica of RelationalTransition.forward with capture; returns out+captures."""
    q, vel = batch.pos, batch.velocities
    z, masses = batch.atomic_numbers.reshape(-1).long(), batch.atomic_masses.reshape(-1)
    bt = getattr(batch, "batch", None)
    if bt is None:
        bt = torch.zeros(len(q), dtype=torch.long, device=q.device)
    cfg = model.cfg
    edges = batch.edge_index.flip(0)
    src, dst = edges
    center = lambda value: value - RT.mass_mean(value, masses, bt)
    vrel = center(vel) / cfg.velocity_scale
    s = model.element(z) + model.kinematics(torch.stack([masses.log(), vrel.square().sum(-1)], -1))
    v = model.velocity_embedding(z)[:, :, None] * vrel[:, None, :]
    init_v = v.detach().cpu().numpy().astype(np.float32)
    d0 = q[src] - q[dst] + batch.shifts
    r0 = d0.norm(dim=-1)
    u0 = vrel[src] - vrel[dst]
    initial = model.relations(d0, u0, d0, u0)
    e = RT.pair_mlp(model.edge_embedding, s, src, dst, initial[0], model.factorized_edges)
    layer_rows = []
    v_feat_store = {"init": init_v}
    msg_bins = None

    def do_block(stage, idx, block, s, v, e, relation):
        s0, v0, e0 = s, v, e
        invariants, directions, weight = relation
        geometry = block.geometry_features(v, edges, directions)
        extras = torch.cat([e, invariants, geometry], -1)
        e_new = block.edge_norm(e + RT.pair_mlp(block.edge_update, s, src, dst, extras,
                                                block.factorized_edges))
        message = block.message(e_new)
        ms = message[:, :block.ds]
        coefficients = message[:, block.ds:].reshape(-1, 5, block.dv)
        mv = torch.einsum("ekc,ekd->ecd", coefficients[:, :4], directions)
        mv = mv + coefficients[:, 4, :, None] * RT.mix_vectors(block.sender_mix, v)[src]
        aggregate_s = torch.zeros_like(s).index_add(0, dst, (ms * weight[:, None]).to(s.dtype))
        aggregate_v = torch.zeros_like(v).index_add(0, dst, (mv * weight[:, None, None]).to(v.dtype))
        degree = s.new_zeros(len(s)).index_add(0, dst, weight).clamp_min(1)
        aggregate_s = aggregate_s / degree[:, None]
        aggregate_v = aggregate_v / degree[:, None, None]
        s_mid = block.scalar_norm(s + block.scalar_update(torch.cat([s, aggregate_s], -1)))
        agg_gate = torch.sigmoid(block.aggregate_gate(s_mid))
        delta_agg = agg_gate[:, :, None] * aggregate_v
        v_mid = v + delta_agg
        u, w = RT.mix_vectors(block.mixing_vectors, v_mid).split(block.dv, dim=1)
        norm = (u.square().sum(-1) + 1e-8).sqrt()
        dot = (u * w).sum(-1)
        s_delta, vec_gate_pre = block.mixing(torch.cat([s_mid, norm, dot], -1)).split([block.ds, block.dv], -1)
        s_new = block.output_norm(s_mid + s_delta)
        vec_gate = torch.tanh(vec_gate_pre)
        delta_mix = 0.1 * vec_gate[:, :, None] * w
        v_new = v_mid + delta_mix
        v_delta = v_new - v0
        s_delta_tot = s_new - s0
        cap = {}
        if collect_layer:
            cap["stage"] = stage; cap["index"] = idx
            cap["s_in_RMS"] = rms_t(s0); cap["v_in_RMS"] = rms_t(v0); cap["e_in_RMS"] = rms_t(e0)
            cap["s_out_RMS"] = rms_t(s_new); cap["v_out_RMS"] = rms_t(v_new); cap["e_out_RMS"] = rms_t(e_new)
            cap["scalar_delta_RMS"] = rms_t(s_delta); cap["vector_delta_RMS"] = rms_t(v_delta)
            cap["aggregate_s_RMS"] = rms_t(aggregate_s); cap["aggregate_v_RMS"] = rms_t(aggregate_v)
            cap["delta_aggregate_RMS"] = rms_t(delta_agg); cap["delta_mix_RMS"] = rms_t(delta_mix)
            cap["agg_gate_mean"] = float(agg_gate.mean().detach().cpu())
            cap["agg_gate_std"] = float(agg_gate.std().detach().cpu())
            cap["agg_gate_sat_low_frac"] = float((agg_gate < 0.01).float().mean().detach().cpu())
            cap["agg_gate_sat_high_frac"] = float((agg_gate > 0.99).float().mean().detach().cpu())
            cap["vec_gate_tanh_mean"] = float(vec_gate.mean().detach().cpu())
            cap["vec_gate_tanh_std"] = float(vec_gate.std().detach().cpu())
            cap["vec_gate_sat_frac"] = float((vec_gate.abs() > 0.99).float().mean().detach().cpu())
            cap["delta_agg_over_v_in"] = cap["delta_aggregate_RMS"] / max(cap["v_in_RMS"], 1e-30)
            cap["delta_mix_over_v_in"] = cap["delta_mix_RMS"] / max(cap["v_in_RMS"], 1e-30)
            cap["vector_residual_ratio"] = rms_t(v_delta) / max(rms_t(v0), 1e-30)
            cap["scalar_residual_ratio"] = rms_t(s_delta_tot) / max(rms_t(s0), 1e-30)
            cap["edge_residual_ratio"] = rms_t(e_new - e0) / max(rms_t(e0), 1e-30)
            cap["geometry_RMS"] = rms_t(geometry)
            cap["message_scalar_RMS"] = rms_t(ms); cap["message_vector_RMS"] = rms_t(mv)
            cap["raw_neighbor_count_mean"] = float(torch.bincount(dst, minlength=len(q)).float().mean().detach().cpu())
            cap["weighted_degree_mean"] = float(degree.mean().detach().cpu())
            cap["weighted_degree_min"] = float(degree.min().detach().cpu())
            cap["weighted_degree_max"] = float(degree.max().detach().cpu())
            cap["effective_over_raw_degree"] = cap["weighted_degree_mean"] / max(cap["raw_neighbor_count_mean"], 1e-30)
            # gate quantiles
            cap["agg_gate_p05"] = float(torch.quantile(agg_gate.reshape(-1), 0.05).detach().cpu())
            cap["agg_gate_p50"] = float(torch.quantile(agg_gate.reshape(-1), 0.50).detach().cpu())
            cap["agg_gate_p95"] = float(torch.quantile(agg_gate.reshape(-1), 0.95).detach().cpu())
            cap["vec_gate_p05"] = float(torch.quantile(vec_gate.reshape(-1), 0.05).detach().cpu())
            cap["vec_gate_p50"] = float(torch.quantile(vec_gate.reshape(-1), 0.50).detach().cpu())
            cap["vec_gate_p95"] = float(torch.quantile(vec_gate.reshape(-1), 0.95).detach().cpu())
            layer_rows.append(cap)
        if collect_svd_frames is not None:
            v_feat_store[f"{stage}_{idx}"] = v_new.detach().cpu().numpy().astype(np.float32)
        return s_new, v_new, e_new, cap, (ms, mv, weight, degree, e_new, coefficients, aggregate_s, aggregate_v)

    block_caps = []
    for idx, block in enumerate(model.proposal_blocks):
        s, v, e, cap, raw = do_block("proposal", idx, block, s, v, e, initial)
        block_caps.append(cap)
        if collect_first_block_bins and idx == 0:
            ms, mv, weight, degree, e_new, coefficients, agg_s_raw, agg_v_raw = raw
            # classify edges using molecule grouping (O,H,H triplet order)
            mol = torch.arange(len(q), device=q.device) // 3
            intra = mol[src] == mol[dst]
            isOH = (z[src] != z[dst]) & intra & (r0 < 1.3)
            isHH = (z[src] == z[dst]) & intra & (r0 < 2.5)
            bins = [
                ("intra_OH_covalent_lt1.3A", isOH),
                ("intra_HH_lt2.5A", isHH & ~isOH),
                ("inter_1.3_3.0A", (~intra) & (r0 >= 1.3) & (r0 < 3.0)),
                ("inter_3.0_6.0A", (r0 >= 3.0) & (~intra)),
                ("other_lt1.3A", (~isOH) & (r0 < 1.3)),
            ]
            ms2 = (ms.float() ** 2).sum(-1)
            mv2 = (mv.float() ** 2).sum((-1, -2))
            wf = weight.float()
            rec_deg = degree[dst].float().clamp_min(1.0)
            msg_bins = {}
            total_e = float(weight.sum().detach().cpu())
            tot_s = float((weight.float() * ms2).sum().detach().cpu())
            tot_v = float((weight.float() * mv2).sum().detach().cpu())
            for bname, mask in bins:
                n_e = int(mask.sum().detach().cpu())
                wb = float(wf[mask].sum().detach().cpu()) if n_e else 0.0
                sb = float((wf[mask] * ms2[mask]).sum().detach().cpu()) if n_e else 0.0
                vb = float((wf[mask] * mv2[mask]).sum().detach().cpu()) if n_e else 0.0
                # normalized contribution: edge message divided by receiver weighted degree
                sbn = float(((wf[mask] / rec_deg[mask]) * ms2[mask]).sum().detach().cpu()) if n_e else 0.0
                vbn = float(((wf[mask] / rec_deg[mask]) * mv2[mask]).sum().detach().cpu()) if n_e else 0.0
                msg_bins[bname] = dict(
                    edge_count_fraction=n_e / max(len(r0), 1),
                    weight_fraction=wb / max(total_e, 1e-30),
                    scalar_message_energy_fraction=sb / max(tot_s, 1e-30),
                    vector_message_energy_fraction=vb / max(tot_v, 1e-30),
                    scalar_message_norm=math.sqrt(max(sb, 0.0)),
                    vector_message_norm=math.sqrt(max(vb, 0.0)),
                    normalized_scalar_fraction=sbn / max(sum(float(((wf[m_] / rec_deg[m_]) * ms2[m_]).sum().detach().cpu()) for _, m_ in bins), 1e-30),
                    normalized_vector_fraction=vbn / max(sum(float(((wf[m_] / rec_deg[m_]) * mv2[m_]).sum().detach().cpu()) for _, m_ in bins), 1e-30),
                    n_edges=n_e,
                )
            msg_bins["_totals"] = dict(total_edges=int(len(r0)), raw_degree_mean=float(torch.bincount(dst, minlength=len(q)).float().mean().detach().cpu()),
                                       weighted_degree_mean=float(degree.mean().detach().cpu()),
                                       degree_after_norm_scalar_RMS=rms_t(agg_s_raw), degree_after_norm_vector_RMS=rms_t(agg_v_raw))
    proposal = model.proposal_head(s, v)
    dq0 = cfg.horizon_fs * vel + model.rms_targets[0] * center(proposal[:, 0])
    v0 = vel + model.rms_targets[1] * center(proposal[:, 1])
    d1 = d0 + dq0[src] - dq0[dst]
    u1 = (v0[src] - v0[dst]) / cfg.velocity_scale
    collective_stats = None
    ds = dv = None
    if model.collective is not None and use_collective:
        cell = batch.cell
        ds, dv = model.collective(s, v, q + dq0, v0, q, vel, masses, bt, cell)
        if collect_layer:
            collective_stats = collective_math_stats(model.collective, s, v, q + dq0, v0, q, vel,
                                                     masses, bt, cell)
            collective_stats["relative_scalar_residual"] = rms_t(ds) / max(rms_t(s), 1e-30)
            collective_stats["relative_vector_residual"] = rms_t(dv) / max(rms_t(v), 1e-30)
            collective_stats["ds_RMS"] = rms_t(ds); collective_stats["dv_RMS"] = rms_t(dv)
            collective_stats["s_before_RMS"] = rms_t(s); collective_stats["v_before_RMS"] = rms_t(v)
            collective_stats["s_after_RMS"] = rms_t(s + ds); collective_stats["v_after_RMS"] = rms_t(v + dv)
        s = s + ds; v = v + dv
    future = model.relations(d0, u0, d1, u1)
    for j, block in enumerate(model.refinement_blocks):
        idx = len(model.proposal_blocks) + j
        s, v, e, cap, raw = do_block("refinement", j, block, s, v, e, future)
        block_caps.append(cap)
        if collect_svd_frames is not None:
            pass
    correction = model.correction_head(s, v)
    dq = dq0 + model.rms_targets[0] * center(correction[:, 0])
    vn = v0 + model.rms_targets[1] * center(correction[:, 1])
    out = dict(displacements=dq, velocities=vn,
               proposal_displacements=dq0, proposal_velocities=v0,
               correction_displacements=dq - dq0, correction_velocities=vn - v0,
               target=torch.cat([dq / model.rms_targets[0], vn / model.rms_targets[1]], -1))
    return out, dict(layers=layer_rows, collective=collective_stats, msg_bins=msg_bins,
                     v_feat=v_feat_store if collect_svd_frames is not None else None)


def proposal_refinement_stats(dq_prop, vn_prop, dq, vn, ref_dq, ref_vn, z):
    """C1 metrics (frame-major flattened [F*N,3] inputs -> [F,N,3])."""
    F = len(dq) // len(z); N = len(z); eps = 1e-12
    dqp = dq_prop.reshape(F, N, 3); vnp = vn_prop.reshape(F, N, 3)
    dqf = dq.reshape(F, N, 3); vnf = vn.reshape(F, N, 3)
    rdq = ref_dq.reshape(F, N, 3); rvn = ref_vn.reshape(F, N, 3)
    out = {}
    H = z == 1; O = z == 8
    masks = [("all", np.ones(N, bool)), ("H", H), ("O", O)]
    for label, dp, vp in [("proposal", dqp, vnp), ("final", dqf, vnf)]:
        e = dp - rdq; ev = vp - rvn
        for subset, m in masks:
            key = f"{label}_{subset}"
            em = e[:, m, :]; evm = ev[:, m, :]
            dpm = dp[:, m, :]; vpm = vp[:, m, :]
            rdm = rdq[:, m, :]; rvm = rvn[:, m, :]
            out[key] = dict(
                position_RMSE_A=float(np.sqrt(np.mean(em ** 2))),
                velocity_RMSE_A_fs=float(np.sqrt(np.mean(evm ** 2))),
                position_MAE_A=float(np.mean(np.abs(em))),
                velocity_MAE_A_fs=float(np.mean(np.abs(evm))),
                position_signed_error_A=float(np.mean(em)),
                velocity_signed_error_A_fs=float(np.mean(evm)),
                position_output_RMS_A=float(np.sqrt(np.mean(dpm ** 2))),
                velocity_output_RMS_A_fs=float(np.sqrt(np.mean(vpm ** 2))),
                position_target_RMS_A=float(np.sqrt(np.mean(rdm ** 2))),
                velocity_target_RMS_A_fs=float(np.sqrt(np.mean(rvm ** 2))),
                position_relative_RMSE=float(np.sqrt(np.mean(em ** 2)) / max(np.sqrt(np.mean(rdm ** 2)), eps)),
                velocity_relative_RMSE=float(np.sqrt(np.mean(evm ** 2)) / max(np.sqrt(np.mean(rvm ** 2)), eps)),
                position_error_p05_A=float(np.percentile(np.linalg.norm(em, axis=-1), 5)),
                position_error_p50_A=float(np.percentile(np.linalg.norm(em, axis=-1), 50)),
                position_error_p95_A=float(np.percentile(np.linalg.norm(em, axis=-1), 95)),
                velocity_error_p05_A_fs=float(np.percentile(np.linalg.norm(evm, axis=-1), 5)),
                velocity_error_p50_A_fs=float(np.percentile(np.linalg.norm(evm, axis=-1), 50)),
                velocity_error_p95_A_fs=float(np.percentile(np.linalg.norm(evm, axis=-1), 95)),
                cos_prediction_target_pos=float(np.sum(dpm * rdm) / max(np.sqrt(np.sum(dpm ** 2) * np.sum(rdm ** 2)), eps)),
                cos_prediction_target_vel=float(np.sum(vpm * rvm) / max(np.sqrt(np.sum(vpm ** 2) * np.sum(rvm ** 2)), eps)),
            )
    corr_p = dqf - dqp; corr_v = vnf - vnp
    tm_p = rdq - dqp; tm_v = rvn - vnp
    for subset, m in masks:
        cp = corr_p[:, m, :]; cv = corr_v[:, m, :]
        tp = tm_p[:, m, :]; tv = tm_v[:, m, :]
        out[f"refinement_{subset}"] = dict(
            cos_correction_target_minus_proposal_pos=float(np.sum(cp * tp) / max(np.sqrt(np.sum(cp ** 2) * np.sum(tp ** 2)), eps)),
            cos_correction_target_minus_proposal_vel=float(np.sum(cv * tv) / max(np.sqrt(np.sum(cv ** 2) * np.sum(tv ** 2)), eps)),
            correction_RMS_pos_A=float(np.sqrt(np.mean(cp ** 2))),
            correction_RMS_vel_A_fs=float(np.sqrt(np.mean(cv ** 2))),
            correction_over_proposal_error_pos=float(np.sqrt(np.mean(cp ** 2)) / max(np.sqrt(np.mean(tp ** 2)), eps)),
            correction_over_proposal_error_vel=float(np.sqrt(np.mean(cv ** 2)) / max(np.sqrt(np.mean(tv ** 2)), eps)),
        )
    fp = np.sqrt(np.mean((dqf - rdq) ** 2, axis=(1, 2)))
    pp = np.sqrt(np.mean((dqp - rdq) ** 2, axis=(1, 2)))
    fv = np.sqrt(np.mean((vnf - rvn) ** 2, axis=(1, 2)))
    pv = np.sqrt(np.mean((vnp - rvn) ** 2, axis=(1, 2)))
    ratio_p = fp / np.maximum(pp, eps); ratio_v = fv / np.maximum(pv, eps)
    out["_frame"] = {
        "proposal_pos_RMSE_A": pp, "final_pos_RMSE_A": fp,
        "proposal_vel_RMSE_A_fs": pv, "final_vel_RMSE_A_fs": fv,
        "refinement_pos_gain_fraction": 1.0 - fp / np.maximum(pp, eps),
        "refinement_vel_gain_fraction": 1.0 - fv / np.maximum(pv, eps),
        "final_over_proposal_pos": ratio_p, "final_over_proposal_vel": ratio_v,
        "worsened_pos": fp > pp, "worsened_vel": fv > pv,
        "error_cancel_pos": (pp ** 2 - fp ** 2) / np.maximum(pp ** 2, eps),
        "error_cancel_vel": (pv ** 2 - fv ** 2) / np.maximum(pv ** 2, eps),
    }
    out["_summary_refine"] = {
        "fraction_samples_worsened_pos": float(np.mean(fp > pp)),
        "fraction_samples_worsened_vel": float(np.mean(fv > pv)),
        "refinement_gain_pos_mean": float(np.mean(1 - fp / np.maximum(pp, eps))),
        "refinement_gain_vel_mean": float(np.mean(1 - fv / np.maximum(pv, eps))),
        "final_over_proposal_pos_mean": float(np.mean(ratio_p)),
        "final_over_proposal_vel_mean": float(np.mean(ratio_v)),
        "error_cancellation_ratio_pos_mean": float(np.mean((pp ** 2 - fp ** 2) / np.maximum(pp ** 2, eps))),
        "error_cancellation_ratio_vel_mean": float(np.mean((pv ** 2 - fv ** 2) / np.maximum(pv ** 2, eps))),
    }
    return out

def rbf_diagnostics_dsrt(distances):
    """DSRT RBF 16 centers [0,6], gamma=(16/6)^2, cosine cutoff."""
    n = 16; cutoff = 6.0
    centers = np.linspace(0.0, cutoff, n)
    gamma = (n / cutoff) ** 2
    r = np.asarray(distances, dtype=np.float64)[:, None]
    vals = np.exp(-gamma * (r - centers[None, :]) ** 2)
    env = np.where(r[:, 0] < cutoff, 0.5 * (1 + np.cos(np.pi * np.minimum(r[:, 0], cutoff) / cutoff)), 0.0)
    feat = vals * env[:, None]
    # effective rank on normalised feature rows weighted equally
    s = np.linalg.svd(feat, compute_uv=False)
    e = s ** 2
    p = e / max(e.sum(), 1e-30)
    erank = float(1.0 / np.sum(p ** 2))
    top5 = float(p[:5].sum())
    # derivative norm via finite difference 1e-4 A
    h = 1e-4
    def f(rv):
        rr = rv[:, None]
        vv = np.exp(-gamma * (rr - centers[None, :]) ** 2)
        ee = np.where(rv < cutoff, 0.5 * (1 + np.cos(np.pi * np.minimum(rv, cutoff) / cutoff)), 0.0)
        return vv * ee[:, None]
    deriv = (f(np.asarray(distances, float) + h) - f(np.asarray(distances, float) - h)) / (2 * h)
    deriv_norm = np.linalg.norm(deriv, axis=1)
    delta = (f(np.asarray(distances, float) + 0.01) - f(np.asarray(distances, float) - 0.01)) / 2
    diff_norm = np.linalg.norm(delta, axis=1)
    return feat, dict(effective_rank_participation=erank, top5_energy_fraction=top5,
                      mean_activation_per_center=feat.mean(0).tolist(),
                      active_centers_frac=float((feat.mean(0) > 1e-4).mean()),
                      derivative_norm_mean=float(np.mean(deriv_norm)),
                      derivative_norm_p05=float(np.percentile(deriv_norm, 5)),
                      derivative_norm_p95=float(np.percentile(deriv_norm, 95)),
                      perturbation_0p02A_feature_diff_norm_mean=float(np.mean(diff_norm)),
                      condition_number_top16=float(np.linalg.cond(feat) if feat.shape[0] > feat.shape[1] else np.nan))


def basis_official_diagnostics(distances, roots, rmax, p=6, kind="bessel"):
    d = np.asarray(distances, dtype=np.float64)
    if kind == "bessel":
        roots = np.asarray(roots, dtype=np.float64)
        num = np.sin(roots[None, :] * d[:, None] / rmax)
        feat = (2.0 / rmax) * (num / (d[:, None] + 1e-5))
        cutoff = np.where(d < rmax, 1.0 - 6 * (d / rmax) ** 5 + 5 * (d / rmax) ** 6, 0.0)
        feat = feat * cutoff[:, None]
        def f(rv):
            num = np.sin(roots[None, :] * rv[:, None] / rmax)
            raw = (2.0 / rmax) * (num / (rv[:, None] + 1e-5))
            cut = np.where(rv < rmax, 1.0 - 6 * (rv / rmax) ** 5 + 5 * (rv / rmax) ** 6, 0.0)
            return raw * cut[:, None]
    else:  # FixedBasis gaussian soft_one_hot_linspace with cutoff
        n = len(roots) if roots is not None else 8
        # emulate e3nn soft_one_hot_linspace(start=0,end=rmax,number=8,basis='gaussian',cutoff=True)*sqrt(8)
        centers = np.linspace(0.0, rmax, n)
        # e3nn gaussian normalization: width chosen such that normalization? use actual module if available
        raise NotImplementedError
    s = np.linalg.svd(feat, compute_uv=False); e = s ** 2; pr = e / max(e.sum(), 1e-30)
    erank = float(1.0 / np.sum(pr ** 2))
    h = 1e-4
    deriv = (f(d + h) - f(d - h)) / (2 * h)
    dnorm = np.linalg.norm(deriv, axis=1)
    return feat, dict(effective_rank_participation=erank, top5_energy_fraction=float(pr[:5].sum()),
                      mean_activation_per_basis=feat.mean(0).tolist(),
                      active_basis_frac=float((feat.mean(0) > 1e-4).mean()),
                      derivative_norm_mean=float(np.mean(dnorm)),
                      derivative_norm_p05=float(np.percentile(dnorm, 5)),
                      derivative_norm_p95=float(np.percentile(dnorm, 95)),
                      condition_number=float(np.linalg.cond(feat)) if feat.shape[0] >= feat.shape[1] else float(np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-n", type=int, default=VAL_N)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    C.initialize_standard_flags()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    n_val = min(args.val_n, 1250)
    ds = C.load_validation_graphs("val", torch.float64)
    graphs_d = [ds[i].clone() for i in range(n_val)]
    z_np = graphs_d[0].atomic_numbers.reshape(-1).numpy().astype(int)
    from torch_geometric.loader import DataLoader
    loader32 = DataLoader([C.cast_graph(g.clone(), torch.float32) for g in graphs_d],
                          batch_size=args.batch_size, shuffle=False)
    loader64 = DataLoader([g.clone() for g in graphs_d], batch_size=4, shuffle=False)
    only = set(args.only.split(",")) if args.only else None
    # data distribution and encoding diagnostics (shared, computed once)
    print("[rep] computing data distribution & encoding diagnostics", flush=True)
    dval = np.load(ROOT / "runs/round12_data/targets_val.npz")
    q = dval["q"].astype(np.float64); v = dval["v"].astype(np.float64)
    cell = dval["cell"].astype(np.float64); masses = dval["masses"].astype(np.float64)
    geom = C.water_geometry(q[0], cell)
    # moments across all 1250 VAL frames (vectorized enough loop)
    bond1 = []; bond2 = []; hh = []; ang = []
    for f in range(len(q)):
        ff = dval["q"][f].astype(np.float64); gg = C.water_geometry(ff, cell)
        bond1.append(gg["b1"]); bond2.append(gg["b2"]); hh.append(gg["b12"]); ang.append(gg["angle_deg"])
    bond1 = np.concatenate(bond1); bond2 = np.concatenate(bond2); hh = np.concatenate(hh); ang = np.concatenate(ang)
    def dist_stats(a):
        return {"n": int(a.size), "mean": float(np.mean(a)), "std": float(np.std(a)),
                "p01": float(np.percentile(a, 1)), "p50": float(np.percentile(a, 50)),
                "p99": float(np.percentile(a, 99)), "min": float(np.min(a)), "max": float(np.max(a))}
    # speeds and relative OH projections
    z = dval["z"]; H = z == 1; O = z == 8
    speeds = np.linalg.norm(v, axis=-1)  # [F,N]
    vrelOH = v[:, 1::3] - v[:, 0::3]  # H1 relative O [F,64,3]
    h1 = q[:, 1::3] - q[:, 0::3]
    # minimum image for H1-O current positions across frames
    inv = np.linalg.inv(cell)
    frac = h1 @ inv; frac -= np.round(frac); rOH = frac @ cell
    nOH = rOH / np.maximum(np.linalg.norm(rOH, axis=-1, keepdims=True), 1e-12)
    proj_rad = np.sum(vrelOH * nOH, axis=-1)
    data_stats = {
        "frames": int(len(q)), "atoms": 192,
        "OH_bond_length_A": dist_stats(np.concatenate([bond1, bond2])),
        "HH_intramolecular_distance_A": dist_stats(hh),
        "HOH_angle_deg": dist_stats(ang),
        "H_speed_A_fs": dist_stats(speeds[:, H]), "O_speed_A_fs": dist_stats(speeds[:, O]),
        "H1_relative_OH_speed_A_fs": dist_stats(np.linalg.norm(vrelOH, axis=-1)),
        "H_speed_squared_distribution": dist_stats(speeds[:, H] ** 2),
        "projected_radial_OH_relative_velocity_A_fs": dist_stats(proj_rad),
        "projected_radial_fraction_of_relative_speed": float(np.std(proj_rad) / max(np.std(np.linalg.norm(vrelOH, axis=-1)), 1e-30)),
    }
    # edge distances from first 32 VAL cache graphs (real neighbor graph)
    edge_dists = []
    for i in range(min(32, len(graphs_d))):
        g = graphs_d[i]
        src0, dst0 = g.edge_index[0], g.edge_index[1]
        dv = g.pos[dst0] - g.pos[src0] + g.shifts
        edge_dists.append(torch.linalg.norm(dv, dim=-1).numpy())
    edge_dists = np.concatenate(edge_dists)
    data_stats["edge_distance_A_32frames"] = dist_stats(edge_dists)
    data_stats["edge_count_32frames"] = int(edge_dists.size)
    # basis diagnostics on real edges (sample every 10th edge)
    sub = edge_dists[::10].astype(np.float64)
    feat_dsrt, radial_dsrt = rbf_diagnostics_dsrt(sub)
    # official edge Bessel basis from checkpoint
    off_payload = C.safe_load(str(C.OFFICIAL_CKPT), map_location="cpu", weights_only=False)
    roots = off_payload["model"]["_encoding.EdgeLengthEncoding.radial_basis.bessel_roots"].numpy().astype(np.float64)
    feat_off, radial_off = basis_official_diagnostics(sub, roots, 6.0, p=6, kind="bessel")
    # velocity encoding FixedBasis actual e3nn soft_one_hot_linspace on speeds
    from e3nn.math import soft_one_hot_linspace
    spd = speeds[:, :][::4].ravel().astype(np.float64)
    rng = np.random.default_rng(0)
    spd = rng.choice(speeds.ravel(), size=min(50000, speeds.size), replace=False)
    def fixed_basis(x, rmax=0.135, n=8):
        t = torch.tensor(x, dtype=torch.float64)
        return soft_one_hot_linspace(t, start=0.0, end=rmax, number=n, basis="gaussian", cutoff=True).numpy() * n ** 0.5
    fb = fixed_basis(spd)
    fb_s = fb.astype(np.float64); ss = np.linalg.svd(fb_s, compute_uv=False); pp = ss ** 2 / max((ss ** 2).sum(), 1e-30)
    fb_speed_stats = {
        "n_samples": int(spd.size), "rmax": 0.135, "n_basis": 8,
        "speed_sample_mean": float(np.mean(spd)), "speed_sample_p50": float(np.percentile(spd, 50)),
        "speed_sample_p95": float(np.percentile(spd, 95)), "speed_sample_p99": float(np.percentile(spd, 99)),
        "mean_activation_per_basis": fb_s.mean(0).tolist(),
        "max_activation_per_basis": fb_s.max(0).tolist(),
        "effective_rank_participation": float(1.0 / np.sum(pp ** 2)),
        "top3_energy_fraction": float(pp[:3].sum()),
        "active_basis_frac_mean_gt_1e-4": float((fb_s.mean(0) > 1e-4).mean()),
        "speed_fraction_above_1pct_rmax": float(np.mean(spd > 0.01 * 0.135)),
        "speed_fraction_above_10pct_rmax": float(np.mean(spd > 0.10 * 0.135)),
        "note": "Official velocity speed basis is FixedBasis Gaussian soft one-hot on [0, 0.135] A/fs with cutoff; actual speeds are ~0.01-0.02 A/fs (see data stats).",
    }
    C.write_json(OUT / "encoding_radial_diagnostics.json", {
        "edge_distance_samples": int(sub.size),
        "dsrt_RBF16_cosine_cutoff": radial_dsrt,
        "official_Bessel8_polynomial6": radial_off,
        "official_basis_roots": roots.tolist(),
        "dsrt_RBF_parameters": {"centers": np.linspace(0, 6, 16).tolist(), "gamma": (16 / 6) ** 2, "cutoff": 6.0},
    })
    C.write_json(OUT / "encoding_velocity_diagnostics.json", fb_speed_stats)
    C.write_json(OUT / "data_distance_statistics.json", data_stats)
    rows_data = [{"quantity": k, **({kk: vv for kk, vv in val.items()} if isinstance(val, dict) and "mean" in val else {"value": val})}
                 for k, val in data_stats.items() if k not in ("frames", "atoms", "edge_count_32frames")]
    fields = []
    for r in rows_data:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT / "data_distance_statistics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_data)
    with open(OUT / "encoding_radial_diagnostics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["basis", "effective_rank_participation", "top5_energy_fraction", "active_frac", "derivative_norm_mean", "derivative_norm_p05", "derivative_norm_p95", "condition_number"])
        w.writerow(["DSRT_RBF16_cutoff6", radial_dsrt["effective_rank_participation"], radial_dsrt["top5_energy_fraction"], radial_dsrt["active_centers_frac"], radial_dsrt["derivative_norm_mean"], radial_dsrt["derivative_norm_p05"], radial_dsrt["derivative_norm_p95"], radial_dsrt["condition_number_top16"]])
        w.writerow(["Official_Bessel8_poly6", radial_off["effective_rank_participation"], radial_off["top5_energy_fraction"], radial_off["active_basis_frac"], radial_off["derivative_norm_mean"], radial_off["derivative_norm_p05"], radial_off["derivative_norm_p95"], radial_off["condition_number"]])
    print("[rep] encoding diagnostics done", flush=True)

    proposal_summary_rows = []
    proposal_sample_rows = []
    layer_rows_all = []
    layer_spectra_rows = []
    collective_rows = []
    message_bin_rows = []
    verification_rows = []

    # official final-only context on same VAL_N frames (fast enough; optional if only excludes)
    if not only or "official" in only:
        print("[rep] official final-only context", flush=True)
        om, opay, ocfg = C.load_official_model(device=device, dtype="fp64")
        off_dq, off_vn, off_ref_dq, off_ref_vn = [], [], [], []
        with torch.no_grad(), C.default_dtype_context("fp64"):
            for batch in loader64:
                r_dq = batch.displacements.numpy(); r_vn = batch.update_velocities.numpy()
                b = C.cast_batch(batch.to(device), torch.float64)
                o = om(b)
                off_dq.append((o.target[:, :3] * om.rms_targets[0]).detach().cpu().numpy())
                off_vn.append((o.target[:, 3:6] * om.rms_targets[1]).detach().cpu().numpy())
                off_ref_dq.append(r_dq); off_ref_vn.append(r_vn)
        off_dq = np.concatenate(off_dq); off_vn = np.concatenate(off_vn)
        off_ref_dq = np.concatenate(off_ref_dq); off_ref_vn = np.concatenate(off_ref_vn)
        # use final metrics from proposal_refinement_stats (proposal ignored)
        st = proposal_refinement_stats(off_dq, off_vn, off_dq, off_vn, off_ref_dq, off_ref_vn, z_np)
        for key, val in st.items():
            if key.startswith("_") or not isinstance(val, dict):
                continue
            proposal_summary_rows.append(dict(checkpoint="official", seed="official", model="Official",
                                              entry=key, **val))
        fr = st["_frame"]
        off_n = off_dq.shape[0] // len(z_np)
        for i in range(off_n):
            proposal_sample_rows.append(dict(checkpoint="official", seed="official", model="Official",
                                             sample_id=i, **{k: (float(v[i]) if np.isscalar(v[i]) else bool(v[i])) for k, v in fr.items()}))
        del om, opay
        torch.cuda.empty_cache()

    for key, seed, model_name, path, role in C.CKPTS:
        if key == "official":
            continue
        if only and key not in only:
            continue
        t0 = time.time()
        model, payload, cfg = C.load_dsrt_model(path, device=device, dtype="fp32")
        model.eval()
        total_frames = 0
        # accumulate C1 metrics across batches
        dq_p_all, vn_p_all, dq_all, vn_all, ref_dq_all, ref_vn_all = [], [], [], [], [], []
        cap_layers = []; v_feat_frames = {k: [] for k in ["init", "proposal_0", "proposal_1", "refinement_0", "refinement_1"]}
        collective_stats_all = []
        coll_extra_rows = []
        msg_bins_accum = {}
        layer_start = len(layer_rows_all)
        # per-batch loop without collective (for B/C reliance) separately if B/C
        is_collective = model.collective is not None
        with torch.no_grad():
            for bi, batch in enumerate(loader32):
                # reference target raw on CPU before model; batch from loader32 is float32; use raw refs from graphs_d
                start = bi * args.batch_size
                n = batch.num_graphs
                ref_dq_np = np.concatenate([graphs_d[start + j].displacements.numpy() for j in range(n)])
                ref_vn_np = np.concatenate([graphs_d[start + j].update_velocities.numpy() for j in range(n)])
                b = C.cast_batch(batch.to(device), torch.float32)
                # verification normal vs instrumented on first batch
                if bi == 0:
                    out_norm = model(b)
                    out_inst, cap = run_instrumented(model, b, collect_layer=True, use_collective=is_collective,
                                                     collect_first_block_bins=True, collect_svd_frames=True)
                    diff = float(max((out_norm["displacements"] - out_inst["displacements"]).abs().max().detach().cpu(),
                                     (out_norm["velocities"] - out_inst["velocities"]).abs().max().detach().cpu()))
                    verification_rows.append({"checkpoint": key, "max_abs_diff_instrumented_vs_model": diff})
                else:
                    out_inst, cap = run_instrumented(model, b, collect_layer=True, use_collective=is_collective,
                                                     collect_first_block_bins=True, collect_svd_frames=True)
                dq_p_all.append(out_inst["proposal_displacements"].detach().cpu().numpy())
                vn_p_all.append(out_inst["proposal_velocities"].detach().cpu().numpy())
                dq_all.append(out_inst["displacements"].detach().cpu().numpy())
                vn_all.append(out_inst["velocities"].detach().cpu().numpy())
                ref_dq_all.append(ref_dq_np); ref_vn_all.append(ref_vn_np)
                cap_layers.extend(cap["layers"])
                if cap["v_feat"] is not None:
                    for lk, arr in cap["v_feat"].items():
                        v_feat_frames[lk].append(arr.reshape(n, 192, arr.shape[1], 3))
                if cap["collective"] is not None:
                    collective_stats_all.append(cap["collective"])
                if cap["msg_bins"] is not None:
                    for bname, val in cap["msg_bins"].items():
                        if bname == "_totals":
                            msg_bins_accum.setdefault("_totals", []).append(val)
                        else:
                            msg_bins_accum.setdefault(bname, []).append(val)
                if is_collective:
                    # leave-collective-out output
                    out_nc, _ = run_instrumented(model, b, collect_layer=False, use_collective=False)
                    dqe = out_inst["displacements"].detach().cpu().numpy(); vne = out_inst["velocities"].detach().cpu().numpy()
                    dqn = out_nc["displacements"].detach().cpu().numpy(); vnn = out_nc["velocities"].detach().cpu().numpy()
                    coll_extra_rows.append({
                        "checkpoint": key, "seed": seed, "model": model_name,
                        "frames": int(n),
                        "RMS_output_change_pos_A": float(np.sqrt(np.mean((dqe - dqn) ** 2))),
                        "RMS_output_change_vel_A_fs": float(np.sqrt(np.mean((vne - vnn) ** 2))),
                        "max_output_change_pos_A": float(np.max(np.abs(dqe - dqn))),
                        "max_output_change_vel_A_fs": float(np.max(np.abs(vne - vnn))),
                        "error_with_collective_pos_RMSE_A": float(np.sqrt(np.mean((dqe - ref_dq_np) ** 2))),
                        "error_without_collective_pos_RMSE_A": float(np.sqrt(np.mean((dqn - ref_dq_np) ** 2))),
                        "error_with_collective_vel_RMSE_A_fs": float(np.sqrt(np.mean((vne - ref_vn_np) ** 2))),
                        "error_without_collective_vel_RMSE_A_fs": float(np.sqrt(np.mean((vnn - ref_vn_np) ** 2))),
                    })
                total_frames += n
        dq_p = np.concatenate(dq_p_all); vn_p = np.concatenate(vn_p_all)
        dq = np.concatenate(dq_all); vn = np.concatenate(vn_all)
        ref_dq = np.concatenate(ref_dq_all); ref_vn = np.concatenate(ref_vn_all)
        st = proposal_refinement_stats(dq_p, vn_p, dq, vn, ref_dq, ref_vn, z_np)
        # summary rows for this checkpoint
        for ekey, val in st.items():
            if ekey.startswith("_") or not isinstance(val, dict):
                continue
            proposal_summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, entry=ekey, **val))
        # add refinement summary as row
        proposal_summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, entry="refinement_summary", **st["_summary_refine"]))
        fr = st["_frame"]
        for i in range(total_frames):
            proposal_sample_rows.append(dict(checkpoint=key, seed=seed, model=model_name, sample_id=i,
                                             **{k: (float(v[i]) if np.isscalar(v[i]) else bool(v[i])) for k, v in fr.items()}))
        # C2 layer summaries averaged across frames (layers rows contain per-batch aggregated values; weight by frames? each layer_rows has one row per batch per block)
        # We stored one cap per block per batch; aggregate mean across batches; plus SVD spectra from v_feat store.
        # Need reconstruct per block grouping: each batch contributes 4 rows in order proposal0,1,refinement0,1.
        nblocks = 4
        for bi in range(total_frames // args.batch_size + (1 if total_frames % args.batch_size else 0)):
            pass
        # group caps by (stage,index): since each batch adds 4 entries sequentially
        # simpler use order index within batch modulo 4
        grouped = {}
        for i, cap in enumerate(cap_layers):
            stage = "proposal" if i % 4 < 2 else "refinement"
            idx = (i % 4) if i % 4 < 2 else (i % 4) - 2
            grouped.setdefault((stage, idx), []).append(cap)
        for (stage, idx), caps in grouped.items():
            row = {"checkpoint": key, "seed": seed, "model": model_name,
                   "stage": stage, "block_index": idx,
                   "n_batch_captures": len(caps)}
            for k in caps[0]:
                if k in ("stage", "index"):
                    continue
                vals = [c[k] for c in caps]
                row[k] = float(np.mean(vals))
            row["vector_scale_learnable_parameter_present"] = False
            row["vector_update_path_aggregate"] = "v += sigmoid(aggregate_gate(s)) * aggregate_v"
            row["vector_update_path_mixing"] = "v += 0.1 * tanh(vector_gate) * w (fixed 0.1, not learnable)"
            layer_rows_all.append(row)
        # spectra for init and 4 blocks
        for lk, frames_list in v_feat_frames.items():
            if not frames_list:
                continue
            arr = np.concatenate(frames_list, axis=0)  # [F,N,Dv,3]
            ss = spectra_stats(arr)
            layer_spectra_rows.append({"checkpoint": key, "seed": seed, "model": model_name, "layer": lk,
                                       "frames": int(arr.shape[0]), "atoms": int(arr.shape[1]),
                                       "vector_channels": int(arr.shape[2]), **ss})
        # C3 aggregate collective stats
        if is_collective and collective_stats_all:
            cagg = {"checkpoint": key, "seed": seed, "model": model_name, "frames": total_frames,
                    "collective_context": cfg["model"].get("collective_context")}
            for k in collective_stats_all[0]:
                vals = [c[k] for c in collective_stats_all]
                if isinstance(vals[0], (int, float)):
                    cagg[k] = float(np.mean(vals))
            # merge extra leave-out rows weighted by frames (frames per batch equal except last)
            # compute weighted sums from coll_extra_rows
            rr = [x for x in coll_extra_rows if x["checkpoint"] == key]
            w = np.array([x["frames"] for x in rr], dtype=float)
            for k in ["RMS_output_change_pos_A", "RMS_output_change_vel_A_fs", "max_output_change_pos_A",
                      "max_output_change_vel_A_fs", "error_with_collective_pos_RMSE_A",
                      "error_without_collective_pos_RMSE_A", "error_with_collective_vel_RMSE_A_fs",
                      "error_without_collective_vel_RMSE_A_fs"]:
                vals = np.array([x[k] for x in rr], dtype=float)
                if "max_" in k:
                    cagg[k] = float(np.max(vals))
                elif "RMSE" in k:
                    cagg[k] = float(np.sqrt(np.average(vals ** 2, weights=w)))
                else:
                    cagg[k] = float(np.sqrt(np.average(vals ** 2, weights=w)))
            cagg["error_change_pos_due_to_collective_A"] = cagg["error_with_collective_pos_RMSE_A"] - cagg["error_without_collective_pos_RMSE_A"]
            cagg["error_change_vel_due_to_collective_A_fs"] = cagg["error_with_collective_vel_RMSE_A_fs"] - cagg["error_without_collective_vel_RMSE_A_fs"]
            collective_rows.append(cagg)
        # C4 message bins aggregate weighted by total? compute mean over batches; store row per bin/checkpoint
        for bname, vals in msg_bins_accum.items():
            if bname == "_totals":
                row = {"checkpoint": key, "seed": seed, "model": model_name, "bin": "_totals"}
                for k in vals[0]:
                    row[k] = float(np.mean([v[k] for v in vals]))
                message_bin_rows.append(row)
            else:
                row = {"checkpoint": key, "seed": seed, "model": model_name, "bin": bname}
                # weighted averages require edge counts/weights; report simple means and n_edges sum
                for k in ["edge_count_fraction", "weight_fraction", "scalar_message_energy_fraction",
                          "vector_message_energy_fraction", "normalized_scalar_fraction", "normalized_vector_fraction"]:
                    row[k] = float(np.mean([v[k] for v in vals]))
                row["n_edges_mean"] = float(np.mean([v["n_edges"] for v in vals]))
                row["scalar_message_norm_mean"] = float(np.mean([v["scalar_message_norm"] for v in vals]))
                row["vector_message_norm_mean"] = float(np.mean([v["vector_message_norm"] for v in vals]))
                message_bin_rows.append(row)
        print(f"[rep] {key} done frames={total_frames} pos={st['final_all']['position_RMSE_A']:.4e} prop_pos={st['proposal_all']['position_RMSE_A']:.4e} elapsed={time.time()-t0:.1f}s", flush=True)
        del model, payload
        torch.cuda.empty_cache()

    def wcsv(path, rows):
        if not rows:
            return
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    wcsv(OUT / "proposal_refinement_summary.csv", proposal_summary_rows)
    wcsv(OUT / "proposal_refinement_per_sample.csv", proposal_sample_rows)
    wcsv(OUT / "layerwise_block_metrics.csv", layer_rows_all)
    wcsv(OUT / "layerwise_vector_spectra.csv", layer_spectra_rows)
    wcsv(OUT / "collective_diagnostics.csv", collective_rows)
    wcsv(OUT / "message_bin_diagnostics.csv", message_bin_rows)
    wcsv(OUT / "instrumented_forward_verification.csv", verification_rows)
    # aggregate JSON
    C.write_json(OUT / "representation_summary.json", {
        "val_frames": n_val, "batch_size": args.batch_size,
        "checkpoints": sorted({r["checkpoint"] for r in proposal_summary_rows}),
        "proposal_refinement_rows": proposal_summary_rows,
        "collective_rows": collective_rows,
        "layerwise_verification": verification_rows,
        "encoding_radial": {"dsrt": radial_dsrt, "official": radial_off},
        "encoding_velocity_official": fb_speed_stats,
        "data_stats": data_stats,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print("REPRESENTATION DONE", flush=True)


if __name__ == "__main__":
    main()
