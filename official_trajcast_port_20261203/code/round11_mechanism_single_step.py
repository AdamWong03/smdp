"""Round-11 D1/D2: frozen-checkpoint B/C/D/E single-step intervention diagnostics.

Loads existing B/C checkpoints for both training seeds, evaluates the four
collective input combinations (C/D/E/B) on official VAL graphs, and reports
output changes, collective residual/feature changes and per-wavenumber
contributions. No ground-truth future state is used as model input.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT))

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from spectral_collective import reciprocal_modes  # noqa: E402


def load_model(path):
    payload = _ORIGINAL_LOAD(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"], rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"], strict=True)
    model.float().eval()
    return model


def get_graphs(n=64):
    ds = AtomicGraphDataset(root=str(EXP / "cache_6p0"), name="water_val",
                            cutoff_radius=6.0, files=[])
    out = []
    for i in range(n):
        g = ds[i].clone()
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
        out.append(g.apply(lambda x: x.float() if x.is_floating_point() else x))
    return out


def mass_center(x, masses, batch):
    n_graph = int(batch.max()) + 1
    total = torch.zeros(n_graph, dtype=x.dtype)
    total.index_add_(0, batch, masses.to(x.dtype))
    out = torch.zeros(n_graph, 3, dtype=x.dtype)
    out.index_add_(0, batch, masses[:, None].to(x.dtype) * x)
    return out / total[:, None].clamp_min(1e-12)


def collective_coeffs(mod, s_in, v_in, q_use, v_use, masses, batch, cell):
    """Replicate the collective feature/phase coefficients for per-k tracking."""
    n_graph = int(batch.max()) + 1
    cell_n = mod._normalize_cell(cell, n_graph)
    s_feat = mod.s_proj(s_in)
    v_feat = mod._mix_vector(mod.v_proj, v_in)
    vc = v_use - mass_center(v_use, masses, batch)[batch]
    v_feat = v_feat + vc[:, None, :] * mod.vel_gate(s_feat)[:, :, None]
    n = s_feat.shape[0] // n_graph
    kvec = reciprocal_modes(cell_n[0], operator=mod.spectral_operator,
                            physical_cutoff=mod.physical_cutoff).to(s_feat.dtype)
    s_b = s_feat.reshape(n_graph, n, mod.cs)
    v_b = v_feat.reshape(n_graph, n, mod.cv, 3)
    q_b = q_use.reshape(n_graph, n, 3)
    weight = masses.reshape(n_graph, n).to(s_feat.dtype)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
    phase = torch.einsum("gnc,kc->gnk", q_b, kvec)
    cos, sin = torch.cos(phase), torch.sin(phase)
    basis = torch.cat([cos, sin], dim=-1).transpose(1, 2)  # [G,2K,n]
    feature = torch.cat([s_b, v_b.reshape(n_graph, n, 3 * mod.cv)], dim=-1)
    coeff = torch.bmm(basis * weight[:, None, :], feature)
    # split cos/sin halves and scalar/vector feature parts
    K = kvec.shape[0]
    coeff_cos = coeff[:, :K, :]
    coeff_sin = coeff[:, K:, :]
    coeff_s = torch.cat([coeff_cos[..., :mod.cs], coeff_sin[..., :mod.cs]], dim=1)
    coeff_v = torch.cat([coeff_cos[..., mod.cs:], coeff_sin[..., mod.cs:]], dim=1)
    return {"phase": phase, "kvec": kvec, "coeff_s": coeff_s, "coeff_v": coeff_v}


def main():
    graphs = get_graphs(64)
    batches = [Batch.from_data_list(graphs[i:i+8]) for i in range(0, 64, 8)]
    ckpts = {
        "seed20261204_B": EXP / "runs/dsrt_c_v2_water_B_50k/best.pt",
        "seed20261204_C": EXP / "runs/dsrt_c_v2_water_C_50k/best.pt",
        "seed20261214_B": EXP / "runs/dsrt_independent_water_B_50k/best.pt",
        "seed20261214_C": EXP / "runs/dsrt_independent_water_C_50k/best.pt",
    }
    variants = {
        "C": ("current", "current"),
        "D": ("proposed", "current"),
        "E": ("current", "proposed"),
        "B": ("proposed", "proposed"),
    }
    all_out = {}
    summary_rows = []
    per_k_out = {}
    for ck_name, ck_path in ckpts.items():
        model = load_model(ck_path)
        mod = model.collective
        captured = {}
        def pre_hook(m, inputs):
            captured["inputs"] = inputs
        def fwd_hook(m, inputs, output):
            captured["output"] = output
        h1 = mod.register_forward_pre_hook(pre_hook)
        h2 = mod.register_forward_hook(fwd_hook)
        native_p, native_v = mod.position_source, mod.velocity_source
        # Native outputs
        native_outs = []
        with torch.no_grad():
            for b in batches:
                o = model(b)
                native_outs.append({k: o[k].detach().cpu().numpy().astype(np.float64) for k in
                                    ("displacements", "velocities",
                                     "proposal_displacements", "proposal_velocities")})
        native_key = ("proposed", "proposed") if native_p == "proposed" else ("current", "current")
        ck_res = {"native_sources": [native_p, native_v],
                  "native_equivalent_variant": "B" if native_key == ("proposed", "proposed") else "C",
                  "variants": {}, "equivalence_max_diff": {}, "proposal_identical_across_variants": True}
        variant_outs = {}
        variant_caps = {}
        for vname, (pos_src, vel_src) in variants.items():
            mod.position_source = pos_src
            mod.velocity_source = vel_src
            outs = []
            caps = []
            with torch.no_grad():
                for b in batches:
                    o = model(b)
                    outs.append({k: o[k].detach().cpu().numpy().astype(np.float64)
                                 for k in ("displacements", "velocities",
                                           "proposal_displacements", "proposal_velocities")})
                    ins = captured["inputs"]
                    s_in, v_in, q_pred, v_pred, q_cur, v_cur, masses, batch, cell = ins
                    coeff = collective_coeffs(mod, s_in, v_in,
                                              q_pred if pos_src == "proposed" else q_cur,
                                              v_pred if vel_src == "proposed" else v_cur,
                                              masses, batch, cell)
                    caps.append({
                        "phase": coeff["phase"].cpu().numpy(),
                        "coeff_s": coeff["coeff_s"].cpu().numpy(),
                        "coeff_v": coeff["coeff_v"].cpu().numpy(),
                        "kvec": coeff["kvec"].cpu().numpy(),
                        "ds": captured["output"][0].detach().cpu().numpy(),
                        "dv": captured["output"][1].detach().cpu().numpy(),
                        "s_in": s_in.detach().cpu().numpy(),
                        "v_in": v_in.detach().cpu().numpy(),
                        "q_pred": q_pred.detach().cpu().numpy(),
                        "q_cur": q_cur.detach().cpu().numpy(),
                        "v_pred": v_pred.detach().cpu().numpy(),
                        "v_cur": v_cur.detach().cpu().numpy(),
                    })
            variant_outs[vname] = outs
            variant_caps[vname] = caps
            # aggregate metrics
            dq = np.concatenate([o["displacements"] for o in outs], axis=0)
            dv = np.concatenate([o["velocities"] for o in outs], axis=0)
            pdq = np.concatenate([o["proposal_displacements"] for o in outs], axis=0)
            pdv = np.concatenate([o["proposal_velocities"] for o in outs], axis=0)
            ds = np.concatenate([c["ds"] for c in caps], axis=0)
            dvec = np.concatenate([c["dv"] for c in caps], axis=0)
            ck_res["variants"][vname] = {
                "displacements": dq, "velocities": dv,
                "proposal_displacements": pdq, "proposal_velocities": pdv,
                "ds": ds, "dv": dvec,
                "phase_abs_mean": float(np.mean([np.mean(np.abs(c["phase"])) for c in caps])),
                "coeff_s_rms": float(np.sqrt(np.mean(
                    np.concatenate([c["coeff_s"].reshape(-1) for c in caps]) ** 2))),
                "coeff_v_rms": float(np.sqrt(np.mean(
                    np.concatenate([c["coeff_v"].reshape(-1) for c in caps]) ** 2))),
            }
        # equivalence native vs variant
        native_equiv = "B" if native_key == ("proposed", "proposed") else "C"
        max_d = max(float(np.max(np.abs(native_outs[i]["displacements"] -
                                        variant_outs[native_equiv][i]["displacements"])))
                    for i in range(len(batches)))
        max_v = max(float(np.max(np.abs(native_outs[i]["velocities"] -
                                        variant_outs[native_equiv][i]["velocities"])))
                    for i in range(len(batches)))
        ck_res["equivalence_max_diff"] = {"displacements_A": max_d, "velocities_A_fs": max_v}
        # proposal identity across variants
        for vname in variants:
            for i in range(len(batches)):
                if not np.array_equal(variant_outs[vname][i]["proposal_displacements"],
                                      variant_outs["C"][i]["proposal_displacements"]):
                    ck_res["proposal_identical_across_variants"] = False
        # comparisons relative to C, and labels error (final endpoint diagnostic)
        base = ck_res["variants"]["C"]
        # ground-truth labels from graphs (not model input)
        ref_dq = np.concatenate([g.displacements.numpy() for g in graphs], axis=0)
        ref_dv = np.concatenate([g.update_velocities.numpy() for g in graphs], axis=0)
        # Save raw arrays locally (outside Git snapshot) so every summary value can
        # be recomputed from arrays rather than copied from printed tables.
        raw_dir = EXP / "runs/round11_mechanism_single_step_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw = {"ref_displacements": np.asarray(ref_dq, dtype=np.float64),
               "ref_update_velocities": np.asarray(ref_dv, dtype=np.float64)}
        for vname, outs in variant_outs.items():
            for key in ("displacements", "velocities",
                        "proposal_displacements", "proposal_velocities"):
                raw[f"{vname}_{key}"] = np.concatenate([o[key] for o in outs], axis=0)
            raw[f"{vname}_ds"] = np.concatenate([c["ds"] for c in variant_caps[vname]], axis=0)
            raw[f"{vname}_dv"] = np.concatenate([c["dv"] for c in variant_caps[vname]], axis=0)
        np.savez(raw_dir / f"raw_{ck_name}.npz", **raw)
        for vname, rec in ck_res["variants"].items():
            diff_dq = rec["displacements"] - base["displacements"]
            diff_dv = rec["velocities"] - base["velocities"]
            diff_ds = rec["ds"] - base["ds"]
            diff_dv_feat = rec["dv"] - base["dv"]
            cc = ck_res["variants"][vname]
            row = {
                "checkpoint": ck_name,
                "variant": vname,
                "position_source": variants[vname][0],
                "velocity_source": variants[vname][1],
                "delta_disp_rms_A": float(np.sqrt(np.mean(diff_dq ** 2))),
                "delta_vel_rms_A_fs": float(np.sqrt(np.mean(diff_dv ** 2))),
                "delta_disp_max_A": float(np.max(np.abs(diff_dq))),
                "delta_vel_max_A_fs": float(np.max(np.abs(diff_dv))),
                "delta_collective_scalar_rms": float(np.sqrt(np.mean(diff_ds ** 2))),
                "delta_collective_vector_rms": float(np.sqrt(np.mean(diff_dv_feat ** 2))),
                "collective_scalar_residual_rms": float(np.sqrt(np.mean(rec["ds"] ** 2))),
                "collective_vector_residual_rms": float(np.sqrt(np.mean(rec["dv"] ** 2))),
                "position_RMSE_vs_label_A": float(np.sqrt(np.mean((rec["displacements"] - ref_dq) ** 2))),
                "velocity_RMSE_vs_label_A_fs": float(np.sqrt(np.mean((rec["velocities"] - ref_dv) ** 2))),
                "proposal_position_RMSE_A": float(np.sqrt(np.mean((rec["proposal_displacements"] - ref_dq) ** 2))),
                "proposal_velocity_RMSE_A_fs": float(np.sqrt(np.mean((rec["proposal_velocities"] - ref_dv) ** 2))),
            }
            summary_rows.append(row)
        # per-k coefficient/phase differences relative C
        pk = {"k_norm_Ainv": [], "phase_abs_diff_D": [], "coeff_s_diff_D": [],
              "coeff_v_diff_D": [], "phase_abs_diff_E": [], "coeff_s_diff_E": [],
              "coeff_v_diff_E": [], "coeff_s_diff_B": [], "coeff_v_diff_B": [],
              "phase_abs_diff_B": []}
        kvec0 = variant_caps["C"][0]["kvec"]
        for ki in range(len(kvec0)):
            pk["k_norm_Ainv"].append(float(np.linalg.norm(kvec0[ki])))
            for vname in ("D", "E", "B"):
                pd = []
                csd = []
                cvd = []
                for ci in range(len(batches)):
                    base_c = variant_caps["C"][ci]
                    rec_c = variant_caps[vname][ci]
                    phase_ref = base_c["phase"]
                    phase_v = rec_c["phase"]
                    # mean |(q_use_var - q_use_C) @ k| over graphs/atoms:
                    dq_use = (rec_c["q_pred"] if variants[vname][0] == "proposed"
                              else rec_c["q_cur"]) - (base_c["q_pred"] if variants["C"][0] == "proposed"
                                                      else base_c["q_cur"])
                    pd.append(float(np.mean(np.abs(dq_use @ kvec0[ki]))))
                    csd.append(float(np.mean((rec_c["coeff_s"][:, ki, :] - base_c["coeff_s"][:, ki, :]) ** 2)))
                    cvd.append(float(np.mean((rec_c["coeff_v"][:, ki, :] - base_c["coeff_v"][:, ki, :]) ** 2)))
                pk[f"phase_abs_diff_{vname}"].append(float(np.mean(pd)))
                pk[f"coeff_s_diff_{vname}"].append(float(np.sqrt(np.mean(csd))))
                pk[f"coeff_v_diff_{vname}"].append(float(np.sqrt(np.mean(cvd))))
        per_k_out[ck_name] = pk
        # remove large arrays from json output
        ck_res_small = {
            "native_sources": ck_res["native_sources"],
            "native_equivalent_variant": ck_res["native_equivalent_variant"],
            "equivalence_max_diff": ck_res["equivalence_max_diff"],
            "proposal_identical_across_variants": ck_res["proposal_identical_across_variants"],
            "variants": {k: {kk: vv for kk, vv in v.items()
                             if kk in ("phase_abs_mean", "coeff_s_rms", "coeff_v_rms")}
                         for k, v in ck_res["variants"].items()},
        }
        all_out[ck_name] = ck_res_small
        h1.remove(); h2.remove()
        del model
        print("done", ck_name, flush=True)
    out_dir = EXP / "results/round11/mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frozen_intervention_single_step.json").write_text(
        json.dumps({"checkpoints": all_out, "summary_rows": summary_rows,
                    "n_val_graphs": len(graphs)}, indent=2) + "\n")
    (out_dir / "frozen_intervention_per_k.json").write_text(
        json.dumps(per_k_out, indent=2) + "\n")
    import csv
    with open(out_dir / "frozen_intervention_single_step.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
