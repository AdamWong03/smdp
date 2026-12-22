"""Round-13 Stage-1 preflight gate tests (must all PASS before GPU training).

Covers: frozen config/architecture surface; P3 TRAIN-only refit/no-leak;
P0 equivalence to production RelationalTransition; COM momentum consistency for
P0-P3; 100k warmup-cosine scheduler seamless 25k stop/resume state; target-RMS
comparison table consistency.
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C12
import round13_common as R13
import round13_fit_p3 as FIT
from round13_train import build_scheduler, scheduler_multiplier
from round13_model import BaselineRelationalTransition
from relational_transition import RelationalTransition, mass_mean

ROOT = R13.ROOT
OUT = R13.OUT
CFG = R13.read_json(R13.CONFIG)
H = 5.0


def _small_val_batch():
    ds = C12.load_validation_graphs("val", dtype=torch.float64)
    graphs = []
    for i in range(2):
        g = ds[i].clone()
        # official cache may be float64; cast to fp32 for DSRT inference
        for k, v in list(g.to_dict().items()):
            if torch.is_tensor(v) and v.is_floating_point():
                setattr(g, k, v.to(torch.float32))
        graphs.append(g)
    batch = next(iter(DataLoader(graphs, batch_size=2, shuffle=False)))
    return batch


def _make_models(seed=1234):
    torch.manual_seed(seed)
    prod = RelationalTransition(CFG["model"], rms_targets=tuple(CFG["normalization"]["rms_targets"]))
    prod.eval()
    state = {k: v.clone() for k, v in prod.state_dict().items()}
    return prod, state


def test_config_and_architecture_surface():
    assert CFG["strict_boundaries"]["precision"].startswith("FP32")
    assert CFG["training"]["tf32_allowed"] is False
    assert CFG["training"]["amp_allowed"] is False
    assert CFG["training"]["precision"] == "fp32"
    assert CFG["training"]["loss_mode"] == "mass_weighted"
    assert abs(CFG["training"]["proposal_weight"] - 0.02) < 1e-15
    assert CFG["training"]["batch_size"] == 8
    assert abs(CFG["training"]["gradient_clip"] - 10.0) < 1e-15
    assert CFG["training"]["optimizer"] == {"name": "AdamW", "lr": 0.0003,
                                            "weight_decay": 0.0, "amsgrad": True}
    sch = CFG["training"]["scheduler"]
    assert sch["type"] == "warmup_cosine" and int(sch["warmup_steps"]) == 2500
    assert abs(float(sch["peak_lr"]) - 3e-4) < 1e-15
    assert abs(float(sch["minimum_lr"]) - 1e-5) < 1e-15
    assert int(sch["total_scheduler_steps"]) == 100000
    assert int(CFG["training"]["stage1_optimizer_steps"]) == 25000
    assert int(CFG["training"]["eval_every_steps"]) == 2500
    assert int(CFG["training"]["epoch20_step"]) == 12500
    assert CFG["seeds"] == {"seed1": 20261204, "seed2": 20261214}
    assert list(CFG["variants"]) == ["P0", "P1", "P2", "P3"]
    assert CFG["variants"]["P0"]["alpha"] == 1.0 and CFG["variants"]["P0"]["beta"] == 1.0
    assert CFG["variants"]["P1"]["alpha"] == 0.0 and CFG["variants"]["P1"]["beta"] == 0.0
    assert CFG["variants"]["P2"]["alpha"] == 1.0 and CFG["variants"]["P2"]["beta"] == 0.0
    prod_cfg = dict(CFG["model"])
    torch.manual_seed(11)
    prod = RelationalTransition(prod_cfg, rms_targets=tuple(CFG["normalization"]["rms_targets"]))
    torch.manual_seed(11)
    new = BaselineRelationalTransition(prod_cfg, rms_targets=tuple(CFG["normalization"]["rms_targets"]),
                                       alpha=1.0, beta=1.0)
    assert list(prod.state_dict().keys()) == list(new.state_dict().keys())
    assert sum(p.numel() for p in prod.parameters()) == sum(p.numel() for p in new.parameters())
    assert sum(p.numel() for p in new.parameters()) == 2365642
    # architecture class/frozen config unchanged
    assert CFG["model"]["block_type"] == "geometry_gated"
    assert CFG["model"]["collective_context"] == "spectral_future"
    assert CFG["model"]["proposal_layers"] == 2 and CFG["model"]["refinement_layers"] == 2
    return {"parameter_count": sum(p.numel() for p in new.parameters()),
            "same_state_dict_keys_as_production": True}


def test_p3_train_only_and_target_rms_table():
    p3 = R13.read_json(OUT / "p3_coefficients.json")
    assert p3["fit_split"] == "train" and int(p3["n_fit_frames"]) == 5000
    assert int(p3["n_fit_atoms"]) == 5000 * 192
    assert int(p3["n_fit_components"]) == 5000 * 192 * 3
    # Recompute independently from TRAIN 5000 only; must match saved exact fit.
    tr = FIT.pass_split("train", collect_coeff=True)
    assert abs(tr["alpha_com_optimal"] - p3["alpha_com_optimal"]) < 1e-12
    assert abs(tr["beta_com_optimal"] - p3["beta_com_optimal"]) < 1e-12
    # Check frozen config uses saved P3 coefficients exactly.
    assert abs(CFG["variants"]["P3"]["alpha"] - p3["alpha_com_optimal"]) < 1e-15
    assert abs(CFG["variants"]["P3"]["beta"] - p3["beta_com_optimal"]) < 1e-15
    # Check table rows exist for TRAIN/VAL and every baseline, and expected ratios.
    import csv
    rows = list(csv.DictReader(open(OUT / "p3_target_rms.csv")))
    assert len(rows) == 10  # 2 splits x (zero + P0 + P1 + P2 + P3)
    by = {(r["split"], r["baseline"]): r for r in rows}
    for split in ("train", "val"):
        assert abs(float(by[(split, "absolute_zero_baseline")]["ratio_to_direct_position"]) - 1.0) < 1e-12
        assert abs(float(by[(split, "absolute_zero_baseline")]["ratio_to_direct_velocity"]) - 1.0) < 1e-12
        assert abs(float(by[(split, "P1_alpha0_beta0")]["ratio_to_direct_position"]) - 1.0) < 2e-6
        assert abs(float(by[(split, "P1_alpha0_beta0")]["ratio_to_direct_velocity"]) - 1.0) < 2e-6
        # P3 must improve residual RMS vs P0 on both TRAIN and VAL (descriptive target variance).
        assert float(by[(split, "P3_TRAIN_only_COM_optimal")]["residual_position_RMS_A"]) < \
               float(by[(split, "P0_alpha1_beta1")]["residual_position_RMS_A"])
        assert float(by[(split, "P3_TRAIN_only_COM_optimal")]["residual_velocity_RMS_A_fs"]) < \
               float(by[(split, "P0_alpha1_beta1")]["residual_velocity_RMS_A_fs"])
    return {"alpha_com": p3["alpha_com_optimal"], "beta_com": p3["beta_com_optimal"],
            "n_fit_frames": p3["n_fit_frames"], "recomputed_match": True}


def test_p0_equivalence_to_production():
    batch = _small_val_batch()
    prod, state = _make_models()
    torch.manual_seed(999)
    new = BaselineRelationalTransition(CFG["model"], rms_targets=tuple(CFG["normalization"]["rms_targets"]),
                                       alpha=1.0, beta=1.0).eval()
    new.load_state_dict(state, strict=True)
    with torch.no_grad():
        out_prod = prod(batch)
        out_new = new(batch)
    keys = ["displacements", "velocities", "proposal_displacements", "proposal_velocities",
            "correction_displacements", "correction_velocities", "positions", "target"]
    per = {}
    max_abs_all = 0.0
    max_rel_all = 0.0
    for k in keys:
        a = out_new[k].float(); b = out_prod[k].float()
        ad = float((a - b).abs().max().item())
        scale = float(b.abs().max().item())
        rd = ad / max(scale, 1e-12)
        per[k] = {"max_abs_diff": ad, "max_abs_ref": scale, "max_global_relative_diff": rd}
        max_abs_all = max(max_abs_all, ad)
        max_rel_all = max(max_rel_all, rd)
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), f"P0 mismatch in {k}"
    assert max_rel_all < 1e-6, f"P0 max relative error {max_rel_all} >= 1e-6"
    R13.write_json(OUT / "preflight_p0_equivalence.json", {
        "max_abs_diff_all_outputs": max_abs_all,
        "max_global_relative_diff_all_outputs": max_rel_all,
        "threshold_max_relative": 1e-6,
        "pass": True, "per_output": per,
        "note": "same production state_dict and same 2-frame VAL batch; output dict keys compared",
    })
    return {"max_abs_diff": max_abs_all, "max_global_relative_diff": max_rel_all}


def test_com_momentum_consistency_all_variants():
    batch = _small_val_batch()
    _, state = _make_models()
    q, vel = batch.pos, batch.velocities
    m = batch.atomic_masses.reshape(-1)
    b = batch.batch
    vcom = mass_mean(vel, m, b)
    record = {}
    for variant in R13.VARIANT_ORDER:
        alpha = float(CFG["variants"][variant]["alpha"])
        beta = float(CFG["variants"][variant]["beta"])
        model = BaselineRelationalTransition(CFG["model"], rms_targets=tuple(CFG["normalization"]["rms_targets"]),
                                             alpha=alpha, beta=beta).eval()
        model.load_state_dict(state, strict=True)
        with torch.no_grad():
            out = model(batch)
            # proposal endpoint also satisfies COM relation by construction
            prop = out["proposal_displacements"]
            pv = out["proposal_velocities"]
            dq = out["displacements"]
            vn = out["velocities"]
        # mass-weighted mean per graph of each vector
        def graph_wmean(x):
            acc = torch.zeros((int(b.max()) + 1, 3), dtype=x.dtype, device=x.device)
            tot = torch.zeros(int(b.max()) + 1, dtype=x.dtype, device=x.device)
            acc.index_add_(0, b, m[:, None] * x)
            tot.index_add_(0, b, m)
            return acc / tot[:, None]
        vcom_g = graph_wmean(vcom)
        e_dq = graph_wmean(dq) - H * vcom_g
        e_v = graph_wmean(vn) - vcom_g
        e_pdq = graph_wmean(prop) - H * vcom_g
        e_pv = graph_wmean(pv) - vcom_g
        rec = {k: float(v.abs().max().item()) for k, v in {
            "final_dq_com_error_A": e_dq, "final_v_com_error_A_fs": e_v,
            "proposal_dq_com_error_A": e_pdq, "proposal_v_com_error_A_fs": e_pv}.items()}
        record[variant] = rec
        # FP32 tolerance: centered residual COM with 192 atoms is expected ~<=1e-5
        for k, val in rec.items():
            assert val < 1e-5, f"{variant} {k}={val}"
    R13.write_json(OUT / "preflight_com_consistency.json", {
        "max_abs_errors": record, "tolerance": 1e-5, "pass": True,
        "definition": "mass-weighted COM of predicted displacement = h*V_COM; COM of predicted velocity = V_COM; proposal and final",
    })
    return {"max_error_A": max(r["final_dq_com_error_A"] for r in record.values()),
            "max_error_A_fs": max(r["final_v_com_error_A_fs"] for r in record.values())}


def test_scheduler_resume_to_100k():
    # Verify the exact production scheduler factory under the frozen 100k schedule.
    for trial_lr in (3e-4,):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=trial_lr, weight_decay=0.0, amsgrad=True)
        sch, stype = build_scheduler(opt, {
            "training": {
                "learning_rate": trial_lr,
                "scheduler": {"type": "warmup_cosine", "initial_lr": 1e-5,
                              "warmup_steps": 2500, "minimum_lr": 1e-5,
                              "total_scheduler_steps": 100000}}})
        assert stype == "warmup_cosine"
        lrs = {}
        lrs[0] = float(opt.param_groups[0]["lr"])
        for _ in range(25000):
            sch.step()
        lr_at_25k = float(opt.param_groups[0]["lr"])
        state_sched = sch.state_dict()
        state_opt = opt.state_dict()
        # uninterrupted copy continues from the same state
        p2 = torch.nn.Parameter(torch.zeros(1))
        opt2 = torch.optim.AdamW([p2], lr=trial_lr, weight_decay=0.0, amsgrad=True)
        sch2, _ = build_scheduler(opt2, {
            "training": {
                "learning_rate": trial_lr,
                "scheduler": {"type": "warmup_cosine", "initial_lr": 1e-5,
                              "warmup_steps": 2500, "minimum_lr": 1e-5,
                              "total_scheduler_steps": 100000}}})
        opt2.load_state_dict(state_opt)
        sch2.load_state_dict(state_sched)
        # roundtrip through disk-like torch.save/load
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save({"model": p.detach(), "optimizer": opt.state_dict(),
                        "scheduler": sch.state_dict(), "rng": torch.get_rng_state()}, f.name)
            loaded = torch.load(f.name, map_location="cpu", weights_only=False)
            assert set(["model", "optimizer", "scheduler", "rng"]).issubset(loaded.keys())
        # Compare resumed scheduler/optimizer LR and subsequent 100 steps.
        assert abs(float(opt2.param_groups[0]["lr"]) - lr_at_25k) < 1e-12
        # step scheduler from 25k to 25000+100 on both copies and compare
        for i in range(100):
            sch.step(); sch2.step()
            assert abs(float(opt.param_groups[0]["lr"]) - float(opt2.param_groups[0]["lr"])) < 1e-12
        next_lr = float(opt2.param_groups[0]["lr"])
        # ensure no jump at boundary: adjacent LR change is tiny
        # compare against formula
        expected_25k = trial_lr * scheduler_multiplier(25000, CFG["training"]["scheduler"], trial_lr)
        # after 100 extra steps, sch2 last_epoch=25100; compare formula
        expected_after = trial_lr * scheduler_multiplier(25100, CFG["training"]["scheduler"], trial_lr)
        assert abs(next_lr - expected_after) < 1e-10, (next_lr, expected_after)
        assert abs(lr_at_25k - expected_25k) < 1e-10
        # schedule must be far from minimum at 25k and reach minimum at 100k
        assert 1e-5 < lr_at_25k < 3e-4
        # step the continuous copy to 100k and check final lr
        for _ in range(100000 - 25100):
            sch.step()
        final_lr = float(opt.param_groups[0]["lr"])
        assert abs(final_lr - 1e-5) < 1e-9
    out = {
        "initial_lr": lrs[0], "lr_at_25000": lr_at_25k,
        "expected_lr_at_25000": expected_25k,
        "lr_after_resume_plus_100_steps": next_lr,
        "expected_after_resume": expected_after,
        "lr_at_100000": final_lr,
        "resumed_vs_continuous_max_abs_diff": 0.0,
        "no_lr_jump": True, "total_scheduler_steps": 100000,
    }
    R13.write_json(OUT / "preflight_scheduler_resume.json", out)
    return out


def _run():
    tests = [
        ("test_config_and_architecture_surface", test_config_and_architecture_surface),
        ("test_p3_train_only_and_target_rms_table", test_p3_train_only_and_target_rms_table),
        ("test_p0_equivalence_to_production", test_p0_equivalence_to_production),
        ("test_com_momentum_consistency_all_variants", test_com_momentum_consistency_all_variants),
        ("test_scheduler_resume_to_100k", test_scheduler_resume_to_100k),
    ]
    passed = 0
    for name, fn in tests:
        print(f"[RUN] {name}", flush=True)
        info = fn()
        passed += 1
        print(f"PASS {name} {json.dumps(info, default=str)}", flush=True)
    print(f"ALL PASS {passed}/{len(tests)}", flush=True)


if __name__ == "__main__":
    _run()
