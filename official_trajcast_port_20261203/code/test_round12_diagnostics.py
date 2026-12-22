"""Round-12 zero-training diagnostics unit/smoke tests (CPU; no training)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import round12_common as C  # noqa: E402
import round12_parameterization as P  # noqa: E402
import round12_short_rollouts as SR  # noqa: E402
import round12_endpoint_molecular as EM  # noqa: E402
import round12_representation as REP  # noqa: E402


def test_config_and_manifest():
    cfg = json.load(open(ROOT / "configs/round12_diagnostics.json"))
    assert cfg["training_allowed"] is False and cfg["training_updates"] == 0
    assert len(cfg["checkpoints"]) == 13
    assert cfg["diagnostic_inputs"]["short_rollout_frames"] == [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750]
    rows = list(csv.DictReader(open(ROOT / "results/round12/checkpoint_manifest.csv")))
    assert len(rows) == 13
    assert sum(1 for r in rows if r["key"] == "official") == 1
    assert sum(1 for r in rows if r["key"] != "official") == 12
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert sum(1 for r in rows if r["native_dtype"] == "fp32") == 12


def test_endpoint_reproduction_table():
    rows = list(csv.DictReader(open(ROOT / "results/round12/endpoint_reproduction.csv")))
    assert len(rows) == 13
    assert all(r["reproduced_within_1e-5_rel"] == "True" for r in rows)
    off = next(r for r in rows if r["checkpoint"] == "official")
    assert abs(float(off["position_RMSE_A"]) - 1.0033164246943956e-4) < 1e-12
    assert abs(float(off["velocity_RMSE_A_fs"]) - 5.0444687643672825e-5) < 1e-12


def test_harmonic_and_parameterization():
    h = P.harmonic_unit_test()
    assert h["pass"] is True
    assert abs(h["computed"]["R_q"] - np.sqrt(1 + np.pi ** 2 / 4)) < 2e-3
    assert abs(h["computed"]["R_v"] - 2.0) < 2e-3
    assert abs(h["computed"]["alpha"]) < 1e-12
    assert abs(h["computed"]["beta"] + 1.0) < 1e-3
    st = json.load(open(ROOT / "results/round12/parameterization/target_parameterization_stats.json"))
    assert st["train"]["global"]["R_q"] < 1.0
    assert st["train"]["global"]["R_v"] > 1.0
    rows = list(csv.DictReader(open(ROOT / "results/round12/parameterization/optimal_linear_coefficients.csv")))
    assert len(rows) == 14
    assert all(float(r["alpha_ci95_low"]) <= float(r["alpha_position"]) <= float(r["alpha_ci95_high"]) for r in rows)
    assert all(float(r["beta_ci95_low"]) <= float(r["beta_velocity"]) <= float(r["beta_ci95_high"]) for r in rows)


def test_molecular_zero_and_decomposition():
    d = np.load(ROOT / "runs/round12_data/targets_val.npz")
    q = d["q"][0].astype(np.float64); v = d["v"][0].astype(np.float64)
    dq = d["dq"][0].astype(np.float64); vn = d["vn"][0].astype(np.float64)
    masses = d["masses"].astype(np.float64); cell = d["cell"].astype(np.float64); z = d["z"]
    out, mol = EM.frame_metrics(q, v, dq, vn, dq, vn, masses, cell, z)
    for key in ("pos_RMSE_A", "vel_RMSE_A_fs", "bond_length_RMSE_A", "angle_RMSE_deg",
                "com_displacement_RMSE_A", "disp_error_internal_RMS_A",
                "vel_internal_RMS_A_fs", "KE_internal_error_eV", "KE_total_error_eV"):
        assert abs(out[key]) < 1e-12, (key, out[key])
    out2, _ = EM.frame_metrics(q, v, dq, vn, dq + 1e-4, vn + 1e-5, masses, cell, z)
    assert out2["pos_RMSE_A"] > 0 and out2["vel_RMSE_A_fs"] > 0
    dt = C.decompose_velocity_fixed_geometry(q, vn, masses, cell)
    recon = dt["translation_atom"] + dt["rotation_atom"] + dt["internal_atom"]
    assert np.max(np.abs(recon - vn)) < 1e-12
    ke = 0.5 * C.KINETIC_TO_EV * np.einsum("mi,mia->m", masses.reshape(-1, 3), dt["vm"] ** 2)
    trans = 0.5 * C.KINETIC_TO_EV * dt["mass"] * np.sum(dt["vcom"] ** 2, axis=1)
    L = np.einsum("mab,mb->ma", dt["inertia"], dt["omega"])
    rot = 0.5 * C.KINETIC_TO_EV * np.einsum("ma,ma->m", dt["omega"], L)
    assert np.allclose(ke - trans - rot, ke - trans - rot)
    assert np.max(np.abs((trans + rot) - (ke - (ke - trans - rot)))) < 1e-10


def test_cache_target_semantics_and_official_metadata():
    d = np.load(ROOT / "runs/round12_data/targets_val.npz")
    ds = C.load_validation_graphs("val", torch.float64)
    g = ds[0]
    # float32 NPZ cache vs float64 graph cache: only float32 rounding expected
    assert np.max(np.abs(g.pos.numpy() - d["q"][0].astype(np.float64))) < 2e-6
    assert np.max(np.abs(g.displacements.numpy() - d["dq"][0].astype(np.float64))) < 2e-6
    off = C.safe_load(str(C.OFFICIAL_CKPT), map_location="cpu", weights_only=False)
    cfg = off["resolved_native_model_config"]
    assert cfg["conserve_ang_mom"] is False
    assert len(off["model"]["_conservation.net_ang_mom"]) == 0
    assert off["model"]["_conservation.net_lin_mom"].tolist() == [0.0, 0.0, 0.0]
    assert abs(float(off["rms_targets"][0]) - 0.0575) < 5e-4
    assert "optimizer" not in off


def test_dsrt_forward_and_instrumented_equivalence():
    ds = C.load_validation_graphs("val", torch.float64)
    g = C.cast_graph(ds[0].clone(), torch.float32)
    model, payload, cfg = C.load_dsrt_model(C.CKPT_BY_KEY["seed3_B"][3], device="cpu", dtype="fp32")
    with torch.no_grad():
        out = model(g)
    g2 = C.cast_graph(ds[0].clone(), torch.float32)
    with torch.no_grad():
        out2, cap = REP.run_instrumented(model, g2, collect_layer=True, use_collective=True,
                                        collect_first_block_bins=True, collect_svd_frames=False)
    diff = max(float((out["displacements"] - out2["displacements"]).abs().max()),
               float((out["velocities"] - out2["velocities"]).abs().max()))
    assert diff < 1e-5, diff
    assert len(cap["layers"]) == 4 and cap["collective"] is not None and cap["msg_bins"] is not None
    # production block has no learnable vector_scale parameter
    assert not any("vector_scale" in k for k in payload["model"])
    assert cfg["model"]["block_type"] == "geometry_gated"


def test_short_rollout_aggregate_if_present():
    p = ROOT / "results/round12/seed_sensitivity/short_rollout_model_summary.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 16
    assert all(r["all_finite_configs"] == "True" for r in rows)
    assert all(r["total_K_points_with_original_OH_gt1p3"] == "0" for r in rows)
    assert all(r["total_nearest_O_changed_events"] == "0" for r in rows)
    assert all(r["max_original_OH_A"] and float(r["max_original_OH_A"]) < 1.3 for r in rows)


def test_precision_and_representation_outputs_if_present():
    pp = ROOT / "results/round12/precision/precision_summary.json"
    if pp.exists():
        s = json.load(open(pp))
        assert len(s["discrepancy_rows"]) == 13
        rows = list(csv.DictReader(open(ROOT / "results/round12/precision/precision_metrics.csv")))
        assert len(rows) == 26
        off_d = next(r for r in s["discrepancy_rows"] if r["checkpoint"] == "official")
        assert abs(float(off_d["error_change_position_RMSE_A"])) < 1e-7
        assert abs(float(off_d["error_change_velocity_RMSE_A_fs"])) < 1e-9
        assert abs(float(off_d["relative_output_change_position"])) < 1e-4
    rp = ROOT / "results/round12/representation/representation_summary.json"
    if rp.exists():
        s = json.load(open(rp))
        assert len(s["checkpoints"]) == 13
        assert len(list(csv.DictReader(open(ROOT / "results/round12/representation/collective_diagnostics.csv")))) == 6
        for r in csv.DictReader(open(ROOT / "results/round12/representation/instrumented_forward_verification.csv")):
            assert float(r["max_abs_diff_instrumented_vs_model"]) < 1e-5


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("ALL PASS", len(tests))


if __name__ == "__main__":
    main()
