"""Round-12 Step 0: freeze diagnostics config, checkpoint manifest and raw-target caches.

Zero training. Reads official Water extxyz snapshots and frozen checkpoint files;
computes SHA-256 hashes, selected epoch/step/config metadata, and writes compact
NumPy target caches under runs/round12_data/ (outside Git).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
DATA_DIR = ROOT / "runs/round12_data"
OUT_ROOT = ROOT / "results/round12"


def checkpoint_metadata():
    rows = []
    for key, seed, model, path, role in C.CKPTS:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if key == "official":
            payload = C.safe_load(str(path), map_location="cpu", weights_only=False)
            cfg = dict(payload["resolved_native_model_config"])
            epoch = payload.get("epoch")
            steps = None
            native_dtype = "fp64"
            n_params = int(sum(v.numel() for k, v in payload["model"].items()
                               if torch_is_float(v)))
            cols = dict(
                key=key, seed=seed, model=model, path=str(path),
                sha256=C.sha256_file(path), size_bytes=path.stat().st_size,
                role=role, native_dtype=native_dtype,
                selected_epoch=epoch, selected_optimizer_steps=steps,
                parameters=2258856, architecture="EfficientTrajCastModel",
                block_type="official_e3nn",
                collective_context="official", validation_selection="published pretrained checkpoint",
                training_lineage="published TrajCast Water checkpoint; no retraining",
                config_summary=json.dumps({
                    "num_chem_elements": cfg.get("num_chem_elements"),
                    "edge_cutoff": cfg.get("edge_cutoff"),
                    "num_edge_rbf": cfg.get("num_edge_rbf"),
                    "num_vel_rbf": cfg.get("num_vel_rbf"),
                    "vel_max": cfg.get("vel_max"),
                    "max_rotation_order": cfg.get("max_rotation_order"),
                    "num_hidden_channels": cfg.get("num_hidden_channels"),
                    "num_mp_layers": cfg.get("num_mp_layers"),
                    "conserve_ang_mom": cfg.get("conserve_ang_mom"),
                    "precision": cfg.get("precision"),
                }),
            )
            rows.append(cols)
            continue
        payload = C.safe_load(str(path), map_location="cpu", weights_only=False)
        cfg = payload["config"]
        mc = cfg["model"]
        md_path = path.parent / "metadata.json"
        if md_path.exists():
            n_params = int(json.load(open(md_path)).get("parameters", 0))
        else:
            n_params = sum(v.numel() for k, v in payload["model"].items()
                           if hasattr(v, "numel") and torch_is_float(v))
        rows.append(dict(
            key=key, seed=seed, model=model, path=str(path),
            sha256=C.sha256_file(path), size_bytes=path.stat().st_size,
            role=role, native_dtype=cfg.get("precision", "fp32"),
            selected_epoch=int(payload["epoch"]) + 1,
            selected_optimizer_steps=int(payload.get("optimizer_steps", -1)),
            parameters=n_params, architecture=cfg.get("architecture", "dsrt"),
            block_type=mc.get("block_type", "legacy"),
            collective_context=mc.get("collective_context", "off"),
            validation_selection=cfg.get("validation_selection"),
            training_lineage=cfg.get("status"),
            config_summary=json.dumps({k: mc.get(k) for k in (
                "scalar_channels", "vector_channels", "edge_channels", "radial_channels",
                "cutoff_angstrom", "horizon_fs", "proposal_layers", "refinement_layers",
                "velocity_scale", "block_type", "collective_context",
                "collective_scalar_channels", "collective_vector_channels") if k in mc}),
        ))
    return rows


def torch_is_float(v):
    try:
        import torch
        return torch.is_tensor(v) and v.is_floating_point()
    except Exception:
        return False


def write_config():
    cfg = {
        "round": "Round 12",
        "purpose": "Zero-training root-cause diagnosis of DSRT endpoint accuracy and seed sensitivity",
        "training_allowed": False,
        "training_updates": 0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "project_root": str(ROOT),
        "protocol": "round6-com-v1; Water 192 atoms, 5 fs horizon, 6 A cutoff",
        "splits": {"train": 5000, "val": 1250, "test": 1000},
        "units": {"position": "Angstrom", "velocity": "Angstrom/fs", "time": "fs",
                  "energy": "eV", "mass": "amu", "angle": "degree"},
        "checkpoints": [
            {"key": k, "seed": s, "model": m, "path": str(p), "role": r}
            for k, s, m, p, r in C.CKPTS
        ],
        "diagnostic_inputs": {
            "endpoint_test_indices": "all 1000",
            "endpoint_val_indices": "all 1250",
            "train_target_stats_indices": "all 5000",
            "val_target_stats_indices": "all 1250",
            "representation_val_indices": list(range(128)),
            "representation_batch_size": 8,
            "precision_full_val_indices": "all 1250 for official and seed1_B/seed2_B/seed3_B; first 256 for remaining DSRT checkpoints",
            "precision_subset_val_indices": list(range(256)),
            "molecular_val_indices": "all 1250",
            "short_rollout_frames": [0, 50, 100, 150, 200, 250, 300, 350,
                                     400, 450, 500, 550, 600, 650, 700, 750],
            "short_rollout_K_steps": [0, 1, 2, 4, 8, 16, 32, 64, 128],
            "short_rollout_primary_ensemble": "nve_no_thermostat_momentum_linear_every_1_angular_every_100",
            "short_rollout_nvt_control_models": ["seed1_B", "seed2_B", "seed3_B"],
            "short_rollout_nvt_tdamp_fs": 50.0,
            "short_rollout_timestep_fs": 5.0,
            "long_trajectory_models": ["seed1_B", "seed2_B", "seed3_B", "official"],
            "long_trajectory_initial_state": "VAL frame 0",
            "long_trajectory_stride_frames": 20,
            "long_trajectory_dt_ps": 0.1,
            "long_trajectory_max_ps": 500.0,
        },
        "precision": {
            "tf32": False, "amp": False, "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "official_native": "fp64", "dsrt_native": "fp32",
            "cross_precision_pairs": ["official_fp64_native", "official_fp32",
                                      "dsrt_fp32_native", "dsrt_fp64"],
        },
        "statistical_rules": {
            "independent_training_seeds": 3,
            "independent_molecular_configurations": 1250,
            "molecules_per_configuration": 64,
            "temporal_blocks_not_independent_replicates": True,
            "bootstrap_unit": "independent molecular configuration (VAL frame)",
            "bootstrap_replicates": 200,
            "notes": "Molecules within one frame share the configuration; no significance claims from temporal windows; all seeds/checkpoints retained; no result-driven exclusion.",
        },
        "parameterization": {
            "horizon_fs": 5.0,
            "train_fit_split": "TRAIN only (5000 frames)",
            "validation_eval_split": "VAL (1250 frames)",
            "modes": ["species", "molecular_translation", "molecular_rotation",
                      "molecular_internal", "OH_bond", "HOH_bending", "directional_parallel", "directional_perp"],
            "bootstrap_replicates": 200,
            "frozen_geometry_for_projection": "initial reference geometry (no future labels for deployable features)",
        },
        "seed_sensitivity": {
            "intermediate_epochs": [20, 40, 60, 80],
            "intermediate_models": ["seed1_B", "seed2_B", "seed3_B"],
            "base_intermediate_epochs": [20, 40, 60, 80],
            "note": "checkpoint stages are not independent training replicates",
        },
    }
    path = ROOT / "configs/round12_diagnostics.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path


def prepare_raw_targets():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {}
    split_paths = {"train": C.DATASET_DIR / "train.extxyz",
                   "val": C.DATASET_DIR / "val.extxyz",
                   "test": C.DATASET_DIR.parent / "water_test.extxyz"}
    for split in ["train", "val", "test"]:
        t0 = time.time()
        q, v, dq, vn, z, cell, n = C.read_raw_extxyz_frames(split_paths[split])
        np.savez_compressed(
            DATA_DIR / f"targets_{split}.npz",
            q=q.astype(np.float32), v=v.astype(np.float32),
            dq=dq.astype(np.float32), vn=vn.astype(np.float32),
            z=z, cell=cell.astype(np.float64), molecule_ids=C.water_molecule_ids(len(z)),
            masses=np.where(z == 8, 15.999, 1.008).astype(np.float64),
            frame_index=np.arange(len(q), dtype=np.int32))
        summaries[split] = {
            "frames": int(n), "atoms": int(len(z)),
            "H_atoms": int((z == 1).sum()), "O_atoms": int((z == 8).sum()),
            "elapsed_s": time.time() - t0,
            "shape_q": list(q.shape), "shape_v": list(v.shape),
            "rms_dq": float(np.sqrt(np.mean(dq.astype(np.float64) ** 2))),
            "rms_vn": float(np.sqrt(np.mean(vn.astype(np.float64) ** 2))),
            "rms_v": float(np.sqrt(np.mean(v.astype(np.float64) ** 2))),
        }
    return summaries


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ["precision", "representation", "molecular_errors", "parameterization",
                "seed_sensitivity", "trajectory_consistency", "plots"]:
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)
    cfg_path = write_config()
    rows = checkpoint_metadata()
    fields = list(rows[0].keys())
    with open(OUT_ROOT / "checkpoint_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    C.write_json(OUT_ROOT / "checkpoint_manifest.json", rows)
    # Intermediate checkpoint existence/hashes (metadata only; no training)
    inter = []
    for key, folder in {**C.B_INTERMEDIATE, **C.BASE_INTERMEDIATE}.items():
        row = C.CKPT_BY_KEY[key]
        for epoch in [20, 40, 60, 80]:
            p = folder / f"epoch_{epoch:04d}.pt"
            if p.exists():
                payload = C.safe_load(str(p), map_location="cpu", weights_only=False)
                inter.append({
                    "key": key, "seed": row[1], "model": row[2], "epoch_file": epoch,
                    "path": str(p), "sha256": C.sha256_file(p),
                    "size_bytes": p.stat().st_size,
                    "recorded_epoch": int(payload.get("epoch", -1)) + 1,
                    "optimizer_steps": int(payload.get("optimizer_steps", -1)),
                })
    with open(OUT_ROOT / "intermediate_checkpoint_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inter[0].keys()))
        w.writeheader(); w.writerows(inter)
    data_summary = prepare_raw_targets()
    C.write_json(DATA_DIR / "raw_targets_summary.json", data_summary)
    print("config", cfg_path)
    print("checkpoints", len(rows), "intermediate", len(inter))
    print(json.dumps(data_summary, indent=1))


if __name__ == "__main__":
    import torch  # noqa: E402
    main()
