"""Round-12 Task A helper: machine-check implementation facts and provenance.

Reads production code files, upstream files, checkpoint configs and raw/cache
consistency; writes results/round12/code_audit.json.  No training or weight
modification.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
OUT = ROOT / "results/round12"


def main():
    files = {
        "production_h1h2_relational_transition": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/relational_transition.py",
        "production_h1h2_spectral_collective": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/spectral_collective.py",
        "production_h1h2_dsrt_primitives": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/dsrt_primitives.py",
        "production_h1h2_train_relational": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/train_relational.py",
        "production_h1h2_motion_loss": "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2/motion_loss.py",
        "exp_spectral_collective": str(C.ROOT / "code/spectral_collective.py"),
        "exp_round12_common": str(C.ROOT / "code/round12_common.py"),
        "exp_run_dsrt_rollout": str(C.ROOT / "code/run_dsrt_rollout.py"),
        "exp_run_official_rollout": str(C.ROOT / "code/run_official_rollout.py"),
        "exp_dsrt_forecast_adapter": str(C.ROOT / "code/dsrt_forecast_adapter.py"),
        "upstream_models": str(C.UPSTREAM / "trajcast/model/models.py"),
        "upstream_forecast": str(C.UPSTREAM / "trajcast/model/forecast.py"),
        "upstream_normalization": str(C.UPSTREAM / "trajcast/nn/_normalization.py"),
        "upstream_modules": str(C.UPSTREAM / "trajcast/nn/modules.py"),
        "upstream_message_passing": str(C.UPSTREAM / "trajcast/nn/_message_passing.py"),
        "upstream_encoding": str(C.UPSTREAM / "trajcast/nn/_encoding.py"),
        "upstream_thermostat": str(C.UPSTREAM / "trajcast/model/forecast_tools/_thermostat.py"),
        "upstream_momentum": str(C.UPSTREAM / "trajcast/model/forecast_tools/_momentum.py"),
        "upstream_training": str(C.UPSTREAM / "trajcast/model/training.py"),
        "upstream_losses": str(C.UPSTREAM / "trajcast/model/losses.py"),
        "exp_old_code_snapshot_spectral": str(C.ROOT / "code_snapshot/spectral_collective.py"),
        "snapshot_repo_core_spectral": "/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127/official_trajcast_port_20261203/code_snapshot/spectral_collective.py",
        "snapshot_repo_core_relational": "/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127/official_trajcast_port_20261203/code_snapshot/relational_transition.py",
    }
    hashes = {}
    for name, path in files.items():
        p = Path(path)
        if p.exists():
            st = p.stat()
            hashes[name] = {"path": str(p), "sha256": C.sha256_file(p),
                            "size_bytes": st.st_size, "mtime": st.st_mtime}
        else:
            hashes[name] = {"path": str(p), "exists": False}
    # Official checkpoint facts
    off = C.safe_load(str(C.OFFICIAL_CKPT), map_location="cpu", weights_only=False)
    oc = off["resolved_native_model_config"]
    # DSRT production configs / state keys
    dsrt = {}
    for key, seed, model, path, role in C.CKPTS:
        if key == "official":
            continue
        pl = C.safe_load(str(path), map_location="cpu", weights_only=False)
        mc = pl["config"]["model"]
        dsrt[key] = {
            "path": str(path), "sha256": C.sha256_file(path),
            "epoch_zero_based": int(pl["epoch"]),
            "selected_epoch": int(pl["epoch"]) + 1,
            "selected_optimizer_steps": int(pl.get("optimizer_steps", -1)),
            "config_model": mc,
            "config_normalization": pl["config"].get("normalization"),
            "config_loss": pl["config"].get("loss"),
            "config_selection": pl["config"].get("selection"),
            "config_validation_selection": pl["config"].get("validation_selection"),
            "config_batch_size": pl["config"].get("batch_size"),
            "config_learning_rate": pl["config"].get("learning_rate"),
            "config_precision": pl["config"].get("precision"),
            "state_num_float_tensors": sum(1 for v in pl["model"].values() if torch.is_tensor(v) and v.is_floating_point()),
            "state_float_numel_including_buffers": int(sum(v.numel() for v in pl["model"].values() if torch.is_tensor(v) and v.is_floating_point())),
        }
    # Production spectral module vs experiment copy vs old snapshot
    version_checks = {}
    for a, b in [("production_h1h2_spectral_collective", "exp_spectral_collective"),
                 ("production_h1h2_spectral_collective", "snapshot_repo_core_spectral"),
                 ("production_h1h2_spectral_collective", "exp_old_code_snapshot_spectral"),
                 ("production_h1h2_relational_transition", "snapshot_repo_core_relational")]:
        ha = hashes.get(a, {}).get("sha256"); hb = hashes.get(b, {}).get("sha256")
        version_checks[f"{a}__vs__{b}"] = {"same": bool(ha and ha == hb), "a": ha, "b": hb}
    # Raw cache consistency on VAL frame 0: cache fields equal raw extxyz fields
    d = np.load(ROOT / "runs/round12_data/targets_val.npz")
    ds = C.load_validation_graphs("val", torch.float64)
    g = ds[0]
    cache_checks = {
        "frame0_pos_max_abs_diff": float(np.max(np.abs(g.pos.numpy() - d["q"][0].astype(np.float64)))),
        "frame0_vel_max_abs_diff": float(np.max(np.abs(g.velocities.numpy() - d["v"][0].astype(np.float64)))),
        "frame0_disp_max_abs_diff": float(np.max(np.abs(g.displacements.numpy() - d["dq"][0].astype(np.float64)))),
        "frame0_update_vel_max_abs_diff": float(np.max(np.abs(g.update_velocities.numpy() - d["vn"][0].astype(np.float64)))),
        "frame0_pos_rms_A": float(np.sqrt(np.mean(g.pos.numpy() ** 2))),
        "frame0_disp_rms_A": float(np.sqrt(np.mean(g.displacements.numpy() ** 2))),
        "frame0_vel_rms_A_fs": float(np.sqrt(np.mean(g.velocities.numpy() ** 2))),
        "frame0_update_vel_rms_A_fs": float(np.sqrt(np.mean(g.update_velocities.numpy() ** 2))),
        "edge_index_shape": list(g.edge_index.shape),
        "num_edges": int(g.edge_index.shape[1]),
        "num_atoms": int(g.pos.shape[0]),
        "avg_neighbors": float(g.edge_index.shape[1] / g.pos.shape[0]),
    }
    out = {
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "file_hashes": hashes,
        "version_checks": version_checks,
        "official_checkpoint": {
            "path": str(C.OFFICIAL_CKPT), "sha256": C.sha256_file(C.OFFICIAL_CKPT),
            "note": off.get("note"), "epoch": off.get("epoch"),
            "config": off.get("config"),
            "resolved_native_model_config": oc,
            "rms_targets": [float(x) for x in off["rms_targets"]],
            "mean_targets": None if off.get("mean_targets") is None else [float(x) for x in off["mean_targets"]],
            "avg_num_neighbors": float(off["model"]["avg_num_neighbors"]),
            "conservation": {k: (v.tolist() if hasattr(v, "tolist") and v.numel() < 10 else list(v.shape))
                             for k, v in off["model"].items() if "conservation" in k},
            "state_has_optimizer_or_scheduler": False,
            "state_float_numel_including_buffers": int(sum(v.numel() for v in off["model"].values() if torch.is_tensor(v) and v.is_floating_point())),
        },
        "dsrt_checkpoints": dsrt,
        "cache_vs_raw_val_frame0": cache_checks,
        "source_scope_note": "Official training hyperparameters/optimizer/scheduler/data augmentation are absent from the published checkpoint payload (only model state + architecture + rms targets + provenance note) and are not inferred from README; marked unknown in report. Pinned repository contains inference/model/training classes but no pretrained-run training config.",
    }
    C.write_json(OUT / "code_audit.json", out)
    print(json.dumps({"version_checks": version_checks, "cache_checks": cache_checks}, indent=1))
    print("official conservation", out["official_checkpoint"]["conservation"])


if __name__ == "__main__":
    main()
