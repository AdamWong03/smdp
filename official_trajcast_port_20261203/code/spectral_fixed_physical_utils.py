"""Utilities for the training-cell-fixed spectral operator candidate.

The physical cutoff, K_train and units are read from an explicit configuration
file (``configs/spectral_fixed_physical.json``); they are never chosen from a
target/supercell.  All learned parameters are the frozen original B/C weights.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs/spectral_fixed_physical.json"


def load_spectral_spec(system: str, config_path: Path = DEFAULT_CONFIG) -> dict:
    if system not in {"water", "quartz"}:
        raise ValueError(f"unknown system: {system}")
    cfg = json.loads(Path(config_path).read_text())
    if cfg.get("name") != "spectral_fixed_physical":
        raise ValueError("unexpected spectral candidate config name")
    spec = cfg[system]
    for key in ("training_cell_A", "physical_cutoff_Ainv",
                "training_mode_count_K_train", "reconstruction_normalization"):
        if key not in spec or spec[key] is None:
            raise ValueError(f"missing explicit field {key} for {system}")
    if spec["training_mode_count_K_train"] != spec["reconstruction_normalization"]:
        raise ValueError("K_train and reconstruction normalization must match")
    return spec


def fixed_physical_model_config(original_model_config: dict, system: str,
                                phase: str = "future",
                                config_path: Path = DEFAULT_CONFIG) -> dict:
    """Return a copy of a frozen model config with fixed-physical fields."""
    if phase not in {"future", "current"}:
        raise ValueError("phase must be future or current")
    spec = load_spectral_spec(system, config_path)
    cfg = copy.deepcopy(original_model_config)
    if cfg.get("collective_context") == "off":
        raise ValueError("candidate fixed-physical requires an original "
                         "checkpoint with spectral collective module")
    cfg["collective_context"] = ("spectral_current" if phase == "current"
                                 else "spectral_future")
    cfg["spectral_operator"] = "spectral_fixed_physical"
    cfg["spectral_physical_cutoff_Ainv"] = spec["physical_cutoff_Ainv"]
    cfg["spectral_normalization_mode_count"] = spec["training_mode_count_K_train"]
    cfg["spectral_training_cell_A"] = spec["training_cell_A"]
    cfg["spectral_units"] = "A^-1"
    return cfg


def load_model_from_checkpoint(checkpoint_path: Path, system: str,
                               fixed_physical: bool = False,
                               phase: str = "future",
                               config_path: Path = DEFAULT_CONFIG,
                               map_location="cpu"):
    """Build a frozen RelationalTransition from a checkpoint.

    If ``fixed_physical`` is False this is exactly the original checkpoint
    config/weights path.  If True, only the operator configuration is changed;
    all learned weights are loaded strictly from the same checkpoint.
    """
    import sys
    sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
    from relational_transition import RelationalTransition

    payload = torch.load(checkpoint_path, map_location=map_location,
                         weights_only=False)
    cfg = payload["config"]["model"]
    if fixed_physical:
        cfg = fixed_physical_model_config(cfg, system, phase=phase,
                                          config_path=config_path)
    model = RelationalTransition(
        cfg, rms_targets=payload["config"]["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"], strict=True)
    return model, payload
