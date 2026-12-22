"""Round-13 Stage-1 common paths/constants/utilities.

Single-variable controlled experiment: output baseline (alpha, beta) only.
All new files live under results/round13, configs/round13_*, runs/round13_*.
Existing Round-11/12 files are read-only references and are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

# torch>=2.6 defaults weights_only=True; e3nn constants need pickle/slice (same
# compatibility shim as read-only round12_common, applied before trajcast import).
torch.serialization.add_safe_globals([slice])
_ORIG_TORCH_LOAD = torch.load


def _safe_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*args, **kwargs)


torch.load = _safe_torch_load

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
H1H2 = Path("/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
REPO = Path("/data2/wyd/research/foundation_mlip_adaptation")
UPSTREAM = Path("/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
CACHE = ROOT / "cache_6p0"
OUT = ROOT / "results/round13"
RUNS = ROOT / "runs"
CONFIG = ROOT / "configs/round13_stage1.json"

for _p in (str(CODE), str(H1H2), str(UPSTREAM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEEDS = {"seed1": 20261204, "seed2": 20261214}
VARIANTS = {
    "P0": {"alpha": 1.0, "beta": 1.0, "label": "current ballistic (alpha=1, beta=1)"},
    "P1": {"alpha": 0.0, "beta": 0.0, "label": "direct COM-relative endpoint (alpha=0, beta=0)"},
    "P2": {"alpha": 1.0, "beta": 0.0, "label": "position ballistic + velocity COM-relative (alpha=1, beta=0)"},
    "P3": {"alpha": None, "beta": None, "label": "TRAIN-only COM-relative optimal scalar linear baseline"},
}
VARIANT_ORDER = ["P0", "P1", "P2", "P3"]
SEED_ORDER = ["seed1", "seed2"]
RUN_IDS = [f"{v}_{s}" for v in VARIANT_ORDER for s in SEED_ORDER]

FROZEN_NORMALIZATION = {
    "rms_targets": [0.05754248797893524, 0.013043714687228203],
    "mass_weighted_rms_targets": [0.07221529632806778, 0.015784917399287224],
    "source": "existing production DSRT TRAIN-5000 statistics (identical across all variants and seeds)",
}

MODEL_CONFIG = {
    "scalar_channels": 192,
    "vector_channels": 48,
    "edge_channels": 96,
    "radial_channels": 16,
    "cutoff_angstrom": 6.0,
    "horizon_fs": 5.0,
    "proposal_layers": 2,
    "refinement_layers": 2,
    "velocity_scale": 0.01,
    "block_type": "geometry_gated",
    "collective_context": "spectral_future",
}

DATASET_CONFIG = {
    "cache": str(CACHE),
    "dataset_name": "water",
    "atom_type_mapper": {"1": 0, "8": 1},
    "split_counts": {"train": 5000, "val": 1250, "test": 1000},
}

TRAIN_SETTINGS = {
    "batch_size": 8,
    "precision": "fp32",
    "learning_rate": 3.0e-4,
    "optimizer": {"name": "AdamW", "lr": 3.0e-4, "weight_decay": 0.0, "amsgrad": True},
    "scheduler": {
        "type": "warmup_cosine",
        "initial_lr": 1.0e-5,
        "peak_lr": 3.0e-4,
        "warmup_steps": 2500,
        "minimum_lr": 1.0e-5,
        "total_scheduler_steps": 100000,
    },
    "gradient_clip": 10.0,
    "proposal_weight": 0.02,
    "loss_mode": "mass_weighted",
    "selection_mode": "endpoint_unweighted_final_loss",
    "stage1_optimizer_steps": 25000,
    "eval_every_steps": 2500,
    "epoch20_step": 12500,
    "steps_per_epoch": 625,
    "max_epochs_stage1": 40,
    "tf32_allowed": False,
    "amp_allowed": False,
}


def json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=json_default) + "\n")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def sha256_file(path: Path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes):
    return hashlib.sha256(data).hexdigest()


def state_dict_sha256(state_dict):
    """Deterministic digest of model state (tensor names/dtypes/shapes/bytes)."""
    h = hashlib.sha256()
    for key in sorted(state_dict):
        val = state_dict[key]
        h.update(key.encode())
        if torch.is_tensor(val):
            t = val.detach().cpu().contiguous()
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        else:
            h.update(repr(val).encode())
    return h.hexdigest()


def batch_signature(batch):
    """Stable digest of first training batch inputs (pos, velocities, displacements)."""
    h = hashlib.sha256()
    for name in ("pos", "velocities", "displacements", "update_velocities"):
        t = getattr(batch, name, None)
        if t is None:
            continue
        t = t.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run_dir(run_id: str) -> Path:
    return RUNS / f"round13_{run_id}"


def load_p3_coefficients():
    p = OUT / "p3_coefficients.json"
    if not p.exists():
        raise FileNotFoundError(p)
    d = read_json(p)
    return float(d["alpha_com_optimal"]), float(d["beta_com_optimal"]), d


def variant_alpha_beta(variant: str):
    if variant in ("P0", "P1", "P2"):
        d = VARIANTS[variant]
        return float(d["alpha"]), float(d["beta"])
    if variant == "P3":
        a, b, _ = load_p3_coefficients()
        return a, b
    raise ValueError(variant)


def make_dummy_rng_info():
    return {
        "torch": torch.get_rng_state().tolist()[:4],
        "cuda_available": torch.cuda.is_available(),
    }
