"""Round-14 shared paths, dtype-preserving data utilities, and provenance helpers.

New files only: configs/round14.json, code/round14_*, code/test_round14_preflight.py,
runs/round14_*, results/round14/.  All Round-11/12/13 artifacts are read-only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

# e3nn constants and official checkpoints use pickle objects (torch>=2.6
# defaults weights_only=True); install the compatibility shim before e3nn
# or trajcast is imported anywhere.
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
OUT = ROOT / "results/round14"
RUNS = ROOT / "runs"
CONFIG_PATH = ROOT / "configs/round14.json"

for _p in (str(CODE), str(H1H2), str(UPSTREAM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARM_ORDER = ["R14-FP64", "R14-L2"]
SEED_NAME = "seed1"
SEED = 20261204
TOTAL_SCHEDULER_STEPS = 100000
STOP_STEP = 60000
EVAL_EVERY = 2500
SNAPSHOT_STEPS = [25000, 40000, 60000]
PROPOSAL_WEIGHT = 0.02
GRAD_CLIP = 10.0
BATCH_SIZE = 8
LEARNING_RATE = 3.0e-4

L2_EXTRA_KEYS = [
    "l2_channels",
    "l2_coupling_channels",
    "l2_message_channels",
    "l2_geometry_channels",
    "l2_gate_hidden",
    "l2_edge_hidden",
    "l2_lmax",
    "l2_irreps",
]


def read_json(path):
    return json.loads(Path(path).read_text())


def json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=json_default) + "\n")
    tmp.replace(path)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def state_dict_sha256(state_dict):
    """Deterministic digest of model state: names, dtypes, shapes, raw bytes."""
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


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_config(path=CONFIG_PATH):
    cfg = read_json(path)
    # sanity checks on frozen protocol constants
    assert cfg["seed"] == SEED
    assert cfg["training"]["optimizer_steps_per_arm"] == STOP_STEP
    assert cfg["training"]["total_scheduler_steps"] == TOTAL_SCHEDULER_STEPS
    assert cfg["training"]["eval_every_steps"] == EVAL_EVERY
    assert [int(x) for x in cfg["training"]["snapshot_steps"]] == SNAPSHOT_STEPS
    return cfg


def arm_paths(arm, cfg=None):
    cfg = cfg or load_config()
    spec = cfg["arms"][arm]
    run_dir = ROOT / spec["run_dir"]
    return {
        "arm": arm,
        "run_id": spec["run_id"],
        "run_dir": run_dir,
        "checkpoints": run_dir / "checkpoints",
        "last": run_dir / "last.pt",
        "best": run_dir / "best.pt",
        "final": run_dir / "checkpoints/step_060000.pt",
        "metadata": run_dir / "metadata.json",
        "config": run_dir / "config.json",
        "curve": run_dir / "training_curve.jsonl",
        "complete": run_dir / "training_complete.json",
    }


def scheduler_multiplier(step, sched, peak_lr):
    warmup = int(sched["warmup_steps"])
    total = int(sched["total_scheduler_steps"])
    initial = float(sched["initial_lr"])
    minimum = float(sched["minimum_lr"])
    if step <= warmup:
        return (initial + (peak_lr - initial) * step / warmup) / peak_lr
    progress = min(1.0, (step - warmup) / (total - warmup))
    return (minimum + 0.5 * (peak_lr - minimum) * (1.0 + math.cos(math.pi * progress))) / peak_lr


def expected_lr(step, cfg):
    sched = cfg["training"]["scheduler"]
    return float(cfg["training"]["learning_rate"]) * scheduler_multiplier(
        int(step), sched, float(cfg["training"]["learning_rate"]))


# ---------------------------------------------------------------------------
# Data loading with explicit, preserved dtype
# ---------------------------------------------------------------------------
def float_dtypes_in_dict(d):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = str(v.dtype)
    return out


def load_graphs(cache, split, target_dtype, cfg=None):
    """Load official P:64 water split preserving or explicitly casting dtype.

    AtomicGraphDataset's processed P:64 files are read under float64 default
    dtype.  R14-FP64 preserves the float64 tensors (no .float() call).
    All other arms/casts convert the *same* loaded graphs elementwise to
    float32, reproducing the exact production Round-13 read_graphs path.
    """
    from trajcast.data.dataset import AtomicGraphDataset

    if target_dtype not in (torch.float32, torch.float64):
        raise ValueError(target_dtype)
    counts = (cfg or {}).get("dataset", {}).get("split_counts", {
        "train": 5000, "val": 1250, "test": 1000})
    mapper = (cfg or {}).get("dataset", {}).get("atom_type_mapper", {"1": 0, "8": 1})
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ds = AtomicGraphDataset(
            root=str(cache), name=f"water_{split}", cutoff_radius=6.0,
            files=[], atom_type_mapper=mapper)
        graphs = [ds[i].clone() for i in range(len(ds))]
    finally:
        torch.set_default_dtype(old)
    if len(graphs) != int(counts[split]):
        raise ValueError(f"Incomplete formal {split} dataset: {len(graphs)} != {counts[split]}")
    if target_dtype == torch.float32:
        graphs = [
            g.apply(lambda x: x.float() if x.is_floating_point() else x)
            for g in graphs
        ]
    return graphs


def graph_dtype_summary(graphs):
    summary = {}
    for g in graphs[:2]:
        for k, v in g.to_dict().items():
            if torch.is_tensor(v):
                summary.setdefault(k, set()).add(str(v.dtype))
    return {k: sorted(v) for k, v in summary.items()}


def batch_signature(batch, cast_floating_to=None):
    """Canonical input signature (pos/velocities/displacements/update_velocities)."""
    h = hashlib.sha256()
    for name in ("pos", "velocities", "displacements", "update_velocities"):
        t = getattr(batch, name, None)
        if t is None:
            continue
        t = t.detach().cpu()
        if cast_floating_to is not None and t.is_floating_point():
            t = t.to(cast_floating_to)
        t = t.contiguous()
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def dtype_signature(batch):
    return {
        k: str(v.dtype)
        for k, v in batch.to_dict().items()
        if torch.is_tensor(v)
    }


# ---------------------------------------------------------------------------
# Model construction / checkpoint loading
# ---------------------------------------------------------------------------
def build_model(arm, cfg, rms_targets, alpha=1.0, beta=1.0):
    """Construct arm model from config under correct native dtype."""
    from round13_model import BaselineRelationalTransition
    from round14_model import L2RelationalTransition

    if arm == "R14-FP64":
        dtype = torch.float64
        model_cfg = cfg["model_p0"]
    elif arm == "R14-L2":
        dtype = torch.float32
        model_cfg = cfg["model_l2"]
    else:
        raise ValueError(f"unsupported new arm {arm}")
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        if arm == "R14-FP64":
            model = BaselineRelationalTransition(
                model_cfg, rms_targets=tuple(float(x) for x in rms_targets),
                alpha=float(alpha), beta=float(beta))
        else:
            model = L2RelationalTransition(
                model_cfg, rms_targets=tuple(float(x) for x in rms_targets),
                alpha=float(alpha), beta=float(beta))
        model = model.to(dtype=dtype)
    finally:
        torch.set_default_dtype(old)
    return model


def model_dtype_audit(model):
    """All floating parameters/buffers and their dtypes."""
    params = {n: str(p.dtype) for n, p in model.named_parameters()}
    buffers = {n: str(b.dtype) for n, b in model.named_buffers()}
    floating_params = {n: d for n, d in params.items() if d in ("torch.float32", "torch.float64", "torch.float16", "torch.bfloat16")}
    floating_buffers = {n: d for n, d in buffers.items() if d in ("torch.float32", "torch.float64", "torch.float16", "torch.bfloat16")}
    return {
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "parameter_dtypes": sorted(set(floating_params.values())),
        "buffer_dtypes": sorted(set(floating_buffers.values())),
        "all_parameters_same_dtype": len(set(floating_params.values())) == 1,
        "all_buffers_same_dtype": len(set(floating_buffers.values())) == 1,
        "n_nonfloating_parameters": len(params) - len(floating_params),
        "n_nonfloating_buffers": len(buffers) - len(floating_buffers),
        "floating_buffer_names": sorted(floating_buffers),
    }


def load_run_checkpoint(path, arm, device, control_dtype=None):
    """Load a Round-14 or control checkpoint into its exact native arm model.

    R14-FP64 loads float64 state *without* `.float()`.  R14-L2 / P0 controls
    are float32; all floating state is explicitly float32 before load.
    Returns (model, payload, run_cfg, alpha, beta, load_audit).
    """
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    run_cfg = payload["config"]
    b = payload.get("baseline", {})
    if "alpha" in b:
        alpha, beta = float(b["alpha"]), float(b["beta"])
    else:
        alpha = float(run_cfg.get("baseline", {}).get("alpha", 1.0))
        beta = float(run_cfg.get("baseline", {}).get("beta", 1.0))
    rms = tuple(float(x) for x in run_cfg["normalization"]["rms_targets"])
    model_cfg = run_cfg["model"]

    old = torch.get_default_dtype()
    if arm == "R14-FP64":
        torch.set_default_dtype(torch.float64)
        try:
            from round13_model import BaselineRelationalTransition
            model = BaselineRelationalTransition(
                model_cfg, rms_targets=rms, alpha=alpha, beta=beta)
            model = model.to(dtype=torch.float64)
            state = payload["model"]
            bad = [k for k, v in state.items()
                   if torch.is_tensor(v) and v.is_floating_point()
                   and v.dtype != torch.float64]
            if bad:
                raise TypeError(f"FP64 checkpoint has non-float64 state: {bad[:5]}")
            model.load_state_dict(state, strict=True)
        finally:
            torch.set_default_dtype(old)
    elif arm == "R14-L2":
        torch.set_default_dtype(torch.float32)
        try:
            from round14_model import L2RelationalTransition
            model = L2RelationalTransition(
                model_cfg, rms_targets=rms, alpha=alpha, beta=beta)
            model = model.to(dtype=torch.float32)
            state = {
                k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v.clone())
                for k, v in payload["model"].items()
            }
            model.load_state_dict(state, strict=True)
        finally:
            torch.set_default_dtype(old)
    else:
        # Control P0_seed1: existing production P0 FP32 checkpoints.
        torch.set_default_dtype(torch.float32)
        try:
            from round13_model import BaselineRelationalTransition
            model = BaselineRelationalTransition(
                model_cfg, rms_targets=rms, alpha=alpha, beta=beta)
            model = model.to(dtype=torch.float32)
            state = {
                k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v.clone())
                for k, v in payload["model"].items()
            }
            model.load_state_dict(state, strict=True)
        finally:
            torch.set_default_dtype(old)
    model = model.to(device=device, dtype=next(
        p for p in model.parameters() if p.is_floating_point()).dtype).eval()
    audit = {
        "checkpoint": str(path),
        "arm": arm,
        "alpha": alpha,
        "beta": beta,
        "optimizer_steps": int(payload.get("optimizer_steps", -1)),
        "scheduler_last_epoch": int(payload.get("scheduler", {}).get("last_epoch", -1)),
        "model_dtype": str(next(p for p in model.parameters() if p.is_floating_point()).dtype),
    }
    return model, payload, run_cfg, alpha, beta, audit


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def cast_optimizer_step_dtype(optimizer, dtype):
    """Keep AdamW's scalar step counter in the arm's native float dtype.

    PyTorch initializes the scalar `step` tensor as CPU float32 even for
    float64 parameters.  Casting it preserves the exact integer count while
    making every floating optimizer state tensor native to the arm precision.
    """
    for state in optimizer.state.values():
        if "step" in state and torch.is_tensor(state["step"]):
            state["step"] = state["step"].to(dtype=dtype)


def state_dict_shapes(state):
    return {k: list(v.shape) for k, v in state.items() if torch.is_tensor(v)}


def dump_run_config(arm, cfg):
    spec = cfg["arms"][arm]
    return {
        "round": 14,
        "arm": arm,
        "run_id": spec["run_id"],
        "seed_name": SEED_NAME,
        "seed": SEED,
        "precision": spec["precision"],
        "precision_mode": spec["precision_mode"],
        "dataset": cfg["dataset"],
        "model": cfg["model_p0"] if arm == "R14-FP64" else cfg["model_l2"],
        "normalization": cfg["normalization"],
        "baseline": {"alpha": 1.0, "beta": 1.0},
        "training": cfg["training"],
        "proposal_weight": PROPOSAL_WEIGHT,
        "loss_mode": "mass_weighted",
        "selection_mode": "unweighted_endpoint_final_loss_VAL1250",
    }
