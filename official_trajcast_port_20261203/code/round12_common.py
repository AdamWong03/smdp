"""Shared Round-12 zero-training diagnostic utilities.

All model loading/evaluation here is inference-only (`torch.no_grad` /
`inference_mode`); this module never constructs an optimizer or calls backward
for training.  Raw data are read from the official Water dataset; model inputs
are constructed from the frozen cache with exact dtype handling.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
REPO = Path("/data2/wyd/research/foundation_mlip_adaptation")
UPSTREAM = Path("/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
H1H2 = REPO / "code/h1h2"
OFFICIAL_CKPT = REPO / "reference/trajcast_published_water/published_checkpoint.pt"
DATASET_DIR = REPO / "reference/trajcast_published_water/dataset/water"
CACHE = ROOT / "cache_6p0"
KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427
HBAR_FS_EV = 0.6582119569

# torch>=2.6 defaults weights_only=True; e3nn constants need pickle/slice.
torch.serialization.add_safe_globals([slice])
_ORIG_TORCH_LOAD = torch.load


def safe_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*args, **kwargs)


torch.load = safe_load

sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(H1H2))

# ---------------------------------------------------------------------------
# Checkpoint registry
# ---------------------------------------------------------------------------
CKPTS = [
    # key, seed, model, path, role
    ("official", "official", "Official", OFFICIAL_CKPT,
     "published TrajCast Water checkpoint (FP64 native)"),
    ("seed1_base", "seed1_20261204", "base", ROOT / "runs/dsrt_official_water_5fs_6A_mass/best.pt",
     "seed1 250k base fresh"),
    ("seed1_A", "seed1_20261204", "A", ROOT / "runs/dsrt_c_v2_water_A_50k/best.pt", "seed1 A 50k"),
    ("seed1_B", "seed1_20261204", "B", ROOT / "runs/dsrt_c_v2_water_B_50k/best.pt", "seed1 B 50k"),
    ("seed1_C", "seed1_20261204", "C", ROOT / "runs/dsrt_c_v2_water_C_50k/best.pt", "seed1 C 50k"),
    ("seed2_base", "seed2_20261214", "base", ROOT / "runs/dsrt_independent_water_v1_seed20261214/best.pt",
     "seed2 250k base fresh"),
    ("seed2_A", "seed2_20261214", "A", ROOT / "runs/dsrt_independent_water_A_50k/best.pt", "seed2 A 50k"),
    ("seed2_B", "seed2_20261214", "B", ROOT / "runs/dsrt_independent_water_B_50k/best.pt", "seed2 B 50k"),
    ("seed2_C", "seed2_20261214", "C", ROOT / "runs/dsrt_independent_water_C_50k/best.pt", "seed2 C 50k"),
    ("seed3_base", "seed3_20261218", "base", ROOT / "runs/dsrt_round11_water_v1_seed20261218/best.pt",
     "seed3 250k base fresh"),
    ("seed3_A", "seed3_20261218", "A", ROOT / "runs/round11_water_A_seed20261218_50k/best.pt", "seed3 A 50k"),
    ("seed3_B", "seed3_20261218", "B", ROOT / "runs/round11_water_B_seed20261218_50k/best.pt", "seed3 B 50k"),
    ("seed3_C", "seed3_20261218", "C", ROOT / "runs/round11_water_C_seed20261218_50k/best.pt", "seed3 C 50k"),
]
CKPT_BY_KEY = {row[0]: row for row in CKPTS}
DSRT_KEYS = [row[0] for row in CKPTS if row[0] != "official"]

# intermediate checkpoints (actual files only; verified by prepare script)
B_INTERMEDIATE = {
    "seed1_B": ROOT / "runs/dsrt_c_v2_water_B_50k/checkpoints",
    "seed2_B": ROOT / "runs/dsrt_independent_water_B_50k/checkpoints",
    "seed3_B": ROOT / "runs/round11_water_B_seed20261218_50k/checkpoints",
}
BASE_INTERMEDIATE = {
    "seed1_base": ROOT / "runs/dsrt_official_water_5fs_6A_mass/checkpoints",
    "seed2_base": ROOT / "runs/dsrt_independent_water_v1_seed20261214/checkpoints",
    "seed3_base": ROOT / "runs/dsrt_round11_water_v1_seed20261218/checkpoints",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_raw_extxyz_frames(path: Path, max_frames: int = 0, dtype=np.float64):
    """Fast reader for fixed-width official Water extxyz with 4 vector fields.

    Atom line layout: species pos:3 velocities:3 displacements:3
    update_velocities:3.  Returns (q, v, dq, vn, z, cell, n_frames_read).
    """
    path = Path(path)
    q, v, dq, vn = [], [], [], []
    species_re = re.compile(rb"(?m)^[A-Za-z]+")
    cell = None
    z = None
    with open(path, "rb") as f:
        idx = 0
        while True:
            count = f.readline()
            if not count:
                break
            n = int(count)
            comment = f.readline().decode("ascii", errors="ignore")
            if cell is None:
                m = re.search(r'Lattice="([^"]+)"', comment)
                if not m:
                    raise ValueError(f"no Lattice in {path}")
                cell = np.array([float(x) for x in m.group(1).split()], dtype=dtype).reshape(3, 3)
            lines = [f.readline() for _ in range(n)]
            if any(not line for line in lines):
                raise ValueError(f"truncated frame {idx} in {path}")
            block = b"".join(lines)
            if idx == 0:
                z = np.array([8 if line.startswith(b"O") else 1 for line in lines], dtype=np.int64)
            clean = species_re.sub(b"", block)
            vals = np.fromstring(clean, sep=" ", dtype=np.float64)
            if vals.size != n * 12:
                raise ValueError(f"expected {n*12} numbers, got {vals.size} at frame {idx}")
            arr = vals.reshape(n, 12)
            q.append(arr[:, 0:3].astype(dtype))
            v.append(arr[:, 3:6].astype(dtype))
            dq.append(arr[:, 6:9].astype(dtype))
            vn.append(arr[:, 9:12].astype(dtype))
            idx += 1
            if max_frames and idx >= max_frames:
                break
    return (np.stack(q), np.stack(v), np.stack(dq), np.stack(vn), z, cell, idx)


def water_molecule_ids(n_atoms: int = 192):
    if n_atoms % 3:
        raise ValueError("water atom count must be divisible by 3")
    return np.repeat(np.arange(n_atoms // 3, dtype=np.int64), 3)


def minimum_image_vec(vec: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Minimum-image vector for row-vector cell, works on [..., 3]."""
    inv = np.linalg.inv(cell)
    frac = vec @ inv
    frac = frac - np.round(frac)
    return frac @ cell


def minimum_image_batch(vec: np.ndarray, cell: np.ndarray) -> np.ndarray:
    return minimum_image_vec(vec, cell)


# ---------------------------------------------------------------------------
# Model loaders (inference only)
# ---------------------------------------------------------------------------
def _torch_load_dsrt(path: Path, device="cpu"):
    return safe_load(str(path), map_location="cpu", weights_only=False)


def load_official_model(device="cpu", dtype="fp64", checkpoint: Path = OFFICIAL_CKPT):
    """Load the published TrajCast model with explicit inference dtype.

    The official code contains explicit casts to `torch.get_default_dtype()` in
    ElementBasedNormEncoding and `.to(torch.float)` in OneHotAtomTypeEncoding.
    We set default dtype to the requested dtype before construction and loading
    so both weights and runtime casts follow the requested precision (for FP32
    the one-hot embedding remains float32, and all other tensors are cast via
    the model's own parameter dtype; a compatibility wrapper is reported in
    ROUND12_PRECISION_AUDIT.md).
    """
    from trajcast.model.models import EfficientTrajCastModel

    payload = safe_load(str(checkpoint), map_location="cpu", weights_only=False)
    cfg = dict(payload["resolved_native_model_config"])
    cfg["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    target_dtype = torch.float64 if dtype == "fp64" else torch.float32
    old = torch.get_default_dtype()
    torch.set_default_dtype(target_dtype)
    try:
        model = EfficientTrajCastModel(config=cfg, rms_targets=payload["rms_targets"],
                                       mean_targets=[0.0, 0.0])
        state = {}
        for key, val in payload["model"].items():
            if torch.is_floating_point(val):
                state[key] = val.to(target_dtype)
            else:
                state[key] = val.clone()
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=target_dtype).eval()
    finally:
        torch.set_default_dtype(old)
    return model, payload, cfg


def load_dsrt_model(checkpoint: Path, device="cpu", dtype="fp32"):
    """Load a frozen DSRT RelationalTransition checkpoint.

    The model has no explicit `.float()` casts inside forward; all tensors
    follow parameter dtype and default dtype (RBF buffers, `torch.tensor`
    etc.).  We set default dtype and cast parameters/buffers explicitly.
    """
    from relational_transition import RelationalTransition

    payload = safe_load(str(checkpoint), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    target_dtype = torch.float64 if dtype == "fp64" else torch.float32
    old = torch.get_default_dtype()
    torch.set_default_dtype(target_dtype)
    try:
        model = RelationalTransition(cfg["model"],
                                     rms_targets=cfg["normalization"]["rms_targets"])
        state = {}
        for key, val in payload["model"].items():
            if torch.is_floating_point(val):
                state[key] = val.to(target_dtype)
            else:
                state[key] = val.clone()
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=target_dtype).eval()
    finally:
        torch.set_default_dtype(old)
    return model, payload, cfg


def cast_graph(graph, dtype):
    """Cast a single AtomicGraph (PyG Data) floating tensors to dtype.

    Integer index tensors remain int64.  Non-tensor metadata pass through.
    """
    td = torch.float64 if str(dtype).endswith("64") else torch.float32
    for key, val in list(graph.to_dict().items()):
        if torch.is_tensor(val) and val.is_floating_point():
            setattr(graph, key, val.to(td))
    return graph


def cast_batch(batch, dtype):
    return cast_graph(batch, dtype)


def initialize_standard_flags():
    """No TF32 / deterministic inference settings used by diagnostics."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def predictions_from_output(model_kind: str, out, rms_targets):
    """Return physical displacement/velocity/next-position predictions."""
    if model_kind == "official":
        target = out.target
        return target[:, :3] * rms_targets[0], target[:, 3:6] * rms_targets[1]
    return out["displacements"], out["velocities"]


# ---------------------------------------------------------------------------
# Geometry / molecular decomposition helpers (NumPy float64)
# ---------------------------------------------------------------------------
def water_geometry(q, cell):
    """q [N,3] unwrapped-ish positions with O,H,H ordering; returns arrays."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 3)
    o = q[0::3]
    h1 = q[1::3]
    h2 = q[2::3]
    r1 = minimum_image_vec(h1 - o, cell)
    r2 = minimum_image_vec(h2 - o, cell)
    r12 = minimum_image_vec(h2 - h1, cell)
    b1 = np.linalg.norm(r1, axis=1)
    b2 = np.linalg.norm(r2, axis=1)
    b12 = np.linalg.norm(r12, axis=1)
    cosang = np.sum(r1 * r2, axis=1) / np.maximum(b1 * b2, 1e-12)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return dict(r1=r1, r2=r2, b1=b1, b2=b2, b12=b12, angle_deg=ang)


def molecule_com(q, masses, n_mol=64):
    q = np.asarray(q, dtype=np.float64).reshape(n_mol, 3, 3)
    m = np.asarray(masses, dtype=np.float64).reshape(n_mol, 3)
    return np.einsum("mi,mia->ma", m, q) / m.sum(axis=1)[:, None]


def decompose_velocity_fixed_geometry(q_current, v, masses, cell):
    """Mass-weighted molecular translation/rotation/internal velocity.

    Uses the *fixed reference current geometry* for both predicted and
    reference velocities (D2 control) so geometry differences do not mix into
    the rotational projection.  q_current/v [N,3]; returns dict of [N,3]
    components and COM/omega arrays [M,3].
    """
    q = np.asarray(q_current, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    n = len(m)
    nm = n // 3
    qm = q.reshape(nm, 3, 3)
    vm = v.reshape(nm, 3, 3)
    mm = m.reshape(nm, 3)
    mass = mm.sum(axis=1)
    rcom = np.einsum("mi,mia->ma", mm, qm) / mass[:, None]
    rrel = minimum_image_vec(qm - rcom[:, None, :], cell)
    vcom = np.einsum("mi,mia->ma", mm, vm) / mass[:, None]
    vrel = vm - vcom[:, None, :]
    ang = np.einsum("mi,mia,mib->mab", mm, rrel, np.cross(rrel, vrel)) * 0.0
    ang = np.einsum("mi,mic->mc", mm, np.cross(rrel, vrel))
    eye = np.eye(3)
    r2 = np.sum(rrel * rrel, axis=-1)
    inertia = np.einsum("mi,miab->mab", mm, r2[:, :, None, None] * eye[None, None] - rrel[:, :, :, None] * rrel[:, :, None, :])
    omega = np.einsum("mab,mb->ma", np.linalg.pinv(inertia), ang)
    vrot = np.cross(omega[:, None, :], rrel)
    vint = vrel - vrot
    return dict(trans=vcom, rot=omega, internal=vint, vcom=vcom, omega=omega, vint=vint,
                vm=vm, mass=mass, translation_atom=np.broadcast_to(vcom[:, None, :], vm.shape).reshape(n, 3),
                rotation_atom=vrot.reshape(n, 3), internal_atom=vint.reshape(n, 3),
                rrel=rrel, inertia=inertia, rcom=rcom)


def kabsch_rotation(ref, target, weights=None):
    """Mass-weighted proper rotation minimizing ||R ref - target||."""
    ref = np.asarray(ref, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(ref))
    w = np.asarray(weights, dtype=np.float64)
    H = (ref * w[:, None]).T @ target
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


def rotation_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def load_validation_graphs(split="val", dtype=torch.float64):
    """Load official Water cache graphs from P:64/P:32 cache (no recompute)."""
    from trajcast.data.dataset import AtomicGraphDataset

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64 if dtype == torch.float64 else torch.float32)
    try:
        ds = AtomicGraphDataset(root=str(CACHE), name=f"water_{split}",
                                cutoff_radius=6.0, files=[f"{split}.extxyz"])
    finally:
        torch.set_default_dtype(old)
    return ds


def json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=json_default) + "\n")


from contextlib import contextmanager


@contextmanager
def default_dtype_context(dtype):
    """Temporarily set torch default dtype (needed by official FP64 casts)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64 if str(dtype).endswith("64") else torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(old)
