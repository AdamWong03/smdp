"""Round-16 shared paths, config, hashing, and periodic differentiable utilities."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

torch.serialization.add_safe_globals([slice])
_ORIG_LOAD = torch.load


def _safe_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_LOAD(*args, **kwargs)


torch.load = _safe_load

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
H1H2 = Path("/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
UPSTREAM = Path("/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
CACHE = ROOT / "cache_6p0"
OUT = ROOT / "results/round16"
CONFIG = ROOT / "configs/round16.json"

for _p in (str(CODE), str(H1H2), str(UPSTREAM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n"
    )
    os.replace(tmp, path)


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_config(path=CONFIG):
    return read_json(path)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k]
        h.update(k.encode())
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def wrap_box_differentiable(pos: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Wrap coordinates into [0, 1) fractional cell while keeping d(q_wrap)/d(q) = I."""
    cell64 = cell.reshape(3, 3).to(device=pos.device, dtype=torch.float64)
    inv64 = torch.linalg.inv(cell64)
    with torch.no_grad():
        frac = pos.detach().to(torch.float64) @ inv64
        shift_int = torch.floor(frac)
        shift_cart = (shift_int @ cell64).to(dtype=pos.dtype)
    return pos - shift_cart


def periodic_edges_single(pos_detached: torch.Tensor, cell: torch.Tensor, cutoff: float):
    """Exact periodic neighbor list for one graph (returns edge_index [2,E] as [central, neighbor], shifts [E,3]).

    Uses exact brute-force minimum-image all-pairs on GPU/CPU for small cells (e.g. N=192,
    which takes <0.2 ms on GPU and avoids CPU round-trips or external C++ extension issues).
    Matches AtomicGraph convention: edge_vector = pos[edge_index[1]] - pos[edge_index[0]] + shifts.
    """
    q = pos_detached.detach().to(torch.float64)
    c = cell.reshape(3, 3).to(device=q.device, dtype=torch.float64)
    inv = torch.linalg.inv(c)
    # Pairwise vector from central i (dim 0) to neighbor j (dim 1): q[j] - q[i]
    diff = q.unsqueeze(0) - q.unsqueeze(1)  # [N, N, 3]
    frac = diff @ inv
    n_shift = -torch.round(frac)
    shifts_cart = n_shift @ c
    dr = diff + shifts_cart
    dist2 = (dr * dr).sum(dim=-1)
    n = q.shape[0]
    eye = torch.eye(n, device=q.device, dtype=torch.bool)
    mask = (dist2 < float(cutoff) ** 2) & (~eye)
    src_central, dst_neighbor = torch.where(mask)
    edge_index = torch.stack([src_central, dst_neighbor], dim=0).long()
    shifts = shifts_cart[src_central, dst_neighbor].to(dtype=pos_detached.dtype)
    return edge_index, shifts


def load_graphs(split: str, dtype=torch.float32):
    """Load official Water 6.0 A cache split via production train_relational.read_graphs."""
    import train_relational as TR
    fc = {
        "cache": str(CACHE),
        "dataset_name": "water",
        "atom_type_mapper": {"1": 0, "8": 1},
        "split_counts": {"train": 5000, "val": 1250, "test": 1000},
        "model": {"cutoff_angstrom": 6.0},
        "batch_size": 8,
        "precision": "fp32",
        "proposal_weight": 0.02,
    }
    graphs = TR.read_graphs(CACHE, split, fc)
    if dtype != torch.float32:
        graphs = [g.apply(lambda x: x.to(dtype) if torch.is_floating_point(x) else x) for g in graphs]
    return graphs


def epoch_permutation(n: int, generator: torch.Generator):
    _ = torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.randperm(n, generator=generator).tolist()


@torch.no_grad()
def evaluate_val_rmse(model, val_graphs, device="cpu", batch_size=8, is_official=False):
    """Global atom-component Pos/Vel RMSE on VAL1250 (no TEST)."""
    from torch_geometric.data import Batch

    model.eval()
    pos_sq = vel_sq = 0.0
    Hp_sq = Hv_sq = Op_sq = Ov_sq = 0.0
    n_comp = H_comp = O_comp = 0
    for start in range(0, len(val_graphs), batch_size):
        b = Batch.from_data_list(val_graphs[start:start + batch_size]).to(device)
        if is_official:
            # EfficientTrajCastModel's NormalizationLayer overwrites the input
            # target fields in-place with normalized targets; retain raw clones.
            raw_dq = b.displacements.detach().clone()
            raw_v = b.update_velocities.detach().clone()
            out_data = model(b)
            rms_q, rms_v = float(model.rms_targets[0]), float(model.rms_targets[1])
            pred_dq = out_data.target[:, :3] * rms_q
            pred_v = out_data.target[:, 3:6] * rms_v
            eq = pred_dq - raw_dq
            ev = pred_v - raw_v
        else:
            out = model(b)
            pred_dq = out["displacements"]
            pred_v = out["velocities"]
            eq = pred_dq - b.displacements
            ev = pred_v - b.update_velocities
        z = b.atomic_numbers.reshape(-1).long()
        H = z == 1
        O = z == 8
        pos_sq += float(eq.square().sum())
        vel_sq += float(ev.square().sum())
        n_comp += int(eq.numel())
        Hp_sq += float(eq[H].square().sum())
        Hv_sq += float(ev[H].square().sum())
        H_comp += int(H.sum()) * 3
        Op_sq += float(eq[O].square().sum())
        Ov_sq += float(ev[O].square().sum())
        O_comp += int(O.sum()) * 3
    return {
        "n_frames": len(val_graphs),
        "position_RMSE_A": math.sqrt(pos_sq / max(n_comp, 1)),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq / max(n_comp, 1)),
        "H_position_RMSE_A": math.sqrt(Hp_sq / max(H_comp, 1)),
        "O_position_RMSE_A": math.sqrt(Op_sq / max(O_comp, 1)),
        "H_velocity_RMSE_A_fs": math.sqrt(Hv_sq / max(H_comp, 1)),
        "O_velocity_RMSE_A_fs": math.sqrt(Ov_sq / max(O_comp, 1)),
    }
