"""Round-15 shared paths/config/data utilities (new files only under round15)."""
from __future__ import annotations
import hashlib, json, math, os, sys
from pathlib import Path
import torch

torch.serialization.add_safe_globals([slice])
_O = torch.load
def _safe_load(*a, **k):
    k.setdefault("weights_only", False)
    return _O(*a, **k)
torch.load = _safe_load

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
H1H2 = Path("/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
REPO = Path("/data2/wyd/research/foundation_mlip_adaptation")
UPSTREAM = Path("/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
CACHE = ROOT / "cache_6p0"
OUT = ROOT / "results/round15"
CONFIG = ROOT / "configs/round15.json"
for p in (str(CODE), str(H1H2), str(UPSTREAM)):
    if p not in sys.path:
        sys.path.insert(0, p)

ARM_ORDER = ["T0", "T1", "T2"]
SEED_ORDER = ["seed1", "seed2", "seed3"]

def read_json(p):
    return json.loads(Path(p).read_text())

def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    tmp.replace(p)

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
            h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()

def flat_read_cfg(cfg=None):
    cfg = cfg or load_config()
    p1 = cfg["p1_training"]
    return {
        "cache": str(CACHE), "dataset_name": "water",
        "atom_type_mapper": {"1": 0, "8": 1},
        "split_counts": {"train": 5000, "val": 1250, "test": 1000},
        "model": cfg.get("model", {}),
        "batch_size": p1["batch_size"], "precision": p1["precision"],
        "proposal_weight": p1["loss"]["proposal_weight"],
    }

def load_graphs(split, cfg=None, dtype=torch.float32):
    """Load official Water cache split preserving exact production casting (no TEST used in round15)."""
    import train_relational as TR
    cfg = cfg or load_config()
    fc = flat_read_cfg(cfg)
    # read_graphs requires model.cutoff_angstrom; if missing use production B model config
    if not fc.get("model"):
        fc["model"] = {"cutoff_angstrom": 6.0}
    fc["model"] = dict(fc["model"]); fc["model"].setdefault("cutoff_angstrom", 6.0)
    graphs = TR.read_graphs(CACHE, split, fc)
    if dtype != torch.float32:
        graphs = [g.apply(lambda x: x.to(dtype) if torch.is_floating_point(x) else x) for g in graphs]
    return graphs

def val_rmse(model, val_graphs, device="cpu", batch_size=8):
    """Global atom-component Pos/Vel RMSE on VAL1250 (no TEST; no selection)."""
    from torch_geometric.data import Batch
    model.eval()
    pos_sq = vel_sq = 0.0; n = 0
    Hp_sq = Hv_sq = Op_sq = Ov_sq = 0.0; Hn = On = 0
    with torch.no_grad():
        for i in range(0, len(val_graphs), batch_size):
            b = Batch.from_data_list(val_graphs[i:i+batch_size]).to(device)
            out = model(b)
            eq = out["displacements"] - b.displacements
            ev = out["velocities"] - b.update_velocities
            z = b.atomic_numbers.reshape(-1).long()
            H = z == 1; O = z == 8
            pos_sq += float(eq.square().sum()); vel_sq += float(ev.square().sum()); n += int(eq.numel())
            Hp_sq += float(eq[H].square().sum()); Hv_sq += float(ev[H].square().sum()); Hn += int(H.sum())*3
            Op_sq += float(eq[O].square().sum()); Ov_sq += float(ev[O].square().sum()); On += int(O.sum())*3
    return {
        "n_frames": len(val_graphs),
        "position_RMSE_A": math.sqrt(pos_sq/n),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq/n),
        "H_position_RMSE_A": math.sqrt(Hp_sq/max(Hn,1)),
        "O_position_RMSE_A": math.sqrt(Op_sq/max(On,1)),
        "H_velocity_RMSE_A_fs": math.sqrt(Hv_sq/max(Hn,1)),
        "O_velocity_RMSE_A_fs": math.sqrt(Ov_sq/max(On,1)),
    }
