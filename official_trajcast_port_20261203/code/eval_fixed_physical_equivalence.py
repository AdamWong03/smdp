"""Verify fixed-physical candidate is numerically identical on training cell.

Runs original and candidate models (same checkpoint weights) on the complete
official TEST cache for each system and reports max output difference plus
endpoint metrics (which must be unchanged at floating-point precision).
"""

import json
import sys
import time
from pathlib import Path

import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from torch_geometric.loader import DataLoader  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from spectral_fixed_physical_utils import load_model_from_checkpoint  # noqa: E402


def evaluate(system, tag, limit=0, device=None):
    torch.set_default_dtype(torch.float32)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = ROOT / ("cache_6p0" if system == "water" else "cache_quartz30")
    if system == "water":
        cutoff = 6.0; name = "water_test"; mapper = {1: 0, 8: 1}
        ckpt = ROOT / f"runs/dsrt_c_v2_water_{tag}_50k/best.pt"
    else:
        cutoff = 4.5; name = "quartz_test"; mapper = {8: 0, 14: 1}
        ckpt = ROOT / f"runs/dsrt_c_v2_quartz_{tag}_50k/best.pt"
    phase = "future" if tag == "B" else "current"
    orig, _ = load_model_from_checkpoint(ckpt, system, fixed_physical=False)
    fixed, _ = load_model_from_checkpoint(ckpt, system, fixed_physical=True,
                                          phase=phase)
    orig = orig.to(device).eval()
    fixed = fixed.to(device).eval()
    dataset = AtomicGraphDataset(
        root=str(cache), name=name, cutoff_radius=cutoff,
        files=["test.extxyz"], atom_type_mapper=mapper)
    n = min(len(dataset), limit) if limit else len(dataset)
    loader = DataLoader(dataset[:n], batch_size=8, shuffle=False)
    max_diff = {"displacements": 0.0, "velocities": 0.0}
    err = {"orig": [0.0, 0.0, 0], "fixed": [0.0, 0.0, 0]}
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            ref_d = batch.displacements.clone().to(device)
            ref_v = batch.update_velocities.clone().to(device)
            batch = batch.to(device)
            o0 = orig(batch)
            o1 = fixed(batch)
            for key in max_diff:
                max_diff[key] = max(max_diff[key], float(
                    (o0[key] - o1[key]).abs().max()))
            for label, out in (("orig", o0), ("fixed", o1)):
                ed = (out["displacements"] - ref_d).double().cpu()
                ev = (out["velocities"] - ref_v).double().cpu()
                err[label][0] += float(ed.square().sum())
                err[label][1] += float(ev.square().sum())
                err[label][2] += ed.numel()
    result = {
        "system": system, "model": tag, "phase": phase, "samples": n,
        "max_abs_diff_displacements_A": max_diff["displacements"],
        "max_abs_diff_velocities_A_fs": max_diff["velocities"],
        "original": {
            "position_RMSE_A": (err["orig"][0] / err["orig"][2]) ** 0.5,
            "velocity_RMSE_A_fs": (err["orig"][1] / err["orig"][2]) ** 0.5},
        "fixed_physical": {
            "position_RMSE_A": (err["fixed"][0] / err["fixed"][2]) ** 0.5,
            "velocity_RMSE_A_fs": (err["fixed"][1] / err["fixed"][2]) ** 0.5},
        "wall_seconds": time.time() - t0,
    }
    assert max_diff["displacements"] < 1e-5, result
    assert max_diff["velocities"] < 1e-5, result
    return result


def main():
    out = []
    for system in ("water", "quartz"):
        for tag in ("B", "C"):
            r = evaluate(system, tag)
            print(json.dumps(r, indent=2), flush=True)
            out.append(r)
    (ROOT / "FIXED_PHYSICAL_EQUIVALENCE.json").write_text(
        json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
