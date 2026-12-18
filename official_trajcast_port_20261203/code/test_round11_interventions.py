"""Round-11 implementation tests: frozen B/C/D/E input interventions + S2/S3 normalization.

Uses the frozen real Water checkpoints and official VAL graphs. No training.
"""

import copy
import hashlib
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT))

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402


def load_model(path, overrides=None, dtype=torch.float32):
    payload = _ORIGINAL_LOAD(path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(payload["config"]["model"])
    if overrides:
        cfg.update(overrides)
    model = RelationalTransition(cfg, rms_targets=payload["config"]["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(dtype=dtype).eval()
    return model, payload


def get_graphs(cache, name, cutoff, indices=(0, 1)):
    ds = AtomicGraphDataset(root=str(EXP / cache), name=name,
                            cutoff_radius=cutoff, files=[])
    out = []
    for i in indices:
        g = ds[i].clone()
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
        out.append(g.apply(lambda x: x.float() if x.is_floating_point() else x))
    return out


def run(model, graph):
    with torch.no_grad():
        return model(graph)


def maxdiff(a, b):
    return float((a - b).abs().max())


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    b_path = EXP / "runs/dsrt_c_v2_water_B_50k/best.pt"
    c_path = EXP / "runs/dsrt_c_v2_water_C_50k/best.pt"
    graphs = get_graphs("cache_6p0", "water_val", 6.0, (0, 1))
    batch = Batch.from_data_list([g.clone() for g in graphs])
    # keep minimal fields expected by model; Batch moves okay
    # Native B/C
    b_model, _ = load_model(b_path)
    c_model, _ = load_model(c_path)
    out_b_native = run(b_model, batch)
    out_c_native = run(c_model, batch)

    # Explicit intervention models from same checkpoints
    b_explicit, _ = load_model(b_path, {
        "collective_position_source": "proposed",
        "collective_velocity_source": "proposed"})
    c_explicit, _ = load_model(c_path, {
        "collective_position_source": "current",
        "collective_velocity_source": "current"})
    d_model, _ = load_model(c_path, {
        "collective_position_source": "proposed",
        "collective_velocity_source": "current"})
    e_model, _ = load_model(c_path, {
        "collective_position_source": "current",
        "collective_velocity_source": "proposed"})
    b_d_model, _ = load_model(b_path, {
        "collective_position_source": "proposed",
        "collective_velocity_source": "current"})

    out_b_exp = run(b_explicit, batch)
    out_c_exp = run(c_explicit, batch)
    out_d = run(d_model, batch)
    out_e = run(e_model, batch)

    print("B native vs explicit max diff disp/vel:",
          maxdiff(out_b_native["displacements"], out_b_exp["displacements"]),
          maxdiff(out_b_native["velocities"], out_b_exp["velocities"]))
    print("C native vs explicit max diff disp/vel:",
          maxdiff(out_c_native["displacements"], out_c_exp["displacements"]),
          maxdiff(out_c_native["velocities"], out_c_exp["velocities"]))
    print("D(Ckpt) vs C disp/vel max diff:",
          maxdiff(out_d["displacements"], out_c_native["displacements"]),
          maxdiff(out_d["velocities"], out_c_native["velocities"]))
    print("E(Ckpt) vs C disp/vel max diff:",
          maxdiff(out_e["displacements"], out_c_native["displacements"]),
          maxdiff(out_e["velocities"], out_c_native["velocities"]))
    print("B vs C disp/vel max diff:",
          maxdiff(out_b_native["displacements"], out_c_native["displacements"]),
          maxdiff(out_b_native["velocities"], out_c_native["velocities"]))
    print("state hashes B/C intact:", state_hash(b_model) == state_hash(b_explicit),
          state_hash(c_model) == state_hash(c_explicit) == state_hash(d_model) == state_hash(e_model))
    # equivalence thresholds
    assert maxdiff(out_b_native["displacements"], out_b_exp["displacements"]) <= 1e-7
    assert maxdiff(out_b_native["velocities"], out_b_exp["velocities"]) <= 1e-7
    assert maxdiff(out_c_native["displacements"], out_c_exp["displacements"]) <= 1e-7
    assert maxdiff(out_c_native["velocities"], out_c_exp["velocities"]) <= 1e-7
    assert state_hash(b_model) == state_hash(b_explicit)
    assert state_hash(c_model) == state_hash(c_explicit) == state_hash(d_model) == state_hash(e_model)
    # D/E must change outputs on trained checkpoints (not zero-init)
    assert maxdiff(out_d["displacements"], out_c_native["displacements"]) > 0
    assert maxdiff(out_e["displacements"], out_c_native["displacements"]) > 0

    # No ground-truth future labels used: scramble labels and outputs unchanged
    scrambled = batch.clone()
    scrambled.displacements = torch.randn_like(scrambled.displacements)
    scrambled.update_velocities = torch.randn_like(scrambled.update_velocities)
    out_c_scrambled = run(c_model, scrambled)
    assert torch.equal(out_c_native["displacements"], out_c_scrambled["displacements"])
    assert torch.equal(out_c_native["velocities"], out_c_scrambled["velocities"])
    print("No ground-truth future label dependence: PASS")

    # S2 vs S3 fixed-physical normalization: on training cell K=32=K_train,
    # training_cell and current_cell must be exactly identical.
    from spectral_fixed_physical_utils import fixed_physical_model_config
    payload_c = _ORIGINAL_LOAD(c_path, map_location="cpu", weights_only=False)
    base_cfg = copy.deepcopy(payload_c["config"]["model"])
    cfg_s2 = fixed_physical_model_config(base_cfg, "water", phase="current",
                                         normalization_mode="training_cell")
    cfg_s3 = fixed_physical_model_config(base_cfg, "water", phase="current",
                                         normalization_mode="current_cell")
    m_s2 = RelationalTransition(cfg_s2, rms_targets=payload_c["config"]["normalization"]["rms_targets"])
    m_s2.load_state_dict(payload_c["model"], strict=True); m_s2.eval()
    m_s3 = RelationalTransition(cfg_s3, rms_targets=payload_c["config"]["normalization"]["rms_targets"])
    m_s3.load_state_dict(payload_c["model"], strict=True); m_s3.eval()
    out_s2 = run(m_s2, batch)
    out_s3 = run(m_s3, batch)
    print("S2 vs S3 training-cell max diff:",
          maxdiff(out_s2["displacements"], out_s3["displacements"]),
          maxdiff(out_s2["velocities"], out_s3["velocities"]))
    assert torch.equal(out_s2["displacements"], out_s3["displacements"])
    assert torch.equal(out_s2["velocities"], out_s3["velocities"])
    print("ALL ROUND11 INTERVENTION/EQUIVALENCE TESTS PASSED")


if __name__ == "__main__":
    main()
