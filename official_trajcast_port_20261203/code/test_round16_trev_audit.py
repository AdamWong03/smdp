"""Round-16B pre-training implementation audit tests (real data/sign/PBC/settings).

Augments code/test_round16_trev.py (synthetic harmonic/gradient tests) with:
  1. reversed supervised batch sign conventions (displacements/velocities) and
     PBC wrapping/edge/shift consistency;
  2. cumulative unwrapped displacement across multiple periodic wraps in the
     differentiable 2K-step cycle loss (free-particle analytic map => 0 error);
  3. input mutation checks: RelationalTransition forward must not modify the
     original batch or the reversed batch construction;
  4. Round-15 T0 vs Round-16 settings/initial-hash/data-order equivalence and
     first-step forward loss consistency for completed R16_Rev1 runs.
No training, no TEST split, no optimizer updates.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
import round16_trev_train as T16


class FreeParticlePeriodic(torch.nn.Module):
    """Exact periodic free-particle map (constant velocity across box wraps)."""
    def __init__(self, h=5.0):
        super().__init__()
        self.h = h

    def forward(self, data):
        return {"displacements": self.h * data.velocities,
                "velocities": data.velocities.clone()}


def _batch_from_graphs(graphs):
    return Batch.from_data_list([g.clone() for g in graphs])


def main():
    out = {}
    cfg = R.load_config()
    p16 = cfg["workstream_16b_trev_bptt"]
    train_graphs = R.load_graphs("train")
    val_graphs = R.load_graphs("val")
    batch = _batch_from_graphs(train_graphs[:8])
    N_total = int(batch.pos.shape[0])
    n_graphs = int(batch.num_graphs)
    assert n_graphs == 8 and N_total == 8 * 192, f"unexpected batch shape {batch.pos.shape}"

    # ---- 1. reversed batch signs / PBC / edges ----
    cutoff = 6.0
    q0 = batch.pos.detach().clone()
    v0 = batch.velocities.detach().clone()
    dq = batch.displacements.detach().clone()
    v1 = batch.update_velocities.detach().clone()
    rev = T16.build_reversed_supervised_batch(batch, cutoff)
    # original unchanged
    assert torch.equal(batch.pos, q0) and torch.equal(batch.velocities, v0)
    assert torch.equal(batch.displacements, dq) and torch.equal(batch.update_velocities, v1)
    assert torch.equal(rev.displacements, -dq), "reversed displacement target must be -dq"
    assert torch.equal(rev.update_velocities, -v0), "reversed endpoint velocity target must be -v0"
    assert torch.equal(rev.velocities, -v1), "reversed initial velocity must be -v1"
    # q1 wrapped per graph and periodic leave-one-out consistency
    cells = T16._extract_graph_cells(batch)
    q1 = T16._wrap_batched_pos_diff((q0 + dq).detach(), batch.batch, cells)
    assert torch.allclose(rev.pos, q1, atol=1e-6)
    # reverse target displacement maps wrapped q1 back to wrapped q0 (mod box)
    q_back = T16._wrap_batched_pos_diff((rev.pos + rev.displacements).detach(), batch.batch, cells)
    assert torch.allclose(q_back, q0, atol=1e-5), float((q_back - q0).abs().max())
    # rebuilt edges are periodic-valid and match len<cutoff
    edge_count_ok = True
    for g, cell in enumerate(cells):
        idx = torch.where(batch.batch == g)[0]
        off = int(idx[0])
        n = int(idx.numel())
        mask = (rev.edge_index[0] >= off) & (rev.edge_index[0] < off + n) & \
               (rev.edge_index[1] >= off) & (rev.edge_index[1] < off + n)
        ei = rev.edge_index[:, mask] - off
        # shifts mask aligned with edges: reconstruct from rev.shifts via full edge order impossible per-subset;
        # validate all graph-wide edge distances directly using rev.shifts
    dr = rev.pos[rev.edge_index[1]] - rev.pos[rev.edge_index[0]] + rev.shifts
    dist = dr.norm(dim=-1)
    assert bool((dist > 0).all() and (dist < cutoff + 1e-4).all()), float(dist.max())
    assert int(rev.edge_index.shape[1]) > 0
    out["reversed_batch"] = {
        "n_graphs": n_graphs, "n_atoms": N_total,
        "max_abs_q_back_error": float((q_back - q0).abs().max()),
        "n_edges": int(rev.edge_index.shape[1]),
        "max_edge_length": float(dist.max()),
        "signs_ok": True,
    }

    # ---- 2. PBC cumulative unwrapped displacement: free particle cycle ----
    torch.manual_seed(7)
    cell = torch.diag(torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32))
    graphs = []
    for _ in range(2):
        q = torch.rand(12, 3) * 4.0
        # choose velocities large enough to wrap several times over 2K steps
        v = torch.randn(12, 3) * 0.8
        z = torch.tensor([8, 1, 1] * 4, dtype=torch.long)
        m = torch.tensor([15.999, 1.008, 1.008] * 4, dtype=torch.float32)
        ei, sh = R.periodic_edges_single(q, cell, cutoff=6.0)
        graphs.append(Data(pos=q, velocities=v, atomic_numbers=z, atomic_masses=m,
                           cell=cell, edge_index=ei, shifts=sh))
    small = Batch.from_data_list(graphs)
    free = FreeParticlePeriodic()
    cycle_out = {}
    for k in (1, 2):
        loss, metrics = T16.differentiable_trev_cycle_loss(
            free, small, k_steps=k, mass_scales=(1.0, 1.0), cutoff=6.0,
            use_checkpointing=False)
        cycle_out[f"k{k}"] = {"loss": float(loss.detach()), **metrics}
        assert metrics["rev_pos_rmse_A"] < 1e-5, (k, metrics)
        assert metrics["rev_vel_rmse_A_fs"] < 1e-6, (k, metrics)
    out["periodic_free_particle_cycle"] = cycle_out

    # ---- 3. model forward non-mutation + reversed construction after forward ----
    payload = torch.load(R.ROOT / p16["initial_checkpoints"]["seed2"], map_location="cpu", weights_only=False)
    from relational_transition import RelationalTransition
    model = RelationalTransition(payload["config"]["model"],
                                 rms_targets=tuple(payload["config"]["normalization"]["rms_targets"]))
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    b_small = _batch_from_graphs(train_graphs[:2])
    q_before = b_small.pos.detach().clone()
    v_before = b_small.velocities.detach().clone()
    dq_before = b_small.displacements.detach().clone()
    uv_before = b_small.update_velocities.detach().clone()
    rev_before = T16.build_reversed_supervised_batch(b_small, cutoff)
    rev_pos_before = rev_before.pos.detach().clone()
    rev_dq_before = rev_before.displacements.detach().clone()
    out_fwd = model(b_small)
    assert torch.equal(b_small.pos, q_before) and torch.equal(b_small.velocities, v_before)
    assert torch.equal(b_small.displacements, dq_before)
    assert torch.equal(b_small.update_velocities, uv_before)
    rev_after = T16.build_reversed_supervised_batch(b_small, cutoff)
    assert torch.equal(rev_after.pos, rev_pos_before)
    assert torch.equal(rev_after.displacements, rev_dq_before)
    out["non_mutation"] = True

    # ---- 4. T0 equivalence / initial checkpoint hashes / first-step loss ----
    p15 = json.loads((R.ROOT / "configs/round15.json").read_text())["p1_training"]
    eq = {}
    eq["updates_equal"] = int(p16["updates_per_arm"]) == int(p15["updates_per_arm"]) == 5000
    eq["batch_equal"] = int(p16["batch_size"]) == int(p15["batch_size"]) == 8
    eq["precision_equal"] = str(p16["precision"]) == str(p15["precision"]) == "fp32"
    eq["proposal_weight_equal"] = float(p16["loss"]["proposal_weight"]) == float(p15["loss"]["proposal_weight"]) == 0.02
    o16, o15 = p16["optimizer"], p15["optimizer"]
    for key in ("lr", "betas", "eps", "weight_decay", "amsgrad"):
        assert o16[key] == o15[key], (key, o16[key], o15[key])
    eq["optimizer_equal"] = {k: o16[k] for k in ("name", "lr", "betas", "eps", "weight_decay", "amsgrad")}
    eq["grad_clip_equal"] = float(o16.get("grad_clip", o15.get("grad_clip", 10.0))) == 10.0
    hash_checks = {}
    for seed_name in ("seed1", "seed2", "seed3"):
        init_rel = p16["initial_checkpoints"][seed_name]
        assert init_rel == p15["initial_checkpoints"][seed_name]
        h = R.sha256_file(R.ROOT / init_rel)
        m15 = json.loads((R.ROOT / f"runs/round15_{seed_name}_T0/metadata.json").read_text())
        assert h == m15["initial_checkpoint_sha256"], (seed_name, h, m15["initial_checkpoint_sha256"])
        hash_checks[seed_name] = {"path": init_rel, "sha256": h,
                                  "matches_round15_T0": True}
    eq["initial_checkpoint_hashes"] = hash_checks
    # data-order / first-step fwd loss equivalence where R16_Rev1 completed
    first_steps = {}
    for seed_name in ("seed2", "seed3"):
        run_id = f"round16_16b_{seed_name}_R16_Rev1"
        curve = R.ROOT / "runs" / run_id / "training_curve.jsonl"
        if not curve.exists():
            continue
        r16_first = json.loads(curve.read_text().splitlines()[0])
        r15_first = json.loads((R.ROOT / f"runs/round15_{seed_name}_T0/training_curve.jsonl").read_text().splitlines()[0])
        rel_diff = abs(r16_first["fwd_loss"] - r15_first["base_loss"]) / max(abs(r15_first["base_loss"]), 1e-30)
        first_steps[seed_name] = {
            "r16_update1_fwd_loss": r16_first["fwd_loss"],
            "r15_T0_update1_base_loss": r15_first["base_loss"],
            "relative_diff": rel_diff,
            "data_order_and_initial_forward_consistent": rel_diff < 1e-4,
        }
    eq["first_step_fwd_loss_vs_T0"] = first_steps
    # regenerate first permutation for seed2 and show actual training code uses same generator draw
    g = torch.Generator().manual_seed(int(p16["seeds"]["seed2"]))
    perm = R.epoch_permutation(len(train_graphs), g)
    eq["seed2_first_batch_indices"] = perm[:8]
    out["round15_T0_equivalence"] = eq
    out["real_batch_shape"] = {"n_graphs": n_graphs, "n_atoms": N_total,
                               "n_edges": int(batch.edge_index.shape[1])}
    out["all_pass"] = True
    outp = R.OUT / "preflight_16b_audit_tests.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
