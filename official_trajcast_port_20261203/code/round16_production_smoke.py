"""Round-16B production-path smoke test on real checkpoint + real TRAIN batch.

Runs in an isolated process and independent output directory; does NOT touch
formal run directories, formal RNG state, or formal training curves. For each
arm (R16_Aug, R16_Rev1, R16_Rev2) it executes the exact production loss path
on one real 8-graph TRAIN batch (192 atoms/graph) for 2 updates (or 1 for Aug),
checking forward/backward/gradients and measuring GPU peak memory.
Also verifies the instrumented training path's first-step fwd_loss matches the
completed formal seed2 R16_Rev1 run (if available) on the same batch/seed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
import round16_trev_train as T16
import train_relational as TR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", choices=["seed1", "seed2", "seed3"], default="seed2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = R.load_config()
    p = cfg["workstream_16b_trev_bptt"]
    seed_name = args.seed
    seed = int(p["seeds"][seed_name])
    arm_specs = p["arm_spec"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_graphs = R.load_graphs("train")
    assert len(train_graphs) == 5000
    # exact first formal batch: same order generator/seeding as formal training
    rng_state = torch.get_rng_state().clone()
    order_gen = torch.Generator().manual_seed(seed)
    perm = R.epoch_permutation(len(train_graphs), order_gen)
    idxs = perm[:8]
    batch = Batch.from_data_list([train_graphs[i] for i in idxs]).to(device)
    n_atoms = int(batch.pos.shape[0])
    assert n_atoms == 8 * 192, n_atoms
    init_ckpt = R.ROOT / p["initial_checkpoints"][seed_name]
    results = {
        "event": "production_smoke",
        "seed_name": seed_name, "seed": seed,
        "initial_checkpoint": str(init_ckpt.relative_to(R.ROOT)),
        "initial_checkpoint_sha256": R.sha256_file(init_ckpt),
        "batch_graphs": 8, "batch_atoms": n_atoms,
        "n_edges": int(batch.edge_index.shape[1]),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "arms": {},
        "formal_first_fwd_loss": None,
    }
    formal_curve = R.ROOT / f"runs/round16_16b_{seed_name}_R16_Rev1/training_curve.jsonl"
    if formal_curve.exists():
        results["formal_first_fwd_loss"] = json.loads(formal_curve.read_text().splitlines()[0])["fwd_loss"]
    for arm, arm_spec in arm_specs.items():
        payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        init_cfg = payload["config"]
        model = T16.RelationalTransition(
            init_cfg["model"], rms_targets=tuple(init_cfg["normalization"]["rms_targets"]))
        model.load_state_dict(payload["model"], strict=True)
        model.to(device)
        params = list(model.parameters())
        mass_scales = tuple(init_cfg["normalization"]["mass_weighted"]["rms_targets"])
        cutoff = float(init_cfg["model"]["cutoff_angstrom"])
        proposal_weight = float(p["loss"]["proposal_weight"])
        opt_cfg = p["optimizer"]
        optimizer = torch.optim.AdamW(
            params, lr=float(opt_cfg["lr"]), betas=tuple(opt_cfg["betas"]),
            eps=float(opt_cfg["eps"]), weight_decay=float(opt_cfg["weight_decay"]),
            amsgrad=bool(opt_cfg["amsgrad"]))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(seed)
        arm_out = {"updates": [], "arm_spec": arm_spec}
        n_updates = 2
        t0 = time.time()
        for update in (1, 2):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            out_fwd = model(batch)
            loss_fwd, _ = TR.mass_weighted_objective(model, out_fwd, batch, mass_scales, proposal_weight)
            fwd_calls = 1
            if arm_spec.get("time_reversal_aug", False):
                rev_batch = T16.build_reversed_supervised_batch(batch, cutoff)
                out_rev = model(rev_batch)
                loss_rev_sup, _ = TR.mass_weighted_objective(
                    model, out_rev, rev_batch, mass_scales, proposal_weight)
                sup_loss = 0.5 * (loss_fwd + loss_rev_sup)
                fwd_calls += 1
            else:
                loss_rev_sup = torch.zeros_like(loss_fwd)
                sup_loss = loss_fwd
            k = int(arm_spec.get("rev_k_steps", 0))
            every = int(arm_spec.get("rev_every_updates", 0))
            w = float(arm_spec.get("rev_weight", 0.0))
            do_rev = k > 0 and every > 0 and (update % every == 0)
            rev_metrics = None
            if do_rev:
                rev_loss, rev_metrics = T16.differentiable_trev_cycle_loss(
                    model, batch, k_steps=k, mass_scales=mass_scales, cutoff=cutoff,
                    use_checkpointing=bool(arm_spec.get("use_checkpointing", True)))
                fwd_calls += 2 * k
                total_loss = sup_loss + w * rev_loss
            else:
                total_loss = sup_loss
            assert bool(torch.isfinite(total_loss))
            total_loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip"])))
            assert math.isfinite(gn)
            n_with_grad = sum(1 for q in params if q.grad is not None and bool(torch.isfinite(q.grad).all()))
            n_params = sum(q.numel() for q in params)
            n_grad_entries = sum(int(q.grad.numel()) for q in params if q.grad is not None)
            nonzero_grad = sum(int((q.grad != 0).sum()) for q in params if q.grad is not None)
            optimizer.step()
            row = {
                "update": update, "total_loss": float(total_loss.detach()),
                "fwd_loss": float(loss_fwd.detach()),
                "rev_sup_loss": float(loss_rev_sup.detach()),
                "rev_executed": bool(do_rev), "grad_norm": gn,
                "params_with_grad": n_with_grad, "n_params": n_params,
                "grad_entries": n_grad_entries, "nonzero_grad_entries": nonzero_grad,
                "forward_calls": fwd_calls,
                "peak_cuda_mem_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            }
            if rev_metrics:
                row.update(rev_metrics)
            arm_out["updates"].append(row)
        arm_out["elapsed_s"] = time.time() - t0
        arm_out["finite_all"] = all(math.isfinite(r["total_loss"]) and math.isfinite(r["grad_norm"])
                                    for r in arm_out["updates"])
        results["arms"][arm] = arm_out
        print(json.dumps({"event": "arm_smoke_done", "arm": arm, **{
            k: arm_out[k] for k in ("elapsed_s", "finite_all")},
            "peak_mem_GB": arm_out["updates"][-1]["peak_cuda_mem_bytes"] / 2**30 if arm_out["updates"][-1]["peak_cuda_mem_bytes"] else None,
            "fwd_loss_u1": arm_out["updates"][0]["fwd_loss"]}), flush=True)
    # first-step equivalence vs completed formal seed2 Rev1
    if results["formal_first_fwd_loss"] is not None:
        obs = results["arms"]["R16_Rev1"]["updates"][0]["fwd_loss"]
        results["rel_diff_vs_formal_update1"] = abs(obs - results["formal_first_fwd_loss"]) / max(
            abs(results["formal_first_fwd_loss"]), 1e-30)
    out = R.OUT / "production_16b_smoke.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(json.dumps({"event": "production_smoke_done", "out": str(out),
                      "rel_diff_vs_formal_update1": results.get("rel_diff_vs_formal_update1")}, indent=2))


if __name__ == "__main__":
    main()
