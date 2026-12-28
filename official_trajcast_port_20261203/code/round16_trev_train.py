"""Round-16 Workstream 16B: Differentiable Multi-Step Time-Reversal BPTT (T-Rev-BPTT).

Apple-to-apple falsifiable test on the exact frozen Round-11 Water B seeds
(seed1/seed2/seed3) with fixed 5,000-update budget (matching Round-15 T0/T1/T2):
  * R16_Aug : 1-step supervised + 1-step time-reversal data augmentation
              (q1, -v1) -> (q0, -v0) on the exact official TRAIN pairs.
  * R16_Rev1: R16_Aug + differentiable K=1 (2-step) cycle-reversibility loss
              F(R(F(q0, v0))) == R(q0, v0), every update.
  * R16_Rev2: R16_Aug + differentiable K=2 (4-step) cycle-reversibility loss
              F^2(R(F^2(q0, v0))) == R(q0, v0), every 2nd update.

Zero external trajectory data, zero finite-sample batch-8 statistical noise floor,
zero 1000-step unthermostatted OOD drift. Gradients flow through all 2K steps
via exact periodic-box differentiable wrapping and cumulative unwrapped displacement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
import train_relational as TR
from relational_transition import RelationalTransition

EXPECTED_PARAMS = 2365642


class ArmFailure(RuntimeError):
    pass


def load_b_model(ckpt_path: Path, device: torch.device):
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(
        cfg["model"],
        rms_targets=tuple(cfg["normalization"]["rms_targets"]),
    )
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint load mismatch: {missing} {unexpected}")
    model.to(device)
    return model, payload


def _extract_graph_cells(batch) -> list[torch.Tensor]:
    n_graphs = int(batch.num_graphs)
    c = batch.cell
    if c.ndim == 2 and c.shape[0] == 3 * n_graphs:
        return [c[3 * g:3 * g + 3] for g in range(n_graphs)]
    if c.ndim == 3 and c.shape[0] == n_graphs:
        return [c[g] for g in range(n_graphs)]
    if c.ndim == 2 and tuple(c.shape) == (3, 3):
        return [c] * n_graphs
    raise ValueError(f"unexpected batch.cell shape {tuple(c.shape)} for {n_graphs} graphs")


def _rebuild_batched_edges(pos_wrapped: torch.Tensor, batch_vec: torch.Tensor,
                           cells: list[torch.Tensor], cutoff: float):
    """Rebuild exact periodic edge_index [2,E] and shifts [E,3] for a PyG batch."""
    edge_parts = []
    shift_parts = []
    offset = 0
    for g, cell in enumerate(cells):
        idx = torch.where(batch_vec == g)[0]
        n = int(idx.numel())
        ei, sh = R.periodic_edges_single(pos_wrapped[idx], cell, cutoff)
        edge_parts.append(ei + offset)
        shift_parts.append(sh)
        offset += n
    return torch.cat(edge_parts, dim=1), torch.cat(shift_parts, dim=0)


def _wrap_batched_pos_diff(pos: torch.Tensor, batch_vec: torch.Tensor,
                           cells: list[torch.Tensor]) -> torch.Tensor:
    parts = []
    for g, cell in enumerate(cells):
        idx = torch.where(batch_vec == g)[0]
        parts.append(R.wrap_box_differentiable(pos[idx], cell))
    return torch.cat(parts, dim=0)


def build_reversed_supervised_batch(batch, cutoff: float):
    """Construct exact time-reversed 1-step supervised batch: (q1, -v1) -> (-dq, -v0)."""
    cells = _extract_graph_cells(batch)
    q1_wrapped = _wrap_batched_pos_diff((batch.pos + batch.displacements).detach(), batch.batch, cells)
    edge_index_rev, shifts_rev = _rebuild_batched_edges(q1_wrapped, batch.batch, cells, cutoff)
    # Preserve the original batch class (AtomicGraphBatch) so official-model
    # methods such as compute_edge_vectors() remain available; targets are raw
    # clones taken before any model forward that may mutate them in place.
    rev = batch.clone()
    rev.pos = q1_wrapped
    rev.velocities = -batch.update_velocities.detach().clone()
    rev.displacements = -batch.displacements.detach().clone()
    rev.update_velocities = -batch.velocities.detach().clone()
    rev.edge_index = edge_index_rev
    rev.shifts = shifts_rev
    for stale in ("edge_vectors", "edge_lengths", "target"):
        if stale in rev.to_dict():
            del rev[stale]
    return rev


def _make_step_data(pos_t: torch.Tensor, vel_t: torch.Tensor, edge_index: torch.Tensor,
                    shifts: torch.Tensor, template_batch):
    step_data = Data(
        pos=pos_t,
        velocities=vel_t,
        atomic_numbers=template_batch.atomic_numbers,
        atomic_masses=template_batch.atomic_masses,
        cell=template_batch.cell,
        batch=template_batch.batch,
        edge_index=edge_index,
        shifts=shifts,
        num_graphs=template_batch.num_graphs,
    )
    if getattr(template_batch, "timestep", None) is not None:
        step_data.timestep = template_batch.timestep
    return step_data


def differentiable_trev_cycle_loss(
    model: RelationalTransition,
    batch,
    k_steps: int,
    mass_scales: tuple[float, float],
    cutoff: float,
    use_checkpointing: bool = True,
):
    """Differentiable 2K-step time-reversal cycle consistency loss.

    Forward K steps: (q_0, v_0) -> ... -> (q_K, v_K), accumulating unwrapped cum_dq.
    Time-reversal:   (q_K, -v_K).
    Backward K steps: (q_K, -v_K) -> ... -> (q_hat_0, -v_hat_0), accumulating cum_dq.
    Exact Hamiltonian identity: cum_dq == 0 and (-v_rev) - v_0 == 0.
    """
    cells = _extract_graph_cells(batch)
    batch_vec = batch.batch
    q0 = batch.pos.detach()
    v0 = batch.velocities.detach()

    def _one_step(q_in: torch.Tensor, v_in: torch.Tensor, ei: torch.Tensor, sh: torch.Tensor):
        step_data = _make_step_data(q_in, v_in, ei, sh, batch)
        out = model(step_data)
        return out["displacements"], out["velocities"]

    q_cur = q0
    v_cur = v0
    cum_dq = torch.zeros_like(q0)

    # Forward K steps
    for step_idx in range(k_steps):
        if step_idx == 0:
            ei, sh = batch.edge_index, batch.shifts
        else:
            ei, sh = _rebuild_batched_edges(q_cur.detach(), batch_vec, cells, cutoff)
        if use_checkpointing and torch.is_grad_enabled():
            dq_step, v_next = grad_checkpoint(_one_step, q_cur, v_cur, ei, sh, use_reentrant=False)
        else:
            dq_step, v_next = _one_step(q_cur, v_cur, ei, sh)
        cum_dq = cum_dq + dq_step
        q_cur = _wrap_batched_pos_diff(q_cur + dq_step, batch_vec, cells)
        v_cur = v_next

    # Time-reversal involution: (q_K, v_K) -> (q_K, -v_K)
    v_cur = -v_cur

    # Backward K steps
    for _ in range(k_steps):
        ei, sh = _rebuild_batched_edges(q_cur.detach(), batch_vec, cells, cutoff)
        if use_checkpointing and torch.is_grad_enabled():
            dq_step, v_next = grad_checkpoint(_one_step, q_cur, v_cur, ei, sh, use_reentrant=False)
        else:
            dq_step, v_next = _one_step(q_cur, v_cur, ei, sh)
        cum_dq = cum_dq + dq_step
        q_cur = _wrap_batched_pos_diff(q_cur + dq_step, batch_vec, cells)
        v_cur = v_next

    err_q = cum_dq
    err_v = (-v_cur) - v0

    sqrt_m = torch.sqrt(batch.atomic_masses.reshape(-1))[:, None]
    loss_q = ((sqrt_m * err_q) / mass_scales[0]).square().mean()
    loss_v = ((sqrt_m * err_v) / mass_scales[1]).square().mean()
    rev_loss = 0.5 * (loss_q + loss_v)

    metrics = {
        "rev_loss": float(rev_loss.detach()),
        "rev_pos_rmse_A": float(err_q.detach().square().mean().sqrt()),
        "rev_vel_rmse_A_fs": float(err_v.detach().square().mean().sqrt()),
    }
    return rev_loss, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", choices=["seed1", "seed2", "seed3"], required=True)
    ap.add_argument("--arm", choices=["R16_Aug", "R16_Rev1", "R16_Rev2"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-updates", type=int, default=0)
    ap.add_argument("--smoke-run-dir", type=Path, default=None)
    args = ap.parse_args()

    cfg = R.load_config()
    p = cfg["workstream_16b_trev_bptt"]
    arm_spec = p["arm_spec"][args.arm]
    seed_name = args.seed
    seed = int(p["seeds"][seed_name])
    updates = int(args.smoke_updates) if args.smoke_updates else int(p["updates_per_arm"])
    batch_size = int(p["batch_size"])
    smoke = bool(args.smoke_updates)

    run_id = f"round16_16b_{seed_name}_{args.arm}"
    if smoke:
        run_dir = args.smoke_run_dir or (R.ROOT / "runs" / f"SMOKE_{run_id}")
    else:
        run_dir = R.ROOT / "runs" / run_id
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty run dir {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        torch.cuda.set_device(idx)
        device = torch.device("cuda", idx)

    init_ckpt = R.ROOT / p["initial_checkpoints"][seed_name]
    model, payload = load_b_model(init_ckpt, device)
    params = list(model.parameters())
    n_params = sum(param.numel() for param in params)
    if n_params != EXPECTED_PARAMS:
        raise RuntimeError(f"unexpected parameter count {n_params} != {EXPECTED_PARAMS}")

    init_cfg = payload["config"]
    rms_targets = tuple(init_cfg["normalization"]["rms_targets"])
    mass_scales = tuple(init_cfg["normalization"]["mass_weighted"]["rms_targets"])
    cutoff = float(init_cfg["model"]["cutoff_angstrom"])
    proposal_weight = float(p["loss"]["proposal_weight"])

    metadata = {
        "round": 16,
        "workstream": "16B_trev_bptt",
        "run_id": run_id,
        "seed_name": seed_name,
        "seed": seed,
        "arm": args.arm,
        "arm_spec": arm_spec,
        "updates_planned": updates,
        "batch_size": batch_size,
        "initial_checkpoint": str(init_ckpt.relative_to(R.ROOT)),
        "initial_checkpoint_sha256": R.sha256_file(init_ckpt),
        "initial_state_sha256": R.state_sha(model.state_dict()),
        "parameters": n_params,
        "rms_targets": list(rms_targets),
        "mass_weighted_scales": list(mass_scales),
        "proposal_weight": proposal_weight,
        "optimizer": p["optimizer"],
        "precision": "fp32_native",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "config_sha256": R.sha256_file(R.CONFIG),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    R.write_json(run_dir / "metadata.json", metadata)

    graphs = R.load_graphs("train")
    steps_per_epoch = len(graphs) // batch_size
    epochs = max(1, (updates + steps_per_epoch - 1) // steps_per_epoch)
    order_gen = torch.Generator().manual_seed(seed)

    opt_cfg = p["optimizer"]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        amsgrad=bool(opt_cfg["amsgrad"]),
    )

    curve_path = run_dir / "training_curve.jsonl"
    curve_path.write_text("")
    t_start = time.time()
    total_updates = 0
    rev_events = 0
    clipped_count = 0
    max_grad_norm_seen = 0.0
    forward_calls_total = 0
    backward_calls_total = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for epoch in range(epochs):
            perm = R.epoch_permutation(len(graphs), order_gen)
            for bi in range(steps_per_epoch):
                update = total_updates + 1
                if update > updates:
                    break
                idxs = perm[bi * batch_size:(bi + 1) * batch_size]
                batch = Batch.from_data_list([graphs[i] for i in idxs]).to(device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                fwd_calls_update = 0

                # 1. Forward 1-step supervised loss
                out_fwd = model(batch)
                fwd_calls_update += 1
                loss_fwd, _ = TR.mass_weighted_objective(
                    model, out_fwd, batch, mass_scales, proposal_weight
                )

                # 2. Time-reversal 1-step supervised augmentation
                if arm_spec.get("time_reversal_aug", False):
                    rev_batch = build_reversed_supervised_batch(batch, cutoff)
                    out_rev = model(rev_batch)
                    fwd_calls_update += 1
                    loss_rev_sup, _ = TR.mass_weighted_objective(
                        model, out_rev, rev_batch, mass_scales, proposal_weight
                    )
                    sup_loss = 0.5 * (loss_fwd + loss_rev_sup)
                else:
                    loss_rev_sup = torch.zeros_like(loss_fwd)
                    sup_loss = loss_fwd

                # 3. Differentiable 2K-step time-reversal cycle consistency
                k_steps = int(arm_spec.get("rev_k_steps", 0))
                rev_every = int(arm_spec.get("rev_every_updates", 0))
                rev_weight = float(arm_spec.get("rev_weight", 0.0))
                do_rev = k_steps > 0 and rev_every > 0 and (update % rev_every == 0)
                if do_rev:
                    rev_loss, rev_metrics = differentiable_trev_cycle_loss(
                        model,
                        batch,
                        k_steps=k_steps,
                        mass_scales=mass_scales,
                        cutoff=cutoff,
                        use_checkpointing=bool(arm_spec.get("use_checkpointing", True)),
                    )
                    fwd_calls_update += 2 * k_steps
                    total_loss = sup_loss + rev_weight * rev_loss
                    rev_events += 1
                else:
                    rev_metrics = None
                    total_loss = sup_loss

                if not bool(torch.isfinite(total_loss)):
                    raise ArmFailure(f"non-finite total loss at update {update}")

                total_loss.backward()
                backward_calls_update = 1
                forward_calls_total += fwd_calls_update
                backward_calls_total += backward_calls_update
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip"])))
                if not math.isfinite(grad_norm):
                    raise ArmFailure(f"non-finite grad norm at update {update}")
                clipped = bool(grad_norm > float(opt_cfg["grad_clip"]))
                if clipped:
                    clipped_count += 1
                max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
                optimizer.step()
                total_updates = update

                if update == 1 or update % 50 == 0 or update == updates:
                    row = {
                        "update": update,
                        "epoch": epoch + 1,
                        "total_loss": float(total_loss.detach()),
                        "fwd_loss": float(loss_fwd.detach()),
                        "rev_sup_loss": float(loss_rev_sup.detach()),
                        "grad_norm": grad_norm,
                        "elapsed_s": time.time() - t_start,
                        "clipped": clipped,
                        "rev_executed": bool(rev_metrics is not None),
                        "forward_calls": int(fwd_calls_update),
                        "backward_calls": int(backward_calls_update),
                        "peak_cuda_mem_bytes": (int(torch.cuda.max_memory_allocated(device))
                                                if device.type == "cuda" else None),
                    }
                    if rev_metrics is not None:
                        row.update(rev_metrics)
                    with open(curve_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    if update == 1 or update % 500 == 0 or update == updates:
                        print(json.dumps(row), flush=True)
            if total_updates >= updates:
                break

        elapsed = time.time() - t_start
        # Fixed final step evaluation on VAL1250 only (no TEST)
        val_graphs = R.load_graphs("val")
        val_metrics = R.evaluate_val_rmse(model, val_graphs, device=device, batch_size=batch_size)

        final_payload = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "config": init_cfg,
            "normalization": init_cfg["normalization"],
            "epoch": epochs - 1,
            "optimizer_steps": total_updates,
            "round16_metadata": {
                "workstream": "16B_trev_bptt",
                "seed_name": seed_name,
                "arm": args.arm,
                "arm_spec": arm_spec,
                "rev_events": rev_events,
                "val_metrics": val_metrics,
                "elapsed_seconds": elapsed,
            },
        }
        ckpt_out = run_dir / "final.pt"
        R.atomic_save(final_payload, ckpt_out)
        mechanism_summary = {
            "run_id": run_id,
            "arm": args.arm,
            "arm_spec": arm_spec,
            "updates": total_updates,
            "rev_events": rev_events,
            "lambda_rev_weight": float(arm_spec.get("rev_weight", 0.0)),
            "k_steps": int(arm_spec.get("rev_k_steps", 0)),
            "forward_calls_total": int(forward_calls_total),
            "backward_calls_total": int(backward_calls_total),
            "forward_calls_per_update_mean": (float(forward_calls_total) / max(total_updates, 1)),
            "clipped_count": int(clipped_count),
            "clipping_frequency": (float(clipped_count) / max(total_updates, 1)),
            "max_grad_norm_seen": float(max_grad_norm_seen),
            "wall_time_seconds": float(elapsed),
            "peak_cuda_mem_bytes": (int(torch.cuda.max_memory_allocated(device))
                                    if device.type == "cuda" else None),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "logged_rows_for_mechanism": "training_curve.jsonl (every 50 updates; final row always logged)",
        }
        if device.type == "cuda":
            mechanism_summary["max_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
        R.write_json(run_dir / "mechanism_summary.json", mechanism_summary)
        summary = {
            "status": "completed",
            "run_id": run_id,
            "seed_name": seed_name,
            "arm": args.arm,
            "updates": total_updates,
            "rev_events": rev_events,
            "elapsed_seconds": elapsed,
            "val_metrics": val_metrics,
            "final_checkpoint": str(ckpt_out),
            "final_state_sha256": R.state_sha(final_payload["model"]),
            "mechanism_summary": mechanism_summary,
        }
        R.write_json(run_dir / "training_complete.json", summary)
        print(json.dumps({"event": "16b_complete", **summary}), flush=True)
    except Exception as exc:
        fail = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "update": total_updates,
            "traceback": traceback.format_exc(),
        }
        R.write_json(run_dir / "failure.json", fail)
        raise


if __name__ == "__main__":
    main()
