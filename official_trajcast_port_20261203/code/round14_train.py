"""Round-14 training: R14-FP64 vs R14-L2, seed1, exactly 60,000 steps per arm.

Shared protocol identical to P0_seed1 / Round-13:
  * seed 20261204, global batch size 8, Official Water P:64 cache
    (5000/1250/1000), 5 fs horizon, 6 A cutoff
  * mass_weighted endpoint loss + proposal_weight 0.02
  * AdamW(lr=3e-4, weight_decay=0, amsgrad=True), grad clip 10.0
  * 100,000-step warmup_cosine schedule (warmup=2500, peak=3e-4, min=1e-5),
    stopped exactly at optimizer step 60,000 with full resumable state
  * VAL1250 unweighted endpoint final-loss evaluation every 2,500 steps,
    fixed snapshots 25k/40k/60k and global best.pt by VAL1250 selection.

Only the arm differs: native float64 for R14-FP64, native float32 + e3nn
0e+1o+2e block for R14-L2.

Optional data-parallel execution (transparent in metadata) keeps the SAME
global batch size 8 and exact global sampling order: each epoch's global
permutation is reproduced identically on every rank and contiguous rank
slices are weighted so DDP gradient averaging equals the single-batch-8
gradient.  World size 1 is the plain single-GPU path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R
import train_relational as TR
from relational_transition import endpoint_loss_components


STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def split_batch_sizes(global_batch: int, world_size: int):
    base, rem = divmod(int(global_batch), int(world_size))
    sizes = [base + (1 if r < rem else 0) for r in range(world_size)]
    assert sum(sizes) == int(global_batch) and all(s >= 1 for s in sizes)
    return sizes


def epoch_permutation(n, generator):
    """Match torch DataLoader: one base-seed draw then randperm per epoch."""
    _ = torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.randperm(n, generator=generator).tolist()


def batch_from_indices(graphs, indices):
    return Batch.from_data_list([graphs[i] for i in indices])


def raw_grad_norm(params):
    total = None
    for p in params:
        if p.grad is None:
            continue
        sq = p.grad.detach().float().square().sum()
        total = sq if total is None else total + sq
    if total is None:
        return 0.0, False
    norm = float(total.sqrt().item())
    if not math.isfinite(norm):
        return float("inf"), True
    return norm, False


@torch.no_grad()
def evaluate_val(model, val_graphs, device, batch_size=8):
    """Exact Round-13 VAL1250 evaluation definitions (global atom RMSE etc.)."""
    model.eval()
    n_graphs = 0
    pos_sq = 0.0; vel_sq = 0.0
    Hp_sq = 0.0; Hp_n = 0; Op_sq = 0.0; Op_n = 0
    Hv_sq = 0.0; Hv_n = 0; Ov_sq = 0.0; Ov_n = 0
    pos_mae = 0.0; vel_mae = 0.0
    n_atoms = 0
    final_loss = 0.0; prop_loss = 0.0
    final_pos_norm = 0.0; final_vel_norm = 0.0
    prop_pos_norm = 0.0; prop_vel_norm = 0.0
    for start in range(0, len(val_graphs), batch_size):
        graphs = val_graphs[start:start + batch_size]
        batch = Batch.from_data_list(graphs).to(device, non_blocking=True)
        out = model(batch)
        pieces = endpoint_loss_components(
            model, out, batch.displacements, batch.update_velocities)
        n = int(batch.num_graphs)
        n_graphs += n
        eq = out["displacements"] - batch.displacements
        ev = out["velocities"] - batch.update_velocities
        pos_sq += float(eq.square().sum())
        vel_sq += float(ev.square().sum())
        pos_mae += float(eq.abs().sum())
        vel_mae += float(ev.abs().sum())
        z = batch.atomic_numbers.reshape(-1).long()
        H, O = z == 1, z == 8
        Hp_sq += float(eq[H].square().sum()); Hp_n += int(H.sum()) * 3
        Op_sq += float(eq[O].square().sum()); Op_n += int(O.sum()) * 3
        Hv_sq += float(ev[H].square().sum()); Hv_n += int(H.sum()) * 3
        Ov_sq += float(ev[O].square().sum()); Ov_n += int(O.sum()) * 3
        final_loss += float(pieces["final"]) * n
        prop_loss += float(pieces["proposal"]) * n
        final_pos_norm += float(pieces["final_position"]) * n
        final_vel_norm += float(pieces["final_velocity"]) * n
        prop_pos_norm += float(pieces["proposal_position"]) * n
        prop_vel_norm += float(pieces["proposal_velocity"]) * n
        n_atoms += int(eq.numel())
    if n_atoms == 0:
        raise RuntimeError("empty validation set")
    return {
        "n_frames": n_graphs,
        "position_RMSE_A": math.sqrt(pos_sq / n_atoms),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq / n_atoms),
        "position_MAE_A": pos_mae / n_atoms,
        "velocity_MAE_A_fs": vel_mae / n_atoms,
        "H_position_RMSE_A": math.sqrt(Hp_sq / max(Hp_n, 1)),
        "O_position_RMSE_A": math.sqrt(Op_sq / max(Op_n, 1)),
        "H_velocity_RMSE_A_fs": math.sqrt(Hv_sq / max(Hv_n, 1)),
        "O_velocity_RMSE_A_fs": math.sqrt(Ov_sq / max(Ov_n, 1)),
        "selection_loss": final_loss / n_graphs,
        "endpoint_selection_loss": final_loss / n_graphs,
        "proposal_loss": prop_loss / n_graphs,
        "normalized_position_MSE": final_pos_norm / n_graphs,
        "normalized_velocity_MSE": final_vel_norm / n_graphs,
        "proposal_normalized_position_MSE": prop_pos_norm / n_graphs,
        "proposal_normalized_velocity_MSE": prop_vel_norm / n_graphs,
    }


def worker_main(args, rank, world_size, devices, port):
    cfg = R.load_config(args.config)
    arm = args.arm
    arm_spec = cfg["arms"][arm]
    paths = R.arm_paths(arm, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else paths["run_dir"]
    stop_step = int(args.stop_step) if args.stop_step is not None else R.STOP_STEP
    global STOP
    STOP = False
    distributed = world_size > 1
    expected_dtype = torch.float64 if arm == "R14-FP64" else torch.float32
    local_device_index = int(devices[rank])
    device = torch.device(f"cuda:{local_device_index}" if torch.cuda.is_available() else "cpu")

    if distributed:
        import torch.distributed as dist
        if torch.cuda.is_available():
            torch.cuda.set_device(local_device_index)
        torch.distributed.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank, world_size=world_size,
            timeout=timedelta(hours=2),
            device_id=torch.device(f"cuda:{local_device_index}")
            if torch.cuda.is_available() else None)
    else:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_device_index)

    # Deterministic initialization identical on all ranks.
    seed = R.SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)

    preflight_path = R.OUT / "preflight_audit.json"
    if not preflight_path.exists():
        raise FileNotFoundError(preflight_path)
    preflight = R.read_json(preflight_path)
    if not preflight.get("pass"):
        raise RuntimeError("Round-14 preflight audit has not passed")

    if rank == 0:
        if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
            raise FileExistsError(f"refusing to overwrite non-empty run dir {run_dir}")
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    resume_payload = None
    if args.resume:
        lp = run_dir / "last.pt"
        if not lp.exists():
            raise FileNotFoundError(lp)
        resume_payload = torch.load(str(lp), map_location="cpu", weights_only=False)
        if resume_payload.get("arm") != arm:
            raise ValueError("resume arm mismatch")
        if int(resume_payload.get("seed", -1)) != seed:
            raise ValueError("resume seed mismatch")

    # ------------------------------------------------------------------
    # Data: all ranks need train split; only rank0 keeps validation split.
    # ------------------------------------------------------------------
    train_graphs = R.load_graphs(R.CACHE, "train", expected_dtype, cfg)
    val_graphs = R.load_graphs(R.CACHE, "val", expected_dtype, cfg) if rank == 0 else None
    split_sizes = split_batch_sizes(R.BATCH_SIZE, world_size)
    rank_offset = sum(split_sizes[:rank])
    local_bs = split_sizes[rank]
    if local_bs != R.BATCH_SIZE // world_size or (R.BATCH_SIZE % world_size != 0):
        # unequal splits are still supported with exact loss weighting; record
        pass

    # ------------------------------------------------------------------
    # Model / optimizer / scheduler
    # ------------------------------------------------------------------
    run_cfg = R.dump_run_config(arm, cfg)
    run_cfg["arm"] = arm
    run_cfg["precision"] = arm_spec["precision"]
    run_cfg["precision_mode"] = arm_spec["precision_mode"]
    run_cfg["seed"] = seed
    run_cfg["stop_step"] = stop_step
    run_cfg["total_scheduler_steps"] = R.TOTAL_SCHEDULER_STEPS
    model = R.build_model(
        arm, cfg, cfg["normalization"]["rms_targets"], alpha=1.0, beta=1.0)
    model = model.to(device=device, dtype=expected_dtype)
    init_state_sha = R.state_dict_sha256(model.state_dict())
    params = list(model.parameters())
    parameter_count = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(
        params, lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["optimizer"]["weight_decay"]),
        amsgrad=bool(cfg["training"]["optimizer"]["amsgrad"]))
    lr = float(cfg["training"]["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: R.scheduler_multiplier(
            step, cfg["training"]["scheduler"], lr))
    generator = torch.Generator().manual_seed(seed)

    # Verify sampling alignment on the global first batch (all ranks compute
    # local signature; rank0 also computes full global signature).
    gen_check = torch.Generator().manual_seed(seed)
    perm_first = epoch_permutation(len(train_graphs), gen_check)
    expected_signature = R.read_json(
        R.ROOT / "runs/round13_P0_seed1/metadata.json")["first_batch_sha256"]
    global_first_batch = batch_from_indices(train_graphs, perm_first[:R.BATCH_SIZE])
    global_first_sig = R.batch_signature(global_first_batch, cast_floating_to=torch.float32)
    if global_first_sig != expected_signature:
        raise RuntimeError("global first-batch sampling signature mismatch")
    local_first = batch_from_indices(
        train_graphs, perm_first[rank_offset:rank_offset + local_bs])
    local_first_sig = R.batch_signature(local_first)
    local_first_dtypes = {
        k: str(v.dtype) for k, v in local_first.to_dict().items() if torch.is_tensor(v)
    }
    del global_first_batch, local_first

    optimizer_steps = 0
    epoch = 0
    best_loss = float("inf")
    best_step = None
    best_record = None
    elapsed_before = 0.0
    t_start = time.time()
    metadata = None
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer"])
        for state in optimizer.state.values():
            for k, v in list(state.items()):
                if torch.is_tensor(v):
                    state[k] = v.cpu() if k == "step" else v.to(device)
        scheduler.load_state_dict(resume_payload["scheduler"])
        torch.set_rng_state(resume_payload["rng"])
        if torch.cuda.is_available() and resume_payload.get("cuda_rng"):
            torch.cuda.set_rng_state_all(resume_payload["cuda_rng"])
        np.random.set_state(resume_payload["numpy_rng"])
        random.setstate(resume_payload["python_rng"])
        generator.set_state(resume_payload["loader_rng"])
        optimizer_steps = int(resume_payload["optimizer_steps"])
        epoch = optimizer_steps // (len(train_graphs) // R.BATCH_SIZE)
        best_loss = float(resume_payload.get("best", float("inf")))
        best_step = resume_payload.get("best_step")
        best_record = resume_payload.get("record")
        elapsed_before = float(resume_payload.get("elapsed_seconds", 0.0))
        t_start = time.time() - elapsed_before
        metadata = R.read_json(run_dir / "metadata.json")
        if rank == 0:
            print(json.dumps({"event": "resumed", "arm": arm, "rank": rank,
                              "optimizer_steps": optimizer_steps,
                              "best": best_loss, "best_step": best_step}), flush=True)
    else:
        metadata = {
            "round": 14,
            "arm": arm,
            "run_id": arm_spec["run_id"],
            "seed": seed,
            "seed_name": R.SEED_NAME,
            "precision": arm_spec["precision"],
            "precision_mode": arm_spec["precision_mode"],
            "parameters": parameter_count,
            "init_state_sha256": init_state_sha,
            "normalization_rms_targets": [float(x) for x in cfg["normalization"]["rms_targets"]],
            "normalization_mass_weighted_rms_targets": [
                float(x) for x in cfg["normalization"]["mass_weighted_rms_targets"]],
            "dataset_samples": {"train": len(train_graphs), "val": 1250, "test": 1000},
            "first_batch_sha256_global_cast_fp32": global_first_sig,
            "first_batch_sha256_expected_P0_seed1": expected_signature,
            "first_batch_sha256_rank_local": local_first_sig,
            "rank_local_first_batch_dtypes": local_first_dtypes,
            "scheduler_type": "warmup_cosine",
            "scheduler_total_steps": R.TOTAL_SCHEDULER_STEPS,
            "scheduler_warmup_steps": 2500,
            "scheduler_initial_lr": float(cfg["training"]["scheduler"]["initial_lr"]),
            "scheduler_peak_lr": float(cfg["training"]["scheduler"]["peak_lr"]),
            "scheduler_minimum_lr": float(cfg["training"]["scheduler"]["minimum_lr"]),
            "optimizer": "AdamW(lr=3e-4, wd=0.0, amsgrad=True)",
            "batch_size_global": R.BATCH_SIZE,
            "learning_rate": lr,
            "gradient_clip": R.GRAD_CLIP,
            "proposal_weight": R.PROPOSAL_WEIGHT,
            "loss_mode": "mass_weighted",
            "selection": "unweighted endpoint final loss on official VAL1250",
            "tf32": False,
            "amp": False,
            "stop_step": stop_step,
            "snapshot_steps": R.SNAPSHOT_STEPS,
            "eval_every_steps": R.EVAL_EVERY,
            "steps_per_epoch": len(train_graphs) // R.BATCH_SIZE,
            "model_config": cfg["model_p0"] if arm == "R14-FP64" else cfg["model_l2"],
            "ddp": {
                "enabled": bool(distributed),
                "world_size": world_size,
                "devices": [int(x) for x in devices],
                "rank_device_indices": {str(r): int(devices[r]) for r in range(world_size)},
                "local_batch_sizes": split_sizes,
                "gradient_scaling": "DDP average times world_size*local_bs/global_bs = exact global batch-8 mean gradient",
            },
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "preflight_audit_path": str(preflight_path),
            "preflight_audit_sha256": R.sha256_file(preflight_path),
            "protected_control_hashes": preflight.get("protected_control_hashes_before"),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if rank == 0:
            R.write_json(run_dir / "config.json", run_cfg)
            R.write_json(run_dir / "metadata.json", metadata)
            R.write_json(run_dir / "status.json", {
                "state": "training", "arm": arm, "optimizer_steps": 0,
                "started_at": metadata["created_at"]})
            print(json.dumps({"event": "start", "arm": arm, "run_dir": str(run_dir),
                              "world_size": world_size, "devices": devices,
                              "local_batch_sizes": split_sizes,
                              "parameters": parameter_count,
                              "init_state_sha256": init_state_sha,
                              "first_batch_sha256": global_first_sig,
                              "gpu_name": metadata["gpu_name"]}), flush=True)

    # Wrap in DDP only after optimizer/model are constructed and restored.
    if os.environ.get("ROUND14_DEBUG"):
        print(json.dumps({"dbg": "before_ddp", "rank": rank}), flush=True)
    if distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        forward_model = DDP(model, device_ids=[local_device_index] if device.type == "cuda" else None,
                            find_unused_parameters=False)
    else:
        forward_model = model
    if os.environ.get("ROUND14_DEBUG"):
        print(json.dumps({"dbg": "after_ddp", "rank": rank}), flush=True)

    steps_per_epoch = len(train_graphs) // R.BATCH_SIZE
    curve_path = run_dir / "training_curve.jsonl"
    if rank == 0:
        if args.resume:
            if not curve_path.exists():
                raise FileNotFoundError(curve_path)
            lines = [json.loads(x) for x in curve_path.read_text().splitlines() if x.strip()]
            if not lines or int(lines[-1]["step"]) > optimizer_steps:
                raise ValueError("curve last step inconsistent with resume checkpoint")
        elif curve_path.exists():
            raise FileExistsError(curve_path)

    def make_payload(record, best_loss_value, best_step_value, elapsed_seconds, complete=False):
        return dict(
            arm=arm, variant=arm, seed=seed, precision=arm_spec["precision"],
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), config=run_cfg,
            baseline={"alpha": 1.0, "beta": 1.0, "variant": arm},
            optimizer_steps=int(optimizer_steps), epoch=int(epoch),
            best=float(best_loss_value), best_step=best_step_value,
            record=record, elapsed_seconds=float(elapsed_seconds),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            loader_rng=generator.get_state(), numpy_rng=np.random.get_state(),
            python_rng=random.getstate(), metadata=metadata,
            training_complete=bool(complete), stop_step=int(stop_step),
            scheduler_total_steps=int(R.TOTAL_SCHEDULER_STEPS),
            ddp=metadata.get("ddp"),
        )

    def rank_barrier():
        if distributed:
            dist.barrier()

    def any_flag(flag_tensor):
        if distributed:
            dist.all_reduce(flag_tensor, op=torch.distributed.ReduceOp.MAX)
            return bool(flag_tensor.item())
        return bool(flag_tensor.item())

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    debug = bool(os.environ.get("ROUND14_DEBUG"))
    interval = {
        "loss_sum_local_weighted": 0.0,
        "grad_norm": [],
        "nonfinite": 0,
        "skipped": 0,
        "attempts": 0,
    }
    # For resume at a non-boundary (not expected): skip already completed batches
    # within the current epoch is unnecessary because all checkpoints are saved
    # on 2500-step boundaries (4 full epochs).
    if optimizer_steps % R.EVAL_EVERY != 0:
        raise RuntimeError("resume checkpoint must be on 2500-step evaluation boundary")
    if optimizer_steps % steps_per_epoch != 0:
        raise RuntimeError("resume checkpoint must align with epoch boundary")

    while optimizer_steps < stop_step:
        if STOP:
            break
        if os.environ.get("ROUND14_DEBUG"):
            print(json.dumps({"dbg": "epoch_start", "rank": rank, "epoch": epoch}), flush=True)
        perm = epoch_permutation(len(train_graphs), generator)
        if os.environ.get("ROUND14_DEBUG"):
            print(json.dumps({"dbg": "perm_done", "rank": rank, "epoch": epoch}), flush=True)
        for batch_i in range(steps_per_epoch):
            if STOP or optimizer_steps >= stop_step:
                break
            g0 = batch_i * R.BATCH_SIZE
            global_indices = perm[g0:g0 + R.BATCH_SIZE]
            local_indices = global_indices[rank_offset:rank_offset + local_bs]
            if len(local_indices) != local_bs:
                raise RuntimeError("incomplete local batch slice")
            if debug and rank >= 0:
                print(json.dumps({"dbg": "batch_start", "rank": rank, "step": optimizer_steps,
                                  "local_bs": local_bs}), flush=True)
            batch = batch_from_indices(train_graphs, local_indices).to(
                device, non_blocking=True)
            forward_model.train()
            optimizer.zero_grad(set_to_none=True)
            out = forward_model(batch)
            if debug:
                print(json.dumps({"dbg": "fwd_done", "rank": rank, "step": optimizer_steps}), flush=True)
            local_loss, _pieces = TR.mass_weighted_objective(
                model, out, batch,
                (float(cfg["normalization"]["mass_weighted_rms_targets"][0]),
                 float(cfg["normalization"]["mass_weighted_rms_targets"][1])),
                R.PROPOSAL_WEIGHT)
            # DDP averages gradients over ranks; scale local mean so the
            # average equals the exact global batch-8 atom-mean gradient.
            scale = float(world_size) * float(local_bs) / float(R.BATCH_SIZE)
            loss_for_backward = local_loss * scale
            if debug:
                print(json.dumps({"dbg": "loss_done", "rank": rank, "step": optimizer_steps}), flush=True)
            loss_for_backward.backward()
            if debug:
                print(json.dumps({"dbg": "bwd_done", "rank": rank, "step": optimizer_steps}), flush=True)
            raw_t = torch.nn.utils.clip_grad_norm_(
                params, R.GRAD_CLIP, error_if_nonfinite=False)
            if debug:
                print(json.dumps({"dbg": "clip_done", "rank": rank, "step": optimizer_steps}), flush=True)
            raw_norm = float(raw_t.detach().item())
            nonfinite = (not math.isfinite(raw_norm)) or (not bool(torch.isfinite(local_loss)))
            flag = torch.tensor([1 if nonfinite else 0], dtype=torch.int64, device=device)
            if any_flag(flag):
                interval["nonfinite"] += 1
                interval["skipped"] += 1
                interval["attempts"] += 1
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    print(json.dumps({"event": "nonfinite_gradient",
                                      "arm": arm, "step": optimizer_steps,
                                      "raw_grad_norm": raw_norm}), flush=True)
                continue
            optimizer.step()
            R.cast_optimizer_step_dtype(optimizer, expected_dtype)
            scheduler.step()
            optimizer_steps += 1
            if debug:
                print(json.dumps({"dbg": "opt_done", "rank": rank, "step": optimizer_steps}), flush=True)
            interval["attempts"] += 1
            interval["grad_norm"].append(raw_norm)
            interval["loss_sum_local_weighted"] += (
                float(local_loss.detach().item()) * (float(local_bs) / R.BATCH_SIZE))
            if optimizer_steps % 250 == 0 and rank == 0:
                print(json.dumps({
                    "event": "progress", "arm": arm,
                    "optimizer_steps": optimizer_steps,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_s": time.time() - t_start}), flush=True)
            if optimizer_steps % R.EVAL_EVERY != 0:
                continue

            # ---------------- evaluation boundary ----------------
            step_elapsed = time.time() - t_start
            # Global mean loss over this interval: sum of rank-weighted local sums.
            loss_t = torch.tensor(
                [interval["loss_sum_local_weighted"]], dtype=torch.float64, device=device)
            if distributed:
                dist.all_reduce(loss_t, op=torch.distributed.ReduceOp.SUM)
            n_steps_interval = max(int(interval["attempts"]) - int(interval["skipped"]), 1)
            loss_mean = float(loss_t.item()) / n_steps_interval
            grad_vals = np.asarray(interval["grad_norm"], dtype=np.float64)
            finite_vals = grad_vals[np.isfinite(grad_vals)]
            grad_stats = {
                "n_optimizer_steps": len(interval["grad_norm"]),
                "attempts": int(interval["attempts"]),
                "raw_grad_norm_mean": float(np.mean(finite_vals)) if finite_vals.size else None,
                "raw_grad_norm_p95": float(np.percentile(finite_vals, 95)) if finite_vals.size else None,
                "raw_grad_norm_max": float(np.max(finite_vals)) if finite_vals.size else None,
                "nan_inf_count": int(interval["nonfinite"]),
                "skipped_steps": int(interval["skipped"]),
                "loss_mean": loss_mean,
            }
            # suppress unused helper warning if raw_grad_norm isn't needed
            _ = raw_grad_norm
            rank_barrier()
            if rank == 0:
                val_metrics = evaluate_val(model, val_graphs, device, R.BATCH_SIZE)
                lr_now = float(optimizer.param_groups[0]["lr"])
                improved = val_metrics["selection_loss"] < best_loss
                if improved:
                    best_loss = val_metrics["selection_loss"]
                    best_step = optimizer_steps
                record = {
                    "round": 14, "arm": arm, "variant": arm,
                    "run_id": arm_spec["run_id"], "seed": seed,
                    "step": optimizer_steps, "optimizer_steps": optimizer_steps,
                    "epoch": epoch + 1, "lr": lr_now,
                    "precision": arm_spec["precision"],
                    "interval_loss_mean": loss_mean,
                    "grad_stats": grad_stats,
                    "validation": val_metrics,
                    "improved": bool(improved),
                    "best_step": best_step,
                    "best_validation_selection_loss": float(best_loss),
                    "elapsed_seconds": float(step_elapsed),
                    "ddp_world_size": world_size,
                }
                if improved:
                    best_record = record
                    R.atomic_save(
                        make_payload(record, best_loss, best_step, step_elapsed, False),
                        run_dir / "best.pt")
                    R.write_json(run_dir / "best_meta.json", {
                        "arm": arm, "best_step": best_step,
                        "best_selection_loss": best_loss,
                        "validation": val_metrics,
                        "precision": arm_spec["precision"],
                        "source": arm,
                    })
                R.atomic_save(
                    make_payload(record, best_loss, best_step, step_elapsed, False),
                    run_dir / "last.pt")
                if optimizer_steps in R.SNAPSHOT_STEPS:
                    R.atomic_save(
                        make_payload(record, best_loss, best_step, step_elapsed, False),
                        run_dir / "checkpoints" / f"step_{optimizer_steps:06d}.pt")
                    R.write_json(
                        run_dir / "checkpoints" / f"step_{optimizer_steps:06d}_meta.json",
                        record)
                with curve_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                R.write_json(run_dir / "status.json", {
                    "state": "training", "arm": arm,
                    "optimizer_steps": optimizer_steps, **record,
                    "best_step": best_step, "best_selection_loss": best_loss})
                print(json.dumps({
                    "event": "eval", "arm": arm, "step": optimizer_steps,
                    "lr": lr_now,
                    "val_pos": val_metrics["position_RMSE_A"],
                    "val_vel": val_metrics["velocity_RMSE_A_fs"],
                    "val_H_pos": val_metrics["H_position_RMSE_A"],
                    "val_O_pos": val_metrics["O_position_RMSE_A"],
                    "val_H_vel": val_metrics["H_velocity_RMSE_A_fs"],
                    "val_O_vel": val_metrics["O_velocity_RMSE_A_fs"],
                    "selection_loss": val_metrics["selection_loss"],
                    "grad_mean": grad_stats["raw_grad_norm_mean"],
                    "grad_max": grad_stats["raw_grad_norm_max"],
                    "nan_inf": grad_stats["nan_inf_count"],
                    "improved": bool(improved), "best_step": best_step,
                    "elapsed_s": step_elapsed}), flush=True)
            rank_barrier()
            interval = {
                "loss_sum_local_weighted": 0.0,
                "grad_norm": [], "nonfinite": 0, "skipped": 0, "attempts": 0,
            }
        epoch += 1
        if STOP:
            break

    if optimizer_steps != stop_step:
        # Only possible on interruption; preserve whatever completed.
        if rank == 0:
            R.write_json(run_dir / "status.json", {
                "state": "paused", "arm": arm,
                "optimizer_steps": optimizer_steps})
            print(json.dumps({"event": "paused", "arm": arm,
                              "optimizer_steps": optimizer_steps}), flush=True)
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return 2 if STOP else 3

    if stop_step < R.EVAL_EVERY:
        # Hidden smoke-test path only (never used for formal 60k runs).
        loss_t = torch.tensor(
            [interval["loss_sum_local_weighted"]], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(loss_t, op=torch.distributed.ReduceOp.SUM)
        mean_loss = float(loss_t.item()) / max(int(interval["attempts"]) - int(interval["skipped"]), 1)
        if rank == 0:
            print(json.dumps({
                "event": "smoke_done", "arm": arm, "optimizer_steps": optimizer_steps,
                "mean_loss": mean_loss,
                "grad_mean": float(np.mean(interval["grad_norm"])) if interval["grad_norm"] else None,
                "elapsed_s": time.time() - t_start, "world_size": world_size,
                "local_batch_sizes": split_sizes}), flush=True)
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return 0

    # ---------------- completed exactly stop_step ----------------
    final_elapsed = time.time() - t_start
    if rank == 0:
        if not (run_dir / "last.pt").exists():
            raise RuntimeError("missing last.pt at completion")
        final_payload = torch.load(str(run_dir / "last.pt"), map_location="cpu",
                                   weights_only=False)
        # last.pt was saved at the 60k eval boundary; mark completion copy.
        final_payload = dict(final_payload)
        final_payload["training_complete"] = True
        R.atomic_save(final_payload, run_dir / "final.pt")
        # Ensure snapshot exists for stop step (already saved at boundary).
        final_payload_check = final_payload
        lr_end = float(optimizer.param_groups[0]["lr"])
        expected_end_lr = R.expected_lr(stop_step, cfg)
        if abs(lr_end - expected_end_lr) > 1e-12:
            raise RuntimeError(f"final LR {lr_end} != expected {expected_end_lr}")
        if int(final_payload_check["optimizer_steps"]) != stop_step:
            raise RuntimeError("final optimizer_steps mismatch")
        if int(final_payload_check["scheduler"]["last_epoch"]) != stop_step:
            raise RuntimeError("final scheduler last_epoch mismatch")
        snapshots = {
            str(s): str(run_dir / "checkpoints" / f"step_{s:06d}.pt")
            for s in R.SNAPSHOT_STEPS
        }
        for s, sp in snapshots.items():
            if not Path(sp).exists():
                raise FileNotFoundError(sp)
        summary = {
            "state": "training_completed", "arm": arm,
            "run_id": arm_spec["run_id"], "seed": seed,
            "precision": arm_spec["precision"],
            "precision_mode": arm_spec["precision_mode"],
            "parameters": parameter_count,
            "optimizer_steps": int(optimizer_steps),
            "attempts": int(optimizer_steps),
            "scheduler_last_epoch": int(final_payload_check["scheduler"]["last_epoch"]),
            "scheduler_total_steps": R.TOTAL_SCHEDULER_STEPS,
            "final_lr": lr_end,
            "expected_final_lr": expected_end_lr,
            "stop_step": int(stop_step),
            "best_step": best_step,
            "best_selection_loss": float(best_loss),
            "best_meta": R.read_json(run_dir / "best_meta.json"),
            "final_validation": final_payload_check["record"]["validation"],
            "snapshot_paths": snapshots,
            "best_path": str(run_dir / "best.pt"),
            "last_path": str(run_dir / "last.pt"),
            "final_path": str(run_dir / "final.pt"),
            "artifacts_sha256": {
                "best": R.sha256_file(run_dir / "best.pt"),
                "last": R.sha256_file(run_dir / "last.pt"),
                "final": R.sha256_file(run_dir / "final.pt"),
                **{f"step_{int(s):06d}": R.sha256_file(sp) for s, sp in snapshots.items()},
            },
            "elapsed_seconds": float(final_elapsed),
            "elapsed_minutes": float(final_elapsed / 60.0),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "ddp": metadata.get("ddp"),
            "preflight_audit_sha256": metadata.get("preflight_audit_sha256"),
            "init_state_sha256": init_state_sha,
            "first_batch_sha256_global_cast_fp32": global_first_sig,
        }
        R.write_json(run_dir / "training_complete.json", summary)
        R.write_json(run_dir / "status.json", {"state": "training_completed", **summary})
        print(json.dumps({
            "event": "training_completed", "arm": arm,
            "optimizer_steps": optimizer_steps,
            "best_step": best_step, "best_selection_loss": best_loss,
            "final_val_pos": summary["final_validation"]["position_RMSE_A"],
            "final_val_vel": summary["final_validation"]["velocity_RMSE_A_fs"],
            "final_lr": lr_end,
            "elapsed_minutes": summary["elapsed_minutes"],
        }), flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def spawn_ranks(args, devices, port):
    world_size = len(devices)
    if world_size == 1:
        return worker_main(args, 0, 1, devices, port)
    procs = []
    base_cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--arm", args.arm,
        "--config", str(args.config),
        "--devices", ",".join(str(x) for x in devices),
        "--master-port", str(port),
    ]
    if args.run_dir:
        base_cmd += ["--run-dir", str(args.run_dir)]
    if args.stop_step is not None:
        base_cmd += ["--stop-step", str(args.stop_step)]
    if args.resume:
        base_cmd += ["--resume"]
    for rank in range(world_size):
        cmd = base_cmd + ["--rank", str(rank)]
        procs.append(subprocess.Popen(cmd))
    failed = None
    try:
        while True:
            codes = [p.poll() for p in procs]
            if all(c is not None for c in codes):
                if any(c != 0 for c in codes):
                    failed = codes
                break
            if any(c is not None and c != 0 for c in codes):
                failed = codes
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                break
            time.sleep(1.0)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
    if failed is not None:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=R.ARM_ORDER)
    ap.add_argument("--config", type=Path, default=R.CONFIG_PATH)
    ap.add_argument("--devices", default="0",
                    help="comma-separated CUDA device indices; one rank per device")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--master-port", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--stop-step", type=int, default=None)
    args = ap.parse_args()
    devices = [int(x) for x in args.devices.split(",") if x.strip() != ""]
    if len(set(devices)) != len(devices):
        raise ValueError("duplicate device indices")
    if args.rank is not None:
        if not (0 <= args.rank < len(devices)):
            raise ValueError("rank out of range")
        port = args.master_port or 29517
        worker_main(args, args.rank, len(devices), devices, port)
        return
    port = args.master_port
    if port is None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    spawn_ranks(args, devices, port)


if __name__ == "__main__":
    main()
