"""Round-13 Stage-2 lossless continuation: P0/P3 x seed1/seed2, 25k -> 100k.

Reads read-only Stage-1 stage1_final.pt, restores model+optimizer+scheduler+RNG,
continues the same 100k warmup-cosine schedule, and writes only to independent
runs/round13_stage2_<variant>_<seed>/ directories. Never overwrites Stage 1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13
from round13_model import BaselineRelationalTransition
import train_relational as TR
from round13_train import build_scheduler, evaluate_val, atomic_save, raw_grad_norm, scheduler_multiplier

STOP = False
RUN_LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]


def request_stop(*_):
    global STOP
    STOP = True


def main():
    global STOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=R13.ROOT / "configs/round13_stage2.json")
    ap.add_argument("--variant", required=True, choices=["P0", "P3"])
    ap.add_argument("--seed-name", required=True, choices=R13.SEED_ORDER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    stage2_cfg = R13.read_json(args.config)
    pre = R13.read_json(R13.ROOT / "results/round13_stage2/preflight_resume_audit.json")
    if not pre.get("pass"):
        raise RuntimeError("Stage-2 preflight audit has not passed")
    run_id = f"{args.variant}_{args.seed_name}"
    if run_id not in pre["lines"] or not pre["lines"][run_id].get("sha_matches_large_artifacts"):
        raise RuntimeError(f"preflight missing/invalid for {run_id}")
    stage1_rel = stage2_cfg["stage1_final_paths"][run_id]
    stage1_path = R13.ROOT / stage1_rel
    run_dir = R13.ROOT / stage2_cfg["stage2_run_dirs"][run_id]
    resume_payload = None
    if args.resume:
        lp = run_dir / "last.pt"
        if not lp.exists():
            raise FileNotFoundError(lp)
        resume_payload = torch.load(str(lp), map_location="cpu", weights_only=False)
        if resume_payload.get("baseline", {}).get("variant") != args.variant:
            raise ValueError("resume variant mismatch")
        if int(resume_payload.get("config", {}).get("seed", -1)) != int(stage2_cfg["seeds"][args.seed_name]):
            raise ValueError("resume seed mismatch")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty Stage-2 dir {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    seed = int(stage2_cfg["seeds"][args.seed_name])
    expected_alpha = float(stage2_cfg["variants"][args.variant]["alpha"])
    expected_beta = float(stage2_cfg["variants"][args.variant]["beta"])

    # Verify protected Stage-1 final hash again before reading.
    if R13.sha256_file(stage1_path) != pre["lines"][run_id]["sha256"]:
        raise RuntimeError("Stage-1 final SHA changed after preflight")
    payload = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    alpha = float(payload["baseline"]["alpha"])
    beta = float(payload["baseline"]["beta"])
    if abs(alpha - expected_alpha) > 1e-15 or abs(beta - expected_beta) > 1e-15:
        raise ValueError(f"alpha/beta mismatch: {alpha}/{beta} vs {expected_alpha}/{expected_beta}")
    if int(payload["optimizer_steps"]) != 25000:
        raise ValueError("Stage-1 final is not at step 25000")
    if int(payload["scheduler"]["last_epoch"]) != 25000:
        raise ValueError("Stage-1 scheduler last_epoch != 25000")
    if int(cfg["training"]["scheduler"]["total_scheduler_steps"]) != 100000:
        raise ValueError("Stage-1 total scheduler steps != 100000")
    if [float(x) for x in cfg["normalization"]["rms_targets"]] != [float(x) for x in stage2_cfg["normalization"]["rms_targets"]]:
        raise ValueError("Stage-1 normalization mismatch")
    if [float(x) for x in cfg["normalization"]["mass_weighted_rms_targets"]] != [float(x) for x in stage2_cfg["normalization"]["mass_weighted_rms_targets"]]:
        raise ValueError("Stage-1 mass-weighted normalization mismatch")
    # Attach Stage-2 provenance without changing any numeric settings.
    cfg = dict(cfg)
    cfg["run_id"] = run_id
    cfg["variant"] = args.variant
    cfg["seed_name"] = args.seed_name
    cfg["seed"] = seed
    cfg["stage"] = 2
    cfg["stage2"] = {
        "parent_stage1_final": stage1_rel,
        "parent_stage1_sha256": pre["lines"][run_id]["sha256"],
        "stop_optimizer_step": int(stage2_cfg["training"]["stop_optimizer_step"]),
        "snapshot_steps": [int(x) for x in stage2_cfg["training"]["snapshot_steps"]],
        "added_steps": int(stage2_cfg["training"]["stage2_added_steps_per_run"]),
    }
    cfg_flat = {
        "cache": cfg["dataset"]["cache"],
        "dataset_name": cfg["dataset"]["dataset_name"],
        "atom_type_mapper": cfg["dataset"]["atom_type_mapper"],
        "split_counts": cfg["dataset"]["split_counts"],
        "model": cfg["model"],
        "loss": {"mode": "mass_weighted"},
        "precision": "fp32",
        "batch_size": int(cfg["training"]["batch_size"]),
        "learning_rate": float(cfg["training"]["learning_rate"]),
        "proposal_weight": float(cfg["training"]["proposal_weight"]),
        "gradient_clip": float(cfg["training"]["gradient_clip"]),
        "selection": {"mode": "endpoint"},
        "normalization": cfg["normalization"],
    }

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    except Exception:
        pass
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(json.dumps({"event": "stage2_start", "run_id": run_id,
                      "stage1_final": str(stage1_path), "alpha": alpha, "beta": beta,
                      "device": str(device), "device_name": torch.cuda.get_device_name(0)
                      if device.type == "cuda" else None}), flush=True)

    train = TR.read_graphs(Path(cfg["dataset"]["cache"]), "train", cfg_flat)
    val = TR.read_graphs(Path(cfg["dataset"]["cache"]), "val", cfg_flat)
    model = BaselineRelationalTransition(
        cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
        alpha=alpha, beta=beta).to(device)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["optimizer"]["weight_decay"]),
        amsgrad=bool(cfg["training"]["optimizer"]["amsgrad"]))
    scheduler, scheduler_type = build_scheduler(optimizer, cfg)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=cfg_flat["batch_size"], shuffle=True,
        num_workers=0, pin_memory=True, generator=generator)
    val_loader = DataLoader(
        val, batch_size=cfg_flat["batch_size"], shuffle=False,
        num_workers=0, pin_memory=True)

    # Restore complete Stage-1 (or Stage-2 last on resume) state in resume order.
    state_payload = resume_payload if args.resume else payload
    model.load_state_dict(state_payload["model"], strict=True)
    scheduler.load_state_dict(state_payload["scheduler"])
    optimizer.load_state_dict(state_payload["optimizer"])
    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if torch.is_tensor(v):
                state[k] = v.to(device)
    torch.set_rng_state(state_payload["rng"])
    if torch.cuda.is_available() and state_payload.get("cuda_rng"):
        torch.cuda.set_rng_state_all(state_payload["cuda_rng"])
    np.random.set_state(state_payload["numpy_rng"])
    random.setstate(state_payload["python_rng"])
    generator.set_state(state_payload["loader_rng"])

    optimizer_steps = int(state_payload["optimizer_steps"])
    if int(scheduler.state_dict()["last_epoch"]) != optimizer_steps:
        raise RuntimeError("scheduler last_epoch mismatch after restore")
    lr0 = float(optimizer.param_groups[0]["lr"])
    expected_lr0 = float(cfg["training"]["learning_rate"]) * scheduler_multiplier(
        optimizer_steps, cfg["training"]["scheduler"], float(cfg["training"]["learning_rate"]))
    if abs(lr0 - expected_lr0) > 1e-12:
        raise RuntimeError(f"LR after restore {lr0} != {expected_lr0} at step {optimizer_steps}")
    for st in optimizer.state.values():
        for v in st.values():
            if torch.is_tensor(v) and torch.is_floating_point(v) and not bool(torch.isfinite(v).all()):
                raise RuntimeError("non-finite optimizer state after restore")

    if args.resume:
        if optimizer_steps % int(stage2_cfg["training"]["eval_every_steps"]) != 0:
            raise RuntimeError("Stage-2 resume checkpoint not on eval boundary")
        metadata = R13.read_json(run_dir / "metadata.json")
        metadata["resumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        metadata["device"] = str(device)
        metadata["gpu_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else None
        R13.write_json(run_dir / "metadata.json", metadata)
        best_loss = float(state_payload["best"])
        best_step = state_payload.get("best_step")
        best_meta = R13.read_json(run_dir / "best_meta.json")
        best_validation = best_meta.get("validation")
        best_record = state_payload.get("record")
        if not (run_dir / "stage2_best.pt").exists():
            raise FileNotFoundError(run_dir / "stage2_best.pt")
        print(json.dumps({"event": "stage2_resumed", "run_id": run_id,
                          "optimizer_steps": optimizer_steps, "lr": lr0,
                          "best": best_loss, "best_step": best_step}), flush=True)
    else:
        best_validation = payload["record"]["validation"]
        best_loss = float(best_validation["selection_loss"])
        best_step = 25000
        best_record = payload["record"]
        best_meta = {
            "best_step": 25000, "best_selection_loss": best_loss,
            "validation": best_validation, "alpha": alpha, "beta": beta,
            "variant": args.variant, "seed": seed, "source": "stage1_final step25000",
        }
        R13.write_json(run_dir / "best_meta.json", best_meta)
        atomic_save(payload, run_dir / "stage2_best.pt")
        metadata = {
            "run_id": run_id, "variant": args.variant, "seed_name": args.seed_name,
            "seed": seed, "alpha": alpha, "beta": beta,
            "stage1_final": stage1_rel, "stage1_final_sha256": pre["lines"][run_id]["sha256"],
            "stage1_optimizer_steps": 25000, "stage1_scheduler_last_epoch": 25000,
            "stage1_lr": 0.00026353405848480966,
            "parameters": sum(p.numel() for p in params),
            "dataset_samples": {"train": len(train), "val": len(val), "test": 1000},
            "normalization_rms_targets": [float(x) for x in cfg["normalization"]["rms_targets"]],
            "mass_weighted_rms_targets": [float(x) for x in cfg["normalization"]["mass_weighted_rms_targets"]],
            "stop_optimizer_step": int(stage2_cfg["training"]["stop_optimizer_step"]),
            "snapshot_steps": [int(x) for x in stage2_cfg["training"]["snapshot_steps"]],
            "scheduler_total_steps": int(cfg["training"]["scheduler"]["total_scheduler_steps"]),
            "precision": "fp32", "tf32": False, "amp": False,
            "optimizer": "AdamW(lr=3e-4, wd=0, amsgrad=True)", "batch_size": 8,
            "gradient_clip": 10.0, "proposal_weight": 0.02, "loss_mode": "mass_weighted",
            "selection": "unweighted normalized final endpoint loss on VAL1250",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        R13.write_json(run_dir / "config.json", cfg)
        R13.write_json(run_dir / "metadata.json", metadata)
        print(json.dumps({"event": "stage2_metadata", **metadata}), flush=True)

    total_steps = int(stage2_cfg["training"]["stop_optimizer_step"])
    eval_every = int(stage2_cfg["training"]["eval_every_steps"])
    steps_per_epoch = int(stage2_cfg["training"]["steps_per_epoch"])
    snapshot_steps = set(int(x) for x in stage2_cfg["training"]["snapshot_steps"])
    start_step = optimizer_steps + 1
    epoch0 = optimizer_steps // steps_per_epoch
    curve_path = run_dir / "training_curve.jsonl"
    if args.resume:
        if not curve_path.exists():
            raise FileNotFoundError(curve_path)
        lines = [json.loads(x) for x in curve_path.read_text().splitlines() if x.strip()]
        if not lines or int(lines[-1]["step"]) > optimizer_steps:
            raise ValueError("Stage-2 curve last step inconsistent with resume checkpoint")
        if int(lines[-1]["step"]) < optimizer_steps:
            with curve_path.open("a") as f:
                f.write(json.dumps(state_payload["record"]) + "\n")
        prev_record = state_payload["record"]
        cumulative_elapsed = float(state_payload.get("elapsed_seconds", prev_record["elapsed_seconds"]))
        stage2_elapsed_before = float(prev_record.get("stage2_elapsed_seconds", 0.0))
        t_wall0 = time.time() - stage2_elapsed_before
        t_start = time.time() - cumulative_elapsed
    else:
        if curve_path.exists():
            raise FileExistsError(curve_path)
        stage1_elapsed = float(payload.get("elapsed_seconds", 0.0))
        t_wall0 = time.time()
        t_start = t_wall0 - stage1_elapsed
    train_iter = iter(train_loader)
    interval = {"loss_tensors": [], "grad_norm": [], "nonfinite": 0, "skipped": 0}
    final_payload = None

    def make_state(record, best_loss_value, best_step_value, elapsed_seconds, stage2_complete=False):
        return dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), config=cfg,
            baseline={"variant": args.variant, "alpha": alpha, "beta": beta},
            epoch=max(0, (optimizer_steps - 1) // steps_per_epoch) if optimizer_steps else 0,
            best=float(best_loss_value), best_step=best_step_value, stale=0,
            record=record, optimizer_steps=int(optimizer_steps),
            elapsed_seconds=float(elapsed_seconds),
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
            loader_rng=generator.get_state(), numpy_rng=np.random.get_state(),
            python_rng=random.getstate(), metadata=metadata,
            stage2_complete=bool(stage2_complete), stage=2,
            stage2_snapshot_step=int(record["step"]) if stage2_complete else None,
            scheduler_total_steps=int(cfg["training"]["scheduler"]["total_scheduler_steps"]),
        )

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    for scheduled_step in range(start_step, total_steps + 1):
        if STOP:
            R13.write_json(run_dir / "status.json", {
                "state": "paused", "last_step": scheduled_step - 1,
                "optimizer_steps": optimizer_steps})
            print(json.dumps({"event": "paused", "step": scheduled_step - 1}), flush=True)
            return
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch0 += 1
            train_iter = iter(train_loader)
            batch = next(train_iter)
        batch = batch.to(device, non_blocking=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss, pieces = TR.mass_weighted_objective(
            model, out, batch,
            (float(cfg["normalization"]["mass_weighted_rms_targets"][0]),
             float(cfg["normalization"]["mass_weighted_rms_targets"][1])),
            float(cfg["training"]["proposal_weight"]))
        loss.backward()
        raw_norm_t = torch.nn.utils.clip_grad_norm_(
            params, float(cfg["training"]["gradient_clip"]), error_if_nonfinite=False)
        raw_norm = float(raw_norm_t.detach().item())
        nonfinite = not math.isfinite(raw_norm)
        interval["grad_norm"].append(raw_norm)
        if nonfinite:
            interval["nonfinite"] += 1
            interval["skipped"] += 1
            optimizer.zero_grad(set_to_none=True)
            print(json.dumps({"event": "nonfinite_gradient", "step": scheduled_step,
                              "grad_norm": raw_norm}), flush=True)
            continue
        optimizer.step()
        scheduler.step()
        optimizer_steps += 1
        interval["loss_tensors"].append(loss.detach())
        if scheduled_step % 250 == 0:
            print(json.dumps({"event": "progress", "run_id": run_id, "step": scheduled_step,
                              "lr": float(optimizer.param_groups[0]["lr"]),
                              "elapsed_s": time.time() - t_wall0}), flush=True)
        if scheduled_step % eval_every != 0 and scheduled_step != total_steps:
            continue
        step_elapsed = time.time() - t_start
        vals = np.asarray(interval["grad_norm"], dtype=np.float64)
        finite_vals = vals[np.isfinite(vals)]
        grad_stats = {
            "n_optimizer_steps": len(interval["loss_tensors"]),
            "raw_grad_norm_mean": float(np.mean(finite_vals)) if finite_vals.size else None,
            "raw_grad_norm_p95": float(np.percentile(finite_vals, 95)) if finite_vals.size else None,
            "raw_grad_norm_max": float(np.max(finite_vals)) if finite_vals.size else None,
            "nan_inf_count": int(interval["nonfinite"]),
            "skipped_steps": int(interval["skipped"]),
            "loss_mean": float(torch.stack(interval["loss_tensors"]).mean().item())
            if interval["loss_tensors"] else None,
        }
        val_metrics = evaluate_val(model, val_loader, device)
        lr_now = float(optimizer.param_groups[0]["lr"])
        improved = val_metrics["selection_loss"] < best_loss
        if improved:
            best_loss = val_metrics["selection_loss"]
            best_step = optimizer_steps
        record = {
            "run_id": run_id, "variant": args.variant, "seed_name": args.seed_name,
            "seed": seed, "step": scheduled_step, "optimizer_steps": optimizer_steps,
            "epoch": epoch0 + 1, "lr": lr_now,
            "interval_loss_mean": grad_stats["loss_mean"],
            "grad_stats": grad_stats,
            "validation": val_metrics,
            "improved": bool(improved), "best_step": best_step,
            "best_validation_selection_loss": float(best_loss),
            "elapsed_seconds": float(step_elapsed),
            "stage2_elapsed_seconds": float(time.time() - t_wall0),
        }
        if improved:
            best_record = record
            payload_best = make_state(record, best_loss, best_step, step_elapsed, False)
            atomic_save(payload_best, run_dir / "stage2_best.pt")
            R13.write_json(run_dir / "best_meta.json", {
                "best_step": best_step,
                "best_epoch": scheduled_step // steps_per_epoch,
                "best_selection_loss": best_loss, "validation": val_metrics,
                "alpha": alpha, "beta": beta, "variant": args.variant, "seed": seed,
                "source": "stage2",
            })
        payload_last = make_state(record, best_loss, best_step, step_elapsed, False)
        atomic_save(payload_last, run_dir / "last.pt")
        if scheduled_step in snapshot_steps:
            atomic_save(payload_last, run_dir / "checkpoints" / f"step_{scheduled_step:06d}.pt")
            R13.write_json(run_dir / "checkpoints" / f"step_{scheduled_step:06d}_meta.json", record)
        if scheduled_step == total_steps:
            payload_final = make_state(record, best_loss, best_step, step_elapsed, True)
            atomic_save(payload_final, run_dir / "stage2_final.pt")
            final_payload = payload_final
        with curve_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        R13.write_json(run_dir / "status.json", {
            "state": "training", **record, "best_step": best_step,
            "best_selection_loss": best_loss})
        print(json.dumps({"event": "eval", "run_id": run_id, "step": scheduled_step,
                          "lr": lr_now, "val_pos": val_metrics["position_RMSE_A"],
                          "val_vel": val_metrics["velocity_RMSE_A_fs"],
                          "val_H_pos": val_metrics["H_position_RMSE_A"],
                          "val_O_pos": val_metrics["O_position_RMSE_A"],
                          "val_H_vel": val_metrics["H_velocity_RMSE_A_fs"],
                          "val_O_vel": val_metrics["O_velocity_RMSE_A_fs"],
                          "selection_loss": val_metrics["selection_loss"],
                          "grad_mean": grad_stats["raw_grad_norm_mean"],
                          "grad_p95": grad_stats["raw_grad_norm_p95"],
                          "grad_max": grad_stats["raw_grad_norm_max"],
                          "nan_inf": grad_stats["nan_inf_count"],
                          "improved": improved, "best_step": best_step,
                          "elapsed_s": step_elapsed}), flush=True)
        interval = {"loss_tensors": [], "grad_norm": [], "nonfinite": 0, "skipped": 0}
    if optimizer_steps != total_steps:
        raise RuntimeError(f"expected {total_steps} steps, got {optimizer_steps}")
    if final_payload is None:
        raise RuntimeError("stage2_final.pt missing")
    assert int(final_payload["scheduler"]["last_epoch"]) == total_steps
    assert int(final_payload["optimizer_steps"]) == total_steps
    lr_end = float(optimizer.param_groups[0]["lr"])
    summary = {
        "state": "stage2_completed", "run_id": run_id, "variant": args.variant,
        "seed_name": args.seed_name, "seed": seed, "alpha": alpha, "beta": beta,
        "stage1_steps": 25000, "stage2_added_steps": 75000,
        "optimizer_steps": optimizer_steps, "total_steps": total_steps,
        "scheduler_last_epoch": int(final_payload["scheduler"]["last_epoch"]),
        "scheduler_total_steps": int(final_payload["config"]["training"]["scheduler"]["total_scheduler_steps"]),
        "final_lr_after_stage2": lr_end, "expected_final_lr": 1e-5,
        "final_validation": final_payload["record"]["validation"],
        "best_step": best_step, "best_selection_loss": best_loss,
        "best_meta": best_record,
        "checkpoint_paths": {
            "stage2_best": str(run_dir / "stage2_best.pt"),
            "stage2_final": str(run_dir / "stage2_final.pt"),
            "last": str(run_dir / "last.pt"),
            "snapshots": {str(s): str(run_dir / "checkpoints" / f"step_{s:06d}.pt")
                          for s in sorted(snapshot_steps)},
        },
        "stage2_elapsed_seconds": float(time.time() - t_wall0),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage2_training_updates": optimizer_steps - 25000,
        "parent_stage1_final_sha256": pre["lines"][run_id]["sha256"],
    }
    R13.write_json(run_dir / "stage2_complete.json", summary)
    R13.write_json(run_dir / "status.json", {"state": "stage2_completed", **summary})
    print(json.dumps({"event": "stage2_completed", "run_id": run_id,
                      "optimizer_steps": optimizer_steps,
                      "final_lr": lr_end, "best_step": best_step,
                      "best_selection_loss": best_loss,
                      "final_val_pos": final_payload["record"]["validation"]["position_RMSE_A"],
                      "final_val_vel": final_payload["record"]["validation"]["velocity_RMSE_A_fs"],
                      "elapsed_s": float(time.time() - t_wall0)}), flush=True)


if __name__ == "__main__":
    main()
