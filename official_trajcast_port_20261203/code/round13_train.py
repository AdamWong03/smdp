"""Round-13 Stage-1 controlled training: (P0..P3) x (seed1,seed2), 25k steps.

Only the Proposal output baseline (alpha, beta) differs across variants.
Architecture, loss, optimizer, precision, data splits, sampling order and
checkpoint selection are frozen identical to production DSRT protocol.

Saves full model+optimizer+scheduler+RNG state at stage-1 end for seamless
continuation under the same total 100,000-step warmup-cosine schedule.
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
from relational_transition import endpoint_loss_components

STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def scheduler_multiplier(step: int, sched: dict, peak_lr: float):
    # identical formula to production train_relational.make_scheduler
    warmup = int(sched["warmup_steps"])
    total = int(sched["total_scheduler_steps"])
    initial = float(sched["initial_lr"])
    minimum = float(sched["minimum_lr"])
    if step <= warmup:
        return (initial + (peak_lr - initial) * step / warmup) / peak_lr
    progress = min(1.0, (step - warmup) / (total - warmup))
    return (minimum + 0.5 * (peak_lr - minimum) * (1.0 + math.cos(math.pi * progress))) / peak_lr


def build_scheduler(optimizer, cfg):
    # Reuse production make_scheduler with total_optimizer_steps=100000 config.
    prod_cfg = {
        "learning_rate": float(cfg["training"]["learning_rate"]),
        "total_optimizer_steps": int(cfg["training"]["scheduler"]["total_scheduler_steps"]),
        "scheduler": {
            "type": cfg["training"]["scheduler"]["type"],
            "initial_lr": float(cfg["training"]["scheduler"]["initial_lr"]),
            "warmup_steps": int(cfg["training"]["scheduler"]["warmup_steps"]),
            "minimum_lr": float(cfg["training"]["scheduler"]["minimum_lr"]),
        },
    }
    return TR.make_scheduler(optimizer, prod_cfg)


def raw_grad_norm(params):
    """Raw L2 grad norm; GPU reductions only, single host sync at caller if needed."""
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


def h_o_sums(err, z):
    """Return (sum_sq_H, n_H_comp, sum_sq_O, n_O_comp) for error tensor [N,3]."""
    H = z == 1
    O = z == 8
    return (float(err[H].square().sum()), int(H.sum().item()) * 3,
            float(err[O].square().sum()), int(O.sum().item()) * 3)


@torch.no_grad()
def evaluate_val(model, val_loader, device):
    model.eval()
    n_graphs = 0
    pos_sq = 0.0; vel_sq = 0.0
    Hp_sq = 0.0; Hp_n = 0; Op_sq = 0.0; Op_n = 0
    Hv_sq = 0.0; Hv_n = 0; Ov_sq = 0.0; Ov_n = 0
    pos_mae = 0.0; vel_mae = 0.0; n_atoms = 0
    final_loss = 0.0; prop_loss = 0.0
    final_pos_norm = 0.0; final_vel_norm = 0.0
    prop_pos_norm = 0.0; prop_vel_norm = 0.0
    n_atoms_all = 0
    for batch in val_loader:
        batch = batch.to(device, non_blocking=True)
        out = model(batch)
        pieces = endpoint_loss_components(
            model, out, batch.displacements, batch.update_velocities)
        n = int(batch.num_graphs)
        n_graphs += n
        q = float(batch.num_nodes)
        dq = out["displacements"]
        dv = out["velocities"]
        eq = dq - batch.displacements
        ev = dv - batch.update_velocities
        pos_sq += float(eq.square().sum())
        vel_sq += float(ev.square().sum())
        pos_mae += float(eq.abs().sum())
        vel_mae += float(ev.abs().sum())
        z = batch.atomic_numbers.reshape(-1).long()
        hps, hpn, ops, opn = h_o_sums(eq, z)
        hvs, hvn, ovs, ovn = h_o_sums(ev, z)
        Hp_sq += hps; Hp_n += hpn; Op_sq += ops; Op_n += opn
        Hv_sq += hvs; Hv_n += hvn; Ov_sq += ovs; Ov_n += ovn
        final_loss += float(pieces["final"]) * n
        prop_loss += float(pieces["proposal"]) * n
        final_pos_norm += float(pieces["final_position"]) * n
        final_vel_norm += float(pieces["final_velocity"]) * n
        prop_pos_norm += float(pieces["proposal_position"]) * n
        prop_vel_norm += float(pieces["proposal_velocity"]) * n
        n_atoms += q
        n_atoms_all += eq.numel()
    return {
        "n_frames": n_graphs,
        "position_RMSE_A": math.sqrt(pos_sq / n_atoms_all),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq / n_atoms_all),
        "position_MAE_A": pos_mae / n_atoms_all,
        "velocity_MAE_A_fs": vel_mae / n_atoms_all,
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


def main():
    global STOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=R13.CONFIG)
    ap.add_argument("--variant", required=True, choices=R13.VARIANT_ORDER)
    ap.add_argument("--seed-name", required=True, choices=R13.SEED_ORDER)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    base_cfg = R13.read_json(args.config)
    run_id = f"{args.variant}_{args.seed_name}"
    run_dir = args.run or (R13.RUNS / f"round13_{run_id}")
    resume_payload = None
    if args.resume:
        lp = run_dir / "last.pt"
        if not lp.exists():
            raise FileNotFoundError(lp)
        resume_payload = torch.load(str(lp), map_location="cpu", weights_only=False)
        if resume_payload.get("baseline", {}).get("variant") != args.variant:
            raise ValueError("resume variant mismatch")
        if int(resume_payload.get("config", {}).get("seed", -1)) != int(base_cfg["seeds"][args.seed_name]):
            raise ValueError("resume seed mismatch")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run dir {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(base_cfg["seeds"][args.seed_name])
    alpha = float(base_cfg["variants"][args.variant]["alpha"])
    beta = float(base_cfg["variants"][args.variant]["beta"])
    # Verify P3 matches fitted coefficient file exactly.
    if args.variant == "P3":
        p3 = R13.read_json(R13.OUT / "p3_coefficients.json")
        assert abs(alpha - float(p3["alpha_com_optimal"])) < 1e-15
        assert abs(beta - float(p3["beta_com_optimal"])) < 1e-15

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # Build training config (frozen shared values).
    cfg = {
        "run_id": run_id,
        "seed_name": args.seed_name,
        "seed": seed,
        "variant": args.variant,
        "baseline": {"alpha": alpha, "beta": beta,
                     "description": base_cfg["variants"][args.variant]["description"]},
        "dataset": base_cfg["dataset"],
        "model": base_cfg["model"],
        "normalization": base_cfg["normalization"],
        "training": base_cfg["training"],
        "p3_fit_source": str(R13.OUT / "p3_coefficients.json") if args.variant == "P3" else None,
    }
    # Keep config identical in shape to production read_graphs/train_statistics expectations.
    cfg_flat = {
        **base_cfg["dataset"],
        "cache": base_cfg["dataset"]["cache"],
        "seed": seed,
        "model": base_cfg["model"],
        "loss": {"mode": "mass_weighted"},
        "precision": "fp32",
        "batch_size": int(base_cfg["training"]["batch_size"]),
        "learning_rate": float(base_cfg["training"]["learning_rate"]),
        "proposal_weight": float(base_cfg["training"]["proposal_weight"]),
        "gradient_clip": float(base_cfg["training"]["gradient_clip"]),
        "selection": {"mode": "endpoint"},
        "normalization": base_cfg["normalization"],
    }
    if not bool(cfg["training"]["precision"] == "fp32" and not cfg["training"]["tf32_allowed"]):
        raise ValueError("precision/TF32 policy mismatch")
    cache = Path(cfg_flat["cache"])
    t_start = time.time()
    print(json.dumps({"event": "start", "run_id": run_id, "variant": args.variant,
                      "seed": seed, "alpha": alpha, "beta": beta,
                      "device": str(device)}), flush=True)

    # Same production data loader/normalization functions, read-only use.
    train = TR.read_graphs(cache, "train", cfg_flat)
    val = TR.read_graphs(cache, "val", cfg_flat)
    sq, sv, _, stats = TR.train_statistics(cfg_flat, train)
    # Validate recomputed TRAIN statistics agree with frozen production constants.
    if abs(sq - R13.FROZEN_NORMALIZATION["rms_targets"][0]) > 1e-6 or \
       abs(sv - R13.FROZEN_NORMALIZATION["rms_targets"][1]) > 1e-6:
        raise ValueError(f"TRAIN rms mismatch: {sq}, {sv}")
    ms = stats["mass_weighted"]["rms_targets"]
    if abs(ms[0] - R13.FROZEN_NORMALIZATION["mass_weighted_rms_targets"][0]) > 1e-5 or \
       abs(ms[1] - R13.FROZEN_NORMALIZATION["mass_weighted_rms_targets"][1]) > 1e-5:
        raise ValueError(f"mass-weighted TRAIN rms mismatch: {ms}")
    # Use exact frozen normalization bit-identically for all variants.
    sq_frozen, sv_frozen = [float(x) for x in R13.FROZEN_NORMALIZATION["rms_targets"]]
    cfg["normalization"] = dict(
        R13.FROZEN_NORMALIZATION,
        computed_train_rms=[float(sq), float(sv)],
        computed_mass_weighted_train_rms=[float(ms[0]), float(ms[1])],
        source="complete TRAIN 5000 frames only; identical constants all variants",
    )
    cfg_flat["normalization"] = cfg["normalization"]

    model = BaselineRelationalTransition(
        cfg["model"], rms_targets=(sq_frozen, sv_frozen),
        alpha=alpha, beta=beta).to(device)
    params = list(model.parameters())
    param_count = sum(p.numel() for p in params)
    init_state_sha = R13.state_dict_sha256(model.state_dict())

    optimizer = torch.optim.AdamW(
        params, lr=float(base_cfg["training"]["learning_rate"]),
        weight_decay=float(base_cfg["training"]["optimizer"]["weight_decay"]),
        amsgrad=bool(base_cfg["training"]["optimizer"]["amsgrad"]))
    scheduler, scheduler_type = build_scheduler(optimizer, cfg)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=cfg_flat["batch_size"], shuffle=True,
        num_workers=0, pin_memory=True, generator=generator)
    val_loader = DataLoader(
        val, batch_size=cfg_flat["batch_size"], shuffle=False,
        num_workers=0, pin_memory=True)
    if args.resume:
        rp = resume_payload
        model.load_state_dict(rp["model"], strict=True)
        optimizer.load_state_dict(rp["optimizer"])
        for state in optimizer.state.values():
            for k, v in list(state.items()):
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        scheduler.load_state_dict(rp["scheduler"])
        torch.set_rng_state(rp["rng"])
        if torch.cuda.is_available() and rp.get("cuda_rng"):
            torch.cuda.set_rng_state_all(rp["cuda_rng"])
        np.random.set_state(rp["numpy_rng"])
        random.setstate(rp["python_rng"])
        generator.set_state(rp["loader_rng"])
        optimizer_steps = int(rp["optimizer_steps"])
        if int(scheduler.state_dict().get("last_epoch", -1)) != optimizer_steps:
            raise ValueError(f"scheduler last_epoch {scheduler.state_dict().get('last_epoch')} != optimizer_steps {optimizer_steps}")
        if optimizer_steps % int(base_cfg["training"]["eval_every_steps"]) != 0:
            raise ValueError("resume checkpoint is not on an evaluation boundary")
        elapsed_before = float(rp.get("elapsed_seconds", 0.0))
        t_start = time.time() - elapsed_before
        metadata = R13.read_json(run_dir / "metadata.json")
        print(json.dumps({"event": "resumed", "run_id": run_id, "optimizer_steps": optimizer_steps,
                          "best": float(rp["best"]), "elapsed_before": elapsed_before}), flush=True)
    else:
        # Deterministic first-batch signature (separate temp generator; does not consume training generator).
        tmpg = torch.Generator().manual_seed(seed)
        tmp_loader = DataLoader(train, batch_size=cfg_flat["batch_size"], shuffle=True,
                                num_workers=0, generator=tmpg)
        first_batch = next(iter(tmp_loader))
        first_batch_sha = R13.batch_signature(first_batch)
        del tmp_loader, tmpg, first_batch
        metadata = {
            "run_id": run_id, "variant": args.variant, "seed_name": args.seed_name,
            "seed": seed, "alpha": alpha, "beta": beta,
            "parameters": param_count, "init_state_sha256": init_state_sha,
            "first_batch_sha256": first_batch_sha,
            "dataset_samples": {"train": len(train), "val": len(val), "test": 1000},
            "normalization_rms_targets": [sq_frozen, sv_frozen],
            "mass_weighted_rms_targets": [float(x) for x in ms],
            "scheduler_type": scheduler_type,
            "scheduler_total_steps": int(base_cfg["training"]["scheduler"]["total_scheduler_steps"]),
            "stage1_steps": int(base_cfg["training"]["stage1_optimizer_steps"]),
            "loss_mode": "mass_weighted", "proposal_weight": cfg_flat["proposal_weight"],
            "selection": "unweighted endpoint final loss on official VAL1250",
            "precision": "fp32", "tf32": False,
            "device": str(device), "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == "cuda" else None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        R13.write_json(run_dir / "config.json", cfg)
        R13.write_json(run_dir / "metadata.json", metadata)
        print(json.dumps({"event": "metadata", **metadata}), flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    best_loss = float("inf")
    best_step = None
    best_record = None
    total_steps = int(base_cfg["training"]["stage1_optimizer_steps"])
    eval_every = int(base_cfg["training"]["eval_every_steps"])
    epoch20_step = int(base_cfg["training"]["epoch20_step"])
    stage1_steps_per_epoch = int(base_cfg["training"]["steps_per_epoch"])
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    curve_path = run_dir / "training_curve.jsonl"
    if args.resume:
        if not curve_path.exists():
            raise FileNotFoundError(curve_path)
        lines = [json.loads(x) for x in curve_path.read_text().splitlines() if x.strip()]
        if not lines or int(lines[-1]["step"]) > optimizer_steps:
            raise ValueError("curve last step inconsistent with resume checkpoint")
        if int(lines[-1]["step"]) < optimizer_steps:
            with curve_path.open("a") as f:
                f.write(json.dumps(rp["record"]) + "\n")
        best_loss = float(rp["best"])
        best_step = rp.get("best_step")
        bm_path = run_dir / "best.pt"
        if bm_path.exists():
            best_record = torch.load(str(bm_path), map_location="cpu", weights_only=False).get("record")
        start_step = optimizer_steps + 1
        epoch0 = optimizer_steps // stage1_steps_per_epoch
        interval = {"loss_tensors": [], "grad_norm": [], "nonfinite": 0, "skipped": 0}
        loss_sum = 0.0
        last_interval_record = None
        final_payload = None
        elapsed_before = float(rp.get("elapsed_seconds", 0.0))
    else:
        if curve_path.exists():
            raise FileExistsError(curve_path)
        optimizer_steps = 0
        start_step = 1
        epoch0 = 0
        interval = {"loss_tensors": [], "grad_norm": [], "nonfinite": 0, "skipped": 0}
        loss_sum = 0.0
        last_interval_record = None
        final_payload = None
        elapsed_before = 0.0
    train_iter = iter(train_loader)

    # Helper to snapshot full resumable state.
    def make_state(record, best_loss_value, best_step_value, elapsed_seconds, stage1_complete=False):
        return dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), config=cfg,
            baseline={"variant": args.variant, "alpha": alpha, "beta": beta},
            epoch=max(0, (optimizer_steps - 1) // stage1_steps_per_epoch) if optimizer_steps else 0,
            best=float(best_loss_value), best_step=best_step_value, stale=0,
            record=record, optimizer_steps=int(optimizer_steps),
            elapsed_seconds=float(elapsed_seconds),
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
            loader_rng=generator.get_state(), numpy_rng=np.random.get_state(),
            python_rng=random.getstate(), metadata=metadata,
            stage1_complete=bool(stage1_complete),
            scheduler_total_steps=int(base_cfg["training"]["scheduler"]["total_scheduler_steps"]),
        )

    for scheduled_step in range(start_step, total_steps + 1):
        if STOP:
            R13.write_json(run_dir / "status.json", {"state": "paused", "last_scheduled_step": scheduled_step - 1,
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
            cfg_flat["proposal_weight"])
        loss.backward()
        # One fused clip+norm call; total_norm is the raw pre-clip norm and a GPU
        # reduction cast once, avoiding per-parameter host synchronizations.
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

        if scheduled_step % eval_every != 0 and scheduled_step != total_steps:
            continue
        # Each interval ends exactly on an optimizer step boundary when no skip.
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
            "step": scheduled_step, "optimizer_steps": optimizer_steps,
            "epoch": epoch0 + 1, "lr": lr_now,
            "interval_loss_mean": grad_stats["loss_mean"],
            "grad_stats": grad_stats,
            "validation": val_metrics,
            "improved": bool(improved),
            "best_step": best_step,
            "best_validation_selection_loss": float(best_loss),
            "elapsed_seconds": float(step_elapsed),
        }
        last_interval_record = record
        if improved:
            best_record = record
            payload_best = make_state(record, best_loss, best_step, step_elapsed, False)
            atomic_save(payload_best, run_dir / "best.pt")
            R13.write_json(run_dir / "best_meta.json", {
                "best_step": best_step, "best_epoch": scheduled_step // stage1_steps_per_epoch,
                "best_selection_loss": best_loss, "validation": val_metrics,
                "alpha": alpha, "beta": beta, "variant": args.variant, "seed": seed})
        # Keep last.pt at every 2500-step evaluation for resilience.
        payload_last = make_state(record, best_loss, best_step, step_elapsed, False)
        atomic_save(payload_last, run_dir / "last.pt")
        if scheduled_step == epoch20_step:
            atomic_save(payload_last, run_dir / "checkpoints" / "epoch_0020.pt")
            R13.write_json(run_dir / "checkpoints" / "epoch_0020_meta.json", record)
        if scheduled_step == total_steps:
            # Save final full state under explicit stage-1 final name.
            payload_final = make_state(record, best_loss, best_step, step_elapsed, True)
            atomic_save(payload_final, run_dir / "stage1_final.pt")
            final_payload = payload_final
        with curve_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        R13.write_json(run_dir / "status.json", {
            "state": "training", **record,
            "best_step": best_step, "best_selection_loss": best_loss,
        })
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
        loss_sum = 0.0

    if optimizer_steps != total_steps:
        R13.write_json(run_dir / "status.json", {
            "state": "incomplete_optimizer_steps", "optimizer_steps": optimizer_steps,
            "expected": total_steps})
        raise RuntimeError(f"expected {total_steps} optimizer steps, got {optimizer_steps}")
    if final_payload is None:
        raise RuntimeError("stage1_final.pt was not saved")
    # Sanity: saved scheduler state must be at 25k and total 100k.
    assert int(final_payload["scheduler"]["last_epoch"]) == total_steps
    assert int(final_payload["optimizer_steps"]) == total_steps
    assert int(final_payload["config"]["training"]["scheduler"]["total_scheduler_steps"]) == 100000
    summary = {
        "state": "stage1_completed",
        "run_id": run_id, "variant": args.variant, "seed_name": args.seed_name, "seed": seed,
        "alpha": alpha, "beta": beta,
        "optimizer_steps": optimizer_steps, "stage1_target_steps": total_steps,
        "scheduler_total_steps": 100000, "scheduler_last_epoch": int(final_payload["scheduler"]["last_epoch"]),
        "final_lr_after_stage1": float(optimizer.param_groups[0]["lr"]),
        "final_training_step_loss_mean": float(final_payload["record"]["interval_loss_mean"]),
        "final_validation": final_payload["record"]["validation"],
        "best_step": best_step, "best_selection_loss": best_loss,
        "best_meta": best_record,
        "checkpoint_paths": {
            "best": str(run_dir / "best.pt"),
            "stage1_final": str(run_dir / "stage1_final.pt"),
            "epoch20": str(run_dir / "checkpoints" / "epoch_0020.pt"),
            "last": str(run_dir / "last.pt"),
        },
        "elapsed_seconds": float(time.time() - t_start),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "training_updates_stage1": optimizer_steps,
    }
    R13.write_json(run_dir / "stage1_complete.json", summary)
    R13.write_json(run_dir / "status.json", {"state": "stage1_completed", **summary})
    print(json.dumps({"event": "stage1_completed", **summarize_for_log(summary)}), flush=True)


def summarize_for_log(summary):
    return {k: v for k, v in summary.items() if k not in ("best_meta", "final_validation")}


if __name__ == "__main__":
    main()
