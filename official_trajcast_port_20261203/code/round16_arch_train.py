"""Round-16 Workstream 16A: 60k-step equal-budget FP32 architecture screening.

Compares:
  * 16A_official_fp32   : Official EfficientTrajCastModel trained from scratch in FP32
  * 16A_dsrtv3_direct   : DSRTv3 (Cartesian l<=2 + receiver-velocity conditioning + direct head)
  * 16A_dsrtv3_ballistic: DSRTv3 with ballistic output baseline

All arms share identical Water 5 fs TRAIN (5000) / VAL (1250), seed 20261204,
batch 8, AdamW(lr=3e-4, amsgrad=True, wd=0), 100k warmup-cosine schedule stopped
at 60k, time-reversal 1-step augmentation, and unweighted VAL1250 evaluation.
No TEST split is used.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
from round16_dsrtv3_model import DSRTv3Config, DSRTv3Transition
from round16_trev_train import build_reversed_supervised_batch


def make_warmup_cosine(optimizer, peak_lr: float, min_lr: float, warmup: int, total: int):
    def mult(step: int):
        if step < warmup:
            return max(1e-3, (step + 1) / float(max(warmup, 1)))
        prog = min(1.0, (step - warmup) / float(max(total - warmup, 1)))
        return (min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))) / peak_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, mult)


def build_official_fp32(rms_targets: tuple[float, float]):
    """Instantiate Official EfficientTrajCastModel in FP32 matching published architecture."""
    from trajcast.model.models import EfficientTrajCastModel

    ref_ckpt = Path(
        "/data2/wyd/research/foundation_mlip_adaptation/reference/"
        "trajcast_published_water/published_checkpoint.pt"
    )
    payload = torch.load(str(ref_ckpt), map_location="cpu", weights_only=False)
    native_cfg = dict(payload["resolved_native_model_config"])
    native_cfg["precision"] = 32
    native_cfg["avg_num_neighbors"] = 89.7544
    model = EfficientTrajCastModel(
        config=native_cfg,
        rms_targets=[float(rms_targets[0]), float(rms_targets[1])],
        mean_targets=[0.0, 0.0],
    )
    model.float()
    return model, native_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        choices=["16A_official_fp32", "16A_dsrtv3_direct", "16A_dsrtv3_ballistic"],
        required=True,
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--microbatch-size", type=int, default=0,
                    help="0 means use configured batch_size; smaller values "
                         "accumulate gradients to keep the same effective batch size")
    args = ap.parse_args()

    cfg = R.load_config()
    p = cfg["workstream_16a_architecture"]
    seed = int(p["seed"])
    batch_size = int(p["batch_size"])
    micro_batch = int(args.microbatch_size) if args.microbatch_size else batch_size
    if micro_batch < 1 or micro_batch > batch_size or batch_size % micro_batch != 0:
        raise ValueError(f"microbatch-size {micro_batch} must divide batch_size {batch_size}")
    n_micro = batch_size // micro_batch
    stop_step = int(args.smoke_steps) if args.smoke_steps else int(p["screen_stop_step"])
    total_sched = int(p["total_scheduler_steps"])
    eval_every = 5 if args.smoke_steps else int(p["eval_every_steps"])
    snapshots = set() if args.smoke_steps else set(int(x) for x in p["snapshots"])
    smoke = bool(args.smoke_steps)

    run_id = f"round16_{args.arm}_seed1"
    run_dir = R.ROOT / "runs" / (f"SMOKE_{run_id}" if smoke else run_id)
    if not smoke and run_dir.exists() and any(run_dir.iterdir()):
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

    train_graphs = R.load_graphs("train")
    val_graphs = R.load_graphs("val")

    sq = float(torch.cat([g.displacements for g in train_graphs]).square().mean().sqrt())
    sv = float(torch.cat([g.update_velocities for g in train_graphs]).square().mean().sqrt())
    rms_targets = (sq, sv)

    is_official = args.arm == "16A_official_fp32"
    if is_official:
        model, model_cfg = build_official_fp32(rms_targets)
    else:
        mcfg = dict(p["dsrtv3_model"])
        mcfg["output_mode"] = "ballistic" if args.arm == "16A_dsrtv3_ballistic" else "direct"
        model = DSRTv3Transition(DSRTv3Config(**mcfg), rms_targets=rms_targets)
        model_cfg = model.config

    model.to(device)
    params = list(model.parameters())
    n_params = sum(param.numel() for param in params)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    opt_cfg = p["optimizer"]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        amsgrad=bool(opt_cfg["amsgrad"]),
    )
    scheduler = make_warmup_cosine(
        optimizer,
        peak_lr=float(opt_cfg["lr"]),
        min_lr=float(opt_cfg["min_lr"]),
        warmup=int(opt_cfg["warmup_steps"]),
        total=total_sched,
    )

    metadata = {
        "round": 16,
        "workstream": "16A_architecture",
        "run_id": run_id,
        "arm": args.arm,
        "seed": seed,
        "parameters": n_params,
        "batch_size": batch_size,
        "micro_batch_size": micro_batch,
        "gradient_accumulation_steps": n_micro,
        "rms_targets": list(rms_targets),
        "model_config": model_cfg,
        "stop_step": stop_step,
        "total_scheduler_steps": total_sched,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "precision": p["precision"],
        "tf32_allowed": bool(p["tf32_allowed"]),
        "amp_allowed": bool(p["amp_allowed"]),
        "optimizer": p["optimizer"],
        "loss": p["loss"],
        "time_reversal_aug": bool(p["loss"]["time_reversal_aug"]),
        "code_sha256_round16_arch_train": R.sha256_file(Path(__file__)),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    R.write_json(run_dir / "metadata.json", metadata)
    print(json.dumps({"event": "16a_start", "run_id": run_id, "params": n_params}), flush=True)

    order_gen = torch.Generator().manual_seed(seed)
    steps_per_epoch = len(train_graphs) // batch_size
    epochs = max(1, (stop_step + steps_per_epoch - 1) // steps_per_epoch)
    proposal_weight = float(p["loss"]["proposal_weight"])
    use_rev_aug = bool(p["loss"]["time_reversal_aug"])
    cutoff = 6.0

    curve_path = run_dir / "training_curve.jsonl"
    curve_path.write_text("")
    best_pos = float("inf")
    step = 0
    t_start = time.time()

    def _compute_loss(b):
        if is_official:
            # Clone raw references first: NormalizationLayer overwrites
            # b.displacements / b.update_velocities in place.
            raw_dq = b.displacements.detach().clone()
            raw_v = b.update_velocities.detach().clone()
            out_data = model(b)
            pred_dq = out_data.target[:, :3] * rms_targets[0]
            pred_v = out_data.target[:, 3:6] * rms_targets[1]
            lq = ((pred_dq - raw_dq) / rms_targets[0]).square().mean()
            lv = ((pred_v - raw_v) / rms_targets[1]).square().mean()
            return 0.5 * (lq + lv)
        out = model(b)
        lq = ((out["displacements"] - b.displacements) / rms_targets[0]).square().mean()
        lv = ((out["velocities"] - b.update_velocities) / rms_targets[1]).square().mean()
        pq = ((out["proposal_displacements"] - b.displacements) / rms_targets[0]).square().mean()
        pv = ((out["proposal_velocities"] - b.update_velocities) / rms_targets[1]).square().mean()
        return 0.5 * (lq + lv) + proposal_weight * 0.5 * (pq + pv)

    try:
        for epoch in range(epochs):
            perm = R.epoch_permutation(len(train_graphs), order_gen)
            for bi in range(steps_per_epoch):
                if step >= stop_step:
                    break
                step += 1
                idxs = perm[bi * batch_size:(bi + 1) * batch_size]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                scale = 1.0 / float(n_micro)
                loss_val = 0.0
                for mi in range(n_micro):
                    sub_idxs = idxs[mi * micro_batch:(mi + 1) * micro_batch]
                    batch = Batch.from_data_list([train_graphs[i] for i in sub_idxs]).to(device)
                    rev_batch = (build_reversed_supervised_batch(batch, cutoff)
                                 if use_rev_aug else None)
                    loss_fwd = _compute_loss(batch)
                    if not bool(torch.isfinite(loss_fwd)):
                        raise RuntimeError(f"non-finite fwd loss at step {step}")
                    if rev_batch is not None:
                        # Backpropagate forward and reversed graphs separately
                        # (equivalent to 0.5*L_fwd + 0.5*L_rev) to limit peak
                        # activation memory; scale by 1/n_micro for gradient
                        # accumulation preserving the configured batch size.
                        (0.5 * scale * loss_fwd).backward()
                        del batch
                        loss_rev = _compute_loss(rev_batch)
                        if not bool(torch.isfinite(loss_rev)):
                            raise RuntimeError(f"non-finite rev loss at step {step}")
                        (0.5 * scale * loss_rev).backward()
                        loss_val += 0.5 * (float(loss_fwd.detach()) + float(loss_rev.detach())) * scale
                        del rev_batch
                    else:
                        (scale * loss_fwd).backward()
                        loss_val += float(loss_fwd.detach()) * scale
                        del batch, rev_batch
                loss = torch.tensor(loss_val, dtype=torch.float32)
                gn = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip"])))
                if not math.isfinite(gn):
                    raise RuntimeError(f"non-finite grad norm at step {step}")
                optimizer.step()
                scheduler.step()

                if step % eval_every == 0 or step == stop_step:
                    vm = R.evaluate_val_rmse(
                        model, val_graphs, device=device, batch_size=batch_size, is_official=is_official
                    )
                    row = {
                        "step": step,
                        "epoch": epoch + 1,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "train_loss": float(loss.detach()),
                        "grad_norm": gn,
                        "elapsed_s": time.time() - t_start,
                        "peak_cuda_mem_bytes": (int(torch.cuda.max_memory_allocated(device))
                                                if device.type == "cuda" else None),
                        **vm,
                    }
                    with open(curve_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)

                    ckpt_payload = {
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "config": {"model": model_cfg, "normalization": {"rms_targets": list(rms_targets)}},
                        "normalization": {"rms_targets": list(rms_targets)},
                        "optimizer_steps": step,
                        "val_metrics": vm,
                    }
                    if vm["position_RMSE_A"] < best_pos:
                        best_pos = vm["position_RMSE_A"]
                        R.atomic_save(ckpt_payload, run_dir / "best.pt")
                    if step in snapshots:
                        R.atomic_save(ckpt_payload, run_dir / f"step_{step:06d}.pt")
                    if step == stop_step:
                        R.atomic_save(ckpt_payload, run_dir / "final.pt")
            if step >= stop_step:
                break

        R.write_json(
            run_dir / "training_complete.json",
            {
                "status": "completed",
                "run_id": run_id,
                "arm": args.arm,
                "steps": step,
                "best_val_pos_RMSE_A": best_pos,
                "elapsed_seconds": time.time() - t_start,
                "peak_cuda_mem_bytes": (int(torch.cuda.max_memory_allocated(device))
                                        if device.type == "cuda" else None),
                "peak_cuda_mem_reserved_bytes": (int(torch.cuda.max_memory_reserved(device))
                                                 if device.type == "cuda" else None),
                "batch_size": batch_size,
                "micro_batch_size": micro_batch,
                "gradient_accumulation_steps": n_micro,
            },
        )
    except Exception as exc:
        R.write_json(
            run_dir / "failure.json",
            {"status": "failed", "step": step, "error": str(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
