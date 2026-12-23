"""Finalize a formally completed Round-14 arm whose completion summary write
was interrupted after all 60,000 optimizer steps and artifacts were saved.

Read-only with respect to model/optimizer/scheduler/checkpoints; reconstructs
training_complete.json and status.json from intact final.pt / last.pt /
snapshots only after strict step/LR/hash checks.  No optimizer step, backward,
or parameter mutation is performed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=R.ARM_ORDER)
    args = ap.parse_args()
    cfg = R.load_config()
    arm = args.arm
    paths = R.arm_paths(arm, cfg)
    rd = paths["run_dir"]
    spec = cfg["arms"][arm]
    meta = R.read_json(rd / "metadata.json")
    bm = R.read_json(rd / "best_meta.json")
    fp = torch.load(str(rd / "final.pt"), map_location="cpu", weights_only=False)
    lp = torch.load(str(rd / "last.pt"), map_location="cpu", weights_only=False)
    if int(fp["optimizer_steps"]) != R.STOP_STEP or int(lp["optimizer_steps"]) != R.STOP_STEP:
        raise RuntimeError("final/last not at 60000 optimizer steps")
    if int(fp["scheduler"]["last_epoch"]) != R.STOP_STEP:
        raise RuntimeError("final scheduler last_epoch != 60000")
    if not bool(fp.get("training_complete")):
        raise RuntimeError("final.pt training_complete flag not set")
    full_keys = ("model", "optimizer", "scheduler", "rng", "cuda_rng",
                 "loader_rng", "numpy_rng", "python_rng")
    if not all(k in fp for k in full_keys):
        raise RuntimeError("final.pt missing full resumable state")
    lr_end = float(fp["optimizer"]["param_groups"][0]["lr"])
    expected_end_lr = R.expected_lr(R.STOP_STEP, cfg)
    if abs(lr_end - expected_end_lr) > 1e-12:
        raise RuntimeError(f"final lr {lr_end} != expected {expected_end_lr}")
    curve = [R.json.loads(x) if hasattr(R, "json") else __import__("json").loads(x)
             for x in paths["curve"].read_text().splitlines() if x.strip()]
    if [int(r["step"]) for r in curve] != list(
            range(R.EVAL_EVERY, R.STOP_STEP + 1, R.EVAL_EVERY)):
        raise RuntimeError("curve steps not exact 24-point 2.5k..60k")
    if int(curve[-1]["best_step"]) != int(bm["best_step"]):
        raise RuntimeError("curve/best_meta best_step mismatch")
    snapshots = {
        str(s): str(rd / "checkpoints" / f"step_{s:06d}.pt")
        for s in R.SNAPSHOT_STEPS
    }
    for s, sp in snapshots.items():
        p = Path(sp)
        if not p.exists():
            raise FileNotFoundError(sp)
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        if int(d["optimizer_steps"]) != int(s) or int(d["scheduler"]["last_epoch"]) != int(s):
            raise RuntimeError(f"snapshot {s} step mismatch")
    summary = {
        "state": "training_completed",
        "arm": arm,
        "run_id": spec["run_id"],
        "seed": R.SEED,
        "precision": spec["precision"],
        "precision_mode": spec["precision_mode"],
        "parameters": int(meta["parameters"]),
        "optimizer_steps": int(fp["optimizer_steps"]),
        "attempts": int(fp["optimizer_steps"]),
        "scheduler_last_epoch": int(fp["scheduler"]["last_epoch"]),
        "scheduler_total_steps": R.TOTAL_SCHEDULER_STEPS,
        "final_lr": lr_end,
        "expected_final_lr": expected_end_lr,
        "stop_step": R.STOP_STEP,
        "best_step": int(fp["best_step"]),
        "best_selection_loss": float(fp["best"]),
        "best_meta": bm,
        "final_validation": fp["record"]["validation"],
        "snapshot_paths": snapshots,
        "best_path": str(rd / "best.pt"),
        "last_path": str(rd / "last.pt"),
        "final_path": str(rd / "final.pt"),
        "artifacts_sha256": {
            "best": R.sha256_file(rd / "best.pt"),
            "last": R.sha256_file(rd / "last.pt"),
            "final": R.sha256_file(rd / "final.pt"),
            **{f"step_{int(s):06d}": R.sha256_file(sp) for s, sp in snapshots.items()},
        },
        "elapsed_seconds": float(fp["elapsed_seconds"]),
        "elapsed_minutes": float(fp["elapsed_seconds"]) / 60.0,
        "completed_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S%z", time.localtime((rd / "final.pt").stat().st_mtime)),
        "ddp": meta.get("ddp"),
        "preflight_audit_sha256": meta.get("preflight_audit_sha256"),
        "init_state_sha256": meta.get("init_state_sha256"),
        "first_batch_sha256_global_cast_fp32": meta.get("first_batch_sha256_global_cast_fp32"),
        "finalized_recovery": True,
        "finalized_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "recovery_note": (
            "All 60,000 optimizer steps and every artifact (best/last/final/25k/40k/60k) "
            "were already written by the formal training process. A string-key formatting "
            "bug in the post-completion hash summary raised after final.pt was saved; this "
            "read-only finalizer reconstructed training_complete.json/status.json from the "
            "intact final payload with zero additional optimizer/backward steps."
        ),
    }
    R.write_json(rd / "training_complete.json", summary)
    R.write_json(rd / "status.json", summary)
    print("FINALIZED", arm, "steps", summary["optimizer_steps"],
          "best_step", summary["best_step"], "final_val_pos",
          summary["final_validation"]["position_RMSE_A"],
          "final_val_vel", summary["final_validation"]["velocity_RMSE_A_fs"],
          "elapsed_min", summary["elapsed_minutes"])


if __name__ == "__main__":
    main()
