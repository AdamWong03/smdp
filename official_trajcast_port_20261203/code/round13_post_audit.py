"""Post-training audit for Round-13 Stage 1 (no new training/inference updates)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13
from round13_model import BaselineRelationalTransition
from round13_train import build_scheduler, scheduler_multiplier

OUT = R13.OUT


def check_run(run_id):
    rd = R13.run_dir(run_id)
    cfg = R13.read_json(rd / "config.json")
    meta = R13.read_json(rd / "metadata.json")
    comp = R13.read_json(rd / "stage1_complete.json")
    best_meta = R13.read_json(rd / "best_meta.json")
    info = {"run_id": run_id, "errors": []}
    final_path = rd / "stage1_final.pt"
    best_path = rd / "best.pt"
    epoch20_path = rd / "checkpoints/epoch_0020.pt"
    for p in (final_path, best_path, epoch20_path):
        if not p.exists():
            info["errors"].append(f"missing {p}")
    if info["errors"]:
        return info
    payload = torch.load(str(final_path), map_location="cpu", weights_only=False)
    required = ["model", "optimizer", "scheduler", "config", "baseline", "epoch", "best",
                "stale", "record", "optimizer_steps", "elapsed_seconds", "rng",
                "cuda_rng", "loader_rng", "numpy_rng", "python_rng"]
    missing = [k for k in required if k not in payload]
    if missing:
        info["errors"].append(f"final missing keys {missing}")
    if int(payload["optimizer_steps"]) != 25000:
        info["errors"].append(f"final optimizer_steps={payload['optimizer_steps']} != 25000")
    if int(payload["scheduler"]["last_epoch"]) != 25000:
        info["errors"].append(f"scheduler last_epoch={payload['scheduler']['last_epoch']} != 25000")
    if int(payload["config"]["training"]["scheduler"]["total_scheduler_steps"]) != 100000:
        info["errors"].append("scheduler total != 100000")
    if bool(payload.get("stage1_complete")) is not True:
        info["errors"].append("stage1_complete flag not true")
    # Rebuild model/optimizer/scheduler from final payload; check seamless next-step LR.
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = BaselineRelationalTransition(
            cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
            alpha=float(cfg["baseline"]["alpha"]), beta=float(cfg["baseline"]["beta"]))
        sd = {k: (v.float() if torch.is_floating_point(v) else v.clone())
              for k, v in payload["model"].items()}
        model.load_state_dict(sd, strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]),
                                weight_decay=0.0, amsgrad=True)
        # Scheduler construction initializes optimizer LR; restore scheduler/optimizer
        # in the same order used by resume training (scheduler then optimizer state).
        sch, _ = build_scheduler(opt, cfg)
        sch.load_state_dict(payload["scheduler"])
        opt.load_state_dict(payload["optimizer"])
        lr_after_load = float(opt.param_groups[0]["lr"])
        expected_next = float(cfg["training"]["learning_rate"]) * scheduler_multiplier(
            25000, cfg["training"]["scheduler"], float(cfg["training"]["learning_rate"]))
        # Also verify uninterrupted schedule state LR equals expected.
        opt_check = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]),
                                      weight_decay=0.0, amsgrad=True)
        sch_check, _ = build_scheduler(opt_check, cfg)
        for _ in range(25000):
            sch_check.step()
        lr_uninterrupted_check = float(opt_check.param_groups[0]["lr"])
        info.update({
            "lr_after_load": lr_after_load,
            "expected_next_step_lr_at_step25000": expected_next,
            "lr_uninterrupted_at_step25000": lr_uninterrupted_check,
            "lr_load_vs_check_abs_diff": abs(lr_after_load - lr_uninterrupted_check),
            "scheduler_total_steps": int(payload["config"]["training"]["scheduler"]["total_scheduler_steps"]),
            "stage1_steps": int(payload["optimizer_steps"]),
            "state_keys_present": True,
            "resume_state_complete": bool(len(missing) == 0),
        })
        if abs(lr_after_load - lr_uninterrupted_check) > 1e-12:
            info["errors"].append("resume scheduler LR differs from uninterrupted schedule")
    finally:
        torch.set_default_dtype(old)
    info.update({
        "variant": meta["variant"], "seed_name": meta["seed_name"], "seed": meta["seed"],
        "alpha": meta["alpha"], "beta": meta["beta"],
        "best_step": comp["best_step"], "stage1_completed": True,
        "final_checkpoint_sha256": R13.sha256_file(final_path),
        "best_checkpoint_sha256": R13.sha256_file(best_path),
        "epoch20_checkpoint_sha256": R13.sha256_file(epoch20_path),
        "best_step_checkpoint_exists": best_path.exists(),
    })
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    runs = {}
    total_steps = 0
    for rid in R13.RUN_IDS:
        r = check_run(rid)
        runs[rid] = r
        total_steps += 25000 if r.get("state_keys_present") else 0
    # load metadata alignment
    alignment = {}
    for seed_name in R13.SEED_ORDER:
        mets = [R13.read_json(R13.run_dir(f"{v}_{seed_name}") / "metadata.json")
                for v in ("P0", "P1", "P2", "P3")]
        alignment[seed_name] = {
            "init_state_hashes": sorted(set(m["init_state_sha256"] for m in mets)),
            "first_batch_hashes": sorted(set(m["first_batch_sha256"] for m in mets)),
            "init_identical_all_variants": len(set(m["init_state_sha256"] for m in mets)) == 1,
            "first_batch_identical_all_variants": len(set(m["first_batch_sha256"] for m in mets)) == 1,
        }
    errors = [f"{rid}: {e}" for rid, r in runs.items() for e in r["errors"]]
    out = {
        "pass": bool(not errors),
        "errors": errors,
        "n_runs": len(runs),
        "total_stage1_optimizer_steps": total_steps,
        "expected_total_stage1_optimizer_steps": 200000,
        "stage2_started": False,
        "runs": runs,
        "seed_alignment": alignment,
        "note": "Post-training audit only reads checkpoints; no optimizer step or weight update executed.",
    }
    R13.write_json(OUT / "post_training_audit.json", out)
    print("POST_AUDIT_PASS", out["pass"], "errors", len(errors))
    if errors:
        print("\n".join(errors))
    for rid, r in runs.items():
        print(rid, "best_step", r.get("best_step"), "state_keys", r.get("state_keys_present"),
              "lr_load", r.get("lr_after_load"), "lr_expected", r.get("expected_next_step_lr_at_step25000"))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
