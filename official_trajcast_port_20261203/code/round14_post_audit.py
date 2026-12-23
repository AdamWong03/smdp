"""Read-only Round-14 post-training audit.

Verifies strict 2 x 60,000 = 120,000 optimizer steps, exact snapshots,
full resumable state for 60k->100k, clear dtype policies (native FP64 vs
native FP32/L2), preflight gate, protected control hashes, and valid sets.
Writes results/round14/post_training_audit.json with POST_AUDIT_PASS.
No optimizer step, backward, or file modification in runs/ is performed.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R


def sha(path):
    return R.sha256_file(Path(path))


def tensor_state_dtypes(payload):
    model_dtypes = set()
    for v in payload["model"].values():
        if torch.is_tensor(v) and v.is_floating_point():
            model_dtypes.add(str(v.dtype))
    opt_dtypes = set()
    opt_keys = set()
    for st in payload["optimizer"].get("state", {}).values():
        for k, v in st.items():
            opt_keys.add(k)
            if torch.is_tensor(v) and v.is_floating_point():
                opt_dtypes.add(str(v.dtype))
    return sorted(model_dtypes), sorted(opt_dtypes), sorted(opt_keys)


def check_snapshot(rec, arm, name, path, expected_step, expected_dtype, best_step=None):
    if not path.exists():
        rec["errors"].append(f"missing snapshot {name}: {path}")
        return None
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    info = {
        "path": str(path), "size_bytes": path.stat().st_size,
        "sha256": sha(path),
        "optimizer_steps": int(payload.get("optimizer_steps", -1)),
        "scheduler_last_epoch": int(payload.get("scheduler", {}).get("last_epoch", -1)),
        "baseline": payload.get("baseline"),
        "full_state_keys_present": all(k in payload for k in (
            "model", "optimizer", "scheduler", "rng", "cuda_rng",
            "loader_rng", "numpy_rng", "python_rng")),
    }
    md, od, ok = tensor_state_dtypes(payload)
    info["model_floating_dtypes"] = md
    info["optimizer_floating_state_dtypes"] = od
    info["optimizer_state_keys"] = ok
    if info["optimizer_steps"] != int(expected_step):
        rec["errors"].append(f"{name}: optimizer_steps {info['optimizer_steps']} != {expected_step}")
    if info["scheduler_last_epoch"] != int(expected_step):
        rec["errors"].append(f"{name}: scheduler_last_epoch {info['scheduler_last_epoch']} != {expected_step}")
    if not info["full_state_keys_present"]:
        rec["errors"].append(f"{name}: missing resumable state keys")
    if md != [expected_dtype]:
        rec["errors"].append(f"{name}: model dtype {md} != {expected_dtype}")
    if od != [expected_dtype]:
        rec["errors"].append(f"{name}: optimizer state dtype {od} != {expected_dtype}")
    if not set(["exp_avg", "exp_avg_sq", "max_exp_avg_sq", "step"]).issubset(set(ok)):
        rec["errors"].append(f"{name}: AdamW amsgrad states missing ({ok})")
    b = payload.get("baseline", {})
    if abs(float(b.get("alpha", -1)) - 1.0) > 1e-15 or abs(float(b.get("beta", -1)) - 1.0) > 1e-15:
        rec["errors"].append(f"{name}: baseline alpha/beta != 1")
    if best_step is not None and int(payload.get("optimizer_steps", -1)) != int(best_step):
        rec["errors"].append(f"{name}: best checkpoint step != best_meta {best_step}")
    rec["snapshots"][name] = info
    return payload


def main():
    cfg = R.load_config()
    preflight = R.read_json(R.OUT / "preflight_audit.json")
    errors = []
    if not preflight.get("pass"):
        errors.append("preflight audit did not pass")
    runs = {}
    total_steps = 0
    for arm in R.ARM_ORDER:
        rec = {"errors": [], "snapshots": {}}
        paths = R.arm_paths(arm, cfg)
        rd = paths["run_dir"]
        expected_dtype = "torch.float64" if arm == "R14-FP64" else "torch.float32"
        comp_p = rd / "training_complete.json"
        if not comp_p.exists():
            rec["errors"].append("missing training_complete.json")
            runs[arm] = rec
            errors.append(f"{arm}: missing training_complete.json")
            continue
        comp = R.read_json(comp_p)
        meta = R.read_json(rd / "metadata.json")
        run_cfg = R.read_json(rd / "config.json")
        curve = [json.loads(x) for x in paths["curve"].read_text().splitlines() if x.strip()]
        steps = [int(r["step"]) for r in curve]
        expected_steps = list(range(R.EVAL_EVERY, R.STOP_STEP + 1, R.EVAL_EVERY))
        if steps != expected_steps:
            rec["errors"].append(f"curve steps mismatch: {len(steps)} points")
        nan_inf_total = int(sum(int(r["grad_stats"]["nan_inf_count"]) for r in curve))
        skipped_total = int(sum(int(r["grad_stats"]["skipped_steps"]) for r in curve))
        nonfinite_validation = 0
        for r in curve:
            v = r["validation"]
            for k, val in v.items():
                if isinstance(val, (int, float)) and not math.isfinite(float(val)):
                    nonfinite_validation += 1
            for k in ("interval_loss_mean", "lr"):
                if not math.isfinite(float(r[k])):
                    nonfinite_validation += 1
        rec.update({
            "arm": arm, "precision": meta["precision"],
            "precision_mode": meta["precision_mode"],
            "parameters": int(meta["parameters"]),
            "expected_parameters": 2365642 if arm == "R14-FP64" else "in_budget_2.13M-2.60M",
            "optimizer_steps": int(comp["optimizer_steps"]),
            "expected_optimizer_steps": R.STOP_STEP,
            "scheduler_last_epoch": int(comp["scheduler_last_epoch"]),
            "scheduler_total_steps": int(comp["scheduler_total_steps"]),
            "final_lr": float(comp["final_lr"]),
            "expected_final_lr": R.expected_lr(R.STOP_STEP, cfg),
            "best_step": int(comp["best_step"]),
            "best_selection_loss": float(comp["best_selection_loss"]),
            "curve_points": len(curve),
            "curve_first_step": steps[0] if steps else None,
            "curve_last_step": steps[-1] if steps else None,
            "curve_nan_inf_total": nan_inf_total,
            "curve_skipped_steps_total": skipped_total,
            "nonfinite_validation_values": nonfinite_validation,
            "world_size": int(meta["ddp"]["world_size"]),
            "devices": meta["ddp"]["devices"],
            "local_batch_sizes": meta["ddp"]["local_batch_sizes"],
            "elapsed_minutes": comp.get("elapsed_minutes"),
            "first_batch_sha256_global": meta["first_batch_sha256_global_cast_fp32"],
            "preflight_audit_sha256_match": (
                meta.get("preflight_audit_sha256") == sha(R.OUT / "preflight_audit.json")),
        })
        if int(comp["optimizer_steps"]) != R.STOP_STEP:
            rec["errors"].append(f"optimizer_steps {comp['optimizer_steps']} != 60000")
        if int(comp["scheduler_last_epoch"]) != R.STOP_STEP:
            rec["errors"].append("scheduler_last_epoch != 60000")
        if int(comp["scheduler_total_steps"]) != R.TOTAL_SCHEDULER_STEPS:
            rec["errors"].append("scheduler_total_steps != 100000")
        if abs(float(comp["final_lr"]) - R.expected_lr(R.STOP_STEP, cfg)) > 1e-12:
            rec["errors"].append(f"final_lr mismatch {comp['final_lr']}")
        if nan_inf_total != 0 or nonfinite_validation != 0:
            rec["errors"].append(f"NaN/Inf present: grad={nan_inf_total}, val={nonfinite_validation}")
        if not rec["preflight_audit_sha256_match"]:
            rec["errors"].append("preflight audit hash mismatch")
        if meta["precision"] != cfg["arms"][arm]["precision"]:
            rec["errors"].append("precision metadata mismatch")
        if int(meta["seed"]) != R.SEED or int(meta["batch_size_global"]) != R.BATCH_SIZE:
            rec["errors"].append("seed/global batch size mismatch")
        if meta["first_batch_sha256_global_cast_fp32"] != R.read_json(
                R.ROOT / "runs/round13_P0_seed1/metadata.json")["first_batch_sha256"]:
            rec["errors"].append("sampling order does not match P0_seed1")
        if [float(x) for x in meta["normalization_rms_targets"]] != [
                float(x) for x in cfg["normalization"]["rms_targets"]]:
            rec["errors"].append("normalization rms mismatch")
        if arm == "R14-FP64":
            if int(meta["parameters"]) != 2365642:
                rec["errors"].append("FP64 parameter count != 2365642")
            if run_cfg["model"] != cfg["model_p0"]:
                rec["errors"].append("FP64 model config != P0")
        else:
            if not (2130000 <= int(meta["parameters"]) <= 2600000):
                rec["errors"].append("L2 parameter count outside budget")
            if run_cfg["model"].get("block_type") != "l2_equivariant":
                rec["errors"].append("L2 block_type != l2_equivariant")
            if run_cfg["model"].get("l2_lmax") != 2 or run_cfg["model"].get("l2_irreps") != "0e+1o+2e":
                rec["errors"].append("L2 lmax/irreps metadata mismatch")
        # snapshots + best/last/final
        bm = R.read_json(rd / "best_meta.json")
        best_step = int(bm["best_step"])
        if best_step != int(comp["best_step"]):
            rec["errors"].append("best_meta vs complete best_step mismatch")
        payloads = {}
        for s in R.SNAPSHOT_STEPS:
            p = rd / "checkpoints" / f"step_{s:06d}.pt"
            payloads[f"step_{s:06d}"] = check_snapshot(
                rec, arm, f"step_{s:06d}", p, s, expected_dtype)
        payloads["best"] = check_snapshot(
            rec, arm, "best", rd / "best.pt", best_step, expected_dtype, best_step=best_step)
        payloads["last"] = check_snapshot(
            rec, arm, "last", rd / "last.pt", R.STOP_STEP, expected_dtype)
        payloads["final"] = check_snapshot(
            rec, arm, "final", rd / "final.pt", R.STOP_STEP, expected_dtype)
        # Reconstruct model + optimizer + scheduler from final payload on CPU.
        try:
            fp = payloads["final"]
            model = R.build_model(arm, cfg, cfg["normalization"]["rms_targets"])
            model.load_state_dict(fp["model"], strict=True)
            for p in model.parameters():
                if p.is_floating_point() and str(p.dtype) != expected_dtype:
                    raise TypeError(f"restored param dtype {p.dtype}")
            # optimizer/scheduler restore on CPU
            lr = float(cfg["training"]["learning_rate"])
            opt = torch.optim.AdamW(
                list(model.parameters()), lr=lr,
                weight_decay=float(cfg["training"]["optimizer"]["weight_decay"]),
                amsgrad=bool(cfg["training"]["optimizer"]["amsgrad"]))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda st: R.scheduler_multiplier(
                    st, cfg["training"]["scheduler"], lr))
            opt.load_state_dict(fp["optimizer"])
            sched.load_state_dict(fp["scheduler"])
            lr_restored = float(opt.param_groups[0]["lr"])
            if abs(lr_restored - R.expected_lr(R.STOP_STEP, cfg)) > 1e-12:
                rec["errors"].append(f"restored final lr {lr_restored} mismatch")
            if int(sched.state_dict()["last_epoch"]) != R.STOP_STEP:
                rec["errors"].append("restored scheduler last_epoch mismatch")
            # dtype check of restored optimizer state
            for st in opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v) and v.is_floating_point() and str(v.dtype) != expected_dtype:
                        rec["errors"].append(f"restored optimizer state {k} dtype {v.dtype}")
                        break
            rec["final_restore_strict"] = True
            rec["final_restored_lr"] = lr_restored
            rec["resume_ready_for_100k_continuation"] = True
            rec["restored_parameter_count"] = sum(p.numel() for p in model.parameters())
            if arm == "R14-L2":
                from round14_model import L2EquivariantRelationalBlock
                rec["restored_all_L2_blocks"] = all(
                    isinstance(b, L2EquivariantRelationalBlock)
                    for b in list(model.proposal_blocks) + list(model.refinement_blocks))
                if not rec["restored_all_L2_blocks"]:
                    rec["errors"].append("restored L2 block classes mismatch")
        except Exception as ex:
            rec["errors"].append(f"final restore failed: {type(ex).__name__}: {ex}")
        total_steps += int(comp["optimizer_steps"])
        rec["pass"] = bool(not rec["errors"])
        errors.extend(f"{arm}: {e}" for e in rec["errors"])
        runs[arm] = rec
    # Cache provenance / protected control hashes from preflight.
    protected_before = preflight.get("protected_control_hashes_before", {})
    protected_now = {}
    protected_ok = True
    for rel, h in protected_before.items():
        p = Path(rel)
        if not p.exists():
            protected_ok = False
            errors.append(f"protected file missing: {rel}")
            continue
        cur = sha(p)
        protected_now[rel] = cur
        if cur != h:
            protected_ok = False
            errors.append(f"protected control modified: {rel}")
    if total_steps != 120000:
        errors.append(f"total optimizer steps {total_steps} != 120000")
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 14,
        "kind": "read_only_post_training_audit",
        "pass": bool(not errors),
        "POST_AUDIT_PASS": bool(not errors),
        "errors": errors,
        "expected_total_optimizer_steps": 120000,
        "actual_total_optimizer_steps": total_steps,
        "steps_per_arm_expected": 60000,
        "n_arms": len(R.ARM_ORDER),
        "arms": runs,
        "preflight_pass": bool(preflight.get("pass")),
        "preflight_audit_sha256": sha(R.OUT / "preflight_audit.json"),
        "protected_control_unchanged": protected_ok,
        "protected_control_hashes_now": protected_now,
        "protocol": {
            "seed": R.SEED, "global_batch_size": R.BATCH_SIZE,
            "normalization": cfg["normalization"],
            "scheduler_total_steps": R.TOTAL_SCHEDULER_STEPS,
            "stop_step": R.STOP_STEP,
            "warmup_cosine": cfg["training"]["scheduler"],
            "optimizer": cfg["training"]["optimizer"],
            "gradient_clip": R.GRAD_CLIP,
            "proposal_weight": R.PROPOSAL_WEIGHT,
            "loss_mode": "mass_weighted",
            "selection": "unweighted endpoint final loss VAL1250",
            "fixed_snapshots": R.SNAPSHOT_STEPS,
        },
        "note": "Read-only audit; no optimizer.step()/backward executed; no file under runs/ written.",
    }
    R.write_json(R.OUT / "post_training_audit.json", out)
    print("POST_AUDIT_PASS", out["POST_AUDIT_PASS"],
          "errors", len(errors), "total_steps", total_steps)
    for e in errors:
        print(e)
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
