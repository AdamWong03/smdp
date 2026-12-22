"""Post-training audit for Round-13 Stage 2.

Verifies exact Stage-2 added steps (4 x 75,000 = 300,000), full-state snapshots,
scheduler/LR continuity to 1e-5 at step 100,000, preserved Stage-1 hashes, and
no Stage-2/P1/P2 contamination. Read-only; no optimizer step or inference.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13
from round13_model import BaselineRelationalTransition
from round13_train import build_scheduler, scheduler_multiplier

ROOT = R13.ROOT
S2 = ROOT / "results/round13_stage2"
CFG = json.loads((ROOT / "configs/round13_stage2.json").read_text())
LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]
SNAP_STEPS = [40000, 60000, 80000, 90000, 95000, 100000]


def sha(p):
    return R13.sha256_file(Path(p))


def main():
    errors = []
    pre = json.loads((S2 / "preflight_resume_audit.json").read_text())
    if not pre.get("pass"):
        errors.append("preflight not pass")
    runs = {}
    total_added = 0
    for line in LINES:
        rd = ROOT / f"runs/round13_stage2_{line}"
        rec = {"errors": []}
        comp_p = rd / "stage2_complete.json"
        if not comp_p.exists():
            rec["errors"].append("missing stage2_complete.json"); runs[line] = rec; continue
        comp = json.loads(comp_p.read_text())
        meta = json.loads((rd / "metadata.json").read_text())
        bm = json.loads((rd / "best_meta.json").read_text())
        variant, seed_name = line.split("_")
        expected_alpha = 1.0 if variant == "P0" else float(CFG["p3_frozen"]["alpha"])
        expected_beta = 1.0 if variant == "P0" else float(CFG["p3_frozen"]["beta"])
        rec.update({
            "optimizer_steps": comp["optimizer_steps"],
            "stage1_steps": comp["stage1_steps"],
            "stage2_added_steps": comp["stage2_added_steps"],
            "scheduler_last_epoch": comp["scheduler_last_epoch"],
            "final_lr": comp["final_lr_after_stage2"],
            "best_step": bm["best_step"],
            "best_selection_loss": bm["best_selection_loss"],
        })
        if int(comp["optimizer_steps"]) != 100000:
            rec["errors"].append(f"optimizer_steps {comp['optimizer_steps']} != 100000")
        if int(comp["stage2_added_steps"]) != 75000:
            rec["errors"].append(f"added steps {comp['stage2_added_steps']} != 75000")
        if int(comp["scheduler_last_epoch"]) != 100000:
            rec["errors"].append("scheduler last_epoch != 100000")
        if abs(float(comp["final_lr_after_stage2"]) - 1e-5) > 1e-12:
            rec["errors"].append(f"final lr {comp['final_lr_after_stage2']} != 1e-5")
        total_added += int(comp["stage2_added_steps"])
        # Verify all required fixed snapshots + stage2_best/last exist and have full state.
        files = {}
        for s in SNAP_STEPS:
            p = rd / "checkpoints" / f"step_{s:06d}.pt"
            files[f"step_{s:06d}"] = p
        files["stage2_best"] = rd / "stage2_best.pt"
        files["stage2_final"] = rd / "stage2_final.pt"
        files["last"] = rd / "last.pt"
        rec["snapshot_checks"] = {}
        for name, p in files.items():
            if not p.exists():
                rec["errors"].append(f"missing {name}"); continue
            payload = torch.load(str(p), map_location="cpu", weights_only=False)
            chk = {"sha256": sha(p), "size_bytes": p.stat().st_size}
            step = int(payload.get("optimizer_steps", -1))
            chk["optimizer_steps"] = step
            chk["scheduler_last_epoch"] = int(payload.get("scheduler", {}).get("last_epoch", -1))
            chk["full_state_keys"] = all(k in payload for k in
                                         ("model", "optimizer", "scheduler", "rng", "cuda_rng",
                                          "loader_rng", "numpy_rng", "python_rng"))
            b = payload.get("baseline", {})
            chk["alpha"] = float(b.get("alpha", float("nan")))
            chk["beta"] = float(b.get("beta", float("nan")))
            if name.startswith("step_"):
                exp = int(name.split("_")[1])
                if step != exp:
                    rec["errors"].append(f"{name} optimizer_steps {step} != {exp}")
                if chk["scheduler_last_epoch"] != exp:
                    rec["errors"].append(f"{name} scheduler last_epoch != {exp}")
            if name == "stage2_final" and step != 100000:
                rec["errors"].append(f"stage2_final step {step} != 100000")
            if not chk["full_state_keys"]:
                rec["errors"].append(f"{name} missing full state keys")
            if abs(chk["alpha"] - expected_alpha) > 1e-15 or abs(chk["beta"] - expected_beta) > 1e-15:
                rec["errors"].append(f"{name} alpha/beta mismatch")
            if name in ("stage2_best", "stage2_final"):
                chk["expected_best_step"] = int(bm["best_step"]) if name == "stage2_best" else None
                if name == "stage2_best" and step != int(bm["best_step"]):
                    rec["errors"].append(f"stage2_best step {step} != best_meta {bm['best_step']}")
            rec["snapshot_checks"][name] = chk
        # Reconstruct full model/optimizer/scheduler from final and verify LR/resume state.
        old = torch.get_default_dtype(); torch.set_default_dtype(torch.float32)
        try:
            final_payload = torch.load(str(rd / "stage2_final.pt"), map_location="cpu", weights_only=False)
            cfg = final_payload["config"]
            model = BaselineRelationalTransition(
                cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
                alpha=float(final_payload["baseline"]["alpha"]),
                beta=float(final_payload["baseline"]["beta"]))
            model.load_state_dict({k: (v.float() if torch.is_floating_point(v) else v.clone())
                                   for k, v in final_payload["model"].items()}, strict=True)
            opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]),
                                    weight_decay=0.0, amsgrad=True)
            sch, _ = build_scheduler(opt, cfg)
            sch.load_state_dict(final_payload["scheduler"])
            opt.load_state_dict(final_payload["optimizer"])
            lr_load = float(opt.param_groups[0]["lr"])
            rec["final_model_restore_strict"] = True
            rec["final_lr_loaded"] = lr_load
            rec["final_lr_expected"] = 1e-5
            if abs(lr_load - 1e-5) > 1e-12:
                rec["errors"].append(f"loaded final lr {lr_load} != 1e-5")
        finally:
            torch.set_default_dtype(old)
        # Protected Stage-1 file hashes unchanged
        for rel, h in pre.get("protected_stage1_hashes", {}).items():
            p = ROOT / rel
            if not p.exists() or sha(p) != h["sha256"]:
                rec["errors"].append(f"protected Stage1 changed: {rel}")
        # Stage-2 source metadata matches preflight alpha/beta/normalization
        if abs(float(meta["alpha"]) - expected_alpha) > 1e-15 or abs(float(meta["beta"]) - expected_beta) > 1e-15:
            rec["errors"].append("metadata alpha/beta mismatch")
        errors.extend(f"{line}: {e}" for e in rec["errors"])
        runs[line] = rec
    if total_added != 300000:
        errors.append(f"total added steps {total_added} != 300000")
    for v in ("P1", "P2"):
        for s in ("seed1", "seed2"):
            if (ROOT / f"runs/round13_stage2_{v}_{s}").exists():
                errors.append(f"unexpected Stage2 dir for paused {v}_{s}")
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pass": bool(not errors),
        "errors": errors,
        "n_lines": len(runs),
        "total_stage2_added_steps": total_added,
        "expected_total_stage2_added_steps": 300000,
        "stage2_paused_lines_p1_p2_untouched": True,
        "preflight_pass": bool(pre.get("pass")),
        "runs": runs,
        "note": "Read-only post-training audit; no optimizer.step/backward executed.",
    }
    (S2 / "post_training_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print("POST_AUDIT_PASS", out["pass"], "errors", len(errors),
          "total_added_steps", total_added)
    for e in errors:
        print(e)
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
