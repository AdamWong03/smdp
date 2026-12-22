"""Round-13 Stage-2 zero-step preflight audit (must PASS before GPU training).

Checks:
1) SHA-256 of four Stage-1 stage1_final.pt against snapshot LARGE_ARTIFACTS_EXTERNAL.json.
2) Full state restoration: optimizer_steps=25000, scheduler.last_epoch=25000,
   total_scheduler_steps=100000, current LR exactly 0.00026353405848480966.
3) P3 frozen alpha/beta and identical s_q/s_v / mass scales for all lines.
4) Records protected Stage-1 artifact hashes (never modified by Stage2).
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
OUT = ROOT / "results/round13_stage2"
OUT.mkdir(parents=True, exist_ok=True)
SNAP = Path("/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127")
STAGE1_LARGE = SNAP / "official_trajcast_port_20261203/results/round13/LARGE_ARTIFACTS_EXTERNAL.json"
CFG = json.loads((ROOT / "configs/round13_stage2.json").read_text())

EXPECTED_ALPHA = 0.611736306101146
EXPECTED_BETA = 0.1767698740047126
EXPECTED_LR_25K = 0.00026353405848480966
EXPECTED_SQ = 0.05754248797893524
EXPECTED_SV = 0.013043714687228203
MASS_SCALES = [0.07221529632806778, 0.015784917399287224]
RUN_LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]


def sha256(path):
    return R13.sha256_file(Path(path))


def main():
    errors = []
    lines = []
    log_path = OUT / "tests/preflight_resume_audit.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def rec(msg):
        print(msg, flush=True)
        lines.append(msg)

    rec(f"[preflight] start {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    large = json.loads(STAGE1_LARGE.read_text())
    sha_index = {x["path"]: x for x in large["excluded_from_git"]}

    results = {}
    protected = {}
    for rid in RUN_LINES:
        variant, seed_name = rid.split("_")
        rel = CFG["stage1_final_paths"][rid]
        p = ROOT / rel
        payload = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = payload["config"]
        b = payload["baseline"]
        alpha, beta = float(b["alpha"]), float(b["beta"])
        entry = {
            "stage1_final_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256": sha256(p),
            "snapshot_large_sha256": sha_index.get(rel, {}).get("sha256"),
            "snapshot_large_size_bytes": sha_index.get(rel, {}).get("size_bytes"),
        }
        entry["sha_matches_large_artifacts"] = (
            entry["sha256"] == entry["snapshot_large_sha256"]
            and entry["size_bytes"] == entry["snapshot_large_size_bytes"])
        if not entry["sha_matches_large_artifacts"]:
            errors.append(f"{rid}: stage1_final SHA/size mismatch vs LARGE_ARTIFACTS")
        # Check baseline exact/frozen
        expected_alpha = 1.0 if variant == "P0" else EXPECTED_ALPHA
        expected_beta = 1.0 if variant == "P0" else EXPECTED_BETA
        entry["alpha"] = alpha
        entry["beta"] = beta
        entry["alpha_matches"] = abs(alpha - expected_alpha) <= 1e-15
        entry["beta_matches"] = abs(beta - expected_beta) <= 1e-15
        if not entry["alpha_matches"] or not entry["beta_matches"]:
            errors.append(f"{rid}: alpha/beta mismatch {alpha}/{beta}")
        # Normalization exact
        norm = cfg["normalization"]
        rms = [float(x) for x in norm["rms_targets"]]
        mass = [float(x) for x in norm["mass_weighted_rms_targets"]]
        entry["rms_targets"] = rms
        entry["mass_weighted_rms_targets"] = mass
        entry["rms_matches_stage1"] = (rms[0] == EXPECTED_SQ and rms[1] == EXPECTED_SV)
        entry["mass_matches_stage1"] = (mass[0] == MASS_SCALES[0] and mass[1] == MASS_SCALES[1])
        if not entry["rms_matches_stage1"] or not entry["mass_matches_stage1"]:
            errors.append(f"{rid}: s_q/s_v or mass scales mismatch")
        # Full state restore check
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            model = BaselineRelationalTransition(
                cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
                alpha=alpha, beta=beta)
            state = {k: (v.float() if torch.is_floating_point(v) else v.clone())
                     for k, v in payload["model"].items()}
            model.load_state_dict(state, strict=True)
            opt = torch.optim.AdamW(model.parameters(),
                                    lr=float(cfg["training"]["learning_rate"]),
                                    weight_decay=0.0, amsgrad=True)
            sch, _ = build_scheduler(opt, cfg)
            sch.load_state_dict(payload["scheduler"])
            opt.load_state_dict(payload["optimizer"])
            lr_load = float(opt.param_groups[0]["lr"])
            # expected LR at step 25000 via same frozen 100k schedule
            expected_lr = float(cfg["training"]["learning_rate"]) * scheduler_multiplier(
                25000, cfg["training"]["scheduler"], float(cfg["training"]["learning_rate"]))
            lr_rounded_12 = round(lr_load, 12)
            entry.update({
                "model_restore_strict": True,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "optimizer_steps": int(payload["optimizer_steps"]),
                "scheduler_last_epoch": int(payload["scheduler"]["last_epoch"]),
                "scheduler_total_steps": int(cfg["training"]["scheduler"]["total_scheduler_steps"]),
                "lr_loaded": lr_load,
                "lr_expected_exact": expected_lr,
                "lr_expected_reported_12dp": 0.000263534058,
                "lr_rounded_12dp": lr_rounded_12,
                "lr_matches_exact": abs(lr_load - expected_lr) <= 1e-15,
                "lr_rounded_matches_reported": lr_rounded_12 == 0.000263534058,
                "full_state_keys_present": all(k in payload for k in (
                    "model", "optimizer", "scheduler", "rng", "cuda_rng", "loader_rng",
                    "numpy_rng", "python_rng", "optimizer_steps")),
            })
            if entry["optimizer_steps"] != 25000:
                errors.append(f"{rid}: optimizer_steps {entry['optimizer_steps']} != 25000")
            if entry["scheduler_last_epoch"] != 25000:
                errors.append(f"{rid}: scheduler.last_epoch {entry['scheduler_last_epoch']} != 25000")
            if entry["scheduler_total_steps"] != 100000:
                errors.append(f"{rid}: scheduler total {entry['scheduler_total_steps']} != 100000")
            if not entry["lr_matches_exact"] or not entry["lr_rounded_matches_reported"]:
                errors.append(f"{rid}: LR check failed {lr_load} vs {expected_lr}")
            if not entry["full_state_keys_present"]:
                errors.append(f"{rid}: missing full state keys")
        finally:
            torch.set_default_dtype(old)
        # For P3 additionally verify against p3_coefficients.json exact text values
        if variant == "P3":
            p3 = json.loads((ROOT / "results/round13/p3_coefficients.json").read_text())
            entry["p3_source_alpha"] = float(p3["alpha_com_optimal"])
            entry["p3_source_beta"] = float(p3["beta_com_optimal"])
            entry["p3_matches_source"] = (
                alpha == float(p3["alpha_com_optimal"])
                and beta == float(p3["beta_com_optimal"]))
            if not entry["p3_matches_source"]:
                errors.append(f"{rid}: P3 coefficients differ from p3_coefficients.json")
        results[rid] = entry
        rec(f"[preflight] {rid}: sha_match={entry['sha_matches_large_artifacts']} "
            f"alpha={alpha} beta={beta} steps={entry['optimizer_steps']} "
            f"last_epoch={entry['scheduler_last_epoch']} lr={lr_load:.16f} pass={not any(rid in e for e in errors)}")

    # Record protected Stage-1 artifacts for post-training verification.
    protected_paths = []
    for rid in RUN_LINES:
        for suffix in ("stage1_final.pt", "best.pt", "checkpoints/epoch_0020.pt"):
            rel = f"runs/round13_{rid}/{suffix}"
            protected_paths.append(rel)
    protected_paths += ["ROUND13_STAGE1_REPORT.md", "results/round13/MANIFEST.json",
                        "results/round13/SUMMARY.json", "results/round13/learning_curves.csv",
                        "configs/round13_stage1.json"]
    for rel in protected_paths:
        p = ROOT / rel
        if p.exists():
            protected[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
        else:
            errors.append(f"protected Stage1 path missing: {rel}")

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pass": bool(not errors),
        "errors": errors,
        "stage2_config": str(ROOT / "configs/round13_stage2.json"),
        "stage1_large_artifacts_index": str(STAGE1_LARGE),
        "lines": results,
        "expected": {
            "alpha_P3": EXPECTED_ALPHA, "beta_P3": EXPECTED_BETA,
            "alpha_P0": 1.0, "beta_P0": 1.0,
            "s_q": EXPECTED_SQ, "s_v": EXPECTED_SV,
            "mass_weighted_rms_targets": MASS_SCALES,
            "optimizer_steps": 25000, "scheduler_last_epoch": 25000,
            "total_scheduler_steps": 100000,
            "lr_at_25000_exact": EXPECTED_LR_25K,
            "lr_at_25000_reported_12dp": 0.000263534058,
        },
        "protected_stage1_hashes": protected,
    }
    (OUT / "preflight_resume_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    rec(f"PREFLIGHT_RESUME_AUDIT_PASS {out['pass']} errors={len(errors)}")
    log_path.write_text("\n".join(lines) + "\n")
    if errors:
        print("\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
