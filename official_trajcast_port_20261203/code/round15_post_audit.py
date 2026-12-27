"""Read-only post-run audit for Round-15 artifacts and protocol compliance."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

OUT_AUDIT = R.OUT / "POST_AUDIT.json"

def lj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None

def main():
    cfg = R.load_config()
    errors = []
    warnings = []
    audit = {"round": 15, "config_sha256": R.sha256_file(R.CONFIG)}
    # P0/preflight checks
    p0t = lj(R.OUT / "p0_offline" / "p0_tests.json")
    p1t = lj(R.OUT / "p1_training" / "p1_stats_tests.json")
    if not (p0t and p0t.get("all_pass")): errors.append("P0 tests not all_pass")
    if not (p1t and p1t.get("all_pass")): errors.append("P1 preflight tests not all_pass")
    for rel, h in (p1t or {}).get("tested_code_sha256", {}).items():
        if R.sha256_file(R.ROOT / rel) != h:
            errors.append(f"tested code hash mismatch {rel}")
    audit["p0_tests_all_pass"] = bool(p0t and p0t.get("all_pass"))
    audit["p1_preflight_all_pass"] = bool(p1t and p1t.get("all_pass"))
    audit["p1"] = {}
    expected = {"T0": 0, "T1": 1000, "T2": 961}
    for seed in R.SEED_ORDER:
        audit["p1"][seed] = {}
        for arm in R.ARM_ORDER:
            rd = R.ROOT / "runs" / f"round15_{seed}_{arm}"
            rec = {"errors": []}
            res = lj(rd / "result.json"); fail = lj(rd / "failure.json")
            meta = lj(rd / "metadata.json")
            if fail is not None:
                rec["failed"] = True
                rec["failure"] = fail
                rec["errors"].append("arm failed: " + str(fail.get("reason") or fail.get("error")))
                audit["p1"][seed][arm] = rec
                continue
            if res is None:
                rec["errors"].append("missing result.json (incomplete)")
                audit["p1"][seed][arm] = rec
                continue
            rec.update({"failed": False, "state": res.get("state"), "updates": res.get("updates"),
                        "final_step": res.get("final_step"),
                        "stats_events": res.get("stats_events"),
                        "t2_events": res.get("t2_events"),
                        "t2_reset_count": res.get("t2_reset_count"),
                        "final_checkpoint_sha256": res.get("final_checkpoint_sha256")})
            if res.get("state") != "completed": rec["errors"].append("not completed")
            if int(res.get("updates", -1)) != 5000: rec["errors"].append("updates != 5000")
            if int(res.get("final_step", -1)) != 5000: rec["errors"].append("final_step != 5000")
            if int(res.get("stats_events", -1)) != expected[arm]:
                rec["errors"].append(f"stats_events {res.get('stats_events')} != {expected[arm]}")
            if arm == "T2" and int(res.get("t2_events", -1)) != 961:
                rec["errors"].append(f"t2_events {res.get('t2_events')} != 961")
            if arm == "T2" and int(res.get("t2_reset_count", -1)) != 7:
                rec["errors"].append(f"t2_reset_count {res.get('t2_reset_count')} != 7")
            # diagnostic rows
            cp = rd / "training_curve.jsonl"; sp = rd / "stats_diagnostics.jsonl"
            curve = [json.loads(x) for x in cp.read_text().splitlines() if x.strip()] if cp.exists() else []
            srows = [json.loads(x) for x in sp.read_text().splitlines() if x.strip()] if sp.exists() else []
            rec["training_curve_rows"] = len(curve); rec["stats_diag_rows"] = len(srows)
            if len(curve) != 5000: rec["errors"].append(f"training curve rows {len(curve)} != 5000")
            if len(srows) != expected[arm]: rec["errors"].append(f"stats diag rows {len(srows)} != {expected[arm]}")
            if curve:
                lrs = {float(x.get("lr", -1)) for x in curve}
                if lrs != {1e-5}: rec["errors"].append(f"lr not fixed 1e-5: {lrs}")
                ups = [int(x.get("update", -1)) for x in curve]
                if ups != list(range(1, 5001)): rec["errors"].append("curve update numbering not 1..5000")
                nonfin = sum(1 for x in curve if not all(math.isfinite(float(x[k])) for k in ("base_loss", "base_grad_norm", "total_grad_norm_pre_clip")))
                if nonfin: rec["errors"].append(f"{nonfin} nonfinite training curve rows")
            if srows:
                ups = [int(x.get("update", -1)) for x in srows]
                exp_ups = [i for i in range(1, 5001) if i % 5 == 0 and (arm != "T2" or i >= 200)]
                if ups != exp_ups: rec["errors"].append("stats update cadence/start mismatch")
                for x in srows:
                    if not x.get("one_step_gradient_only"): rec["errors"].append("one_step_gradient_only not recorded"); break
                    sn = float(x.get("stats_grad_norm", float("nan"))); bn = float(x.get("base_grad_norm", float("nan")))
                    scale = float(x.get("stats_gradient_scale", float("nan")))
                    if not math.isfinite(sn) or not math.isfinite(bn) or not math.isfinite(scale):
                        rec["errors"].append("nonfinite fatigue diagnostics"); break
                    if sn < 1e-10:
                        if not x.get("stats_treated_zero") or scale != 0.0:
                            rec["errors"].append("stats zero-threshold rule mismatch"); break
                    else:
                        if abs(scale * sn - 0.25 * bn) > 1e-5 * max(1.0, 0.25 * bn):
                            rec["errors"].append("stats gradient rescale not 25% of base norm"); break
                if arm == "T2":
                    ages = [x.get("t2_replica", {}).get("sampled_ages") for x in srows]
                    if any(a is None or max(a) > 1000 or min(a) < 8 for a in ages):
                        rec["errors"].append("T2 ages invalid")
                    resets = sum(1 for x in srows if x.get("t2_replica", {}).get("reset_performed_after_sampling"))
                    rec["t2_resets_logged"] = resets
                    if resets != 7: rec["errors"].append(f"T2 resets logged {resets} != 7")
                    # age progression: starts at 8, increments 8 per active event, reset after 1000
                    prev_age = 0; exp_ages = [8]
                    for k in range(1, len(srows)):
                        prev = exp_ages[-1]
                        if prev >= 1000: prev = 0
                        exp_ages.append(prev + 8)
                    got = [min(x["t2_replica"]["sampled_ages"]) for x in srows]
                    if got != exp_ages: rec["errors"].append("T2 age progression/reset mismatch")
                    # distinct TRAIN starts per event
                    for x in srows:
                        ids = x.get("t2_replica", {}).get("replica_start_ids", [])
                        if len(ids) != 8 or len(set(ids)) != 8:
                            rec["errors"].append("T2 replicas not 8 distinct starts"); break
            # checkpoint state hash and dtype
            fp = rd / "final.pt"
            if not fp.exists():
                rec["errors"].append("missing final.pt")
            else:
                payload = torch.load(str(fp), map_location="cpu", weights_only=False)
                sha = R.state_sha(payload["model"])
                rec["final_state_sha256"] = sha
                if sha != res.get("final_state_sha256"): rec["errors"].append("final state sha mismatch")
                if R.sha256_file(fp) != res.get("final_checkpoint_sha256"): rec["errors"].append("final file sha mismatch")
                dtypes = {str(v.dtype) for v in payload["model"].values() if torch.is_tensor(v) and v.is_floating_point()}
                if dtypes != {"torch.float32"}: rec["errors"].append(f"final model dtypes {dtypes}")
                if int(payload.get("optimizer_steps", -1)) != 5000: rec["errors"].append("checkpoint optimizer_steps !=5000")
                if meta and int(meta.get("parameters", -1)) != 2365642: rec["errors"].append("metadata parameter count != 2365642")
                if meta and meta.get("initial_state_sha256") != res.get("initial_state_sha256"): rec["errors"].append("initial sha mismatch meta/result")
                if meta and meta.get("config_sha256") != R.sha256_file(R.CONFIG): rec["errors"].append("config hash mismatch vs current config")
            if rec["errors"]:
                errors.extend([f"P1 {seed} {arm}: {e}" for e in rec["errors"]])
            audit["p1"][seed][arm] = rec
    # P2 audit
    audit["p2"] = {}
    roll = R.OUT / "p2_rollouts" / "rollouts"
    for seed in R.SEED_ORDER:
        audit["p2"][seed] = {}
        for arm in R.ARM_ORDER:
            d = roll / f"{seed}_{arm}"
            rec = {"errors": []}
            fail = lj(d / "failure.json"); res = lj(d / "result.json"); safety = lj(d / "safety_100ps.json")
            if fail is not None:
                rec["failed"] = True; rec["failure_reason"] = (fail.get("failure") or {}).get("reason")
                if not (d / "SAFETY_PASSED_100PS").exists() and not (fail.get("step") or fail.get("failed_step")):
                    rec["errors"].append("failed arm missing failure step")
                # Failed arms are allowed scientific failures; artifact consistency only checked.
            elif res is None:
                rec["errors"].append("missing rollout result/failure (incomplete)")
            else:
                rec["failed"] = False; rec["state"] = res.get("state"); rec["steps"] = res.get("steps")
                rec["duration_ps"] = res.get("duration_ps")
                if res.get("state") != "completed" or int(res.get("steps", -1)) != 100000:
                    rec["errors"].append("rollout not completed 100000 steps")
                if not (d / "ARM_COMPLETED").exists(): rec["errors"].append("missing ARM_COMPLETED")
                if not (d / "SAFETY_PASSED_100PS").exists(): rec["errors"].append("missing SAFETY_PASSED_100PS")
                if not (safety and safety.get("arm_safety_pass")): rec["errors"].append("safety summary not pass")
                for state in ("val0", "val600"):
                    td = d / state
                    for fn in ("trajectory.extxyz", "trajectory_100ps.extxyz", "state.extxyz", "rng.pt",
                               "positions.f32.npy", "velocities.f32.npy", "events_100ps.json", "events_500ps.json",
                               "result.json", "COMPLETED"):
                        if not (td / fn).exists(): rec["errors"].append(f"missing {state}/{fn}")
                    if (td / "positions.f32.npy").exists():
                        q = np.load(td / "positions.f32.npy", mmap_mode="r"); v = np.load(td / "velocities.f32.npy", mmap_mode="r")
                        if tuple(q.shape) != (100001, 192, 3) or tuple(v.shape) != (100001, 192, 3):
                            rec["errors"].append(f"array shape mismatch {state}: {q.shape} {v.shape}")
                        if not (np.isfinite(q).all() and np.isfinite(v).all()):
                            rec["errors"].append(f"nonfinite arrays {state}")
            if rec["errors"]:
                errors.extend([f"P2 {seed} {arm}: {e}" for e in rec["errors"]])
            audit["p2"][seed][arm] = rec
    # Baseline arrays
    for seed in R.SEED_ORDER:
        for state in ("val0", "val600"):
            nm = f"{seed}_B_{state}"
            for suf in ("positions", "velocities"):
                p = R.OUT / "p2_rollouts" / "baseline_arrays" / f"{nm}_{suf}.f32.npy"
                if not p.exists(): errors.append(f"missing baseline array {p.name}")
    audit["errors"] = errors
    audit["warnings"] = warnings
    audit["POST_AUDIT_PASS"] = bool(len(errors) == 0)
    R.write_json(OUT_AUDIT, audit)
    print(json.dumps({"POST_AUDIT_PASS": audit["POST_AUDIT_PASS"], "n_errors": len(errors),
                      "errors_sample": errors[:20]}, indent=2), flush=True)
    if errors:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
