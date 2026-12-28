"""Build Round-16 lightweight manifests, endpoint tables, curves and compute log.

Scans formal Round-16 runs and rollout outputs without touching them. Safe to
re-run as experiments progress; deterministic output under results/round16/.
Large weights/trajectories are referenced by path/sha, not copied.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

OUT = R.ROOT / "results/round16"
SEEDS = ["seed1", "seed2", "seed3"]
ARMS16B = ["R16_Aug", "R16_Rev1", "R16_Rev2"]
ARMS16A = ["16A_official_fp32", "16A_dsrtv3_direct", "16A_dsrtv3_ballistic"]


def sha256_or_none(p):
    p = Path(p)
    return R.sha256_file(p) if p.is_file() else None


def read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def status_of(dirp):
    if (dirp / "training_complete.json").is_file():
        return "completed"
    if (dirp / "failure.json").is_file():
        return "failed"
    if (dirp / "metadata.json").is_file():
        return "running_or_interrupted"
    if dirp.exists():
        return "initializing"
    return "not_started"


def endpoint_row(label, seed_name, arm, run_dir, baseline):
    meta = read_json(run_dir / "metadata.json") or {}
    comp = read_json(run_dir / "training_complete.json") or {}
    fail = read_json(run_dir / "failure.json")
    val = comp.get("val_metrics")
    if val is None and run_dir.name.startswith("round15_"):
        res = read_json(run_dir / "result.json") or {}
        val = res.get("val_metrics")
        if val is None:
            p = run_dir / "status.json"
            st = read_json(p) or {}
            val = st.get("val_metrics") or st.get("final_validation")
    b = baseline.get(seed_name, {}).get("val_metrics", {}) if baseline else {}
    row = {
        "label": label, "seed_name": seed_name, "arm": arm,
        "run_dir": str(run_dir), "status": status_of(run_dir),
        "checkpoint": str(run_dir / "final.pt") if (run_dir / "final.pt").is_file() else "",
        "checkpoint_sha256": sha256_or_none(run_dir / "final.pt"),
        "started_at": meta.get("started_at", ""),
        "updates_or_steps": comp.get("updates", meta.get("updates_planned", "")),
        "elapsed_seconds": comp.get("elapsed_seconds", ""),
    }
    if val:
        row.update({
            "position_RMSE_A": val.get("position_RMSE_A"),
            "velocity_RMSE_A_fs": val.get("velocity_RMSE_A_fs"),
            "H_position_RMSE_A": val.get("H_position_RMSE_A"),
            "O_position_RMSE_A": val.get("O_position_RMSE_A"),
            "H_velocity_RMSE_A_fs": val.get("H_velocity_RMSE_A_fs"),
            "O_velocity_RMSE_A_fs": val.get("O_velocity_RMSE_A_fs"),
            "n_frames": val.get("n_frames", 1250),
        })
        if b:
            row["position_worsening_pct_vs_B"] = 100.0 * (val["position_RMSE_A"] - b["position_RMSE_A"]) / b["position_RMSE_A"]
            row["velocity_worsening_pct_vs_B"] = 100.0 * (val["velocity_RMSE_A_fs"] - b["velocity_RMSE_A_fs"]) / b["velocity_RMSE_A_fs"]
    if fail:
        row["failure_error"] = fail.get("error") or fail.get("error_type", "")
    return row


def build_checkpoint_manifest():
    baseline = read_json(R.OUT / "p1_training/baseline_B_val_rmse.json") or {}
    rows = []
    # initial B checkpoints
    cfg16 = read_json(R.ROOT / "configs/round16.json") or {}
    init16 = cfg16.get("workstream_16b_trev_bptt", {}).get("initial_checkpoints", {})
    for seed in SEEDS:
        rel = init16.get(seed)
        if rel:
            p = R.ROOT / rel
            rows.append({
                "checkpoint_id": f"B_{seed}", "role": "16B_initial_round11_B",
                "seed_name": seed, "arm": "B", "path": str(p),
                "exists": p.is_file(), "sha256": sha256_or_none(p),
                "bytes": p.stat().st_size if p.is_file() else None,
                "status": "frozen_initial",
                "val_position_RMSE_A": baseline.get(seed, {}).get("val_metrics", {}).get("position_RMSE_A"),
                "val_velocity_RMSE_A_fs": baseline.get(seed, {}).get("val_metrics", {}).get("velocity_RMSE_A_fs"),
            })
    # 16B finals
    for seed in SEEDS:
        for arm in ARMS16B:
            d = R.ROOT / f"runs/round16_16b_{seed}_{arm}"
            st = status_of(d)
            meta = read_json(d / "metadata.json") or {}
            comp = read_json(d / "training_complete.json") or {}
            rows.append({
                "checkpoint_id": f"{arm}_{seed}", "role": "16B_trev_final_fixed_step_5000",
                "seed_name": seed, "arm": arm,
                "path": str(d / "final.pt"), "exists": (d / "final.pt").is_file(),
                "sha256": sha256_or_none(d / "final.pt"),
                "bytes": (d / "final.pt").stat().st_size if (d / "final.pt").is_file() else None,
                "status": st,
                "updates": comp.get("updates"), "rev_events": comp.get("rev_events"),
                "val_position_RMSE_A": (comp.get("val_metrics") or {}).get("position_RMSE_A"),
                "val_velocity_RMSE_A_fs": (comp.get("val_metrics") or {}).get("velocity_RMSE_A_fs"),
                "started_at": meta.get("started_at"),
                "elapsed_seconds": comp.get("elapsed_seconds"),
            })
    # 16A finals/snapshots
    for arm in ARMS16A:
        d = R.ROOT / f"runs/round16_{arm}_seed1"
        st = status_of(d)
        meta = read_json(d / "metadata.json") or {}
        comp = read_json(d / "training_complete.json") or {}
        for fn in ("final.pt", "best.pt", "step_025000.pt", "step_040000.pt", "step_060000.pt"):
            p = d / fn
            if p.is_file():
                rows.append({
                    "checkpoint_id": f"{arm}_{fn.replace('.pt','')}",
                    "role": "16A_architecture_screening",
                    "seed_name": "seed1", "arm": arm, "path": str(p),
                    "exists": True, "sha256": sha256_or_none(p), "bytes": p.stat().st_size,
                    "status": st, "step": fn,
                    "started_at": meta.get("started_at"),
                    "elapsed_seconds": comp.get("elapsed_seconds"),
                })
        if not any(r["arm"] == arm for r in rows):
            rows.append({
                "checkpoint_id": f"{arm}_none_yet", "role": "16A_architecture_screening",
                "seed_name": "seed1", "arm": arm, "path": str(d / "final.pt"), "exists": False,
                "sha256": None, "bytes": None, "status": st,
                "started_at": meta.get("started_at"),
            })
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "checkpoint_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    return rows


def build_endpoint_tables():
    baseline = read_json(R.OUT / "p1_training/baseline_B_val_rmse.json") or {}
    rows = []
    for seed in SEEDS:
        b = (baseline.get(seed) or {}).get("val_metrics", {})
        if b:
            rows.append({
                "label": f"B_{seed}", "seed_name": seed, "arm": "B",
                "position_RMSE_A": b.get("position_RMSE_A"),
                "velocity_RMSE_A_fs": b.get("velocity_RMSE_A_fs"),
                "H_position_RMSE_A": b.get("H_position_RMSE_A"),
                "O_position_RMSE_A": b.get("O_position_RMSE_A"),
                "H_velocity_RMSE_A_fs": b.get("H_velocity_RMSE_A_fs"),
                "O_velocity_RMSE_A_fs": b.get("O_velocity_RMSE_A_fs"),
                "position_worsening_pct_vs_B": 0.0, "velocity_worsening_pct_vs_B": 0.0,
                "source": "results/round15/p1_training/baseline_B_val_rmse.json",
            })
    # round15 T0 finals
    for seed in SEEDS:
        d = R.ROOT / f"runs/round15_{seed}_T0"
        r = endpoint_row(f"T0_{seed}", seed, "T0", d, baseline)
        rows.append(r)
    # round16 B arms
    for seed in SEEDS:
        for arm in ARMS16B:
            d = R.ROOT / f"runs/round16_16b_{seed}_{arm}"
            rows.append(endpoint_row(f"{arm}_{seed}", seed, arm, d, baseline))
    # 16A smokes/formal
    for arm in ARMS16A:
        for tag, d in (("formal", R.ROOT / f"runs/round16_{arm}_seed1"),
                       ("smoke", R.ROOT / f"runs/SMOKE_round16_{arm}_seed1")):
            if d.exists():
                r = endpoint_row(f"{arm}_{tag}_seed1", "seed1", arm, d, None)
                # smoke curve last row may have val metrics only in curve
                if not r.get("position_RMSE_A"):
                    cpath = d / "training_curve.jsonl"
                    if cpath.is_file():
                        lines = [l for l in cpath.read_text().splitlines() if l.strip()]
                        if lines:
                            last = json.loads(lines[-1])
                            for k in ("position_RMSE_A", "velocity_RMSE_A_fs", "H_position_RMSE_A",
                                      "O_position_RMSE_A", "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs"):
                                r[k] = last.get(k)
                            r["steps_logged"] = last.get("step")
                            r["train_loss_last"] = last.get("train_loss")
                rows.append(r)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    (OUT / "endpoint_metrics").mkdir(parents=True, exist_ok=True)
    with open(OUT / "endpoint_metrics/val1250_endpoint_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    (OUT / "endpoint_metrics/val1250_endpoint_metrics.json").write_text(
        json.dumps(rows, indent=2, default=str) + "\n")
    return rows


def build_training_curves_and_mechanism():
    tc = OUT / "training_curves"
    tc.mkdir(parents=True, exist_ok=True)
    mech = []
    for seed in SEEDS:
        for arm in ARMS16B:
            d = R.ROOT / f"runs/round16_16b_{seed}_{arm}"
            cp = d / "training_curve.jsonl"
            if not cp.is_file():
                continue
            lines = [l for l in cp.read_text().splitlines() if l.strip()]
            shutil.copy2(cp, tc / f"round16_16b_{seed}_{arm}.jsonl")
            rows = [json.loads(l) for l in lines if l.strip()]
            if not rows:
                continue
            ms = read_json(d / "mechanism_summary.json") or (read_json(d / "training_complete.json") or {}).get("mechanism_summary") or {}
            gn = [r["grad_norm"] for r in rows if r.get("grad_norm") is not None]
            rev = [r.get("rev_loss") for r in rows if r.get("rev_loss") is not None]
            mech.append({
                "run_id": f"round16_16b_{seed}_{arm}", "seed_name": seed, "arm": arm,
                "status": status_of(d), "n_curve_rows": len(rows),
                "last_update": rows[-1].get("update"),
                "fwd_loss_last": rows[-1].get("fwd_loss"),
                "rev_sup_loss_last": rows[-1].get("rev_sup_loss"),
                "rev_loss_last": rows[-1].get("rev_loss"),
                "rev_loss_min": min(rev) if rev else None,
                "rev_pos_rmse_A_last": rows[-1].get("rev_pos_rmse_A"),
                "rev_vel_rmse_A_fs_last": rows[-1].get("rev_vel_rmse_A_fs"),
                "grad_norm_last": rows[-1].get("grad_norm"),
                "max_grad_norm_all": max(gn) if gn else None,
                "clipping_frequency": ms.get("clipping_frequency"),
                "clipped_count": ms.get("clipped_count"),
                "wall_time_seconds": ms.get("wall_time_seconds") or rows[-1].get("elapsed_s"),
                "peak_cuda_mem_bytes": ms.get("peak_cuda_mem_bytes") or rows[-1].get("peak_cuda_mem_bytes"),
                "forward_calls_total": ms.get("forward_calls_total"),
                "backward_calls_total": ms.get("backward_calls_total"),
            })
    (OUT / "mechanism_analysis").mkdir(parents=True, exist_ok=True)
    with open(OUT / "mechanism_analysis/mechanism_training_summary.csv", "w", newline="") as f:
        if mech:
            w = csv.DictWriter(f, fieldnames=list(mech[0].keys())); w.writeheader(); w.writerows(mech)
    (OUT / "mechanism_analysis/mechanism_training_summary.json").write_text(
        json.dumps(mech, indent=2, default=str) + "\n")
    # 16A curves
    for arm in ARMS16A:
        d = R.ROOT / f"runs/round16_{arm}_seed1"
        cp = d / "training_curve.jsonl"
        if cp.is_file():
            shutil.copy2(cp, tc / f"round16_{arm}_seed1.jsonl")
    return mech


def build_trajectory_manifest():
    rows = []
    base = OUT / "rollout_metrics/rollouts"
    if base.exists():
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if "_" in name:
                seed, arm = name.split("_", 1)
            else:
                seed, arm = "", name
            for state in ("val0", "val600"):
                sd = d / state
                if not sd.exists():
                    continue
                comp = (sd / "COMPLETED").is_file()
                res = read_json(sd / "result.json") or {}
                fail = read_json(d / "failure.json")
                traj = sd / "trajectory.extxyz"
                row = {
                    "seed_name": seed, "arm": arm, "initial_state": state,
                    "status": "completed" if comp else ("failed" if fail else "incomplete"),
                    "trajectory_path": str(traj), "trajectory_bytes": traj.stat().st_size if traj.is_file() else None,
                    "trajectory_sha256": res.get("trajectory_sha256") or sha256_or_none(traj),
                    "steps": res.get("steps"), "duration_ps": res.get("duration_ps"),
                    "first_sustained_exchange_ps": res.get("events_first_sustained_exchange_ps"),
                    "safety_passed_100ps": (d / "SAFETY_PASSED_100PS").is_file(),
                    "failure": (fail or {}).get("reason") or (fail or {}).get("error_type"),
                    "result_path": str(sd / "result.json") if (sd / "result.json").is_file() else "",
                }
                rows.append(row)
    cols = ["seed_name", "arm", "initial_state", "status", "trajectory_path", "trajectory_bytes",
            "trajectory_sha256", "steps", "duration_ps", "first_sustained_exchange_ps",
            "safety_passed_100ps", "failure", "result_path"]
    (OUT / "rollout_metrics").mkdir(parents=True, exist_ok=True)
    with open(OUT / "trajectory_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    return rows


def build_compute_log():
    cfg16 = read_json(R.ROOT / "configs/round16.json") or {}
    runs = []
    budget_16b = int(cfg16["workstream_16b_trev_bptt"]["updates_per_arm"]) * 9
    budget_16a = int(cfg16["workstream_16a_architecture"]["screen_stop_step"]) * 3
    for seed in SEEDS:
        for arm in ARMS16B:
            d = R.ROOT / f"runs/round16_16b_{seed}_{arm}"
            st = status_of(d)
            meta = read_json(d / "metadata.json") or {}
            comp = read_json(d / "training_complete.json") or {}
            cp = d / "training_curve.jsonl"
            last = None
            updates_done = 0
            if cp.is_file():
                lines = [l for l in cp.read_text().splitlines() if l.strip()]
                if lines:
                    last = json.loads(lines[-1])
                    updates_done = int(last.get("update", 0))
            if comp.get("updates") is not None:
                updates_done = int(comp["updates"])
            ms = comp.get("mechanism_summary") or read_json(d / "mechanism_summary.json") or {}
            runs.append({
                "workstream": "16B", "run_id": f"round16_16b_{seed}_{arm}",
                "seed_name": seed, "arm": arm, "status": st,
                "started_at": meta.get("started_at"),
                "updates_planned": 5000, "updates_done": updates_done,
                "elapsed_seconds": comp.get("elapsed_seconds", (last or {}).get("elapsed_s")),
                "device": str(meta.get("device", "")), "gpu_name": meta.get("gpu_name"),
                "peak_cuda_mem_bytes": ms.get("peak_cuda_mem_bytes") or (last or {}).get("peak_cuda_mem_bytes"),
                "forward_calls_total": ms.get("forward_calls_total"),
                "backward_calls_total": ms.get("backward_calls_total"),
                "clipping_frequency": ms.get("clipping_frequency"),
            })
    for arm in ARMS16A:
        d = R.ROOT / f"runs/round16_{arm}_seed1"
        st = status_of(d)
        meta = read_json(d / "metadata.json") or {}
        comp = read_json(d / "training_complete.json") or {}
        cp = d / "training_curve.jsonl"
        last = None
        steps_done = 0
        if cp.is_file():
            lines = [l for l in cp.read_text().splitlines() if l.strip()]
            if lines:
                last = json.loads(lines[-1])
                steps_done = int(last.get("step", 0))
        runs.append({
            "workstream": "16A", "run_id": f"round16_{arm}_seed1",
            "seed_name": "seed1", "arm": arm, "status": st,
            "started_at": meta.get("started_at"),
            "updates_planned": 60000, "updates_done": steps_done,
            "elapsed_seconds": comp.get("elapsed_seconds", (last or {}).get("elapsed_s")),
            "device": str(meta.get("device", "")), "gpu_name": meta.get("gpu_name"),
            "batch_size": meta.get("batch_size"), "micro_batch_size": meta.get("micro_batch_size"),
            "gradient_accumulation_steps": meta.get("gradient_accumulation_steps"),
            "peak_cuda_mem_bytes": comp.get("peak_cuda_mem_bytes") or (last or {}).get("peak_cuda_mem_bytes"),
        })
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "branch": "research/official-trajcast-port-20261203",
        "base_commit": "35bce911c5aa2d06b99f1bb985f513b31c2bb145",
        "authorized_budget": {
            "16B_updates": budget_16b, "16B_arms": 9, "16B_updates_per_arm": 5000,
            "16A_updates": budget_16a, "16A_arms": 3, "16A_steps_per_arm": 60000,
            "total_updates": budget_16b + budget_16a,
        },
        "actual_updates_completed": {
            "16B": sum(r["updates_done"] for r in runs if r["workstream"] == "16B"),
            "16A": sum(r["updates_done"] for r in runs if r["workstream"] == "16A"),
        },
        "runs": runs,
        "notes": [
            "Existing pre-decision 16B runs seed2/seed3 R16_Rev1 were started 2026-12-28 15:21/16:08 +0800 and preserved unchanged.",
            "Post-decision launches and audit chronology recorded in ROUND16_IMPLEMENTATION_AUDIT.md.",
            "16B seed1 R16_Aug completed 2026-12-29 ~02:01 +0800; 16A dsrtv3_direct launched 01:51 +0800.",
        ],
        "training_updates": 0,
    }
    (OUT / "COMPUTE_LOG.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def build_anomaly_register():
    rows = [
        {"date": "2026-12-28", "stage": "P0-v1", "id": "v1_symplectic_probe_degenerate_4th_direction",
         "category": "implementation_bug", "severity": "high",
         "description": "local_collective_mixed lies in span of local_internal and long_wave_collective; Gram-Schmidt residual normalized -> S0 error 0.43-0.82.",
         "resolution": "Corrected in phase_space_diagnostics_v2.py; v1 preserved; dependent input rejected in regression test.",
         "status": "resolved"},
        {"date": "2026-12-28", "stage": "16B-predecsion", "id": "seed2_seed3_Rev1_started_before_decision",
         "category": "governance_chronology", "severity": "info",
         "description": "seed2/seed3 R16_Rev1 already running before 2026-12-29 Research Lead decision.",
         "resolution": "Kept original config/results; start times recorded in audit/compute log.", "status": "documented"},
        {"date": "2026-12-28", "stage": "16A-smoke", "id": "official_fp32_full_batch8_oom_shared_gpu",
         "category": "resource", "severity": "medium",
         "description": "Official FP32 batch-8 forward+reverse backward exceeded ~25 GB free GPU memory before separate backward and microbatch fixes.",
         "resolution": "Separate fwd/rev backward + microbatch gradient accumulation (effective batch=8); microbatch audit passed.", "status": "resolved"},
        {"date": "2026-12-29", "stage": "16A-launch", "id": "dsrtv3_direct_gpu1_tenant_slowdown_interrupted",
         "category": "infrastructure_recovery", "severity": "medium",
         "description": "16A_dsrtv3_direct on GPU1 (GPU-e021...) ran ~30 min with <2500 steps due to shared-card tenant 100% utilization; no checkpoint/eval logged.",
         "resolution": "Interrupted run preserved at runs/round16_16A_dsrtv3_direct_seed1_interrupted_0151/ with failure.json; same config restarted 02:22 on GPU3 (GPU-9e62...) as runs/round16_16A_dsrtv3_direct_seed1.", "status": "recovered"},
        {"date": "2026-12-29", "stage": "16A-audit", "id": "official_fp32_microbatch8_oom_on_shared_card",
         "category": "resource", "severity": "low",
         "description": "Official full batch-8 microbatch audit OOM on 95 GB card because other tenant held 58 GB and a 16B job held 13.7 GB.",
         "resolution": "Official formal runs must use --microbatch-size 2 or 4; micro4 vs micro2 numeric equality confirmed.", "status": "mitigated"},
        {"date": "2026-12-29", "stage": "P2-audit", "id": "official_fp64_torchscript_default_dtype",
         "category": "implementation_interpretation", "severity": "low",
         "description": "Casting TorchScript e3nn Official model after constructing under float32 default caused scripted-op error in ad-hoc benchmark.",
         "resolution": "Benchmark loads and forwards official FP64 with torch default dtype float64 active (same as eval_official_checkpoint.py); works.", "status": "resolved"},
        {"date": "2026-12-29", "stage": "16A-audit", "id": "dsrtv3_prototype_not_complete_method",
         "category": "method_scope", "severity": "info",
         "description": "DSRTv3 blocks all consume initial geometry; proposal only feeds collective branch; S2 fixed-physical operator not enabled (relative).",
         "resolution": "Marked as DSRTv3 backbone screening prototype in audit/report; no config change during training.", "status": "documented"},
    ]
    # add any run failures found
    for seed in SEEDS:
        for arm in ARMS16B:
            d = R.ROOT / f"runs/round16_16b_{seed}_{arm}"
            f = read_json(d / "failure.json")
            if f:
                rows.append({"date": time.strftime("%Y-%m-%d"), "stage": "16B", "id": f"failure_{seed}_{arm}",
                             "category": "run_failure", "severity": "high",
                             "description": str(f.get("error"))[:300],
                             "resolution": "failure.json preserved; not retried automatically", "status": "open"})
    for arm in ARMS16A:
        d = R.ROOT / f"runs/round16_{arm}_seed1"
        f = read_json(d / "failure.json")
        if f:
            rows.append({"date": time.strftime("%Y-%m-%d"), "stage": "16A", "id": f"failure_{arm}",
                         "category": "run_failure", "severity": "high",
                         "description": str(f.get("error"))[:300],
                         "resolution": "failure.json preserved", "status": "open"})
    base = OUT / "rollout_metrics/rollouts"
    if base.exists():
        for d in base.iterdir():
            f = read_json(d / "failure.json")
            if f:
                rows.append({"date": time.strftime("%Y-%m-%d"), "stage": "16B-rollout", "id": f"rollout_failure_{d.name}",
                             "category": "physical_or_safety_failure", "severity": "high",
                             "description": str(f)[:300],
                             "resolution": "failure artifact preserved; no retry with changed RNG/initial state", "status": "open"})
    cols = ["date", "stage", "id", "category", "severity", "description", "resolution", "status"]
    with open(OUT / "anomaly_register.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = build_checkpoint_manifest()
    ep = build_endpoint_tables()
    mech = build_training_curves_and_mechanism()
    traj = build_trajectory_manifest()
    comp = build_compute_log()
    anom = build_anomaly_register()
    print(json.dumps({"event": "manifest_build_done",
                      "checkpoint_rows": len(ck), "endpoint_rows": len(ep),
                      "mechanism_rows": len(mech), "trajectory_rows": len(traj),
                      "actual_updates": comp["actual_updates_completed"],
                      "anomalies": len(anom)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
