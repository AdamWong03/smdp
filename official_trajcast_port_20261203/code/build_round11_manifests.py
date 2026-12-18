"""Build Round-11 checkpoint/trajectory manifests, compute log, MANIFEST, SUMMARY.

Reads live file state; running jobs/training checkpoints are marked explicitly
as snapshot/running rather than final. Run at report/commit time:
  python code/build_round11_manifests.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round11"
OUT.mkdir(parents=True, exist_ok=True)


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def sha256(path: Path, max_bytes: int | None = None) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except Exception:
        return str(p)


def latest_epoch(run_dir: Path):
    p = run_dir / "history.jsonl"
    if not p.exists():
        return None, None, None
    last = None
    n = 0
    for line in p.open():
        if line.strip():
            try:
                last = json.loads(line)
                n += 1
            except Exception:
                pass
    if last is None:
        return None, None, None
    return n, last.get("epoch"), last.get("optimizer_steps")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Checkpoint manifest
# ---------------------------------------------------------------------------
ck_rows = []
ck_specs = [
    # run dir, role, seed, status, init_checkpoint, notes
    ("dsrt_official_water_5fs_6A_mass", "seed1 250k base", 20261204, "completed_frozen", None,
     "fresh base; best selected epoch 400/250000; metadata false correct for fresh base"),
    ("dsrt_c_v2_water_A_50k", "seed1 A 50k", 20261204, "completed_frozen", "runs/dsrt_official_water_5fs_6A_mass/best.pt",
     "initialized_from_pretrained=false in metadata is resume overwrite bug; line-1 log proves base init missing keys 0"),
    ("dsrt_c_v2_water_B_50k", "seed1 B 50k", 20261204, "completed_frozen", "runs/dsrt_official_water_5fs_6A_mass/best.pt",
     "metadata false/None due resume overwrite bug; line-1 log proves base init missing keys 18"),
    ("dsrt_c_v2_water_C_50k", "seed1 C 50k", 20261204, "completed_frozen", "runs/dsrt_official_water_5fs_6A_mass/best.pt",
     "metadata true; line-1 log base init missing keys 18"),
    ("dsrt_independent_water_v1_seed20261214", "seed2 250k base", 20261214, "completed_frozen", None,
     "independent fresh base; best epoch 398/248750"),
    ("dsrt_independent_water_A_50k", "seed2 A 50k", 20261214, "completed_frozen", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "metadata/log consistent"),
    ("dsrt_independent_water_B_50k", "seed2 B 50k", 20261214, "completed_frozen", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "metadata/log consistent"),
    ("dsrt_independent_water_C_50k", "seed2 C 50k", 20261214, "completed_frozen", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "metadata/log consistent"),
    ("dsrt_c_v2_quartz_B_50k", "seed1 Quartz B 50k", None, "completed_frozen", None, "Quartz barrier original seed"),
    ("dsrt_c_v2_quartz_C_50k", "seed1 Quartz C 50k", None, "completed_frozen", None, "Quartz barrier original seed"),
    ("dsrt_independent_quartz_B_50k", "seed2 Quartz B 50k", None, "completed_frozen", None, "Quartz barrier independent seed"),
    ("dsrt_independent_quartz_C_50k", "seed2 Quartz C 50k", None, "completed_frozen", None, "Quartz barrier independent seed"),
    ("dsrt_round11_water_v1_seed20261218", "seed3 250k base", 20261218, "running_training", None,
     "Round-11 pre-registered third seed 20261218; 400 epochs/250k updates; see logs/round11_third_seed_*"),
    ("round11_water_A_seed20261218_50k", "seed3 A 50k", 20261218, "configured_waiting_on_base", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "configs/round11_water_A_seed20261218_50k.json"),
    ("round11_water_B_seed20261218_50k", "seed3 B 50k", 20261218, "configured_waiting_on_base", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "configs/round11_water_B_seed20261218_50k.json"),
    ("round11_water_C_seed20261218_50k", "seed3 C 50k", 20261218, "configured_waiting_on_base", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "configs/round11_water_C_seed20261218_50k.json"),
    ("round11_water_D_seed20261204_50k", "seed1 D 50k mechanism", 20261204, "running_training", "runs/dsrt_official_water_5fs_6A_mass/best.pt", "D pos=proposed vel=current; init log missing keys 18"),
    ("round11_water_E_seed20261204_50k", "seed1 E 50k mechanism", 20261204, "running_training", "runs/dsrt_official_water_5fs_6A_mass/best.pt", "E pos=current vel=proposed; init log missing keys 18"),
    ("round11_water_D_seed20261214_50k", "seed2 D 50k mechanism", 20261214, "running_training", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "D pos=proposed vel=current; init log missing keys 18; initial shared-GPU OOM restarted cleanly"),
    ("round11_water_E_seed20261214_50k", "seed2 E 50k mechanism", 20261214, "running_training", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "E pos=current vel=proposed; init log missing keys 18; initial shared-GPU OOM restarted cleanly"),
]
for run, role, seed, status, init, notes in ck_specs:
    d = ROOT / "runs" / run
    best = d / "best.pt"
    cfg = jload(d / "config.json") or {}
    tm = jload(d / "test_metrics.json")
    md = jload(d / "metadata.json")
    ep_n, ep_last, steps_last = latest_epoch(d)
    # For completed frozen runs status may still say running if no test_metrics? keep declared unless process running
    row = {
        "run": run, "role": role, "seed": seed,
        "declared_seed_config": cfg.get("seed"),
        "status": status,
        "best_pt_path": rel(best) if best.exists() else "missing",
        "best_pt_exists": best.exists(),
        "best_pt_size_bytes": best.stat().st_size if best.exists() else None,
        "best_pt_mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(best.stat().st_mtime)) if best.exists() else None,
        "best_pt_sha256_at_snapshot": (sha256(best) if (best.exists() and status == "completed_frozen") else None),
        "history_epochs_done": ep_n,
        "history_last_epoch": ep_last,
        "history_last_optimizer_steps": steps_last,
        "config_path": rel(d / "config.json") if (d / "config.json").exists() else None,
        "max_epochs": cfg.get("max_epochs"),
        "total_steps_config": cfg.get("total_optimizer_steps"),
        "learning_rate": cfg.get("learning_rate"),
        "init_checkpoint_expected": init,
        "metadata_initialized_from_pretrained": md.get("initialized_from_pretrained") if md else None,
        "metadata_init_checkpoint": md.get("init_checkpoint") if md else None,
        "selected_epoch": tm.get("selected_epoch") if tm else None,
        "selected_optimizer_steps": tm.get("selected_optimizer_steps") if tm else None,
        "test_position_RMSE_A": tm.get("position_RMSE_A") if tm else None,
        "test_velocity_RMSE_A_fs": tm.get("velocity_RMSE_A_fs") if tm else None,
        "test_selection_loss": tm.get("selection_loss") if tm else None,
        "notes": notes,
    }
    if status == "running_training" and not tm:
        row["status"] = "running_training_no_test_metrics_yet"
    ck_rows.append(row)
# official published checkpoint
pub = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt")
ck_rows.append({
    "run": "official_trajcast_published_water", "role": "official published Water checkpoint",
    "seed": None, "status": "completed_frozen_reference",
    "best_pt_path": str(pub), "best_pt_exists": pub.exists(),
    "best_pt_size_bytes": pub.stat().st_size if pub.exists() else None,
    "best_pt_sha256_at_snapshot": sha256(pub),
    "notes": "Official TrajCast pretrained checkpoint; no retraining in Round 11."
})
write_csv(OUT / "checkpoint_manifest.csv", ck_rows)

# ---------------------------------------------------------------------------
# Trajectory manifest
# ---------------------------------------------------------------------------
tr_rows = []


def add_traj(tid: str, path: Path, status: str, protocol: str, model: str,
             seed: str = "", val=None, checkpoint: str = "", notes: str = ""):
    state = "missing"
    comp = path.parent / "COMPLETED"
    if path.exists():
        state = "completed" if (comp.exists() or status == "completed") else "present_incomplete_or_running"
    row = {
        "trajectory_id": tid, "path": rel(path), "status": status if status else state,
        "file_exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        "completed_marker": comp.exists() if str(path).endswith("trajectory.extxyz") else None,
        "protocol": protocol, "model": model, "seed": seed, "val": val,
        "checkpoint": checkpoint, "notes": notes,
    }
    tr_rows.append(row)


for seed, base in [("seed1_20261204", "results/round6_water_linear"), ("seed2_20261214", "results/round7_water_ind05")]:
    for m in ("A", "B", "C"):
        for v in (0, 600):
            p = ROOT / base / f"{m}_val{v}_500ps" / "trajectory.extxyz"
            ck = (f"runs/dsrt_c_v2_water_{m}_50k/best.pt" if seed.startswith("seed1")
                  else f"runs/dsrt_independent_water_{m}_50k/best.pt")
            add_traj(f"{seed}_{m}_val{v}_500ps", p, "completed", "round6-com-v1", m, seed, v, ck)
for seed, base in [("seed1_20261204", "results/round7_water_2p5ns"), ("seed2_20261214", "results/round9_water_ind_2p5ns")]:
    for m in ("B", "C"):
        for v in (0, 600):
            d = ROOT / base / f"{m}_val{v}_seed42_2p5ns"
            p = d / "trajectory.extxyz"
            if not p.exists() and (d / "trajectory_part1.extxyz").exists():
                p = d / "trajectory_part1.extxyz"
            ck = (f"runs/dsrt_c_v2_water_{m}_50k/best.pt" if seed.startswith("seed1")
                  else f"runs/dsrt_independent_water_{m}_50k/best.pt")
            add_traj(f"{seed}_{m}_val{v}_2p5ns", p, "completed", "round6-com-v1", m, seed, v, ck,
                     notes="2.5 ns full trajectory (multi-part artifact)" if "part1" not in p.name else "part 1 of multi-part 2.5 ns artifact; full analysis spans part1/part2")
            if (d / "normal_state" / "analysis_v2.json").exists():
                add_traj(f"{seed}_{m}_val{v}_2p5ns_normal_state", p, "completed_analysis_window",
                         "round6-com-v1", m, seed, v, ck, notes="analysis pre-event 20-800 ps window of same trajectory; not separate trajectory")
for m in ("B", "C"):
    for v in (300, 900):
        d = ROOT / f"results/round10_water_formal_bc/{m}_val{v}_seed42_2p5ns"
        add_traj(f"seed1_20261204_{m}_val{v}_2p5ns_control", d / "trajectory.extxyz",
                 "completed" if (d / "COMPLETED").exists() else "incomplete",
                 "round6-com-v1", m, "seed1_20261204", v,
                 f"runs/dsrt_c_v2_water_{m}_50k/best.pt", notes="Round-10 additional initial-state control; completed 2026-12-17")
for name, label in [("A", "round10_A_state0"), ("orig_B", "round10_orig_B_S1_state0"), ("fixed_B", "round10_fixed_B_S2_state0")]:
    d = ROOT / f"results/round10_water_super_500ps/{name}"
    add_traj(label, d / "trajectory.extxyz", "completed", "round6-com-v1 Water", name, "seed1_20261204", "state0",
             f"runs/dsrt_c_v2_water_{'A' if name=='A' else 'B'}_50k/best.pt",
             notes="1536-atom supercell 500 ps; event A 43.0 ps / orig_B 408.8 ps / fixed_B none")
d = ROOT / "results/round10_water_super_extension/fixed_B_frame250ps_500ps"
add_traj("round10_fixed_B_S2_frame250ps_state1", d / "trajectory.extxyz",
         "completed" if (d / "COMPLETED").exists() else "incomplete", "round6-com-v1 Water",
         "fixed_B_S2", "seed1_20261204", "state_frame250ps", "runs/dsrt_c_v2_water_B_50k/best.pt",
         notes="1536-atom second initial state 500 ps; analyzed Round11")
d = ROOT / "results/round10_water_super_extension/fixed_B_2p5ns"
add_traj("round10_fixed_B_S2_state0_2p5ns_PARTIAL", d / "trajectory.extxyz",
         "partial_incomplete_excluded", "round6-com-v1 Water", "fixed_B_S2", "seed1_20261204", "state0",
         "runs/dsrt_c_v2_water_B_50k/best.pt",
         notes="PARTIAL ~473,558/500,000 steps (~2365 ps), no COMPLETED/RNG/state; not completed 2.5 ns evidence")
add_traj("official_native_val0_500ps_historical", ROOT / "results/long_published_val0_500ps/trajectory.extxyz",
         "completed_native_protocol_not_matched", "official native: angular-only every 100 (linear off)",
         "Official TrajCast pretrained", "", 0, str(pub),
         notes="Historical native protocol; not matched round6-com-v1; kept separate")
for v in (0, 600):
    d = ROOT / f"results/round11/official_trajcast/traj_published_matched_val{v}_500ps"
    add_traj(f"round11_official_matched_val{v}_500ps", d / "trajectory.extxyz",
             "completed" if (d / "COMPLETED").exists() else "running",
             "round6-com-v1 matched: linear every 1, angular every 100",
             "Official TrajCast pretrained", "", v, str(pub),
             notes="Round-11 matched Official comparison run on shared GPU; see logs/round11_official_matched_val*")
# short intervention rollouts
short_root = ROOT / "results/round11/mechanism/rollouts"
if short_root.exists():
    for d in sorted(short_root.iterdir()):
        if not d.is_dir() or not d.name.endswith("_20ps"):
            continue
        p = d / "trajectory.extxyz"
        done = (d / "COMPLETED").exists()
        add_traj("short_" + d.name, p, "completed" if done else "running_or_incomplete",
                 "round6-com-v1", d.name, "", "", "",
                 notes="20 ps frozen intervention; see status column for completed count")
# D/E and third-seed rollouts (planned/absent)
for spec in ["D_seed20261204_val0_500ps", "D_seed20261204_val600_500ps",
             "E_seed20261204_val0_500ps", "E_seed20261204_val600_500ps",
             "D_seed20261214_val0_500ps", "D_seed20261214_val600_500ps",
             "E_seed20261214_val0_500ps", "E_seed20261214_val600_500ps"]:
    d = ROOT / "results/round11/mechanism/rollouts/500ps" / spec
    add_traj("round11_D/E_" + spec, d / "trajectory.extxyz", "not_started_waiting_on_training",
             "round6-com-v1", spec, "", "", "", notes="queued via code/round11_watch_de_rollouts.sh")
for spec in ["A_val0_500ps", "A_val600_500ps", "B_val0_2p5ns", "B_val600_2p5ns",
             "C_val0_2p5ns", "C_val600_2p5ns"]:
    d = ROOT / "results/round11/water_three_seed/rollouts" / spec
    add_traj("round11_seed3_" + spec, d / "trajectory.extxyz", "not_started_waiting_on_training",
             "round6-com-v1", spec.split("_")[0], "seed3_20261218", spec.split("_")[1],
             f"runs/round11_water_{spec.split('_')[0]}_seed20261218_50k/best.pt",
             notes="queued via code/round11_watch_third_seed.sh")
write_csv(OUT / "trajectory_manifest.csv", tr_rows)

# ---------------------------------------------------------------------------
# Compute log
# ---------------------------------------------------------------------------
def gpu_query():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,memory.free",
             "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception as exc:
        return [str(exc)]


def gpu_apps():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
            text=True).strip().splitlines()
    except Exception as exc:
        return [str(exc)]


jobs = []
# training jobs with epoch_seconds from history
train_meta = [
    ("third_seed_base_20261218", "runs/dsrt_round11_water_v1_seed20261218", 400, 250000, "GPU2 shared L40S (trained concurrently)"),
    ("D_seed20261204_50k", "runs/round11_water_D_seed20261204_50k", 80, 50000, "GPU0 shared L40S concurrent"),
    ("E_seed20261204_50k", "runs/round11_water_E_seed20261204_50k", 80, 50000, "GPU0 shared L40S concurrent"),
    ("D_seed20261214_50k", "runs/round11_water_D_seed20261214_50k", 80, 50000, "GPU5 shared L40S concurrent"),
    ("E_seed20261214_50k", "runs/round11_water_E_seed20261214_50k", 80, 50000, "GPU0 shared L40S concurrent"),
]
for name, rundir, maxep, maxsteps, gpu in train_meta:
    d = ROOT / rundir
    epochs, ep, steps = latest_epoch(d)
    elapsed = 0.0
    if (d / "history.jsonl").exists():
        for line in (d / "history.jsonl").open():
            try:
                elapsed += float(json.loads(line).get("epoch_seconds") or 0)
            except Exception:
                pass
    tm = jload(d / "test_metrics.json")
    jobs.append({
        "job": name, "type": "training", "run_dir": rundir, "gpu": gpu,
        "status": "completed" if tm else ("running" if epochs else "configured_or_no_history"),
        "epochs_done": epochs, "epochs_target": maxep,
        "optimizer_updates_target": maxsteps,
        "sum_epoch_seconds_recorded": elapsed,
        "estimated_wall_hours_from_epoch_sum": elapsed / 3600.0 if elapsed else None,
        "test_metrics_present": bool(tm),
        "note": "shared GPU contention; epoch_seconds are wall-clock per-epoch durations recorded by trainer, not exclusive GPU-hours"
    })
# official matched progress parse
for v in (0, 600):
    log = ROOT / f"logs/round11_official_matched_val{v}_500ps.log"
    prog = None
    if log.exists():
        txt = log.read_text(errors="ignore").replace("\r", "\n")
        pats = re.findall(r"(\d+)/100000 \[([0-9:]+)<[^,]*,\s*([0-9.]+)it/s\]", txt)
        if pats:
            step, elapsed, rate = pats[-1]
            prog = {"steps_done": int(step), "steps_target": 100000,
                    "elapsed_clock": elapsed, "last_reported_it_per_s": float(rate)}
    d = ROOT / f"results/round11/official_trajcast/traj_published_matched_val{v}_500ps"
    jobs.append({
        "job": f"official_matched_val{v}_500ps", "type": "rollout", "gpu": "shared L40S GPU1 (VAL0) / GPU4 (VAL600)",
        "status": "completed" if (d / "COMPLETED").exists() else ("running" if prog else "not_started"),
        "progress": prog,
        "note": "Official Forecast FP64; matched momentum linear every 1/angular every 100; shared-cluster contention"
    })
# short rollouts count
short_done = len(list(short_root.glob("*/COMPLETED"))) if short_root.exists() else 0
short_dirs = len([x for x in short_root.iterdir() if x.is_dir() and x.name.endswith("_20ps")]) if short_root.exists() else 0
jobs.append({
    "job": "frozen_intervention_short_rollouts_20ps", "type": "rollout",
    "gpu": "GPU5/GPU0/GPU2/GPU4 shared L40S; low concurrency (3+2+2+1 workers)",
    "status": "partially_completed_running",
    "completed_runs": short_done, "dirs_present": short_dirs, "planned_runs": 32,
    "note": "4000 steps each; full 32-run matrix planned; only COMPLETED dirs analyzed"
})
# analyses
jobs.append({
    "job": "pending_cpu_analyses", "type": "analysis",
    "status": "running_or_completed",
    "note": "Round10 VAL300/900 events+vdos, supercell pre-event windows, native official reanalysis, propagation benchmark; see logs/round11_*"
})
compute = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "note": "Round-11 added training budget cap 600,000 updates = third-seed base 250k + A/B/C continuations 3x50k (400k) + D/E mechanism 4x50k (200k). No extra retraining of official TrajCast, no third material, no new architecture/loss search.",
    "training_update_budget_plan": {"third_seed_total": 400000, "mechanism_DE_total": 200000, "total_cap": 600000},
    "jobs": jobs,
    "gpu_state_snapshot": gpu_query(),
    "gpu_compute_apps_snapshot": gpu_apps(),
    "host": {"cpu_count": os.cpu_count(), "platform": os.uname().sysname + " " + os.uname().release},
    "disk_data2": subprocess.check_output(["df", "-h", "/data2"], text=True).strip().splitlines()[-1] if Path("/data2").exists() else None,
    "result_dir_usage": subprocess.check_output(["du", "-sh", str(ROOT / "results/round11")], text=True).strip() if (ROOT / "results/round11").exists() else None,
    "anomalies_csv": "results/round11/anomaly_register.csv",
}
(OUT / "COMPUTE_LOG.json").write_text(json.dumps(compute, indent=2) + "\n")

# ---------------------------------------------------------------------------
# results/round11/MANIFEST.json and SUMMARY.json
# ---------------------------------------------------------------------------
# stat key result files and dirs
def dir_summary(path: Path):
    if not path.exists():
        return {"exists": False}
    n = sum(1 for _ in path.rglob("*") if _.is_file()) if path.is_dir() else None
    sz = 0
    for f in (path.rglob("*") if path.is_dir() else [path]):
        if f.is_file():
            try:
                sz += f.stat().st_size
            except Exception:
                pass
    return {"exists": True, "path": rel(path), "n_files": n, "size_bytes": sz,
            "size_human": subprocess.check_output(["du", "-sh", str(path)], text=True).split()[0] if path.exists() else None}

manifest = {
    "round": "Round 11",
    "project": "frozen DSRT-C v2 Spectrum-Future / official_trajcast_port_20261203",
    "protocol_version": "round6-com-v1",
    "generated_at": compute["generated_at"],
    "snapshot_repo_branch": "research/official-trajcast-port-20261203",
    "previous_committed_snapshot": "7d17627",
    "reports": {
        "ROUND11_EXPERIMENT_INVENTORY.md": "Round-11 baseline inventory (Git/GPU/storage/assets/protocol risks/order)",
        "ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md": "P0-A lineage/reference/protocol/asset audit",
        "ROUND11_WATER_THREE_SEED_RESULTS.md": "P0-B water three-seed results (existing two seeds + completed controls; third seed status)",
        "ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md": "P0-C official TrajCast audit/native sanity/matched status/efficiency",
        "ROUND11_FUTURE_CONDITIONING_MECHANISM.md": "P0-D code audit, frozen single-step/short sensitivity, D/E training status",
        "ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md": "P1-A replication/S1-S3/state-0+frame250/new states/Quartz status",
        "ROUND11_EFFICIENCY_AND_SCALING.md": "P1-B efficiency/scaling benchmark and O(NK) discussion",
        "ROUND11_THERMOSTAT_SENSITIVITY.md": "P2 status: budget-deferred; NVE audit caveats",
        "ROUND11_PAPER_EVIDENCE_MATRIX.md": "Claim-by-claim evidence classification for NMI paper",
        "ROUND11_FINAL_REPORT.md": "Final Round-11 report with completed/running/incomplete/deferred and commits",
    },
    "results_tree": {
        "water_three_seed": dir_summary(OUT / "water_three_seed"),
        "official_trajcast": dir_summary(OUT / "official_trajcast"),
        "mechanism": dir_summary(OUT / "mechanism"),
        "supercell": dir_summary(OUT / "supercell"),
        "efficiency": dir_summary(OUT / "efficiency"),
        "thermostat": dir_summary(OUT / "thermostat"),
        "plot_data": dir_summary(OUT / "plot_data"),
        "checkpoint_manifest.csv": dir_summary(OUT / "checkpoint_manifest.csv"),
        "trajectory_manifest.csv": dir_summary(OUT / "trajectory_manifest.csv"),
        "COMPUTE_LOG.json": dir_summary(OUT / "COMPUTE_LOG.json"),
        "anomaly_register.csv": dir_summary(OUT / "anomaly_register.csv"),
        "lineage_audit.json": dir_summary(OUT / "lineage_audit.json"),
    },
    "large_artifacts_policy": "Checkpoints and raw trajectories remain under runs/, results/round*/, size_generalization/ outside Git; manifests record paths/sizes/statuses. Small code/config/reports/structured JSON/CSV/plot data are committed to snapshot repo.",
    "running_or_incomplete_at_snapshot": "See SUMMARY.json and ROUND11_FINAL_REPORT.md; do not treat planned/running runs as completed results.",
}
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

# Summary of status/counts/metrics
wr = list(csv.DictReader(open(OUT / "plot_data/water_runs_summary.csv"))) if (OUT / "plot_data/water_runs_summary.csv").exists() else []
short_csv = OUT / "mechanism/short_rollout_summary.csv"
short_rows = list(csv.DictReader(open(short_csv))) if short_csv.exists() else []
prop_path = OUT / "efficiency/efficiency_propagation.json"
prop = jload(prop_path) if prop_path.exists() else None
summary = {
    "generated_at": compute["generated_at"],
    "protocol_version": "round6-com-v1",
    "diffusion_references": {
        "formal_192_block_D": {"D_mean_A2_per_ps": 0.189463, "D_std_temporal_blocks": 0.029100,
                               "definition": "corrected 192-atom NVT CSVR 2.5 ns, 25x100 ps blocks, 3D O MSD fit 10-90 ps, D=slope/6"},
        "external_source_short": {"D_A2_per_ps": 0.1844823715954398, "definition": "official fig4c source MD curve 1-10 ps fit; external short-time only; not mixed with block-D"},
        "supercell_1536_reference": {"D_mean_A2_per_ps": 0.2259082492196914, "D_std_temporal_blocks": 0.01638301637085669,
                                     "definition": "1536-atom 500 ps Reference MD, 5x100 ps blocks, 10-90 ps fit"},
    },
    "status_counts": {
        "water_runs_entries": len(wr),
        "water_runs_completed": sum(1 for r in wr if r.get("status") == "completed"),
        "water_runs_running_or_incomplete": sum(1 for r in wr if r.get("status") not in ("completed",)),
        "short_rollouts_completed": short_done,
        "short_rollouts_planned": 32,
        "short_rollout_analyzed_rows": len(short_rows),
        "third_seed_base_epochs_done": next((j.get("epochs_done") for j in jobs if j["job"] == "third_seed_base_20261218"), None),
        "third_seed_base_epochs_target": 400,
        "third_seed_base_test_metrics_present": bool((ROOT / "runs/dsrt_round11_water_v1_seed20261218/test_metrics.json").exists()),
        "DE_trainings_epochs_done": {j["job"]: j.get("epochs_done") for j in jobs if j["job"].startswith(("D_seed", "E_seed"))},
    },
    "completed_evidence": {
        "seed1_2_water_05ns_and_25ns": "completed and analyzed (see water_runs_summary.csv)",
        "round10_val300_900_controls": "4/4 completed and fully analyzed (analysis_v2/com_coupling/events/vdos rc=0); events none (max exchange count 0, max assigned O-H 1.181-1.208 A); VDOS 24x100ps window mean H/O vs MD 0.9867-0.9902",
        "mechanism_single_step": "4 checkpoints x 64 VAL graphs x 4 variants completed",
        "spectral_replication_audit": "completed (Water+Quartz mode counts, cancellation, S2/S3 tiling, full-model tiling)",
        "efficiency_model_only": "completed on shared L40S; shared-load caveat",
        "efficiency_propagation": "completed" if prop else "running_or_not_available_at_snapshot",
        "supercell_state0_500ps_and_frame250_fixedB_500ps": "completed; frame250 analyzed Round11",
        "official_native_500ps_sanity": "completed historical native protocol; not matched",
        "official_matched_500ps": "running at snapshot" if not all((OUT / f"official_trajcast/traj_published_matched_val{v}_500ps/COMPLETED").exists() for v in (0, 600)) else "completed",
        "thermostat_P2": "not executed / budget-deferred",
    },
    "running": {
        "third_seed_base": "running; A/B/C continuations+rollouts queued",
        "DE_mechanism_trainings": "4x50k running; 8x500ps rollouts queued",
        "official_matched": "VAL0/VAL600 500 ps running",
        "short_intervention_rollouts": f"completed {short_done}/32 at snapshot; analyzed rows {len(short_rows)}; no remaining short rollouts if 32/32",
        "supercell_window_reanalyses": "completed: state0 orig_B/fixed_B 20-400ps common windows and A 20-40ps short window (D not estimable for A 20-40ps)",
        "native_official_reanalysis": "completed: formal block-D 0.20742 +/- 0.02596 A^2/ps (4x100ps 10-90ps), events none; still native protocol (not matched)",
    },
    "technical_incomplete_excluded": [
        "Round-10 fixed_B 2.5 ns supercell partial ~473,558/500,000 steps (no COMPLETED/RNG/state) — not labeled completed",
        "Historical official 500 ps native protocol trajectory is not matched; reported separately",
        "Quartz 15 ns PE unavailable; 1 ns energy rerun not substituted",
    ],
    "paths": manifest["results_tree"],
}
(OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print("wrote manifests", len(ck_rows), len(tr_rows), "short_done", short_done)
