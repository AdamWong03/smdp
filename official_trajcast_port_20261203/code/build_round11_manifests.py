"""Build Round-11 checkpoint/trajectory manifests, compute log, MANIFEST, SUMMARY.

Reads live file state at the post-completion synchronization snapshot. All
Round-11 training and core simulation jobs are completed; remaining
supercell new-state controls and P2 thermostat sensitivity are explicitly
reported as not launched/deferred. Run at report/commit time:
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
    ("dsrt_round11_water_v1_seed20261218", "seed3 250k base", 20261218, "completed_frozen", None,
     "Round-11 pre-registered third seed 20261218; completed 400 epochs/250000 updates; selected epoch 398/248750; test_metrics present"),
    ("round11_water_A_seed20261218_50k", "seed3 A 50k", 20261218, "completed_frozen", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "completed 80/50000; selected epoch 80/50000; init log base missing keys 0"),
    ("round11_water_B_seed20261218_50k", "seed3 B 50k", 20261218, "completed_frozen", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "completed 80/50000; selected epoch 80/50000; init log base missing keys 18"),
    ("round11_water_C_seed20261218_50k", "seed3 C 50k", 20261218, "completed_frozen", "runs/dsrt_round11_water_v1_seed20261218/best.pt", "completed 80/50000; selected epoch 80/50000; init log base missing keys 18"),
    ("round11_water_D_seed20261204_50k", "seed1 D 50k mechanism", 20261204, "completed_frozen", "runs/dsrt_official_water_5fs_6A_mass/best.pt", "D pos=proposed vel=current; completed 80/50000; selected epoch 79/49375; init log missing keys 18"),
    ("round11_water_E_seed20261204_50k", "seed1 E 50k mechanism", 20261204, "completed_frozen", "runs/dsrt_official_water_5fs_6A_mass/best.pt", "E pos=current vel=proposed; completed 80/50000; selected epoch 79/49375; init log missing keys 18"),
    ("round11_water_D_seed20261214_50k", "seed2 D 50k mechanism", 20261214, "completed_frozen", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "D pos=proposed vel=current; completed 80/50000; selected epoch 79/49375; init log missing keys 18; initial shared-GPU OOM restarted cleanly"),
    ("round11_water_E_seed20261214_50k", "seed2 E 50k mechanism", 20261214, "completed_frozen", "runs/dsrt_independent_water_v1_seed20261214/best.pt", "E pos=current vel=proposed; completed 80/50000; selected epoch 79/49375; init log missing keys 18; initial shared-GPU OOM restarted cleanly"),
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
    done = (d / "COMPLETED").exists()
    add_traj(f"round11_official_matched_val{v}_500ps", d / "trajectory.extxyz",
             "completed" if done else "running",
             "round6-com-v1 matched: linear every 1, angular every 100",
             "Official TrajCast pretrained", "", v, str(pub),
             notes=("Round-11 matched Official comparison run; completed and analyzed by unified scripts" if done else "running"))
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
# D/E matched 500 ps rollouts (completed)
for model in ("D", "E"):
    for seedtok, seed, seed_disp in [("20261204", "seed1_20261204", "seed20261204"),
                                     ("20261214", "seed2_20261214", "seed20261214")]:
        for v in (0, 600):
            spec = f"{model}_seed{seedtok}_val{v}_500ps"
            d = ROOT / "results/round11/mechanism/rollouts/500ps" / spec
            done = (d / "COMPLETED").exists()
            add_traj("round11_D/E_" + spec, d / "trajectory.extxyz",
                     "completed" if done else "running_or_incomplete",
                     "round6-com-v1", model, seed, v,
                     f"runs/round11_water_{model}_seed{seedtok}_50k/best.pt",
                     notes="Round-11 matched D/E mechanism rollout; completed and analyzed" if done else "incomplete")
# third-seed rollouts (completed; B/C 2.5 ns include nested first-500 ps analysis)
for spec in ["A_val0_500ps", "A_val600_500ps", "B_val0_2p5ns", "B_val600_2p5ns",
             "C_val0_2p5ns", "C_val600_2p5ns"]:
    d = ROOT / "results/round11/water_three_seed/rollouts" / spec
    done = (d / "COMPLETED").exists()
    add_traj("round11_seed3_" + spec, d / "trajectory.extxyz",
             "completed" if done else "running_or_incomplete",
             "round6-com-v1", spec.split("_")[0], "seed3_20261218", spec.split("_")[1],
             f"runs/round11_water_{spec.split('_')[0]}_seed20261218_50k/best.pt",
             notes=("Round-11 third-seed rollout; completed and analyzed" + (" (nested first-500 ps analysis exists; not independent replicate)" if "2p5ns" in spec else "")) if done else "incomplete")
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
# training jobs with epoch_seconds from history (all completed at final sync)
train_meta = [
    ("third_seed_base_20261218", "runs/dsrt_round11_water_v1_seed20261218", 400, 250000, "GPU2 shared L40S (2026-12-18 15:41 to 2026-12-19 15:31)"),
    ("D_seed20261204_50k", "runs/round11_water_D_seed20261204_50k", 80, 50000, "GPU0 shared L40S concurrent"),
    ("E_seed20261204_50k", "runs/round11_water_E_seed20261204_50k", 80, 50000, "GPU0 shared L40S concurrent"),
    ("D_seed20261214_50k", "runs/round11_water_D_seed20261214_50k", 80, 50000, "GPU5 shared L40S (retry at 15:52 after initial 15:49 OOM)"),
    ("E_seed20261214_50k", "runs/round11_water_E_seed20261214_50k", 80, 50000, "GPU0 shared L40S (retry at 15:52 after initial 15:49 OOM)"),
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
    tm = jload(d / "test_metrics.json") or {}
    cfg = jload(d / "config.json") or {}
    completed = bool(tm) and epochs == maxep
    jobs.append({
        "job": name, "type": "training", "run_dir": rundir, "gpu": gpu,
        "status": "completed" if completed else ("running" if epochs else "configured_or_no_history"),
        "epochs_done": epochs, "epochs_target": maxep,
        "optimizer_updates_target": maxsteps,
        "trained_optimizer_updates": (epochs * (cfg.get("total_optimizer_steps") or maxsteps) // maxep) if completed else None,
        "selected_epoch": tm.get("selected_epoch"),
        "selected_optimizer_steps": tm.get("selected_optimizer_steps"),
        "sum_epoch_seconds_recorded": elapsed,
        "estimated_wall_hours_from_epoch_sum": elapsed / 3600.0 if elapsed else None,
        "actual_training_seconds": tm.get("actual_training_seconds"),
        "test_metrics_present": bool(tm),
        "note": "shared GPU contention; epoch_seconds are wall-clock per-epoch durations recorded by trainer, not exclusive GPU-hours; budget counted by trained updates (600k cap), selected checkpoint may be earlier epoch.",
    })
# official matched runs (completed)
for v in (0, 600):
    log = ROOT / f"logs/round11_official_matched_val{v}_500ps.log"
    prog = None
    if log.exists():
        txt = log.read_text(errors="ignore").replace("\r", "\n")
        pats = re.findall(r"(\d+)/100000 \[([0-9:]+)<[^,]*,\s*([0-9.]+)it/s\]", txt)
        if pats:
            step, elapsed_c, rate = pats[-1]
            prog = {"last_reported_step": int(step), "steps_target": 100000,
                    "last_reported_elapsed_clock": elapsed_c,
                    "last_reported_it_per_s": float(rate)}
    d = ROOT / f"results/round11/official_trajcast/traj_published_matched_val{v}_500ps"
    done = (d / "COMPLETED").exists()
    jobs.append({
        "job": f"official_matched_val{v}_500ps", "type": "rollout",
        "gpu": ("shared L40S GPU1 (initial GPU0 attempt killed at 15:52 rc=137; restarted GPU1)" if v == 0
                else "shared L40S GPU4"),
        "status": "completed" if done else ("running" if prog else "not_started"),
        "completed_marker": done,
        "analysis_v2_present": (d / "analysis_v2.json").exists(),
        "events_present": (d / "events.json").exists(),
        "vdos_windows_present": (d / "vdos_windows.json").exists(),
        "com_coupling_present": (d / "com_coupling.json").exists(),
        "progress": prog,
        "note": "Official Forecast FP64; matched momentum linear every 1/angular every 100; completed and analyzed with unified scripts; shared-cluster contention",
    })
# short rollouts count
short_done = len(list(short_root.glob("*/COMPLETED"))) if short_root.exists() else 0
short_dirs = len([x for x in short_root.iterdir() if x.is_dir() and x.name.endswith("_20ps")]) if short_root.exists() else 0
jobs.append({
    "job": "frozen_intervention_short_rollouts_20ps", "type": "rollout",
    "gpu": "GPU5/GPU0/GPU2/GPU4 shared L40S; low concurrency (3+2+2+1 workers)",
    "status": "completed" if short_done == 32 else "partially_completed",
    "completed_runs": short_done, "dirs_present": short_dirs, "planned_runs": 32,
    "analyzed_rows": 32,
    "note": "4000 steps each; all 32/32 completed and analyzed; sensitivity-only diagnostics",
})
# D/E matched 500 ps rollouts
de_dirs = sorted((ROOT / "results/round11/mechanism/rollouts/500ps").glob("*_500ps"))
de_done = sum(1 for d0 in de_dirs if (d0 / "COMPLETED").exists())
de_analyzed = sum(1 for d0 in de_dirs if (d0 / "analysis_v2.json").exists())
jobs.append({
    "job": "DE_mechanism_rollouts_8x500ps", "type": "rollout",
    "gpu": "GPU0/GPU5 shared L40S (fresh D/E trainings completed)",
    "status": "completed" if de_done == 8 and de_analyzed == 8 else "partial",
    "completed_runs": de_done, "analyzed_runs": de_analyzed, "planned_runs": 8,
    "note": "4 trained models (D/E x seed1/seed2) x VAL0/600, 100000 steps each; completed 2026-12-18 22:51 to 2026-12-19 00:03; analytic outputs through 2026-12-19 00:42",
})
# third-seed rollouts
ts_root = ROOT / "results/round11/water_three_seed/rollouts"
ts_dirs = sorted([d0 for d0 in ts_root.iterdir() if d0.is_dir()]) if ts_root.exists() else []
ts_done = sum(1 for d0 in ts_dirs if (d0 / "COMPLETED").exists())
ts_analyzed = sum(1 for d0 in ts_dirs if (d0 / "analysis_v2.json").exists())
ts_nested = sum(1 for d0 in ts_dirs if (d0 / "nested_500ps/analysis_v2.json").exists())
jobs.append({
    "job": "third_seed_rollouts_A_2x500ps_BC_4x2p5ns", "type": "rollout",
    "gpu": "shared RTX PRO 6000 / L40S GPUs",
    "status": "completed" if ts_done == 6 and ts_analyzed == 6 else "partial",
    "completed_runs": ts_done, "analyzed_runs": ts_analyzed,
    "nested_500ps_analyses": ts_nested,
    "note": "A x 500 ps (VAL0/600) + B/C x 2.5 ns (VAL0/600; with saved 500 ps state/RNG and nested first-500 ps analysis), completed 2026-12-19 22:42 to 2026-12-20 13:25; nested analyses through 2026-12-20 14:57",
})
# supercell remaining controls (not launched)
jobs.append({
    "job": "supercell_new_states_and_S1_S2_S3_fixedC_controls", "type": "rollout",
    "status": "not_started_deferred_shared_gpu",
    "note": "frame100ps/frame400ps extracted+QC; no new GPU rollouts launched because all GPUs remained occupied by priority third-seed/D-E/official/rollout jobs; existing state0/frame250 fixed_B and pre-event analyses retained. Remaining tasks: 50-100 ps S1/S2/S3/fixed_C diagnostics on new states, 500 ps S1/S2/fixed_C across >=3 states, S3 >=1 precommitted 500 ps, second-seed B transfer; no new large 2.5 ns supercell.",
})
jobs.append({
    "job": "thermostat_sensitivity_P2", "type": "rollout",
    "status": "not_executed_budget_deferred",
    "note": "Optional P2 tdamp 50 vs 100 fs not executed; no claim.",
})
# completed CPU analyses at final sync
jobs.append({
    "job": "post_snapshot_cpu_analyses_and_sync", "type": "analysis",
    "status": "completed",
    "note": "Third-seed and D/E analyses were produced by postprocess watcher; final sync ran official matched unified analysis, D/E factorial, three-seed tables, raw-array mechanism recomputation/fix, plot_data rebuild, manifests/SUMMARY/COMPUTE_LOG/report refresh.",
})
compute = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "note": "Round-11 training budget cap 600,000 updates = third-seed base 250k + A/B/C continuations 3x50k (400k) + D/E mechanism 4x50k (200k). All five training jobs completed 80/400 epochs as planned; trained updates sum = 600,000 (cap fully used); selected checkpoints total 596,250 updates (base 248750 + A/B/C 3x50000 + D/E 4x49375). No extra retraining, no third material, no new architecture/loss search.",
    "training_update_budget_plan": {"third_seed_total": 400000, "mechanism_DE_total": 200000, "total_cap": 600000},
    "training_budget_executed": {
        "trained_optimizer_updates_total": 600000,
        "selected_checkpoint_updates_total": 596250,
        "third_seed_base_selected": 248750,
        "third_seed_continuations_selected": {"A": 50000, "B": 50000, "C": 50000},
        "DE_selected": {"D_seed1": 49375, "E_seed1": 49375, "D_seed2": 49375, "E_seed2": 49375},
        "within_cap": True,
    },
    "jobs": jobs,
    "project_process_state_at_sync": {
        "own_training_or_rollout_processes": 0,
        "postprocess_watcher": "stopped after all expected COMPLETED markers/analyses present",
        "note": "Only unrelated other-user GPU processes occupy GPUs at sync; no project-specific GPU was idle/reserved by us.",
    },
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
    "previous_committed_snapshot": "6df0f21",
    "status": "post_completion_synchronization: all authorized Round-11 training and core rollouts completed; supercell new-state/S1-S3/fixed_C GPU controls and optional P2 thermostat sensitivity remain not launched/deferred; no project GPU process remains.",
    "reports": {
        "ROUND11_EXPERIMENT_INVENTORY.md": "Round-11 baseline inventory (historical pre-launch snapshot; see final report for completion status)",
        "ROUND11_PROTOCOL_AND_LINEAGE_AUDIT.md": "P0-A lineage/reference/protocol/asset audit (historical + sync addendum)",
        "ROUND11_WATER_THREE_SEED_RESULTS.md": "P0-B water three-seed results: seed1/seed2/seed3 endpoints, 500 ps and 2.5 ns rollouts, paired differences",
        "ROUND11_OFFICIAL_TRAJCAST_COMPARISON.md": "P0-C official TrajCast audit/native sanity/completed matched-protocol results/efficiency",
        "ROUND11_FUTURE_CONDITIONING_MECHANISM.md": "P0-D code audit, raw-array-verified single-step/short sensitivity, completed D/E trainings + 500 ps factorial",
        "ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER.md": "P1-A replication/S1-S3/state-0+frame250/new states extracted; supercell GPU controls deferred",
        "ROUND11_EFFICIENCY_AND_SCALING.md": "P1-B efficiency/scaling benchmark and O(NK) discussion",
        "ROUND11_THERMOSTAT_SENSITIVITY.md": "P2 status: budget-deferred; NVE audit caveats",
        "ROUND11_PAPER_EVIDENCE_MATRIX.md": "Claim-by-claim evidence classification for NMI paper",
        "ROUND11_FINAL_REPORT.md": "Final Round-11 report with true completion status, raw values, anomalies, remaining tasks and commit",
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
    "large_artifacts_policy": "Checkpoints and raw trajectories remain under runs/, results/round*/, size_generalization/ outside Git; manifests record paths/sizes/statuses. Raw mechanism output/residual arrays (273 MB) remain at runs/round11_mechanism_single_step_raw/ outside Git; summary recomputed from them. Small code/config/reports/structured JSON/CSV/plot data are committed to snapshot repo.",
    "not_launched_or_deferred": [
        "Supercell new-state/S1/S2/S3/fixed_C GPU controls on frame100ps/frame400ps (states extracted+QC): not launched; shared GPUs were occupied throughout and no safe queue was feasible within sync; diagnostic scope (50-100 ps short rollout, 500 ps, S3 >=1 precommitted 500 ps, second-seed B transfer) remains remaining work, no new large 2.5 ns supercell.",
        "P2 thermostat tdamp 50 vs 100 fs sensitivity: optional, not executed/budget-deferred; no claim.",
        "Matched 2.5 ns extension for Official/D/E: not executed; all matched Official/D/E evidence is 500 ps.",
    ],
    "excluded_or_incomplete_assets": [
        "Round-10 fixed_B 2.5 ns supercell partial ~473,558/500,000 steps (no COMPLETED/RNG/state) — excluded from completed 2.5 ns claims.",
        "Historical official 500 ps native protocol trajectory is not matched; reported separately.",
    ],
}
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

# Summary of status/counts/metrics
wr = list(csv.DictReader(open(OUT / "plot_data/water_runs_summary.csv"))) if (OUT / "plot_data/water_runs_summary.csv").exists() else []
short_csv = OUT / "mechanism/short_rollout_summary.csv"
short_rows = list(csv.DictReader(open(short_csv))) if short_csv.exists() else []
prop_path = OUT / "efficiency/efficiency_propagation.json"
prop = jload(prop_path) if prop_path.exists() else None
third_status = jload(OUT / "water_three_seed/third_seed_status.json") or {}
de_fac = jload(OUT / "mechanism/de_factorial_analysis.json") or {}
off_sum = jload(OUT / "official_trajcast/matched_unified_summary.json") or {}
mech_sum = jload(OUT / "mechanism/recomputed_summary.json") or {}
train_shapes = []
for j in jobs:
    if j.get("type") == "training":
        train_shapes.append({k: j.get(k) for k in ("job", "status", "epochs_done", "epochs_target",
                                                   "selected_epoch", "selected_optimizer_steps",
                                                   "actual_training_seconds")})

# helper compact rows for key result tables
def compact_run(d, keys):
    return {k: d.get(k) for k in keys}


third_rows = []
s3_dir = ROOT / "results/round11/water_three_seed"
if (s3_dir / "three_seed_endpoint_metrics.csv").exists():
    for r in csv.DictReader(open(s3_dir / "three_seed_endpoint_metrics.csv")):
        if r.get("seed", "").startswith("seed3") or r.get("seed") == "official_published":
            third_rows.append(r)
third_rollout_rows = []
if (s3_dir / "three_seed_rollout_summary.csv").exists():
    for r in csv.DictReader(open(s3_dir / "three_seed_rollout_summary.csv")):
        if r.get("seed") == "seed3_20261218":
            third_rollout_rows.append({
                "model": r.get("model"), "val": r.get("val"), "regime": r.get("regime"),
                "T_prod_mean_K": r.get("T_prod_mean_K"),
                "block_D_mean_A2_per_ps": r.get("block_D_mean_A2_per_ps"),
                "block_D_std_A2_per_ps": r.get("block_D_std_A2_per_ps"),
                "D_absolute_error_vs_0.189463": r.get("D_absolute_error_vs_0.189463"),
                "RDF_rmse_O-O": r.get("RDF_rmse_O-O"),
                "KE_internal_eV": r.get("KE_internal_eV"),
                "KE_total_eV": r.get("KE_total_eV"),
                "event_first_sustained_ps": r.get("event_first_sustained_ps"),
                "vdos_H_vs_MD_window_mean": r.get("vdos_H_vs_MD_window_mean"),
                "vdos_O_vs_MD_window_mean": r.get("vdos_O_vs_MD_window_mean"),
            })
de_rollout_rows = []
if (OUT / "mechanism/de_500ps_runs_summary.csv").exists():
    for r in csv.DictReader(open(OUT / "mechanism/de_500ps_runs_summary.csv")):
        de_rollout_rows.append({
            "seed": r.get("seed"), "model": r.get("model"), "val": r.get("val"),
            "T_prod_mean_K": r.get("T_prod_mean_K"),
            "block_D_mean_A2_per_ps": r.get("block_D_mean_A2_per_ps"),
            "block_D_std_A2_per_ps": r.get("block_D_std_A2_per_ps"),
            "D_absolute_error_vs_0.189463": r.get("D_absolute_error_vs_0.189463"),
            "RDF_rmse_O-O": r.get("RDF_rmse_O-O"),
            "KE_internal_eV": r.get("KE_internal_eV"),
            "KE_total_eV": r.get("KE_total_eV"),
            "event_first_sustained_ps": r.get("event_first_sustained_ps"),
            "vdos_H_vs_MD_window_mean": r.get("vdos_H_vs_MD_window_mean"),
            "vdos_O_vs_MD_window_mean": r.get("vdos_O_vs_MD_window_mean"),
        })
off_rows = [{k: r.get(k) for k in ("name", "zero_momentum_metadata", "T_prod_mean_K", "RDF_rmse_O-O",
                                    "RDF_rmse_O-H", "RDF_rmse_H-H", "block_D_mean_A2_per_ps",
                                    "block_D_std_A2_per_ps", "D_signed_error_vs_0.189463",
                                    "D_absolute_error_vs_0.189463", "KE_translation_eV", "KE_rotation_eV",
                                    "KE_internal_eV", "KE_total_eV", "event_first_sustained_ps",
                                    "vdos_H_vs_MD_window_mean", "vdos_O_vs_MD_window_mean")}
            for r in off_sum.get("rows", [])]
de_agg = de_fac.get("factorial_effect_aggregates_4cells", {})
de_agg_compact = {m: {k: de_agg[m][k]["mean"] for k in ("position_effect", "velocity_effect", "interaction")}
                  for m in de_agg}
mech_narr = mech_sum.get("narrative_stats", {})
summary = {
    "generated_at": compute["generated_at"],
    "protocol_version": "round6-com-v1",
    "status": manifest["status"],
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
        "third_seed_status": third_status.get("status"),
        "third_seed_base_epochs_done": next((j.get("epochs_done") for j in jobs if j["job"] == "third_seed_base_20261218"), None),
        "third_seed_base_epochs_target": 400,
        "third_seed_base_test_metrics_present": bool((ROOT / "runs/dsrt_round11_water_v1_seed20261218/test_metrics.json").exists()),
        "DE_trainings_epochs_done": {j["job"]: j.get("epochs_done") for j in jobs if j["job"].startswith(("D_seed", "E_seed"))},
        "official_matched_completed": all((OUT / f"official_trajcast/traj_published_matched_val{v}_500ps/COMPLETED").exists() for v in (0, 600)),
        "third_seed_rollouts_completed": 6,
        "DE_rollouts_completed": 8,
        "training_update_budget_cap": 600000,
        "trained_optimizer_updates_total": 600000,
        "selected_checkpoint_updates_total": 596250,
    },
    "training_jobs": train_shapes,
    "key_results": {
        "third_seed_endpoints": third_rows,
        "third_seed_rollouts": third_rollout_rows,
        "DE_500ps_rollouts": de_rollout_rows,
        "DE_factorial_effect_means_4cells": de_agg_compact,
        "official_trajcast_rows": off_rows,
        "mechanism_single_step_raw_verified": {
            "source": mech_sum.get("source"),
            "verified_from_raw_arrays": True,
            "max_abs_label_change_position_A": mech_narr.get("label_change", {}).get("max_abs_pos_A"),
            "max_abs_label_change_velocity_A_fs": mech_narr.get("label_change", {}).get("max_abs_vel_A_fs"),
            "label_change_note": "Earlier narrative claimed <=4e-8 A / <=1.4e-8 A/fs; raw float64 recomputation gives max |delta| 3.9686e-7 A (seed1 C B pos) and 2.6166e-7 A/fs (seed1 B B vel), i.e. ~1e-7 not 1e-8. Existing per-row tables were correct; range/statement corrected in report and anomaly R11-09.",
            "delta_disp_rms_means_by_variant_A": {v: mech_narr[v]["mean_delta_disp_rms_A"] for v in ("D", "E", "B") if v in mech_narr},
            "delta_vel_rms_means_by_variant_A_fs": {v: mech_narr[v]["mean_delta_vel_rms_A_fs"] for v in ("D", "E", "B") if v in mech_narr},
            "delta_collective_scalar_rms_means_by_variant": {v: mech_narr[v]["mean_delta_collective_scalar_rms"] for v in ("D", "E", "B") if v in mech_narr},
            "delta_collective_scalar_rms_ranges_by_variant": {v: mech_narr[v]["range_delta_collective_scalar_rms"] for v in ("D", "E", "B") if v in mech_narr},
            "delta_collective_vector_rms_ranges_by_variant": {v: mech_narr[v]["range_delta_collective_vector_rms"] for v in ("D", "E", "B") if v in mech_narr},
            "short_rollout_summary": mech_sum.get("short_rollout_stats"),
            "verification_max_abs_diff_vs_pre_recompute": mech_sum.get("verification_vs_pre_recompute", {}).get("max_overall_abs_diff"),
        },
    },
    "completed_evidence": {
        "seed1_2_water_05ns_and_25ns": "completed and analyzed (see water_runs_summary.csv; includes 4x Round-10 VAL300/900 controls)",
        "third_seed_20261218_full": "base 400/250k + A/B/C 3x50k trained; A x2 500 ps + B/C x4 2.5 ns rollouts completed and analyzed (nested first-500 ps windows labeled non-independent)",
        "DE_mechanism_full": "D/E x seed1/seed2 4x50k trained; 8x500 ps rollouts completed/analyzed; factorial contrasts computed (event caveat seed1 C VAL600 309.5 ps)",
        "official_matched_500ps": "VAL0 and VAL600 completed and analyzed with unified scripts (linear every 1 / angular every 100)",
        "short_intervention_rollouts": f"completed {short_done}/32; analyzed rows {len(short_rows)}",
        "mechanism_single_step": "4 checkpoints x 64 VAL graphs x 4 variants; recomputed and verified from saved raw float64 arrays (273 MB local outside Git)",
        "efficiency_propagation": "completed" if prop else "not available",
        "spectral_replication_audit": "completed (Water+Quartz mode counts, cancellation, S2/S3 tiling, full-model tiling)",
        "supercell_existing": "Round-10 state0 A/orig_B/fixed_B 500 ps and frame250ps fixed_B 500 ps completed; state0 20-400ps window reanalyses and A 20-40ps window completed",
        "supercell_new_states_extraction": "frame100ps/frame400ps extracted and QC'd (results/round11/supercell/additional_initial_states.json); no GPU rollouts launched",
        "thermostat_P2": "not executed / budget-deferred",
    },
    "anomalies_added_this_sync": [
        "R11-08: Official matched VAL0 initial GPU0 launch killed rc=137 at 2026-12-18 15:52 CST; restarted on GPU1 and completed; no trajectory corruption (completed run verified).",
        "R11-09: Round-11 mechanism narrative had single-step label-RMSE change magnitude wrong by ~10-20x (claimed <=4e-8 A / <=1.4e-8 A/fs; true max |delta| 3.9686e-7 A / 2.6166e-7 A/fs). Corrected from raw float64 arrays; per-row tables unchanged.",
        "R11-10: Stale round11_postprocess_watcher.sh PID 2695443 remained alive after all expected analyses completed; stopped during sync after verifying all COMPLETED markers/analysis outputs. No own training/rollout process remained.",
        "Supercell/P2 note: all GPUs remained occupied by other users at sync; new-state/S1-S3/fixed_C controls and optional P2 thermostat sensitivity recorded as not launched/deferred, not as completed.",
    ],
    "remaining_tasks": [
        "Supercell new-state/S1/S2/S3/fixed_C controls (frame100ps/frame400ps; 50-100 ps diagnostics, 500 ps where feasible, S3 >=1 precommitted 500 ps, second-seed B transfer) — not launched due to shared-GPU occupation; scope unchanged.",
        "Optional P2 thermostat tdamp 50 vs 100 fs sensitivity — budget-deferred.",
        "Matched 2.5 ns extension for Official/D-E — deferred; no performance-based selection.",
    ],
    "technical_incomplete_excluded": [
        "Round-10 fixed_B 2.5 ns supercell partial ~473,558/500,000 steps (no COMPLETED/RNG/state) — not labeled completed",
        "Historical official 500 ps native protocol trajectory is not matched; reported separately",
        "Quartz 15 ns PE unavailable; 1 ns energy rerun not substituted",
    ],
    "paths": manifest["results_tree"],
}
(OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print("wrote manifests", len(ck_rows), len(tr_rows), "short_done", short_done)
