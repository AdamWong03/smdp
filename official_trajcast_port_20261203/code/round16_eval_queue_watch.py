"""Post-training evaluation queue watcher (Round 16).

Policy:
  * When GPU2's seed3 R16_Aug finishes -> launch 16A_official_fp32
    (--microbatch-size 4) on GPU2.
  * For each other GPU slot, when its current 16B training run finishes ->
    launch the next pending 500 ps round6-com-v1 rollout on that GPU.
  * When a rollout completes/fails -> launch the next pending rollout.
Never overlaps slots; preserves existing formal dirs; logs to
logs/round16_eval_queue.log.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
ROLL = ROOT / "results/round16/rollout_metrics/rollouts"
LOG = ROOT / "logs/round16_eval_queue.log"

TRAIN_SLOTS = [
    {"gpu": "GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900", "kind": "train_then_official",
     "current": ("seed3", "R16_Aug")},
    {"gpu": "GPU-ed405bf3-4069-2d20-0432-9ecda26de366", "kind": "train_then_rollout",
     "current": ("seed2", "R16_Rev2"), "rollout": None},
    {"gpu": "GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95", "kind": "train_then_rollout",
     "current": ("seed1", "R16_Rev2"), "rollout": None},
    {"gpu": "GPU-f48b2c84-f983-64e3-000b-d669b9e64454", "kind": "train_then_rollout",
     "current": ("seed3", "R16_Rev2"), "rollout": None},
    {"gpu": "GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987", "kind": "rollout_only",
     "current": None, "rollout": ("seed1", "R16_Aug")},
]
ROLLOUT_ORDER = [(s, a) for a in ("R16_Rev1", "R16_Aug", "R16_Rev2")
                 for s in ("seed1", "seed2", "seed3")]


def log(obj):
    obj = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **obj}
    with open(LOG, "a") as f:
        f.write(json.dumps(obj) + "\n")
    print(json.dumps(obj), flush=True)


def train_done(seed, arm):
    d = RUNS / f"round16_16b_{seed}_{arm}"
    if (d / "training_complete.json").is_file():
        return "complete"
    if (d / "failure.json").is_file():
        return "failed"
    return None


def rollout_state(seed, arm):
    d = ROLL / f"{seed}_{arm}"
    if (d / "ARM_COMPLETED").is_file():
        return "complete"
    if (d / "failure.json").is_file():
        return "failed"
    if d.exists():
        return "running"
    return None


def rollout_pending(seed, arm):
    if rollout_state(seed, arm) is not None:
        return False
    return (RUNS / f"round16_16b_{seed}_{arm}" / "final.pt").is_file()


def launch_rollout(slot, seed, arm):
    log({"event": "launch_rollout", "gpu": slot["gpu"], "seed": seed, "arm": arm})
    logf = ROOT / "logs" / f"round16_eval_launch_rollout_{seed}_{arm}.log"
    with open(logf, "w") as f:
        p = subprocess.Popen(
            ["bash", "code/round16_run_rollout.sh", seed, arm, slot["gpu"]],
            cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
    slot["rollout"] = (seed, arm)
    log({"event": "rollout_pid", "gpu": slot["gpu"], "seed": seed, "arm": arm, "pid": p.pid})


def launch_official(slot):
    log({"event": "launch_official_fp32", "gpu": slot["gpu"], "microbatch": 4})
    logf = ROOT / "logs" / "round16_eval_launch_16A_official_fp32.log"
    with open(logf, "w") as f:
        p = subprocess.Popen(
            ["bash", "code/round16_run_16a.sh", "16A_official_fp32", slot["gpu"], "4"],
            cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
    log({"event": "official_pid", "gpu": slot["gpu"], "pid": p.pid})
    slot["kind"] = "official_running"


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log({"event": "eval_watcher_start", "slots": TRAIN_SLOTS, "rollout_order": ROLLOUT_ORDER})
    while True:
        for slot in TRAIN_SLOTS:
            # 1) resolve current 16B training
            if slot["kind"] in ("train_then_official", "train_then_rollout") and slot.get("current"):
                seed, arm = slot["current"]
                st = train_done(seed, arm)
                if st is None:
                    continue
                log({"event": "train_slot_done", "gpu": slot["gpu"], "run": [seed, arm], "status": st})
                slot["current"] = None
                if slot["kind"] == "train_then_official":
                    if not (RUNS / "round16_16A_official_fp32_seed1").exists():
                        launch_official(slot)
                    else:
                        slot["kind"] = "done"
                    continue
                slot["kind"] = "rollout_slot"
            # 2) resolve previous rollout
            if slot.get("rollout"):
                seed, arm = slot["rollout"]
                rs = rollout_state(seed, arm)
                if rs in (None, "running"):
                    continue
                log({"event": "rollout_slot_done", "gpu": slot["gpu"],
                     "run": [seed, arm], "status": rs})
                slot["rollout"] = None
            # 3) pick next pending rollout (only for rollout-capable slots)
            if slot["kind"] in ("rollout_slot", "rollout_only"):
                for seed, arm in ROLLOUT_ORDER:
                    if rollout_pending(seed, arm):
                        launch_rollout(slot, seed, arm)
                        break
        all_done = True
        for slot in TRAIN_SLOTS:
            if slot["kind"] in ("train_then_official", "train_then_rollout") and slot.get("current"):
                all_done = False
            if slot["kind"] == "rollout_slot" and slot.get("rollout"):
                all_done = False
            if slot["kind"] == "rollout_only" and slot.get("rollout"):
                all_done = False
            if slot["kind"] == "official_running":
                if not (RUNS / "round16_16A_official_fp32_seed1/training_complete.json").is_file() and \
                   not (RUNS / "round16_16A_official_fp32_seed1/failure.json").is_file():
                    all_done = False
        pending_any = False
        for seed, arm in ROLLOUT_ORDER:
            if rollout_pending(seed, arm):
                pending_any = True
        if all_done and not pending_any:
            log({"event": "eval_queue_all_launched_or_done"})
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
