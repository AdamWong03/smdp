"""Simple queue watcher for remaining Round-16B formal arms.

When a currently running 16B slot produces training_complete.json (or
failure.json), launch the next queued arm on that GPU UUID using the existing
code/round16_run_16b.sh launcher. Never overlaps two jobs on one GPU slot.
Logs every launch/event to logs/round16_queue_watch.log.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
LOG = ROOT / "logs" / "round16_queue_watch.log"
SLOTS = [
    {"gpu": "GPU-f48b2c84-f983-64e3-000b-d669b9e64454", "current": ("seed1", "R16_Rev1")},
    {"gpu": "GPU-ed405bf3-4069-2d20-0432-9ecda26de366", "current": ("seed2", "R16_Rev2")},
    {"gpu": "GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95", "current": ("seed2", "R16_Aug")},
    {"gpu": "GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900", "current": ("seed3", "R16_Aug")},
]
QUEUE = [("seed1", "R16_Rev2"), ("seed3", "R16_Rev2")]


def log(obj):
    obj = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **obj}
    with open(LOG, "a") as f:
        f.write(json.dumps(obj) + "\n")
    print(json.dumps(obj), flush=True)


def launched_done(seed, arm):
    d = RUNS / f"round16_16b_{seed}_{arm}"
    if (d / "training_complete.json").is_file():
        return "complete"
    if (d / "failure.json").is_file():
        return "failed"
    return None


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log({"event": "watcher_start", "queue": QUEUE, "slots": SLOTS})
    while True:
        for slot in SLOTS:
            seed, arm = slot["current"]
            st = launched_done(seed, arm)
            if st is None:
                continue
            log({"event": "slot_done", "gpu": slot["gpu"], "run": [seed, arm], "status": st})
            if st == "failed":
                log({"event": "slot_failed_no_retry", "gpu": slot["gpu"], "run": [seed, arm]})
            if not QUEUE:
                slot["current"] = (None, None)
                continue
            ns, na = QUEUE.pop(0)
            rd = RUNS / f"round16_16b_{ns}_{na}"
            if rd.exists() and any(rd.iterdir()):
                log({"event": "skip_existing_run", "run": [ns, na]})
                slot["current"] = (ns, na)
                continue
            log_file = ROOT / "logs" / f"round16_queue_launch_{ns}_{na}.log"
            with open(log_file, "w") as lf:
                p = subprocess.Popen(
                    ["bash", "code/round16_run_16b.sh", ns, na, slot["gpu"]],
                    cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            slot["current"] = (ns, na)
            log({"event": "launched", "gpu": slot["gpu"], "run": [ns, na], "pid": p.pid,
                 "queue_remaining": QUEUE})
        if all(s["current"][0] is None or launched_done(*s["current"]) is not None for s in SLOTS) and not QUEUE:
            # wait until last launched runs finish or just exit; current jobs monitored elsewhere
            log({"event": "queue_empty_or_all_slots_done", "slots": SLOTS})
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
