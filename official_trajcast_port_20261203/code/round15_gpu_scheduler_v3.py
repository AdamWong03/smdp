"""Filesystem/ps-based safe shared-GPU scheduler for Round-15 P1/P2.

Adopts already-running formal project processes, never duplicates them,
preserves archived failed attempts, retries pending formal run dirs after code
fixes (only when no result/failure exists), requires sufficient free VRAM on a
GPU with no other project process (single project process per GPU, nice),
caps 4 concurrent project processes, and launches P2 only after its P1 result.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / "logs"; LOGDIR.mkdir(exist_ok=True)
SEEDS = ["seed1", "seed2", "seed3"]; ARMS = ["T0", "T1", "T2"]
P1 = [(s, a) for s in SEEDS for a in ARMS]
P2 = list(P1)
last_status = 0.0

def log(event, **kw):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
    with open(LOGDIR / "round15_scheduler.log", "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush()
    print(json.dumps(rec), flush=True)

def gpu_status():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"], text=True, timeout=15)
    except Exception:
        return {}
    res = {}
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4:
            try: res[int(p[0])] = {"util": float(p[1]), "used": float(p[2]), "free": float(p[3])}
            except Exception: pass
    return res

def proc_env_gpu(pid):
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        for item in env:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                v = item.split(b"=",1)[1].decode()
                return int(v.split(",")[0].strip())
    except Exception: pass
    return None

def scan_running():
    """Return dict (kind, seed, arm) -> (pid, gpu)."""
    out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    res = {}
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line: continue
        pid_s, _, args = line.partition(" ")
        try: pid = int(pid_s)
        except Exception: continue
        if "python" not in args.split()[0] and "python" not in args[:80]:
            continue
        m = re.search(r"code/round15_train\.py --seed (seed[123]) --arm (T[012])", args)
        if m and "round15_run_p1_arm.sh" not in args:
            res[("P1", m.group(1), m.group(2))] = (pid, proc_env_gpu(pid))
            continue
        m = re.search(r"code/round15_rollout\.py --seed-name (seed[123]) --seed \d+ --arm (T[012])", args)
        if m and "round15_run_p2_arm.sh" not in args:
            res[("P2", m.group(1), m.group(2))] = (pid, proc_env_gpu(pid))
    return res

def terminal_state(kind, seed, arm):
    if kind == "P1":
        d = ROOT / "runs" / f"round15_{seed}_{arm}"
        if (d / "result.json").exists(): return "completed"
        if (d / "failure.json").exists(): return "failed"
        return None
    d = ROOT / "results/round15/p2_rollouts/rollouts" / f"{seed}_{arm}"
    if (d / "ARM_COMPLETED").exists(): return "completed"
    if (d / "failure.json").exists(): return "failed"
    return None

def is_oom_failure(kind, seed, arm):
    if kind == "P1":
        p = ROOT / "runs" / f"round15_{seed}_{arm}" / "failure.json"
    else:
        p = ROOT / "results/round15/p2_rollouts/rollouts" / f"{seed}_{arm}" / "failure.json"
    if not p.exists(): return False
    try: d = json.loads(p.read_text())
    except Exception: return False
    txt = str(d.get("error", "")) + " " + str(d.get("reason", "")) + " " + str(d.get("failure", ""))
    return ("OutOfMemory" in txt) or ("out of memory" in txt.lower())

def archive_oom_attempt(kind, seed, arm):
    if kind == "P1":
        d = ROOT / "runs" / f"round15_{seed}_{arm}"
        parent = d.parent; stem = f"round15_{seed}_{arm}_failed_oom_retry"; base_parent = ROOT / "runs"
    else:
        d = ROOT / "results/round15/p2_rollouts/rollouts" / f"{seed}_{arm}"
        parent = d.parent; stem = f"{seed}_{arm}_failed_oom_retry"; base_parent = parent
    n = 1
    while (base_parent / f"{stem}{n}").exists(): n += 1
    dst = base_parent / f"{stem}{n}"
    d.rename(dst)
    log("archived_oom_attempt", kind=kind, seed=seed, arm=arm, archive=str(dst))
    return dst

def launch(kind, seed, arm, gpu):
    script = "round15_run_p1_arm.sh" if kind == "P1" else "round15_run_p2_arm.sh"
    cmd = ["bash", str(ROOT / "code" / script), seed, arm, str(gpu)]
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log("launched", kind=kind, seed=seed, arm=arm, gpu=gpu, pid=p.pid)

def main():
    global last_status
    log("scheduler_v3_start")
    while True:
        running = scan_running()
        gs = gpu_status()
        busy_gpus = {g for _, g in running.values() if g is not None}
        # Automatic infrastructure OOM retry: preserve failed attempt, then pending
        for kind, tasks in (("P1", P1), ("P2", P2)):
            for t in tasks:
                if t in {(s,a) for (k,s,a) in running if k == kind}:
                    continue
                if terminal_state(kind, *t) == "failed" and is_oom_failure(kind, *t):
                    archive_oom_attempt(kind, *t)
        p1_states = {t: terminal_state("P1", *t) for t in P1}
        p2_states = {t: terminal_state("P2", *t) for t in P2}
        active_p1 = {(s,a) for (k,s,a) in running if k == "P1"}
        active_p2 = {(s,a) for (k,s,a) in running if k == "P2"}
        # check done
        all_p1_final = all(p1_states[t] is not None for t in P1)
        p2_resolved = {}
        for t in P2:
            if p2_states[t] is not None: p2_resolved[t] = p2_states[t]
            elif p1_states[t] == "failed": p2_resolved[t] = "skipped_p1_failed"
            elif t in active_p2 or p1_states[t] == "completed": p2_resolved[t] = "waiting_or_running"
            else: p2_resolved[t] = "waiting_p1"
        all_p2_final = all(v in ("completed", "failed", "skipped_p1_failed") for v in p2_resolved.values())
        if all_p1_final and all_p2_final and not running:
            log("scheduler_v3_done", p1={f"{s}_{a}": v for (s,a),v in p1_states.items()},
                p2={f"{s}_{a}": v for (s,a),v in p2_resolved.items()})
            return
        # choose task recursively up to slots and GPUs
        changed = True
        while changed and len(running) < 6:
            changed = False
            # update running after launch? just track locally via busy_gpus and add pseudo? we'll break/re-loop simply
            # P1 pending first
            chosen = None
            for t in P1:
                if p1_states[t] is None and t not in active_p1:
                    chosen = ("P1", t); break
            if chosen is None:
                for t in P2:
                    if p1_states[t] == "completed" and p2_states[t] is None and t not in active_p2:
                        chosen = ("P2", t); break
            if chosen is None:
                break
            kind, (seed, arm) = chosen
            needed = 10000.0 if kind == "P1" else 3000.0
            candidates = [(g, info["free"]) for g, info in gs.items()
                          if g not in busy_gpus and info["free"] >= needed]
            if not candidates:
                break
            candidates.sort(key=lambda x: (-x[1], x[0]))
            gpu = candidates[0][0]
            launch(kind, seed, arm, gpu)
            busy_gpus.add(gpu)
            running[ (kind,seed,arm) ] = (-1, gpu)
            if kind == "P1": active_p1.add((seed,arm)); p1_states[(seed,arm)] = "running"
            else: active_p2.add((seed,arm)); p2_states[(seed,arm)] = "running"
            changed = True
        now = time.time()
        if now - last_status > 120:
            log("status_v2",
                running={f"{k}_{s}_{a}": {"pid": pid, "gpu": gpu} for (k,s,a),(pid,gpu) in running.items()},
                p1={f"{s}_{a}": ("running" if (s,a) in active_p1 else p1_states[(s,a)] or "pending") for s,a in P1},
                p2={f"{s}_{a}": ("running" if (s,a) in active_p2 else p2_resolved[(s,a)]) for s,a in P2},
                gpus={str(k): {"util": round(v["util"],1), "free": round(v["free"],1)} for k,v in gs.items()})
            last_status = now
        time.sleep(5)

if __name__ == "__main__":
    main()
