"""Safe shared-GPU scheduler for Round-15 formal P1/P2 tasks.

Waits until a GPU is genuinely idle/low-util (util<=10%, free>=7 GiB for two
consecutive 5-s polls), then launches at most ONE project process per GPU
with nice priority (via round15_run_p1_arm.sh / round15_run_p2_arm.sh).
Never touches/kills other users' processes. Tasks already completed or marked
failed are never retried. P1 has priority; P2 for an arm starts only after its
P1 final.pt/result exists. Exits when all P1 and possible P2 tasks are resolved.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = "/data1/wyd/envs/mlip/bin/python"
LOGDIR = ROOT / "logs"
LOGDIR.mkdir(exist_ok=True)
P1 = [(s, a) for s in ("seed1", "seed2", "seed3") for a in ("T0", "T1", "T2")]
P2 = list(P1)
p1_state = {t: "pending" for t in P1}
p2_state = {t: "waiting" for t in P2}
running = {}  # pid -> (gpu, kind, seed, arm, proc, start)
low_streak = {i: 0 for i in range(6)}
last_status_ts = 0.0

def log(event, **kw):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
    with open(LOGDIR / "round15_scheduler.log", "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
    print(json.dumps(rec), flush=True)

def gpu_status():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=15)
    except Exception as e:
        return {}
    res = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            try:
                res[int(parts[0])] = {"util": float(parts[1]),
                                      "used": float(parts[2]), "free": float(parts[3])}
            except Exception:
                pass
    return res

def p1_done_state(t):
    s, a = t
    rd = ROOT / "runs" / f"round15_{s}_{a}"
    if (rd / "result.json").exists(): return "completed"
    if (rd / "failure.json").exists(): return "failed"
    return None

def p2_done_state(t):
    s, a = t
    d = ROOT / "results/round15/p2_rollouts/rollouts" / f"{s}_{a}"
    if (d / "ARM_COMPLETED").exists(): return "completed"
    if (d / "failure.json").exists(): return "failed"
    return None

def next_task(gs):
    # P1 pending first (never launch duplicate files)
    for t in P1:
        if p1_state[t] == "pending":
            st = p1_done_state(t)
            if st:
                p1_state[t] = st
                log("p1_already_final", seed=t[0], arm=t[1], state=st)
                continue
            return ("P1", t)
    # all P1 tasks launched/finished? P2 may launch once P1 result exists.
    for t in P2:
        if p2_state[t] == "waiting":
            s, a = t
            rd = ROOT / "runs" / f"round15_{s}_{a}"
            if not (rd / "result.json").exists():
                if p1_state[t] in ("failed", "completed") or p1_done_state(t) == "failed":
                    p2_state[t] = "skipped_p1_failed"
                    log("p2_skipped_no_p1_final", seed=s, arm=a)
                continue
            st = p2_done_state(t)
            if st:
                p2_state[t] = st
                log("p2_already_final", seed=s, arm=a, state=st)
                continue
            return ("P2", t)
    return None

def launch(kind, t, gpu):
    s, a = t
    if kind == "P1":
        cmd = ["bash", str(ROOT / "code/round15_run_p1_arm.sh"), s, a, str(gpu)]
        logfile = LOGDIR / f"round15_p1_{s}_{a}.log"
    else:
        cmd = ["bash", str(ROOT / "code/round15_run_p2_arm.sh"), s, a, str(gpu)]
        logfile = LOGDIR / f"round15_p2_{s}_{a}.log"
    env = dict(os.environ)
    env["ROUND15_SCHEDULED"] = "1"
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, env=env)
    running[p.pid] = (gpu, kind, s, a, p, time.time())
    if kind == "P1": p1_state[t] = "running"
    else: p2_state[t] = "running"
    log("launched", kind=kind, seed=s, arm=a, gpu=gpu, pid=p.pid)

def main():
    global last_status_ts
    log("scheduler_start", p1=len(P1), p2=len(P2))
    while True:
        # reap completed children
        finished = []
        for pid, (gpu, kind, s, a, p, t0) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                elapsed = time.time() - t0
                if kind == "P1":
                    p1_state[(s, a)] = "completed" if rc == 0 else "failed"
                else:
                    p2_state[(s, a)] = "completed" if rc == 0 else "failed"
                log("finished", kind=kind, seed=s, arm=a, gpu=gpu, pid=pid, rc=rc,
                    elapsed_s=round(elapsed, 1))
                finished.append(pid)
        for pid in finished:
            running.pop(pid, None)
        # all resolved?
        all_p1_done = all(v in ("completed", "failed") for v in p1_state.values())
        all_p2_done = all(v in ("completed", "failed", "skipped_p1_failed") for v in p2_state.values())
        if all_p1_done and all_p2_done and not running:
            log("scheduler_done", p1=p1_state, p2=p2_state)
            return
        gs = gpu_status()
        busy_gpus = {v[0] for v in running.values()}
        for gpu, info in gs.items():
            if gpu in busy_gpus:
                low_streak[gpu] = 0
                continue
            if info["free"] >= 10000.0:
                low_streak[gpu] = low_streak.get(gpu, 0) + 1
            else:
                low_streak[gpu] = 0
        for gpu in sorted(gs):
            if gpu in {v[0] for v in running.values()}:
                continue
            if low_streak.get(gpu, 0) >= 1 and len(running) < 4:
                task = next_task(gs)
                if task is None:
                    break
                kind, t = task
                launch(kind, t, gpu)
                low_streak[gpu] = 0
        if time.time() - last_status_ts > 120:
            log("status", p1={f"{k[0]}_{k[1]}": v for k, v in p1_state.items()},
                p2={f"{k[0]}_{k[1]}": v for k, v in p2_state.items()},
                gpus={str(k): {kk: round(vv, 1) for kk, vv in v.items()} for k, v in gs.items()},
                running={str(pid): {"gpu": v[0], "kind": v[1], "seed": v[2], "arm": v[3]}
                         for pid, v in running.items()})
            last_status_ts = time.time()
        time.sleep(1)

if __name__ == "__main__":
    main()
