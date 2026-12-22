"""Round-13 Stage-2 background pipeline after training completion.

Wait 4 lines stage2_complete -> node eval (4 parallel) -> 640 fs short rollouts
(20 line-node tasks, 6 workers) -> 100 ps NVT rollouts (8 tasks, 2 per GPU on
GPU0/3/2/4) -> analyses -> post audit -> aggregate -> build outputs.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203")
PY = "/data1/wyd/envs/mlip/bin/python"
LOG = ROOT / "logs/round13_stage2_driver.log"
LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]
NODES = ["40k", "60k", "80k", "100k", "best"]
GPU0 = "GPU-f48b2c84-f983-64e3-000b-d669b9e64454"
GPU3 = "GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95"
GPU2 = "GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900"
GPU4 = "GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85"
GPUS = [GPU0, GPU3, GPU2, GPU4]


def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd, env_extra=None, logfile=None):
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    if env_extra:
        env.update(env_extra)
    cmd = [str(x) for x in cmd]
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        with open(logfile, "a") as f:
            f.write(f"\n[{time.strftime('%F %T')}] CMD {' '.join(cmd)}\n")
            f.flush()
            rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
            f.write(f"[{time.strftime('%F %T')}] RC={rc}\n")
        return rc
    return subprocess.call(cmd, env=env)


def main():
    S2 = ROOT / "results/round13_stage2"
    # 1) Wait for all Stage-2 lines to complete.
    while True:
        done = [l for l in LINES if (ROOT / f"runs/round13_stage2_{l}/stage2_complete.json").exists()]
        if len(done) == 4:
            break
        time.sleep(60)
    log("all 4 Stage-2 lines complete; launching node eval jobs")

    # 2) Node eval: one job per line, distinct GPU each.
    procs = []
    for i, line in enumerate(LINES):
        gpu = GPUS[i]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        lf = open(ROOT / f"logs/round13_stage2_eval_{line}.log", "w")
        p = subprocess.Popen([PY, "-u", "code/round13_stage2_eval.py", "--line", line,
                              "--device", "cuda"], cwd=str(ROOT), env=env,
                             stdout=lf, stderr=subprocess.STDOUT)
        procs.append((line, p, lf, gpu))
    for line, p, lf, gpu in procs:
        rc = p.wait(); lf.close()
        log(f"node eval {line} on {gpu[-12:]} rc={rc}")

    # 3) Short rollouts: 20 line-node tasks, 6 workers, GPUs round-robin.
    log("launching 20 short rollouts (6 workers)")
    tasks = [(line, node) for line in LINES for node in NODES]
    def run_short(idx_task):
        idx, (line, node) = idx_task
        gpu = GPUS[idx % len(GPUS)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        cmd = [PY, "-u", "code/round13_stage2_short_rollouts.py", "--line", line,
               "--node", node, "--device", "cuda"]
        lf = ROOT / f"logs/round13_stage2_short_{line}_{node}.log"
        with open(lf, "w") as f:
            f.write(f"[{time.strftime('%F %T')}] GPU={gpu[-12:]} CMD {' '.join(cmd)}\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
            f.write(f"[{time.strftime('%F %T')}] RC={rc}\n")
        return line, node, rc
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_short, (i, t)) for i, t in enumerate(tasks)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                line, node, rc = fut.result()
                log(f"short {line} {node} rc={rc}")
            except Exception as e:
                log(f"short ERROR {e}")

    # 4) 100 ps NVT rollouts: 8 tasks, all launched concurrently, 2 per GPU.
    log("launching 8 NVT 100 ps rollouts")
    nvt_procs = []
    k = 0
    for line in LINES:
        best_meta = __import__("json").loads((ROOT / f"runs/round13_stage2_{line}/best_meta.json").read_text())
        step = int(best_meta["best_step"])
        ck = ROOT / f"runs/round13_stage2_{line}/stage2_best.pt"
        for state in (0, 600):
            gpu = GPUS[k % len(GPUS)]; k += 1
            out = S2 / f"nvt100ps/{line}_val{state}_100ps"
            out.mkdir(parents=True, exist_ok=True)
            if (out / "COMPLETED").exists():
                log(f"NVT already complete {line} val{state} step={step}")
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            logf = open(out / "launcher.log", "w")
            p = subprocess.Popen(["bash", "code/round13_stage2_nvt100ps_runner.sh",
                                  str(out), str(ck), str(state), "20000", gpu],
                                 cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
            nvt_procs.append((line, state, step, p, logf, gpu))
    for line, state, step, p, logf, gpu in nvt_procs:
        rc = p.wait(); logf.close()
        ok = (S2 / f"nvt100ps/{line}_val{state}_100ps/COMPLETED").exists()
        log(f"NVT {line} val{state} best_step={step} gpu={gpu[-12:]} rc={rc} completed={ok}")

    # 5) Analyses + post audit + aggregate + build outputs.
    log("analyzing 100 ps NVT trajectories")
    rc = run([PY, "-u", "code/round13_stage2_analyze_nvt100ps.py", "--max-workers", "4"],
             logfile=ROOT / "logs/round13_stage2_analyze_nvt100ps.log")
    log(f"analyze nvt100ps rc={rc}")
    rc = run([PY, "-u", "code/round13_stage2_post_audit.py"],
             logfile=ROOT / "logs/round13_stage2_post_audit.log")
    log(f"post audit rc={rc}")
    rc = run([PY, "-u", "code/round13_stage2_aggregate.py"],
             logfile=ROOT / "logs/round13_stage2_aggregate.log")
    log(f"aggregate rc={rc}")
    rc = run([PY, "-u", "code/round13_stage2_build_outputs.py"],
             logfile=ROOT / "logs/round13_stage2_build_outputs.log")
    log(f"build outputs rc={rc}")
    log("DRIVER PIPELINE DONE")


if __name__ == "__main__":
    main()
