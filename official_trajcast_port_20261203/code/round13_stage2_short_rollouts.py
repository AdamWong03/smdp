"""Round-13 Stage-2 640 fs NVE short rollouts for one line/node.

Reuses Round-12's exact 16 fixed VAL initial configurations, 5 fs step,
round6-com-v1 momentum schedule (linear every 1 / angular every 100), NVE,
K=0..128 (640 fs), and inference-only evaluation.  No thermostat is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13
import round12_short_rollouts as R12S
from round13_model import BaselineRelationalTransition

S2 = R13.ROOT / "results/round13_stage2"
OUT = S2
WORK = S2 / "_short_work"
WORK.mkdir(parents=True, exist_ok=True)
NODE_SPECS = {
    "40k": ("checkpoints/step_040000.pt", 40000),
    "60k": ("checkpoints/step_060000.pt", 60000),
    "80k": ("checkpoints/step_080000.pt", 80000),
    "100k": ("checkpoints/step_100000.pt", 100000),
    "best": ("stage2_best.pt", None),
}


def load_model(ckpt: Path, device):
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    b = payload["baseline"]
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = BaselineRelationalTransition(
            cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
            alpha=float(b["alpha"]), beta=float(b["beta"]))
        state = {k: v.float() if torch.is_floating_point(v) else v.clone()
                 for k, v in payload["model"].items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
    finally:
        torch.set_default_dtype(old)
    return model, float(b["alpha"]), float(b["beta"]), int(payload.get("optimizer_steps", -1))


def summarize_config(rows, failed_step, config_index, frame):
    r0 = rows[0]; rlast = rows[-1]
    rec = {
        "config_index": int(config_index), "frame": int(frame),
        "n_K_points": len(rows), "last_step": rlast["step"],
        "last_time_fs": rlast["time_fs"],
        "failed_step": int(failed_step if failed_step is not None else -1),
        "finite_all": bool(all(x["finite"] for x in rows)),
    }
    keys = ["T_K", "KE_total_eV", "KE_translation_eV", "KE_rotation_eV", "KE_internal_eV",
            "COM_speed_system_A_fs", "mol_COM_speed_RMS_A_fs", "OH_bond_mean_A",
            "OH_bond_std_A", "OH_bond_max_A", "HOH_angle_mean_deg", "HOH_angle_std_deg",
            "velocity_cos_v0_vt"]
    for k in keys:
        vals = [x[k] for x in rows]
        rec[f"initial_{k}"] = float(vals[0])
        rec[f"final_{k}"] = float(vals[-1])
        rec[f"delta_final_minus_initial_{k}"] = float(vals[-1] - vals[0])
        rec[f"max_abs_drift_{k}"] = float(max(abs(v - vals[0]) for v in vals))
    rec["max_original_OH_A"] = float(max(x["max_original_OH_A"] for x in rows))
    rec["max_nearest_OH_A"] = float(max(x["max_nearest_OH_A"] for x in rows))
    rec["sum_original_OH_gt1p3_across_K"] = int(sum(x["n_original_OH_gt1p3"] for x in rows))
    rec["n_K_with_original_OH_gt1p3"] = int(sum(1 for x in rows if x["n_original_OH_gt1p3"] > 0))
    rec["sum_nearest_O_changed_across_K"] = int(sum(x["n_nearest_O_changed"] for x in rows))
    rec["max_nearest_O_changed_any_K"] = int(max(x["n_nearest_O_changed"] for x in rows))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"])
    ap.add_argument("--node", required=True, choices=list(NODE_SPECS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=128)
    args = ap.parse_args()
    run_id = args.line
    node = args.node
    run_dir = R13.ROOT / f"runs/round13_stage2_{run_id}"
    done_path = WORK / f"{run_id}__{node}__short_done.json"
    if done_path.exists():
        print(f"[short] skip already done {run_id} {node}", flush=True)
        return
    C12 = __import__("round12_common")
    C12.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta = R13.read_json(run_dir / "metadata.json")
    best_meta = R13.read_json(run_dir / "best_meta.json")
    rel, fixed_step = NODE_SPECS[node]
    ckpt = run_dir / rel
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    step = int(best_meta["best_step"]) if node == "best" else int(fixed_step)
    base_graphs = R12S.build_start_graphs()
    masses = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
    t0 = time.time()
    model, alpha, beta, opt_steps = load_model(ckpt, device)
    rows_all = []
    config_summaries = []
    for ci, (frame, g0) in enumerate(base_graphs):
        init_pos = g0.pos.numpy().astype(np.float64).copy()
        init_vel = g0.velocities.numpy().astype(np.float64).copy()
        orig_o_idx = np.arange(0, 192, 3)
        rows, failed_step = R12S.run_one(
            model, "dsrt", g0, frame, masses, init_pos, init_vel, orig_o_idx,
            "nve", device, steps=args.steps, dtype="fp32")
        for r in rows:
            rows_all.append(dict(run_id=run_id, variant=meta["variant"],
                                 seed_name=meta["seed_name"], seed=meta["seed"],
                                 node=node, checkpoint_step=step,
                                 config_index=ci, frame=frame,
                                 failed_step=failed_step if failed_step is not None else -1,
                                 **r))
        cs = summarize_config(rows, failed_step, ci, frame)
        cs.update(dict(run_id=run_id, variant=meta["variant"], seed_name=meta["seed_name"],
                       seed=meta["seed"], node=node, checkpoint_step=step,
                       alpha=alpha, beta=beta, optimizer_steps=opt_steps))
        config_summaries.append(cs)
        print(f"[short] {run_id} {node} config {ci} frame {frame} "
              f"finite={all(r['finite'] for r in rows)} maxOH={cs['max_original_OH_A']:.4f} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
    R13.write_json(WORK / f"{run_id}__{node}__rows.json", rows_all)
    R13.write_json(WORK / f"{run_id}__{node}__config_summaries.json", {
        "run_id": run_id, "variant": meta["variant"], "seed_name": meta["seed_name"],
        "seed": meta["seed"], "node": node, "checkpoint_step": step,
        "alpha": alpha, "beta": beta, "n_configs": len(config_summaries),
        "rows": config_summaries,
    })
    R13.write_json(done_path, {
        "run_id": run_id, "node": node, "checkpoint_step": step,
        "elapsed_seconds": time.time() - t0,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print(f"[short] FINISHED {run_id} {node} elapsed={time.time()-t0:.1f}s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
