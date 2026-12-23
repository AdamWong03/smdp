"""Round-14 640 fs NVE short rollouts (16 fixed VAL configs, Round-12 protocol).

For R14-FP64 (native float64) and R14-L2 (float32), nodes 25k/40k/60k/best.
Reuses round12_short_rollouts fixed configs, 5 fs step, round6-com-v1
momentum schedule (linear every step, angular every 100), NVE, K=0..128
(640 fs), inference only.  Writes per-node rows/config summaries under
results/round14/_short_work (outside Git).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R
import round12_short_rollouts as R12S
import round14_eval as E14

WORK = R.OUT / "_short_work"
WORK.mkdir(parents=True, exist_ok=True)


def summarize_config(rows, failed_step, config_index, frame):
    r0 = rows[0]; rlast = rows[-1]
    rec = {
        "config_index": int(config_index), "frame": int(frame),
        "n_K_points": len(rows), "last_step": rlast["step"],
        "last_time_fs": rlast["time_fs"],
        "failed_step": int(failed_step if failed_step is not None else -1),
        "finite_all": bool(all(x["finite"] for x in rows)),
    }
    keys = ["T_K", "KE_total_eV", "KE_translation_eV", "KE_rotation_eV",
            "KE_internal_eV", "COM_speed_system_A_fs", "mol_COM_speed_RMS_A_fs",
            "OH_bond_mean_A", "OH_bond_std_A", "OH_bond_max_A",
            "HOH_angle_mean_deg", "HOH_angle_std_deg", "velocity_cos_v0_vt"]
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
    ap.add_argument("--arm", required=True, choices=R.ARM_ORDER)
    ap.add_argument("--nodes", default="25k,40k,60k,best")
    ap.add_argument("--config", type=Path, default=R.CONFIG_PATH)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = R.load_config(args.config)
    C12 = __import__("round12_common")
    C12.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    specs = {n: (p, s, d, k) for n, p, s, d, k in
             E14.node_specs(cfg, args.arm)}
    want = [x.strip() for x in args.nodes.split(",") if x.strip()]
    base_graphs = R12S.build_start_graphs()
    masses = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
    for node in want:
        if node not in specs:
            raise ValueError(f"unknown node {node} for {args.arm}")
        ckpt, step, dtype_str, kind = specs[node]
        if not Path(ckpt).exists():
            raise FileNotFoundError(ckpt)
        done_path = WORK / f"{args.arm}__{node}__short_done.json"
        if done_path.exists() and not args.force:
            print(f"[short14] skip already done {args.arm} {node}", flush=True)
            continue
        model, payload, run_cfg, alpha, beta, audit = R.load_run_checkpoint(
            ckpt, args.arm, device)
        model.eval()
        t0 = time.time()
        rows_all = []
        config_summaries = []
        for ci, (frame, g0) in enumerate(base_graphs):
            init_pos = g0.pos.numpy().astype(np.float64).copy()
            init_vel = g0.velocities.numpy().astype(np.float64).copy()
            orig_o_idx = np.arange(0, 192, 3)
            rows, failed_step = R12S.run_one(
                model, "dsrt", g0, frame, masses, init_pos, init_vel,
                orig_o_idx, "nve", device, steps=args.steps, dtype=dtype_str)
            for r in rows:
                rows_all.append(dict(
                    run_id=args.arm, arm=args.arm, variant=args.arm,
                    seed_name="seed1", seed=R.SEED, node=node,
                    checkpoint_step=step, config_index=ci, frame=frame,
                    failed_step=failed_step if failed_step is not None else -1,
                    eval_dtype=dtype_str, **r))
            cs = summarize_config(rows, failed_step, ci, frame)
            cs.update(dict(
                run_id=args.arm, arm=args.arm, variant=args.arm,
                seed_name="seed1", seed=R.SEED, node=node,
                checkpoint_step=step, alpha=alpha, beta=beta,
                optimizer_steps=int(payload.get("optimizer_steps", -1)),
                eval_dtype=dtype_str))
            config_summaries.append(cs)
            print(f"[short14] {args.arm} {node} config {ci} frame {frame} "
                  f"finite={all(r['finite'] for r in rows)} "
                  f"maxOH={cs['max_original_OH_A']:.4f} "
                  f"T={cs['final_T_K']:.1f} "
                  f"dKEint={cs['delta_final_minus_initial_KE_internal_eV']:+.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
        R.write_json(WORK / f"{args.arm}__{node}__rows.json", rows_all)
        R.write_json(WORK / f"{args.arm}__{node}__config_summaries.json", {
            "run_id": args.arm, "arm": args.arm, "variant": args.arm,
            "seed_name": "seed1", "seed": R.SEED, "node": node,
            "checkpoint_step": step, "eval_dtype": dtype_str,
            "n_configs": len(config_summaries), "rows": config_summaries,
        })
        R.write_json(done_path, {
            "run_id": args.arm, "node": node, "checkpoint_step": step,
            "eval_dtype": dtype_str, "elapsed_seconds": time.time() - t0,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        print(f"[short14] FINISHED {args.arm} {node} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
        del model, payload
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
