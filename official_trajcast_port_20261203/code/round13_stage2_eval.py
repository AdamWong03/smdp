"""Round-13 Stage-2 fixed-node unified evaluation for one line (P0/P3 x seed).

Nodes: 40k, 60k, 80k, 100k, stage2_best.
Reuses Round-13/12 evaluation definitions by importing round13_eval helpers
(read-only) with work paths redirected to results/round13_stage2/_work/eval.
Never writes to results/round13 Stage-1 directories.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13
import round13_eval as E

S2 = R13.ROOT / "results/round13_stage2"
WORK = S2 / "_work/eval"
WORK.mkdir(parents=True, exist_ok=True)
E.WORK = WORK  # redirect per-frame gz writes to Stage-2 work directory

NODE_SPECS = {
    "40k": ("checkpoints/step_040000.pt", 40000),
    "60k": ("checkpoints/step_060000.pt", 60000),
    "80k": ("checkpoints/step_080000.pt", 80000),
    "100k": ("checkpoints/step_100000.pt", 100000),
    "best": ("stage2_best.pt", None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"])
    ap.add_argument("--nodes", default="40k,60k,80k,100k,best")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    E.C12.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = R13.ROOT / f"runs/round13_stage2_{args.line}"
    meta = R13.read_json(run_dir / "metadata.json")
    best_meta = R13.read_json(run_dir / "best_meta.json")
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    done_path = WORK / f"{args.line}__eval_done.json"
    if done_path.exists() and set(nodes).issubset(set(R13.read_json(done_path).get("done_nodes", []))):
        print(f"[s2eval] skip already done {args.line}", flush=True)
        return
    t0 = time.time()
    prev_done = set(R13.read_json(done_path).get("done_nodes", [])) if done_path.exists() else set()
    prev_summary_paths = dict(R13.read_json(done_path).get("summary_paths", {})) if done_path.exists() else {}
    val_graphs = E.cast_f32_graphs("val")
    test_graphs = E.cast_f32_graphs("test")
    summary_paths = dict(prev_summary_paths)
    for node in nodes:
        if node in prev_done:
            print(f"[s2eval] skip already done node {args.line} {node}", flush=True)
            continue
        rel, fixed_step = NODE_SPECS[node]
        ckpt = run_dir / rel
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        step = int(best_meta["best_step"]) if node == "best" else int(fixed_step)
        model, payload, cfg, alpha, beta = E.load_run_model(ckpt, device)
        run_meta = {
            "run_id": args.line, "variant": meta["variant"],
            "seed_name": meta["seed_name"], "seed": meta["seed"],
            "alpha": alpha, "beta": beta,
            "checkpoint_path": str(ckpt), "checkpoint_step": step,
        }
        for split, graphs in (("val", val_graphs), ("test", test_graphs)):
            out_json = WORK / f"{args.line}__{node}__{split}_summary.json"
            print(f"[s2eval] {args.line} {node} {split} start step={step}", flush=True)
            sm = E.evaluate_split(model, cfg, run_meta, node, split, graphs,
                                  args.batch_size, device)
            R13.write_json(out_json, sm)
            summary_paths[f"{node}_{split}"] = str(out_json.relative_to(R13.ROOT))
            print(f"[s2eval] {args.line} {node} {split} done pos={sm['position_RMSE_A']:.6e} "
                  f"vel={sm['velocity_RMSE_A_fs']:.6e} H/O pos={sm['H_position_RMSE_A']:.6e}/"
                  f"{sm['O_position_RMSE_A']:.6e} sec={sm['eval_seconds']:.1f}", flush=True)
        print(f"[s2eval] {args.line} {node} collective start", flush=True)
        cm = E.evaluate_collective(model, val_graphs, args.batch_size, device)
        cm.update({"run_id": args.line, "variant": meta["variant"],
                   "seed_name": meta["seed_name"], "seed": meta["seed"],
                   "node": node, "checkpoint_step": step,
                   "checkpoint_path": str(ckpt), "label": node})
        R13.write_json(WORK / f"{args.line}__{node}__collective.json", cm)
        print(f"[s2eval] {args.line} {node} collective done relS="
              f"{cm['collective_scalar_relative_residual_RMS']:.6e}", flush=True)
        del model, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    prev = R13.read_json(done_path) if done_path.exists() else {"done_nodes": [], "summary_paths": {}}
    done_nodes = sorted(set(prev.get("done_nodes", [])) | set(nodes))
    R13.write_json(done_path, {
        "line": args.line, "done_nodes": done_nodes, "summary_paths": summary_paths,
        "elapsed_seconds": time.time() - t0,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print(f"[s2eval] DONE {args.line} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
