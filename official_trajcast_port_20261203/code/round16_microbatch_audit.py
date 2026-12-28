"""Numerical audit of Round-16A microbatch gradient accumulation.

Runs one identical seeded training step on a real 8-graph TRAIN batch for
different microbatch sizes (n_micro = 8/micro, effective batch always 8) and
compares accumulated gradients / updated weights, peak GPU memory and timing.
Uses the exact loss/backward ordering of round16_arch_train.py (fwd and
reversed graphs backpropagated separately; loss scaled by 0.5/n_micro).
No formal run directory is written; results go to results/round16/efficiency/.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
import round16_arch_train as A
from round16_dsrtv3_model import DSRTv3Config, DSRTv3Transition
from round16_trev_train import build_reversed_supervised_batch


def build_model(arm, rms_targets, p, seed):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    if arm == "16A_official_fp32":
        model, _ = A.build_official_fp32(rms_targets)
    else:
        mcfg = dict(p["dsrtv3_model"])
        mcfg["output_mode"] = "ballistic" if arm == "16A_dsrtv3_ballistic" else "direct"
        model = DSRTv3Transition(DSRTv3Config(**mcfg), rms_targets=rms_targets)
    return model


def run_one(arm, micro, p, train_graphs, rms_targets, batch_indices, device, seed):
    batch_size = int(p["batch_size"])
    stop = batch_size
    assert micro <= batch_size and batch_size % micro == 0
    n_micro = batch_size // micro
    model = build_model(arm, rms_targets, p, seed)
    model.to(device)
    params = list(model.parameters())
    opt_cfg = p["optimizer"]
    optimizer = torch.optim.AdamW(params, lr=float(opt_cfg["lr"]),
                                  betas=tuple(opt_cfg["betas"]), eps=float(opt_cfg["eps"]),
                                  weight_decay=float(opt_cfg["weight_decay"]),
                                  amsgrad=bool(opt_cfg["amsgrad"]))
    scheduler = A.make_warmup_cosine(optimizer, peak_lr=float(opt_cfg["lr"]),
                                     min_lr=float(opt_cfg["min_lr"]),
                                     warmup=int(opt_cfg["warmup_steps"]),
                                     total=int(p["total_scheduler_steps"]))
    is_official = arm == "16A_official_fp32"
    rms = rms_targets
    pw = float(p["loss"]["proposal_weight"])

    def compute_loss(b):
        if is_official:
            raw_dq = b.displacements.detach().clone()
            raw_v = b.update_velocities.detach().clone()
            out_data = model(b)
            pred_dq = out_data.target[:, :3] * rms[0]
            pred_v = out_data.target[:, 3:6] * rms[1]
            lq = ((pred_dq - raw_dq) / rms[0]).square().mean()
            lv = ((pred_v - raw_v) / rms[1]).square().mean()
            return 0.5 * (lq + lv)
        out = model(b)
        lq = ((out["displacements"] - b.displacements) / rms[0]).square().mean()
        lv = ((out["velocities"] - b.update_velocities) / rms[1]).square().mean()
        pq = ((out["proposal_displacements"] - b.displacements) / rms[0]).square().mean()
        pv = ((out["proposal_velocities"] - b.update_velocities) / rms[1]).square().mean()
        return 0.5 * (lq + lv) + pw * 0.5 * (pq + pv)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scale = 1.0 / float(n_micro)
    loss_val = 0.0
    t0 = time.time()
    idxs = batch_indices
    for mi in range(n_micro):
        sub = idxs[mi * micro:(mi + 1) * micro]
        batch = Batch.from_data_list([train_graphs[i] for i in sub]).to(device)
        rev_batch = build_reversed_supervised_batch(batch, 6.0)
        loss_fwd = compute_loss(batch)
        (0.5 * scale * loss_fwd).backward()
        del batch
        loss_rev = compute_loss(rev_batch)
        (0.5 * scale * loss_rev).backward()
        loss_val += 0.5 * (float(loss_fwd.detach()) + float(loss_rev.detach())) * scale
        del rev_batch
    grads_before_clip = [(q.grad.detach().cpu().clone() if q.grad is not None
                          else torch.zeros_like(q).cpu()) for q in params]
    gn = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip"])))
    optimizer.step()
    scheduler.step()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        torch.cuda.empty_cache()
    else:
        peak = None
    elapsed = time.time() - t0
    return {"micro_batch_size": micro, "n_micro": n_micro, "effective_batch_size": micro * n_micro,
            "loss_val": float(loss_val), "grad_norm_preclip": gn,
            "peak_cuda_mem_bytes": peak, "step_elapsed_s": elapsed,
            "state": state, "grads": grads_before_clip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="16A_dsrtv3_direct")
    ap.add_argument("--micro-sizes", default="8,4,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = R.load_config(); p = cfg["workstream_16a_architecture"]
    seed = int(p["seed"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_graphs = R.load_graphs("train")
    sq = float(torch.cat([g.displacements for g in train_graphs]).square().mean().sqrt())
    sv = float(torch.cat([g.update_velocities for g in train_graphs]).square().mean().sqrt())
    rms = (sq, sv)
    order_gen = torch.Generator().manual_seed(seed)
    perm = R.epoch_permutation(len(train_graphs), order_gen)
    idxs = perm[:8]
    runs = []
    try:
        for m in [int(x) for x in args.micro_sizes.split(",")]:
            print(json.dumps({"event": "micro_run_start", "arm": args.arm, "micro": m}), flush=True)
            try:
                r = run_one(args.arm, m, p, train_graphs, rms, idxs, device, seed)
                runs.append(r)
                print(json.dumps({"event": "micro_run_done", "micro": m,
                                  "loss": r["loss_val"], "grad_norm": r["grad_norm_preclip"],
                                  "peak_gb": (r["peak_cuda_mem_bytes"] / 2**30 if r["peak_cuda_mem_bytes"] else None),
                                  "step_s": r["step_elapsed_s"]}), flush=True)
            except RuntimeError as exc:
                print(json.dumps({"event": "micro_run_failed", "micro": m, "error": str(exc)[:300]}), flush=True)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ref = runs[0] if runs else None
    refs = {}
    for r in runs[1:]:
        if ref is None:
            break
        valid_g = [(a, b) for a, b in zip(ref["grads"], r["grads"]) if a.numel() > 0]
        gmax = max(float((a - b).abs().max()) for a, b in valid_g)
        grel = max(float((a - b).norm() / max(float(b.norm()), 1e-30)) for a, b in valid_g)
        valid_w = [k for k in ref["state"] if torch.is_floating_point(ref["state"][k])
                   and ref["state"][k].numel() > 0]
        wmax = max(float((ref["state"][k].float() - r["state"][k].float()).abs().max())
                   for k in valid_w)
        wrel = max(float((ref["state"][k].float() - r["state"][k].float()).norm() /
                         max(float(r["state"][k].float().norm()), 1e-30))
                   for k in valid_w)
        refs[f"micro{r['micro_batch_size']}_vs_micro{ref['micro_batch_size']}"] = {
            "grad_max_abs_diff": gmax, "grad_max_rel_diff": grel,
            "weight_max_abs_diff": wmax, "weight_max_rel_diff": wrel,
        }
    out = {
        "arm": args.arm, "seed": seed, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_indices": [int(x) for x in idxs],
        "rms_targets": list(rms),
        "comparisons": refs,
        "runs": [{k: v for k, v in r.items() if k not in ("state", "grads")} for r in runs],
        "note": "One optimizer step after exact accumulation; all micro sizes use N=8 effective batch and identical initial weights.",
    }
    outp = args.out or (R.OUT / "efficiency" / f"microbatch_audit_{args.arm}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps({"event": "microbatch_audit_done", "out": str(outp),
                      "comparisons": refs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
