"""Round-14 zero-training preflight gate.

Must pass before any GPU training step is launched.  Writes
results/round14/preflight_audit.json (exit code 1 on failure).

Checks:
  1. R14-FP64 exact P0 architecture (2,365,642 parameters) and all floating
     parameters/buffers native float64.
  2. R14-L2 parameter budget 2.13M-2.60M, exact preservation of all non-block
     DSRT modules/parameter names, e3nn 0e+1o+2e (lmax=2) block presence,
     strict SO(3) equivariance <1e-4 relative (block + full model, FP32).
  3. Sampling-order alignment with P0_seed1 first training batch for both
     FP64 and FP32 loaders and global batch-8 rank slicing (single/DDP).
  4. COM/momentum consistency for proposal and final endpoints: absolute
     mass-weighted residual <1e-5 A (position) and <1e-5 A/fs (velocity).
  5. Native end-to-end dtype propagation (inputs/outputs/grads/optimizer).
  6. 10-step dry-run per arm: finite loss/gradients + per-step timing/memory.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R

import train_relational as TR
from e3nn import o3
from e3nn.o3 import matrix_to_angles
from relational_transition import RelationalTransition
from round13_model import BaselineRelationalTransition
from round14_model import L2EquivariantRelationalBlock, L2RelationalTransition


def mass_mean_per_atom(x, masses, batch):
    ng = int(batch.max()) + 1
    acc = torch.promote_types(x.dtype, masses.dtype)
    w = masses.to(acc)
    total = torch.zeros(ng, device=x.device, dtype=acc).index_add(0, batch, w)
    sums = torch.zeros(ng, 3, device=x.device, dtype=acc).index_add(
        0, batch, w[:, None] * x.to(acc))
    return (sums / total[:, None])[batch].to(x.dtype)


def rel_frob(delta, ref):
    return float((delta.norm() / ref.norm().clamp_min(1e-30)).item())


def random_so3(device, dtype):
    a = torch.randn(3, 3, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.det(q))
    return q.to(device=device, dtype=dtype)


def wigner_d2(q, device, dtype):
    alpha, beta, gamma = matrix_to_angles(q.to(torch.float64).cpu())
    return o3.wigner_D(2, alpha, beta, gamma).to(device=device, dtype=dtype)


def epoch_permutation(n, generator):
    """Reproduce torch DataLoader generator consumption (base_seed + randperm)."""
    _ = torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.randperm(n, generator=generator).tolist()


def batch_from_indices(graphs, indices):
    return Batch.from_data_list([graphs[i] for i in indices])


def dtype_dict(batch):
    return {k: str(v.dtype) for k, v in batch.to_dict().items() if torch.is_tensor(v)}


def check_tensor_dtypes(obj, expected, prefix="", out=None):
    out = {} if out is None else out
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            out[prefix] = str(obj.dtype)
            if str(obj.dtype) != str(expected):
                raise TypeError(f"{prefix}: expected {expected}, got {obj.dtype}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_tensor_dtypes(v, expected, f"{prefix}.{k}" if prefix else k, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_tensor_dtypes(v, expected, f"{prefix}[{i}]", out)
    return out


def dry_run_arm(arm, cfg, graphs, device, steps, audit, errors):
    expected_dtype = torch.float64 if arm == "R14-FP64" else torch.float32
    torch.manual_seed(R.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(R.SEED)
    model = R.build_model(
        arm, cfg, cfg["normalization"]["rms_targets"], alpha=1.0, beta=1.0)
    model = model.to(device)
    params = list(model.parameters())
    if any(p.dtype != expected_dtype for p in params):
        raise TypeError(f"{arm}: parameter dtype mismatch before dry run")
    optimizer = torch.optim.AdamW(
        params, lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["optimizer"]["weight_decay"]),
        amsgrad=bool(cfg["training"]["optimizer"]["amsgrad"]))
    lr = float(cfg["training"]["learning_rate"])
    sched_cfg = cfg["training"]["scheduler"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: R.scheduler_multiplier(step, sched_cfg, lr))
    mw = cfg["normalization"]["mass_weighted_rms_targets"]

    generator = torch.Generator().manual_seed(R.SEED)
    perm = epoch_permutation(len(graphs), generator)
    rows = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer_steps = 0
    nonfinite_count = 0
    for step_i in range(steps):
        indices = perm[step_i * R.BATCH_SIZE:(step_i + 1) * R.BATCH_SIZE]
        batch = batch_from_indices(graphs, indices).to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss, pieces = TR.mass_weighted_objective(
            model, out, batch, (float(mw[0]), float(mw[1])), R.PROPOSAL_WEIGHT)
        loss.backward()
        raw = torch.nn.utils.clip_grad_norm_(
            params, R.GRAD_CLIP, error_if_nonfinite=False)
        raw_value = float(raw.detach().item())
        grads_ok = True
        grad_dtypes = set()
        for p in params:
            if p.grad is None:
                grads_ok = False
                continue
            grad_dtypes.add(str(p.grad.dtype))
            if not bool(torch.isfinite(p.grad).all()):
                grads_ok = False
            if p.grad.dtype != expected_dtype:
                grads_ok = False
        if not bool(torch.isfinite(loss)) or not grads_ok or not torch.isfinite(raw):
            nonfinite_count += 1
            raise RuntimeError(f"{arm} dry-run nonfinite at step {step_i}")
        if step_i == 0:
            if str(loss.dtype) != str(expected_dtype):
                raise TypeError(f"{arm} loss dtype {loss.dtype} != {expected_dtype}")
            if grad_dtypes != {str(expected_dtype)}:
                raise TypeError(f"{arm} grad dtypes {grad_dtypes} != {expected_dtype}")
        optimizer.step()
        R.cast_optimizer_step_dtype(optimizer, expected_dtype)
        scheduler.step()
        optimizer_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        rows.append({
            "step": step_i,
            "loss": float(loss.detach().item()),
            "raw_grad_norm": raw_value,
            "step_seconds": elapsed,
        })
    # optimizer state dtype audit after at least one step
    state_dtypes = set()
    for st in optimizer.state.values():
        for v in st.values():
            if torch.is_tensor(v) and v.is_floating_point():
                state_dtypes.add(str(v.dtype))
                if v.dtype != expected_dtype or not bool(torch.isfinite(v).all()):
                    raise TypeError(f"{arm}: optimizer state dtype/nonfinite {v.dtype}")
    if state_dtypes != {str(expected_dtype)}:
        raise TypeError(f"{arm}: optimizer state dtypes {state_dtypes}")
    if optimizer_steps != steps:
        raise RuntimeError(f"{arm}: optimizer steps {optimizer_steps} != {steps}")
    times = [r["step_seconds"] for r in rows]
    times_sorted = sorted(times)
    peak_alloc = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else None
    peak_res = (torch.cuda.max_memory_reserved() / 1e6) if device.type == "cuda" else None
    result = {
        "steps": steps,
        "optimizer_steps": optimizer_steps,
        "nonfinite_count": nonfinite_count,
        "losses_finite": all(torch.isfinite(torch.tensor(r["loss"])) for r in rows),
        "grads_finite": True,
        "loss_dtype": str(expected_dtype),
        "grad_dtype": str(expected_dtype),
        "optimizer_state_dtypes": sorted(state_dtypes),
        "rows": rows,
        "step_seconds_median": float(times_sorted[len(times_sorted) // 2]),
        "step_seconds_mean": float(sum(times) / len(times)),
        "step_seconds_min": float(min(times)),
        "step_seconds_max": float(max(times)),
        "peak_allocated_MB": peak_alloc,
        "peak_reserved_MB": peak_res,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_memory_MB": (torch.cuda.get_device_properties(device).total_memory / 1e6) if device.type == "cuda" else None,
        "pass": bool(nonfinite_count == 0 and len(rows) == steps),
    }
    del model, optimizer, scheduler, batch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    audit[arm]["dry_run"] = result
    if not result["pass"]:
        errors.append(f"{arm}: dry run failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=R.CONFIG_PATH)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", type=Path, default=R.OUT / "preflight_audit.json")
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    audit = {
        "round": 14,
        "kind": "zero_training_preflight_gate",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_path": str(args.config),
        "config_sha256": R.sha256_file(args.config),
        "device": str(device),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_free_memory_MB_start": (torch.cuda.mem_get_info()[0] / 1e6) if device.type == "cuda" else None,
        "arms": {arm: {} for arm in R.ARM_ORDER},
        "checks": {},
        "errors": [],
    }
    errors = audit["errors"]
    checks = audit["checks"]

    # Protected read-only control artifacts hashed before and after.
    protected_paths = [
        R.ROOT / v for v in cfg["control"]["paths"].values()
    ] + [
        R.ROOT / "runs/round13_P0_seed1/metadata.json",
        R.ROOT / "runs/round13_P0_seed1/config.json",
        R.ROOT / "runs/round13_P0_seed1/stage1_complete.json",
        R.ROOT / "runs/round13_stage2_P0_seed1/stage2_complete.json",
        R.ROOT / "runs/round13_stage2_P0_seed1/metadata.json",
    ]
    protected_before = {str(p): R.sha256_file(p) for p in protected_paths}
    audit["protected_control_hashes_before"] = protected_before

    # ------------------------------------------------------------------
    # 1. Architecture / parameter / dtype checks
    # ------------------------------------------------------------------
    torch.manual_seed(R.SEED)
    fp64_model = R.build_model(
        "R14-FP64", cfg, cfg["normalization"]["rms_targets"])
    torch.manual_seed(R.SEED)
    l2_model = R.build_model(
        "R14-L2", cfg, cfg["normalization"]["rms_targets"])
    p0_payload = torch.load(
        str(R.ROOT / cfg["control"]["paths"]["25k"]), map_location="cpu",
        weights_only=False)
    p0_state = p0_payload["model"]
    p0_shapes = {k: tuple(v.shape) for k, v in p0_state.items() if torch.is_tensor(v)}

    fp64_audit = R.model_dtype_audit(fp64_model)
    fp64_shapes = {k: tuple(v.shape) for k, v in fp64_model.state_dict().items() if torch.is_tensor(v)}
    fp64 = {
        "parameters": R.count_parameters(fp64_model),
        "expected_parameters_exact_P0": 2365642,
        "parameter_count_pass": R.count_parameters(fp64_model) == 2365642,
        "dtype_audit": fp64_audit,
        "all_floating_float64": set(fp64_audit["parameter_dtypes"] + fp64_audit["buffer_dtypes"]) == {"torch.float64"},
        "state_keys_shapes_identical_to_P0_seed1": fp64_shapes == p0_shapes,
        "alpha": float(fp64_model.alpha),
        "beta": float(fp64_model.beta),
        "class": type(fp64_model).__name__,
    }
    if not fp64["parameter_count_pass"]:
        errors.append("R14-FP64 parameter count differs from 2,365,642")
    if not fp64["all_floating_float64"]:
        errors.append("R14-FP64 has non-float64 floating parameters/buffers")
    if not fp64["state_keys_shapes_identical_to_P0_seed1"]:
        errors.append("R14-FP64 state keys/shapes differ from P0_seed1 control")
    audit["arms"]["R14-FP64"]["architecture"] = fp64

    l2_audit = R.model_dtype_audit(l2_model)
    l2_count = R.count_parameters(l2_model)
    l2_nonblock_params = {
        k: tuple(v.shape) for k, v in l2_model.named_parameters()
        if not (k.startswith("proposal_blocks.") or k.startswith("refinement_blocks."))
    }
    p0_control_model = BaselineRelationalTransition(
        cfg["model_p0"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
        alpha=1.0, beta=1.0)
    p0_nonblock_params = {
        k: tuple(v.shape) for k, v in p0_control_model.named_parameters()
        if not (k.startswith("proposal_blocks.") or k.startswith("refinement_blocks."))
    }
    blocks = list(l2_model.proposal_blocks) + list(l2_model.refinement_blocks)
    l2 = {
        "parameters": l2_count,
        "parameter_budget_min": 2130000,
        "parameter_budget_max": 2600000,
        "parameter_count_in_budget": 2130000 <= l2_count <= 2600000,
        "parameter_count_near_2p35M": abs(l2_count - 2350000) < 30000,
        "dtype_audit": l2_audit,
        "all_floating_float32": set(l2_audit["parameter_dtypes"] + l2_audit["buffer_dtypes"]) == {"torch.float32"},
        "all_blocks_L2EquivariantRelationalBlock": all(
            isinstance(b, L2EquivariantRelationalBlock) for b in blocks),
        "n_blocks": len(blocks),
        "l2_lmax": int(cfg["model_l2"]["l2_lmax"]),
        "l2_irreps": cfg["model_l2"]["l2_irreps"],
        "block_example_irreps": {
            "node": str(blocks[0].node_irreps),
            "message": str(blocks[0].msg_irreps),
            "coupling": str(blocks[0].cpl_irreps),
            "geometry": str(blocks[0].geo_irreps),
            "tensor_product_instructions": len(blocks[0].product.instructions),
        },
        "nonblock_parameters_identical_to_P0": l2_nonblock_params == p0_nonblock_params,
        "n_nonblock_parameters": len(l2_nonblock_params),
        "forward_inherited_from_BaselineRelationalTransition": (
            L2RelationalTransition.forward is BaselineRelationalTransition.forward),
        "alpha": float(l2_model.alpha),
        "beta": float(l2_model.beta),
        "class": type(l2_model).__name__,
        "mro": [c.__name__ for c in L2RelationalTransition.__mro__],
    }
    if not l2["parameter_count_in_budget"]:
        errors.append(f"R14-L2 parameters {l2_count} outside [2.13M,2.60M]")
    if not l2["all_floating_float32"]:
        errors.append("R14-L2 has non-float32 floating parameters/buffers")
    if not l2["all_blocks_L2EquivariantRelationalBlock"]:
        errors.append("R14-L2 blocks not all L2EquivariantRelationalBlock")
    if not l2["nonblock_parameters_identical_to_P0"]:
        errors.append("R14-L2 non-block parameters differ from P0")
    if not l2["forward_inherited_from_BaselineRelationalTransition"]:
        errors.append("R14-L2 forward not inherited from BaselineRelationalTransition")
    audit["arms"]["R14-L2"]["architecture"] = l2

    # normalization equality with P0_seed1 control config
    p0_cfg = R.read_json(R.ROOT / "runs/round13_P0_seed1/config.json")
    norm_match = (
        [float(x) for x in p0_cfg["normalization"]["rms_targets"]]
        == [float(x) for x in cfg["normalization"]["rms_targets"]]
        and [float(x) for x in p0_cfg["normalization"]["mass_weighted_rms_targets"]]
        == [float(x) for x in cfg["normalization"]["mass_weighted_rms_targets"]]
    )
    checks["normalization_identical_to_P0_seed1"] = bool(norm_match)
    if not norm_match:
        errors.append("normalization constants differ from P0_seed1")

    # ------------------------------------------------------------------
    # 2. R14-FP64 data path, sampling alignment, forward/com/dry-run
    # ------------------------------------------------------------------
    t_load = time.time()
    train64 = R.load_graphs(R.CACHE, "train", torch.float64, cfg)
    audit["arms"]["R14-FP64"]["train_load_seconds"] = time.time() - t_load
    dtype_summary64 = R.graph_dtype_summary(train64)
    fp64["graph_dtype_summary"] = dtype_summary64
    fp64["train_graphs_preserved_float64"] = all(
        "float32" not in dtypes for dtypes in dtype_summary64.values()
    ) and all(
        dtype_summary64[k] == ["torch.float64"]
        for k in ("pos", "velocities", "displacements", "update_velocities",
                  "shifts", "cell", "atomic_masses", "timestep")
    )
    if not fp64["train_graphs_preserved_float64"]:
        errors.append("R14-FP64 train graph tensors not preserved as float64")

    expected_first_batch_sha = R.read_json(
        R.ROOT / "runs/round13_P0_seed1/metadata.json")["first_batch_sha256"]
    gen = torch.Generator().manual_seed(R.SEED)
    perm = epoch_permutation(len(train64), gen)
    first8 = perm[:R.BATCH_SIZE]
    b64 = batch_from_indices(train64, first8)
    raw_sig64 = R.batch_signature(b64)
    cast_sig64 = R.batch_signature(b64, cast_floating_to=torch.float32)
    fp64_input_dtypes = dtype_dict(b64)
    fp64["first_batch"] = {
        "indices": first8,
        "raw_signature": raw_sig64,
        "cast_to_float32_signature": cast_sig64,
        "expected_P0_seed1_first_batch_signature": expected_first_batch_sha,
        "sampling_order_matches_P0_seed1": cast_sig64 == expected_first_batch_sha,
        "all_floating_inputs_float64": all(
            d == "torch.float64" for k, d in fp64_input_dtypes.items()
            if d not in ("torch.int64", "torch.bool")),
        "input_dtypes": fp64_input_dtypes,
    }
    # DDP global batch-8 rank slice alignment (contiguous splits)
    ddp_checks = {}
    for ws, sizes in ((4, [2, 2, 2, 2]), (3, [3, 3, 2]), (2, [4, 4]), (1, [8])):
        offset = 0
        assembled = []
        for rank, bs in enumerate(sizes):
            assembled.extend(perm[:R.BATCH_SIZE][offset:offset + bs])
            offset += bs
        b = batch_from_indices(train64, assembled)
        sig = R.batch_signature(b, cast_floating_to=torch.float32)
        ddp_checks[f"world_size_{ws}_batch_sizes_{sizes}"] = {
            "assembled_indices": assembled,
            "signature_cast_fp32": sig,
            "matches_P0_seed1": sig == expected_first_batch_sha,
        }
    fp64["ddp_batch_order_checks"] = ddp_checks
    for k, v in ddp_checks.items():
        if not v["matches_P0_seed1"]:
            errors.append(f"sampling order mismatch {k}")

    # FP64 validation forward, dtype audit and COM/momentum consistency
    val64 = R.load_graphs(R.CACHE, "val", torch.float64, cfg)
    fp64_model = fp64_model.to(device).eval()
    bval64 = batch_from_indices(val64, list(range(8))).to(device)
    with torch.no_grad():
        out64 = fp64_model(bval64)
    fp64["forward_dtype_audit"] = check_tensor_dtypes(
        {k: out64[k] for k in ("displacements", "velocities", "positions",
                               "proposal_displacements", "proposal_velocities",
                               "target")},
        torch.float64, "out")
    fp64["forward_input_dtypes_device"] = dtype_dict(bval64)
    masses = bval64.atomic_masses.reshape(-1)
    batch_idx = bval64.batch
    vel = bval64.velocities
    h = float(cfg["model_p0"]["horizon_fs"])
    com64 = {
        "proposal_position_center_residual_max_A": float(mass_mean_per_atom(
            out64["proposal_displacements"] - h * vel, masses, batch_idx).abs().max()),
        "final_position_center_residual_max_A": float(mass_mean_per_atom(
            out64["displacements"] - h * vel, masses, batch_idx).abs().max()),
        "proposal_velocity_center_residual_max_A_fs": float(mass_mean_per_atom(
            out64["proposal_velocities"] - vel, masses, batch_idx).abs().max()),
        "final_velocity_center_residual_max_A_fs": float(mass_mean_per_atom(
            out64["velocities"] - vel, masses, batch_idx).abs().max()),
    }
    com64["pass"] = bool(
        com64["proposal_position_center_residual_max_A"] < 1e-5
        and com64["final_position_center_residual_max_A"] < 1e-5
        and com64["proposal_velocity_center_residual_max_A_fs"] < 1e-5
        and com64["final_velocity_center_residual_max_A_fs"] < 1e-5)
    if not com64["pass"]:
        errors.append("R14-FP64 COM/momentum consistency failed")
    audit["arms"]["R14-FP64"]["com_momentum"] = com64

    dry_run_arm("R14-FP64", cfg, train64, device, args.steps, audit["arms"],
                errors)
    del val64, bval64, out64, fp64_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. R14-L2 data path, sampling alignment, equivariance, COM, dry-run
    # ------------------------------------------------------------------
    t_load = time.time()
    train32 = R.load_graphs(R.CACHE, "train", torch.float32, cfg)
    audit["arms"]["R14-L2"]["train_load_seconds"] = time.time() - t_load
    dtype_summary32 = R.graph_dtype_summary(train32)
    l2["graph_dtype_summary"] = dtype_summary32
    l2["train_graphs_float32"] = all(
        dtype_summary32[k] == ["torch.float32"]
        for k in ("pos", "velocities", "displacements", "update_velocities",
                  "shifts", "cell", "atomic_masses", "timestep")
    )
    if not l2["train_graphs_float32"]:
        errors.append("R14-L2 train graph tensors not float32")
    gen32 = torch.Generator().manual_seed(R.SEED)
    perm32 = epoch_permutation(len(train32), gen32)
    first8_32 = perm32[:R.BATCH_SIZE]
    b32 = batch_from_indices(train32, first8_32)
    sig32 = R.batch_signature(b32)
    l2["first_batch"] = {
        "indices": first8_32,
        "signature": sig32,
        "expected_P0_seed1_first_batch_signature": expected_first_batch_sha,
        "sampling_order_matches_P0_seed1": sig32 == expected_first_batch_sha,
        "all_floating_inputs_float32": all(
            d in ("torch.float32", "torch.int64", "torch.bool")
            for d in dtype_dict(b32).values()),
        "input_dtypes": dtype_dict(b32),
    }
    if sig32 != expected_first_batch_sha:
        errors.append("R14-L2 sampling order mismatch with P0_seed1")

    # strict SO(3) equivariance: block-level and full-model-level (FP32)
    l2_model = l2_model.to(device).eval()
    torch.manual_seed(20261204)
    N, E, g = 12, 48, 4
    s = torch.randn(N, 192, device=device, dtype=torch.float32)
    v = torch.randn(N, 48, 3, device=device, dtype=torch.float32)
    t = torch.randn(N, cfg["model_l2"]["l2_channels"], 5, device=device, dtype=torch.float32)
    e = torch.randn(E, 96, device=device, dtype=torch.float32)
    src = torch.randint(0, N, (E,), device=device)
    dst = torch.randint(0, N, (E,), device=device)
    inv = torch.randn(E, 37, device=device, dtype=torch.float32)
    d = torch.randn(E, 4, 3, device=device, dtype=torch.float32)
    n = d[:, :2] / d[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u = d[:, 2:] * 0.5
    directions = torch.cat([n, u], 1)  # relation order [n0, n1, u0, u1]
    weight = torch.rand(E, device=device, dtype=torch.float32) + 0.1
    edges = (src, dst)
    relation = (inv, directions, weight)
    block = l2_model.proposal_blocks[0]
    with torch.no_grad():
        s0b, v0b, e0b, t0b = block(s, v, e, edges, relation, t)
    block_errors = []
    for _ in range(3):
        q = random_so3(device, torch.float32)
        d2 = wigner_d2(q, device, torch.float32)
        with torch.no_grad():
            s1b, v1b, e1b, t1b = block(
                s, v @ q.T, e, edges, (inv, directions @ q.T, weight), t @ d2.T)
        block_errors.append({
            "s_rel": rel_frob(s1b - s0b, s0b),
            "v_rel": rel_frob(v1b - v0b @ q.T, v0b @ q.T),
            "e_rel": rel_frob(e1b - e0b, e0b),
            "t_rel": rel_frob(t1b - t0b @ d2.T, t0b @ d2.T),
        })
    block_max = max(max(r.values()) for r in block_errors)

    # full-model equivariance on real periodic VAL frames (collective enabled)
    bval32 = batch_from_indices(
        [graph.clone() for graph in R.load_graphs(
            R.CACHE, "val", torch.float32, cfg)[:8]],
        list(range(8))).to(device)
    with torch.no_grad():
        out0 = l2_model(bval32)
    model_errors = []
    for _ in range(2):
        q = random_so3(device, torch.float32)
        brot = bval32.clone()
        brot.pos = bval32.pos @ q.T
        brot.velocities = bval32.velocities @ q.T
        brot.shifts = bval32.shifts @ q.T
        brot.cell = bval32.cell @ q.T
        with torch.no_grad():
            out1 = l2_model(brot)
        model_errors.append({
            "displacements_rel": rel_frob(
                out1["displacements"] - out0["displacements"] @ q.T,
                out0["displacements"] @ q.T),
            "velocities_rel": rel_frob(
                out1["velocities"] - out0["velocities"] @ q.T,
                out0["velocities"] @ q.T),
        })
    model_max = max(max(r.values()) for r in model_errors)
    eq = {
        "block_rotations": block_errors,
        "block_max_relative_error": block_max,
        "model_rotations": model_errors,
        "model_max_relative_error": model_max,
        "threshold": 1e-4,
        "block_pass": block_max < 1e-4,
        "model_pass": model_max < 1e-4,
        "pass": bool(block_max < 1e-4 and model_max < 1e-4),
    }
    if not eq["pass"]:
        errors.append("R14-L2 SO(3) equivariance failed")
    audit["arms"]["R14-L2"]["so3_equivariance"] = eq

    # COM/momentum consistency L2 (real VAL batch)
    with torch.no_grad():
        out32 = l2_model(bval32)
    l2["forward_dtype_audit"] = check_tensor_dtypes(
        {k: out32[k] for k in ("displacements", "velocities", "positions",
                               "proposal_displacements", "proposal_velocities",
                               "target")},
        torch.float32, "out")
    masses32 = bval32.atomic_masses.reshape(-1)
    batch32 = bval32.batch
    vel32 = bval32.velocities
    com32 = {
        "proposal_position_center_residual_max_A": float(mass_mean_per_atom(
            out32["proposal_displacements"] - h * vel32, masses32, batch32).abs().max()),
        "final_position_center_residual_max_A": float(mass_mean_per_atom(
            out32["displacements"] - h * vel32, masses32, batch32).abs().max()),
        "proposal_velocity_center_residual_max_A_fs": float(mass_mean_per_atom(
            out32["proposal_velocities"] - vel32, masses32, batch32).abs().max()),
        "final_velocity_center_residual_max_A_fs": float(mass_mean_per_atom(
            out32["velocities"] - vel32, masses32, batch32).abs().max()),
    }
    com32["pass"] = bool(
        com32["proposal_position_center_residual_max_A"] < 1e-5
        and com32["final_position_center_residual_max_A"] < 1e-5
        and com32["proposal_velocity_center_residual_max_A_fs"] < 1e-5
        and com32["final_velocity_center_residual_max_A_fs"] < 1e-5)
    if not com32["pass"]:
        errors.append("R14-L2 COM/momentum consistency failed")
    audit["arms"]["R14-L2"]["com_momentum"] = com32

    dry_run_arm("R14-L2", cfg, train32, device, args.steps, audit["arms"], errors)
    del l2_model, train32, bval32, out32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # protected control unchanged
    protected_after = {str(p): R.sha256_file(p) for p in protected_paths}
    audit["protected_control_hashes_after"] = protected_after
    checks["protected_control_unchanged"] = protected_before == protected_after
    if protected_before != protected_after:
        errors.append("protected Round-13 control artifacts were modified")

    # Summary checks
    checks.update({
        "fp64_parameters_exact_P0": fp64["parameter_count_pass"],
        "fp64_all_native_float64": fp64["all_floating_float64"],
        "fp64_sampling_aligned": fp64["first_batch"]["sampling_order_matches_P0_seed1"],
        "fp64_inputs_float64": fp64["first_batch"]["all_floating_inputs_float64"],
        "fp64_com_momentum": com64["pass"],
        "fp64_dry_run": audit["arms"]["R14-FP64"]["dry_run"]["pass"],
        "l2_parameter_budget": l2["parameter_count_in_budget"],
        "l2_all_native_float32": l2["all_floating_float32"],
        "l2_blocks_equivariant_e3nn": l2["all_blocks_L2EquivariantRelationalBlock"],
        "l2_sampling_aligned": l2["first_batch"]["sampling_order_matches_P0_seed1"],
        "l2_so3_equivariance": eq["pass"],
        "l2_com_momentum": com32["pass"],
        "l2_dry_run": audit["arms"]["R14-L2"]["dry_run"]["pass"],
    })
    audit["pass"] = bool(len(errors) == 0 and all(checks.values()))
    audit["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    audit["elapsed_seconds"] = time.time() - time.mktime(time.strptime(
        audit["started_at"], "%Y-%m-%dT%H:%M:%S%z"))
    R.write_json(args.out, audit)
    print(json.dumps({
        "event": "preflight_complete", "pass": audit["pass"],
        "errors": errors, "checks": checks,
        "fp64_params": fp64["parameters"], "l2_params": l2_count,
        "l2_equiv_block_max": block_max, "l2_equiv_model_max": model_max,
        "fp64_com": com64, "l2_com": com32,
        "fp64_step_median_s": audit["arms"]["R14-FP64"]["dry_run"]["step_seconds_median"],
        "l2_step_median_s": audit["arms"]["R14-L2"]["dry_run"]["step_seconds_median"],
        "fp64_peak_MB": audit["arms"]["R14-FP64"]["dry_run"]["peak_allocated_MB"],
        "l2_peak_MB": audit["arms"]["R14-L2"]["dry_run"]["peak_allocated_MB"],
        "out": str(args.out),
    }, indent=2), flush=True)
    if not audit["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
