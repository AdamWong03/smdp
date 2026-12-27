"""Round-15 P1 fixed-budget training (3 seeds x T0/T1/T2 x 5000 updates).

Formal protocol (configs/round15.json):
  * initialize each arm from that seed's frozen Round-11 B best.pt;
  * exact original B config/model/normalization and all parameters;
  * same deterministic TRAIN order per seed across T0/T1/T2, batch 8, FP32,
    no TF32/AMP, fresh AdamW(lr=1e-5, wd=0, amsgrad=True), no scheduler;
  * original mass_weighted endpoint loss + proposal_weight=0.02;
  * T0: endpoint loss only; T1: every 5th update adds six-stat split-half loss
    with real TRAIN starts + one-step model endpoint; T2: same statistic from
    8 autonomously propagated TRAIN-start replicas (no-grad 8-step propagation
    before each active sample; last 5-fs prediction differentiable only);
  * every stats update computes base and stats gradients independently, scales
    stats gradient norm to 25% of base gradient norm (stats norm <1e-10 => 0),
    adds gradients, then applies the original clip_grad_norm_(10.0) rule;
  * any non-finite loss/gradient/state or sustained exchange stops the arm and
    preserves failure artifacts; no skipping/retrying bad samples;
  * fixed final step 5000 evaluated on official VAL1250 after training only;
    no best-checkpoint selection, no TEST access.
"""
from __future__ import annotations

import argparse, copy, hashlib, json, math, os, random, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_stats as S
import train_relational as TR
from relational_transition import RelationalTransition
from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch

EXPECTED_PARAMS = 2365642
OUT_ROOT = R.OUT / "p1_training"


class ArmFailure(RuntimeError):
    pass


def json_default(x):
    if hasattr(x, "item"):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=json_default) + "\n")


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rel_or_abs(path):
    path = Path(path)
    try:
        return str(path.relative_to(R.ROOT))
    except Exception:
        return str(path)


def sha_state_dict(model):
    return R.state_sha({k: v.detach().cpu() for k, v in model.state_dict().items()})


def grads_snapshot(params):
    out = []
    for p in params:
        if p.grad is None:
            out.append(None)
        else:
            out.append(p.grad.detach().clone())
    return out


def grad_norm_checked(params, label):
    sq = 0.0
    missing = 0
    for p in params:
        if p.grad is None:
            missing += p.numel()
            continue
        g = p.grad.detach().double()
        if not bool(torch.isfinite(g).all()):
            raise ArmFailure(f"non-finite gradient ({label})")
        sq += float(g.square().sum().item())
    norm = math.sqrt(sq)
    if not math.isfinite(norm):
        raise ArmFailure(f"non-finite gradient norm ({label})")
    return norm, missing


def check_params_finite(model, label):
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p.detach()).all()):
            raise ArmFailure(f"non-finite parameter {name} ({label})")


def load_b_model(ckpt_path, device):
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=tuple(cfg["normalization"]["rms_targets"]))
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint load mismatch: {missing} {unexpected}")
    model.to(device)
    return model, payload


def epoch_permutation(n, generator):
    _ = torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.randperm(n, generator=generator).tolist()


def first_batch_hash(graphs, indices):
    h = hashlib.sha256()
    h.update(json.dumps(indices).encode())
    for i in indices:
        g = graphs[i]
        for key in ("pos", "velocities", "displacements", "update_velocities"):
            t = getattr(g, key).detach().cpu().float().contiguous()
            h.update(key.encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def check_preflight():
    test_path = OUT_ROOT / "p1_stats_tests.json"
    ref_path = OUT_ROOT / "train_stat_reference.json"
    if not test_path.is_file():
        raise RuntimeError("missing preflight tests p1_stats_tests.json")
    tests = R.read_json(test_path)
    if not tests.get("all_pass"):
        raise RuntimeError("preflight tests did not pass")
    for rel, expected in tests.get("tested_code_sha256", {}).items():
        actual = R.sha256_file(R.ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"tested code hash mismatch for {rel}: retest required")
    if not ref_path.is_file():
        raise RuntimeError("missing TRAIN-only stat reference")
    if R.sha256_file(ref_path) != tests.get("reference_sha256"):
        raise RuntimeError("TRAIN reference hash mismatch vs preflight tests")
    return tests, ref_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", choices=R.SEED_ORDER, required=True)
    ap.add_argument("--arm", choices=R.ARM_ORDER, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-updates", type=int, default=0,
                    help="DEBUG ONLY preflight execution; never used by formal wrapper")
    ap.add_argument("--smoke-t2-start", type=int, default=200,
                    help="DEBUG ONLY override T2 start update for smoke test")
    ap.add_argument("--smoke-run-dir", type=Path, default=None,
                    help="DEBUG ONLY alternate run dir")
    args = ap.parse_args()
    cfg = R.load_config()
    p1 = cfg["p1_training"]
    seed_name = args.seed; arm = args.arm
    seed = int(p1["seeds"][seed_name])
    updates = int(p1["updates_per_arm"])
    batch_size = int(p1["batch_size"])
    smoke = bool(args.smoke_updates)
    if smoke:
        updates = int(args.smoke_updates)
    elif updates != 5000 or batch_size != 8:
        raise RuntimeError("formal Round-15 config must be 5000 updates / batch 8")
    run_id = f"round15_{seed_name}_{arm}"
    if smoke:
        run_id = f"SMOKE_{seed_name}_{arm}"
        run_dir = args.smoke_run_dir if args.smoke_run_dir else (Path("/tmp/wyd_r14") / run_id)
    else:
        run_dir = R.ROOT / "runs" / run_id
    if run_dir.exists() and any(run_dir.iterdir()) and not smoke:
        raise FileExistsError(f"refusing to overwrite non-empty run dir {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        # clean debug directory only (never formal path)
        for q in list(run_dir.iterdir()):
            if q.is_file(): q.unlink()

    tests, ref_path = check_preflight()
    ref_full = R.read_json(ref_path)
    if ref_full.get("n_frames") != 5000 or ref_full.get("source") != "official Water 5 fs TRAIN split only":
        raise RuntimeError("TRAIN-only reference provenance invalid")
    ref_mean = ref_full["mean"]
    ref_std = ref_full["std_floor"]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        torch.cuda.set_device(idx)
        device = torch.device("cuda", idx)

    init_ckpt = R.ROOT / p1["initial_checkpoints"][seed_name]
    model, payload = load_b_model(init_ckpt, device)
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    if n_params != EXPECTED_PARAMS:
        raise RuntimeError(f"unexpected parameter count {n_params} != {EXPECTED_PARAMS}")
    init_cfg = payload["config"]
    rms_targets = tuple(init_cfg["normalization"]["rms_targets"])
    mass_scales = tuple(init_cfg["normalization"]["mass_weighted"]["rms_targets"])
    init_state_sha = sha_state_dict(model)

    t_start = time.time()
    metadata = {
        "round": 15, "run_id": run_id, "seed_name": seed_name, "seed": seed,
        "arm": arm, "updates_planned": updates, "batch_size": batch_size,
        "initial_checkpoint": str(init_ckpt.relative_to(R.ROOT)),
        "initial_checkpoint_sha256": R.sha256_file(init_ckpt),
        "initial_state_sha256": init_state_sha,
        "initial_selected_epoch": int(payload.get("epoch", -1)) + 1,
        "initial_optimizer_steps": int(payload.get("optimizer_steps", -1)),
        "parameters": n_params,
        "rms_targets": list(rms_targets),
        "mass_weighted_scales": list(mass_scales),
        "proposal_weight": float(p1["loss"]["proposal_weight"]),
        "loss_mode": "mass_weighted",
        "optimizer": {"name": "AdamW", "lr": 1e-5, "betas": [0.9, 0.999],
                      "eps": 1e-8, "weight_decay": 0.0, "amsgrad": True, "scheduler": "none"},
        "gradient_clip": 10.0,
        "precision": "fp32_native", "tf32": False, "amp": False,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "config_sha256": R.sha256_file(R.CONFIG),
        "preflight_tests_sha256": R.sha256_file(OUT_ROOT / "p1_stats_tests.json"),
        "train_reference_sha256": R.sha256_file(ref_path),
        "train_reference_summary": {
            "n_frames": ref_full["n_frames"], "mean": ref_full["mean"],
            "std_sample_ddof1": ref_full["std_sample_ddof1"],
            "total_KE_drift_final_minus_init_eV_per_mol": ref_full["total_KE_drift_final_minus_init_eV_per_mol"],
            "preparation_state_stationarity_note": ref_full["preparation_state_stationarity_note"],
        },
        "model_config": init_cfg["model"],
        "code_sha256": {
            "code/round15_train.py": R.sha256_file(R.CODE / "round15_train.py"),
            "code/round15_stats.py": R.sha256_file(R.CODE / "round15_stats.py"),
            "code/round15_common.py": R.sha256_file(R.CODE / "round15_common.py"),
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    R.write_json(run_dir / "metadata.json", metadata)
    print(json.dumps({"event": "p1_start", "run_id": run_id, "params": n_params,
                      "seed": seed, "arm": arm, "device": str(device),
                      "init_sha": init_state_sha}), flush=True)

    # Load TRAIN-only official data after metadata; VAL is loaded only after
    # training completes at the fixed final step.
    graphs = R.load_graphs("train", cfg)
    if len(graphs) != 5000:
        raise RuntimeError(f"expected 5000 TRAIN graphs got {len(graphs)}")
    steps_per_epoch = len(graphs) // batch_size
    if not smoke and (steps_per_epoch * batch_size != len(graphs) or updates % steps_per_epoch != 0):
        raise RuntimeError("5000 updates must align exactly to TRAIN epochs")
    epochs = max(1, (updates + steps_per_epoch - 1) // steps_per_epoch)
    order_gen = torch.Generator().manual_seed(seed)
    first_perm = epoch_permutation(len(graphs), torch.Generator().manual_seed(seed))
    first_hash = first_batch_hash(graphs, first_perm[:batch_size])
    # Verify first epoch permutation by the actual generator later starts with
    # one same base draw; record hash for cross-arm consistency.
    metadata["steps_per_epoch"] = steps_per_epoch
    metadata["epochs"] = epochs
    metadata["first_batch_indices"] = first_perm[:batch_size]
    metadata["first_batch_sha256"] = first_hash
    R.write_json(run_dir / "metadata.json", metadata)

    optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=0.0, amsgrad=True)
    split_gen = torch.Generator().manual_seed(seed + 1505)
    model.train()
    zero_missing = 0
    curve_path = run_dir / "training_curve.jsonl"
    stats_path = run_dir / "stats_diagnostics.jsonl"
    if curve_path.exists() or stats_path.exists():
        raise FileExistsError("log files already exist in fresh run dir")
    curve_path.write_text("")
    stats_path.write_text("")

    replica_mgr = None
    if arm == "T2":
        t2cfg = p1["stats"]["t2_autonomous"]
        replica_mgr = S.ReplicaManager(
            graphs, seed=seed, device=device,
            t2_start_update=(int(args.smoke_t2_start) if smoke else int(t2cfg["stats_start_update"])),
            advance_steps=int(t2cfg["advance_steps_per_stats_event_without_grad"]),
            reset_age=int(t2cfg["reset_age_steps"]), n_replicas=8)

    n_stats_events = 0
    n_t2_events = 0
    total_updates_done = 0
    elapsed_before = 0.0
    full_state_checks = 0
    last_update = 0
    try:
        for epoch in range(epochs):
            perm = epoch_permutation(len(graphs), order_gen)
            for bi in range(steps_per_epoch):
                update = total_updates_done + 1
                if update > updates:
                    break
                last_update = update
                idxs = perm[bi * batch_size:(bi + 1) * batch_size]
                if len(idxs) != batch_size:
                    raise ArmFailure("incomplete batch")
                batch = Batch.from_data_list([graphs[i] for i in idxs]).to(device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(batch)
                if not (bool(torch.isfinite(out["displacements"]).all()) and
                        bool(torch.isfinite(out["velocities"]).all())):
                    raise ArmFailure(f"non-finite model output at update {update}")
                base_loss, pieces = TR.mass_weighted_objective(
                    model, out, batch, mass_scales, float(p1["loss"]["proposal_weight"]))
                if not bool(torch.isfinite(base_loss)):
                    raise ArmFailure(f"non-finite base loss at update {update}")
                base_loss.backward()
                base_norm, base_missing = grad_norm_checked(params, "base")
                if base_missing:
                    raise ArmFailure(f"base gradient missing {base_missing} elements at update {update}")
                base_grads = None
                is_stats_update = (update % int(p1["stats"]["schedule_every_updates"]) == 0)
                t2_active = (arm == "T2" and is_stats_update and
                             update >= (int(args.smoke_t2_start) if smoke else int(p1["stats"]["t2_autonomous"]["stats_start_update"])))
                do_stats = ((arm == "T1" and is_stats_update) or t2_active)

                if not do_stats:
                    # T0 always or T2 before its start update / non-cadence.
                    try:
                        clip_return = torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                    except RuntimeError as exc:
                        raise ArmFailure(f"non-finite combined gradient at update {update}: {exc}")
                    total_pre = base_norm
                    if not math.isfinite(float(clip_return)):
                        raise ArmFailure(f"non-finite clip return at update {update}")
                    optimizer.step()
                    total_updates_done += 1
                    rec = {
                        "update": update, "epoch": epoch + 1, "arm": arm,
                        "seed_name": seed_name, "seed": seed, "has_stats": False,
                        "base_loss": float(base_loss.detach().item()),
                        "base_final_loss": float(pieces["final"].detach().item()),
                        "base_proposal_loss": float(pieces["proposal"].detach().item()),
                        "base_grad_norm": base_norm, "total_grad_norm_pre_clip": total_pre,
                        "clip_return": float(clip_return), "stats_grad_norm": 0.0,
                        "stats_scale": 0.0, "stats_treated_zero": False,
                        "stats_loss": None, "lr": 1e-5,
                        "elapsed_s": time.time() - t_start,
                    }
                    append_jsonl(curve_path, rec)
                    if update % 100 == 0 or update == updates:
                        check_params_finite(model, f"update {update}")
                        full_state_checks += 1
                    continue

                # Independent base gradient snapshot, then zero grads.
                base_grads = grads_snapshot(params)
                if any(g is None for g in base_grads):
                    raise ArmFailure(f"base gradient snapshot missing at update {update}")
                optimizer.zero_grad(set_to_none=True)

                stats_diag = None
                t2_meta = None
                if arm == "T1":
                    # Separate forward on the same real TRAIN batch starts.
                    out_s = model(batch)
                    q0s = batch.pos.detach(); v0s = batch.velocities.detach()
                    q1s = batch.pos + out_s["displacements"]
                    v1s = out_s["velocities"]
                    stats_batch = S.pair_statistics_batch(
                        q0s, v0s, q1s, v1s, batch.atomic_masses.reshape(-1),
                        batch.cell, batch.batch, batch.atomic_numbers)
                    stats_source = "T1_real_TRAIN_start_plus_model_one_step_end"
                    sampled_ages = None
                else:
                    mgr = replica_mgr
                    sampled_graphs = mgr.sample_and_maybe_reset(model, update)
                    if sampled_graphs is None:
                        raise ArmFailure("T2 active update returned no sampled replicas")
                    sampled_ages = list(mgr.ages)
                    stats_start_ids = list(mgr.start_ids)
                    n_t2_events += 1
                    stats_batch, out_s, sampled_batch = S.predicted_end_state_batch(model, sampled_graphs)
                    stats_source = "T2_autonomous_no_grad_8step_state_plus_differentiable_one_step"
                    t2_meta = {
                        "replica_ages_at_sampling": sampled_ages,
                        "replica_start_ids": stats_start_ids,
                        "replica_weight_version": update - 1,
                        "replica_reset_count_before": mgr.reset_count,
                        "replica_total_no_grad_steps": mgr.total_no_grad_steps,
                        "truncated_gradient_one_step": True,
                        "sample_state_detached": all(not g.pos.requires_grad for g in sampled_graphs),
                        "no_thermostat": True, "no_post_rescaling": True,
                        "no_momentum_postprocessing": True,
                    }
                if stats_batch.shape != (8, 6) or not bool(torch.isfinite(stats_batch).all()):
                    raise ArmFailure(f"invalid/non-finite statistics batch at update {update}")
                stats_loss, sdiag = S.split_half_stat_loss(
                    stats_batch, ref_mean, ref_std, generator=split_gen)
                if not bool(torch.isfinite(stats_loss)):
                    raise ArmFailure(f"non-finite stats loss at update {update}")
                stats_loss.backward()
                stats_norm, stats_missing = grad_norm_checked(params, "stats")
                if stats_missing and arm == "T1":
                    # not fatal: base covers all; record
                    pass
                base_norm2 = math.sqrt(sum(float(g.double().square().sum().item()) for g in base_grads))
                stats_zero = bool(stats_norm < float(p1["stats"]["gradient"]["stats_norm_zero_threshold"]))
                if stats_zero:
                    scale = 0.0
                else:
                    scale = float(p1["stats"]["gradient"]["mix_fraction_of_base_norm"]) * base_norm2 / stats_norm
                if not math.isfinite(scale):
                    raise ArmFailure(f"non-finite stats gradient scale at update {update}")
                # Combine independent gradients into .grad, then apply original clip rule.
                for p, bg in zip(params, base_grads):
                    sg = p.grad
                    if stats_zero or sg is None:
                        p.grad = bg
                    else:
                        if not bool(torch.isfinite(sg.detach()).all()):
                            raise ArmFailure(f"non-finite stats grad at update {update}")
                        p.grad = bg + scale * sg
                total_pre_sq = 0.0
                for p in params:
                    if not bool(torch.isfinite(p.grad.detach()).all()):
                        raise ArmFailure(f"non-finite combined gradient at update {update}")
                    total_pre_sq += float(p.grad.detach().double().square().sum().item())
                total_pre = math.sqrt(total_pre_sq)
                try:
                    clip_return = torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                except RuntimeError as exc:
                    raise ArmFailure(f"non-finite combined gradient clip at update {update}: {exc}")
                if not math.isfinite(float(clip_return)):
                    raise ArmFailure(f"non-finite clip return at update {update}")
                optimizer.step()
                reset_performed = False
                reset_events_snapshot = None
                if arm == "T2":
                    reset_events_snapshot = list(replica_mgr.reset_events)
                    reset_performed = bool(replica_mgr.post_sample_reset_if_due(update))
                    t2_meta["sampled_ages"] = sampled_ages
                    t2_meta["reset_performed_after_sampling"] = reset_performed
                    t2_meta["replica_reset_count_after"] = replica_mgr.reset_count
                    t2_meta["replica_ages_next_event"] = list(replica_mgr.ages)
                    t2_meta["replica_next_start_ids"] = list(replica_mgr.start_ids)
                    t2_meta["reset_events_snapshot"] = reset_events_snapshot
                    t2_meta["weight_version_after_step"] = update
                total_updates_done += 1
                n_stats_events += 1
                rec = {
                    "update": update, "epoch": epoch + 1, "arm": arm,
                    "seed_name": seed_name, "seed": seed, "has_stats": True,
                    "base_loss": float(base_loss.detach().item()),
                    "base_final_loss": float(pieces["final"].detach().item()),
                    "base_proposal_loss": float(pieces["proposal"].detach().item()),
                    "base_grad_norm": base_norm2, "stats_loss": float(stats_loss.detach().item()),
                    "stats_grad_norm": stats_norm, "stats_scale": scale,
                    "stats_scaled_target_norm": 0.0 if stats_zero else 0.25 * base_norm2,
                    "stats_treated_zero": stats_zero,
                    "total_grad_norm_pre_clip": total_pre,
                    "clip_return": float(clip_return), "lr": 1e-5,
                    "stats_events_total": n_stats_events,
                    "elapsed_s": time.time() - t_start,
                }
                append_jsonl(curve_path, rec)
                sdiag.update({
                    "update": update, "arm": arm, "seed_name": seed_name, "seed": seed,
                    "weight_version": update - 1, "stats_source": stats_source,
                    "stats_batch_values": stats_batch.detach().cpu().tolist(),
                    "ref_mean": ref_mean, "ref_std_floor": ref_std,
                    "stats_loss": float(stats_loss.detach().item()),
                    "stats_grad_norm": stats_norm, "base_grad_norm": base_norm2,
                    "stats_gradient_scale": scale,
                    "scaled_stats_norm_target": 0.0 if stats_zero else 0.25 * base_norm2,
                    "stats_treated_zero": stats_zero,
                    "stats_missing_grad_elements": stats_missing,
                    "total_grad_norm_pre_clip": total_pre,
                    "clip_return": float(clip_return),
                    "one_step_gradient_only": True,
                    "truncated_gradient_approximation": arm == "T2",
                    "t2_replica": t2_meta,
                })
                append_jsonl(stats_path, sdiag)
                if update % 100 == 0 or update == updates:
                    check_params_finite(model, f"update {update}")
                    full_state_checks += 1
                if n_stats_events % 100 == 0:
                    print(json.dumps({"event": "stats_progress", "run_id": run_id,
                                      "update": update, "stats_loss": float(stats_loss.detach().item()),
                                      "base_loss": float(base_loss.detach().item()),
                                      "total_norm": total_pre,
                                      "elapsed_s": time.time() - t_start}), flush=True)
        if total_updates_done != updates:
            raise ArmFailure(f"incomplete updates {total_updates_done}/{updates}")
        elapsed = time.time() - t_start
        check_params_finite(model, "final")
        final_state_sha = sha_state_dict(model)
        # Save exact fixed-step final checkpoint (no selection; no other checkpoint).
        payload_out = dict(
            model={k: v.detach().cpu() for k, v in model.state_dict().items()},
            optimizer=optimizer.state_dict(),
            config=init_cfg,
            epoch=0, best=None, stale=None, record=None,
            optimizer_steps=updates, elapsed_seconds=elapsed,
            round15={
                "run_id": run_id, "seed_name": seed_name, "seed": seed, "arm": arm,
                "updates": updates, "final_state_sha256": final_state_sha,
                "initial_checkpoint": str(init_ckpt.relative_to(R.ROOT)),
                "initial_state_sha256": init_state_sha,
                "rms_targets": list(rms_targets), "mass_weighted_scales": list(mass_scales),
                "proposal_weight": float(p1["loss"]["proposal_weight"]),
                "fixed_final_step_only": True, "no_model_selection": True,
                "stats_events": n_stats_events, "t2_events": n_t2_events,
                "t2_reset_events": (replica_mgr.reset_events if replica_mgr else []),
                "metadata": metadata,
            },
        )
        atomic_save(payload_out, run_dir / "final.pt")
        # Fixed final-step VAL1250 evaluation (loaded only now; no TEST access).
        if smoke:
            val_metrics = {"position_RMSE_A": None, "velocity_RMSE_A_fs": None,
                           "note": "smoke debug skipped VAL evaluation"}
        else:
            val_graphs = R.load_graphs("val", cfg)
            if len(val_graphs) != 1250:
                raise ArmFailure(f"expected 1250 VAL graphs got {len(val_graphs)}")
            val_metrics = R.val_rmse(model, val_graphs, device=device, batch_size=8)
            if not all(math.isfinite(float(val_metrics[k])) for k in ("position_RMSE_A", "velocity_RMSE_A_fs")):
                raise ArmFailure("non-finite VAL RMSE")
        result = {
            "run_id": run_id, "seed_name": seed_name, "seed": seed, "arm": arm,
            "state": "completed", "updates": updates,
            "final_step": updates, "checkpoint": rel_or_abs(run_dir / "final.pt"),
            "final_checkpoint_sha256": R.sha256_file(run_dir / "final.pt"),
            "final_state_sha256": final_state_sha,
            "initial_state_sha256": init_state_sha,
            "val_metrics": val_metrics,
            "stats_events": n_stats_events, "t2_events": n_t2_events,
            "t2_reset_count": (replica_mgr.reset_count if replica_mgr else 0),
            "t2_reset_events": (replica_mgr.reset_events if replica_mgr else []),
            "first_batch_sha256": first_hash,
            "first_batch_indices": metadata["first_batch_indices"],
            "elapsed_seconds": elapsed,
            "params": n_params,
            "full_state_finite_checks": full_state_checks,
            "nonfinite_events": 0,
            "failure": None,
            "code_sha256": metadata["code_sha256"],
            "config_sha256": metadata["config_sha256"],
            "resource_usage": {
                "wall_seconds": elapsed,
                "gpu_name": metadata["gpu_name"],
                "peak_cuda_memory_allocated_bytes": (int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None),
                "updates": updates, "stats_events": n_stats_events,
                "t2_no_grad_steps": (replica_mgr.total_no_grad_steps if replica_mgr else 0),
            },
        }
        R.write_json(run_dir / "result.json", result)
        R.write_json(run_dir / "status.json", {"state": "completed", **result})
        metadata["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        metadata["elapsed_seconds"] = elapsed
        R.write_json(run_dir / "metadata.json", metadata)
        print(json.dumps({"event": "p1_complete", "run_id": run_id,
                          "val_pos": val_metrics["position_RMSE_A"],
                          "val_vel": val_metrics["velocity_RMSE_A_fs"],
                          "elapsed_s": elapsed}), flush=True)
    except Exception as exc:
        elapsed = time.time() - t_start
        failure = {
            "run_id": run_id, "seed_name": seed_name, "seed": seed, "arm": arm,
            "state": "failed", "failed_at_update": last_update,
            "updates_completed": total_updates_done, "error_type": type(exc).__name__,
            "error": str(exc), "traceback": traceback.format_exc(),
            "elapsed_seconds": elapsed,
            "retained_logs": {"training_curve": rel_or_abs(curve_path),
                              "stats_diagnostics": rel_or_abs(stats_path)},
            "policy": "arm stopped; failure retained; bad samples not dropped or retried; incomplete arm not pass",
        }
        R.write_json(run_dir / "failure.json", failure)
        try:
            failed_payload = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "config": init_cfg,
                "optimizer_steps": total_updates_done,
                "round15_failed": failure,
            }
            atomic_save(failed_payload, run_dir / "failed_partial.pt")
        except Exception:
            pass
        R.write_json(run_dir / "status.json", {"state": "failed", "reason": str(exc),
                                               "failed_at_update": last_update})
        print(json.dumps({"event": "p1_failed", **failure}), flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
