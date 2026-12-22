"""Round-12 Task B: FP32/FP64 cross-inference precision audit (zero training).

Primary comparison: Official native FP64 versus converted FP32 and DSRT native
FP32 versus converted FP64 using identical molecular configurations.
Full VAL (1250) for Official + three B checkpoints; fixed first 256 VAL frames
for the remaining nine DSRT checkpoints (configs/round12_diagnostics.json).
Also records layer-wise activation discrepancies and explicit-cast issues.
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
import round12_common as C

ROOT = C.ROOT
OUT = ROOT / "results/round12/precision"
VAL_INDICES_FULL = list(range(1250))
VAL_INDICES_SUBSET = list(range(256))
PRIMARY = {"official", "seed1_B", "seed2_B", "seed3_B"}


def get_graphs(indices, dtype):
    ds = C.load_validation_graphs("val", torch.float64)
    return [C.cast_graph(ds[i].clone(), dtype) for i in indices]


def forward_predictions(model, kind, graphs, batch_size, device, dtype):
    from torch_geometric.loader import DataLoader
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    n_samples = len(graphs)
    n_atoms = graphs[0].pos.shape[0]
    dq = np.zeros((n_samples, n_atoms, 3), dtype=np.float64)
    vn = np.zeros((n_samples, n_atoms, 3), dtype=np.float64)
    ref_dq = np.zeros_like(dq); ref_vn = np.zeros_like(vn)
    idx = 0
    torch_dtype = torch.float64 if dtype == "fp64" else torch.float32
    with torch.no_grad(), C.default_dtype_context(dtype):
        for batch in loader:
            ng = batch.num_graphs
            r_dq = batch.displacements.clone().detach().cpu().numpy()
            r_vn = batch.update_velocities.clone().detach().cpu().numpy()
            b = C.cast_batch(batch.to(device), torch_dtype)
            if kind == "official":
                out = model(b)
                p_dq = (out.target[:, :3] * model.rms_targets[0]).detach().cpu().numpy()
                p_vn = (out.target[:, 3:6] * model.rms_targets[1]).detach().cpu().numpy()
            else:
                out = model(b)
                p_dq = out["displacements"].detach().cpu().numpy()
                p_vn = out["velocities"].detach().cpu().numpy()
            ptr = batch.ptr.cpu().numpy() if hasattr(batch, "ptr") and batch.ptr is not None else None
            if ptr is None:
                step = len(r_dq) // ng
                ptr = np.arange(0, (ng + 1) * step, step)
            for gi in range(ng):
                a, e = ptr[gi], ptr[gi + 1]
                dq[idx + gi] = p_dq[a:e]; vn[idx + gi] = p_vn[a:e]
                ref_dq[idx + gi] = r_dq[a:e]; ref_vn[idx + gi] = r_vn[a:e]
            idx += ng
    return dq, vn, ref_dq, ref_vn


def metric_summary(pred_dq, pred_vn, ref_dq, ref_vn, z):
    er = pred_dq - ref_dq; ev = pred_vn - ref_vn
    H = z == 1; O = z == 8
    m = np.where(z == 1, 1.008, 15.999)[:, None]
    n = er.size
    out = {
        "n_frames": int(len(er)), "n_atoms_values": int(n),
        "position_RMSE_A": float(np.sqrt(np.mean(er ** 2))),
        "position_MAE_A": float(np.mean(np.abs(er))),
        "velocity_RMSE_A_fs": float(np.sqrt(np.mean(ev ** 2))),
        "velocity_MAE_A_fs": float(np.mean(np.abs(ev))),
        "position_RMSE_H_A": float(np.sqrt(np.mean(er[:, H, :] ** 2))),
        "position_RMSE_O_A": float(np.sqrt(np.mean(er[:, O, :] ** 2))),
        "position_MAE_H_A": float(np.mean(np.abs(er[:, H, :]))),
        "position_MAE_O_A": float(np.mean(np.abs(er[:, O, :]))),
        "velocity_RMSE_H_A_fs": float(np.sqrt(np.mean(ev[:, H, :] ** 2))),
        "velocity_RMSE_O_A_fs": float(np.sqrt(np.mean(ev[:, O, :] ** 2))),
        "velocity_MAE_H_A_fs": float(np.mean(np.abs(ev[:, H, :]))),
        "velocity_MAE_O_A_fs": float(np.mean(np.abs(ev[:, O, :]))),
        "max_abs_position_error_A": float(np.max(np.abs(er))),
        "max_abs_velocity_error_A_fs": float(np.max(np.abs(ev))),
        "mass_weighted_position_RMSE_A": float(np.sqrt(np.mean(m[None, :, :] * er ** 2) / np.mean(m))),
        "mass_weighted_velocity_RMSE_A_fs": float(np.sqrt(np.mean(m[None, :, :] * ev ** 2) / np.mean(m))),
    }
    return out


def per_sample_rows(pred_dq, pred_vn, ref_dq, ref_vn, z):
    rows = []
    for i in range(len(pred_dq)):
        er = pred_dq[i] - ref_dq[i]; ev = pred_vn[i] - ref_vn[i]
        H = z == 1; O = z == 8
        rows.append({
            "sample_id": i,
            "position_RMSE_A": float(np.sqrt(np.mean(er ** 2))),
            "velocity_RMSE_A_fs": float(np.sqrt(np.mean(ev ** 2))),
            "position_RMSE_H_A": float(np.sqrt(np.mean(er[H] ** 2))),
            "position_RMSE_O_A": float(np.sqrt(np.mean(er[O] ** 2))),
            "velocity_RMSE_H_A_fs": float(np.sqrt(np.mean(ev[H] ** 2))),
            "velocity_RMSE_O_A_fs": float(np.sqrt(np.mean(ev[O] ** 2))),
        })
    return rows


def discrepancy_summary(a_dq, a_vn, b_dq, b_vn, ref_dq, ref_vn, label_a, label_b):
    dd = b_dq - a_dq; dv = b_vn - a_vn
    def q(a, b):
        return {f"p{p}": float(np.percentile(np.abs(b - a), p)) for p in (50, 95, 99, 100)}
    return {
        "comparison": f"{label_b}_minus_{label_a}",
        "output_discrepancy_position_RMS_A": float(np.sqrt(np.mean(dd ** 2))),
        "output_discrepancy_position_max_abs_A": float(np.max(np.abs(dd))),
        "output_discrepancy_velocity_RMS_A_fs": float(np.sqrt(np.mean(dv ** 2))),
        "output_discrepancy_velocity_max_abs_A_fs": float(np.max(np.abs(dv))),
        "output_discrepancy_position_abs_quantiles_A": q(a_dq, b_dq),
        "output_discrepancy_velocity_abs_quantiles_A_fs": q(a_vn, b_vn),
        "relative_output_change_position": float(np.sqrt(np.mean(dd ** 2)) / max(np.sqrt(np.mean(a_dq ** 2)), 1e-30)),
        "relative_output_change_velocity": float(np.sqrt(np.mean(dv ** 2)) / max(np.sqrt(np.mean(a_vn ** 2)), 1e-30)),
        "error_change_position_RMSE_A": float(np.sqrt(np.mean((b_dq - ref_dq) ** 2)) - np.sqrt(np.mean((a_dq - ref_dq) ** 2))),
        "error_change_velocity_RMSE_A_fs": float(np.sqrt(np.mean((b_vn - ref_vn) ** 2)) - np.sqrt(np.mean((a_vn - ref_vn) ** 2))),
    }


def collect_tensors(obj, prefix=""):
    out = []
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            out.append((prefix, obj.detach().float().cpu().numpy()))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k in ("target", "node_features", "v", "s", "edge_attributes"):
                out.extend(collect_tensors(v, f"{prefix}.{k}" if prefix else k))
    elif hasattr(obj, "to_dict"):
        try:
            d = obj.to_dict()
        except Exception:
            d = {}
        for k in ("node_features", "target", "x"):
            if k in d:
                out.extend(collect_tensors(d[k], f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            out.extend(collect_tensors(v, f"{prefix}.{i}" if prefix else str(i)))
    return out


def layerwise_discrepancy(model, kind, graphs, device):
    """Capture selected module outputs on a small fixed batch."""
    import copy
    mods = {}
    if kind == "official":
        inner = model._int_out
        targets = {
            "encoding": model._encoding,
            "LinearInit": inner.LinearInit,
            "mp_layer_0": inner.mp_layer_0,
            "mp_layer_1": inner.mp_layer_1,
            "mp_layer_2": inner.mp_layer_2,
            "mp_layer_3": inner.mp_layer_3,
            "LinearCompression": inner.LinearCompression,
            "LinearReadOut": inner.LinearReadOut,
            "Conservation": model._conservation,
        }
    else:
        targets = {
            "element": model.element,
            "relations": model.relations,
            "proposal_block_0": model.proposal_blocks[0],
            "proposal_block_1": model.proposal_blocks[1],
            "proposal_head": model.proposal_head,
            "refinement_block_0": model.refinement_blocks[0],
            "refinement_block_1": model.refinement_blocks[1],
            "correction_head": model.correction_head,
        }
        if model.collective is not None:
            targets["collective"] = model.collective
    handles = []
    captured = {name: [] for name in targets}

    def make_hook(name):
        def hook(module, inp, out):
            captured[name].extend(collect_tensors(out, name))
        return hook

    for name, mod in targets.items():
        handles.append(mod.register_forward_hook(make_hook(name)))
    # run separately by caller with dtype context; return captured values
    return captured, handles


def run_layerwise_one(model, kind, graphs, device, dtype):
    cap, handles = layerwise_discrepancy(model, kind, graphs, device)
    td = torch.float64 if dtype == "fp64" else torch.float32
    from torch_geometric.loader import DataLoader
    loader = DataLoader([C.cast_graph(g.clone(), td) for g in graphs], batch_size=min(4, len(graphs)), shuffle=False)
    with torch.no_grad(), C.default_dtype_context(dtype):
        for batch in loader:
            b = C.cast_batch(batch.to(device), td)
            _ = model(b)
    for h in handles:
        h.remove()
    # aggregate each layer's captured tensors by rms and max over concatenated
    out = {}
    for name, vals in cap.items():
        if not vals:
            continue
        arr = np.concatenate([v.reshape(-1) for _, v in vals])
        out[name] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--official-batch-size", type=int, default=4)
    args = ap.parse_args()
    C.initialize_standard_flags()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    settings = {
        "torch_version": torch.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "amp_enabled": False,
        "official_native_dtype": "torch.float64",
        "dsrt_native_dtype": "torch.float32",
        "batch_size_dsrt": args.batch_size,
        "batch_size_official": args.official_batch_size,
        "full_val_indices": "0..1249 (Official + seed1_B/seed2_B/seed3_B)",
        "subset_val_indices": "0..255 (remaining DSRT checkpoints)",
        "notes": "No training. All floating parameters/buffers and inputs are cast to the requested dtype; index tensors remain int64. Official forward requires torch.get_default_dtype() set to float64 for FP64 because ElementBasedNormEncoding uses get_default_dtype(); otherwise a RuntimeError 'both inputs should have same dtype' occurs at its FullyConnectedTensorProduct. Official OneHotAtomTypeEncoding always emits float32 via .to(torch.float); for FP32 this matches, for FP64 the surrounding OP casts to float64 (verified forward succeeds).",
        "operator_failure_observed": {
            "model": "official",
            "condition": "weights/inputs float64 while torch.get_default_dtype() is float32",
            "location": "trajcast/nn/_encoding.py ElementBasedNormEncoding.forward -> FullyConnectedTensorProduct",
            "error": "RuntimeError: both inputs should have same dtype",
            "resolution": "set default dtype to float64 for entire forward (production eval_official_checkpoint.py also sets global default dtype float64); no silent model rewrite",
        },
        "initialization_controls": {"tf32_disabled": True, "amp_disabled": True,
                                    "cudnn_deterministic": True},
    }
    C.write_json(OUT / "precision_settings.json", settings)
    summary_rows = []
    discrepancy_rows = []
    sample_rows = []
    layer_rows = []
    # fixed small layerwise sample: first 8 VAL frames
    layer_graphs = get_graphs(list(range(8)), torch.float64)
    for key, seed, model_name, path, role in C.CKPTS:
        kind = "official" if key == "official" else "dsrt"
        indices = VAL_INDICES_FULL if key in PRIMARY else VAL_INDICES_SUBSET
        print(f"[precision] {key} kind={kind} frames={len(indices)}", flush=True)
        # load raw graphs double for input construction
        g_double = get_graphs(indices, torch.float64)
        if kind == "official":
            # native FP64
            model64, payload, cfg = C.load_official_model(device=device, dtype="fp64")
            t0 = time.time()
            p64_dq, p64_vn, ref_dq, ref_vn = forward_predictions(model64, kind, g_double, args.official_batch_size, device, "fp64")
            t64 = time.time() - t0
            m64 = metric_summary(p64_dq, p64_vn, ref_dq, ref_vn, g_double[0].atomic_numbers.reshape(-1).numpy().astype(int))
            print(f"[precision] {key} fp64 done {t64:.1f}s pos={m64['position_RMSE_A']:.8e}", flush=True)
            del model64, payload
            torch.cuda.empty_cache()
            model32, payload32, cfg32 = C.load_official_model(device=device, dtype="fp32")
            t0 = time.time()
            p32_dq, p32_vn, _, _ = forward_predictions(model32, kind, g_double, args.official_batch_size, device, "fp32")
            t32 = time.time() - t0
            m32 = metric_summary(p32_dq, p32_vn, ref_dq, ref_vn, g_double[0].atomic_numbers.reshape(-1).numpy().astype(int))
            print(f"[precision] {key} fp32 done {t32:.1f}s pos={m32['position_RMSE_A']:.8e}", flush=True)
            # layerwise
            l64 = run_layerwise_one(model64 if False else None, "official", [], device, "fp64") if False else None
            del model32, payload32
            torch.cuda.empty_cache()
        else:
            # DSRT native FP32
            model32, payload, cfg = C.load_dsrt_model(path, device=device, dtype="fp32")
            t0 = time.time()
            p32_dq, p32_vn, ref_dq, ref_vn = forward_predictions(model32, kind, g_double, args.batch_size, device, "fp32")
            t32 = time.time() - t0
            z = g_double[0].atomic_numbers.reshape(-1).numpy().astype(int)
            m32 = metric_summary(p32_dq, p32_vn, ref_dq, ref_vn, z)
            print(f"[precision] {key} fp32 done {t32:.1f}s pos={m32['position_RMSE_A']:.8e}", flush=True)
            del model32, payload
            torch.cuda.empty_cache()
            model64, payload64, cfg64 = C.load_dsrt_model(path, device=device, dtype="fp64")
            t0 = time.time()
            p64_dq, p64_vn, _, _ = forward_predictions(model64, kind, g_double, args.batch_size, device, "fp64")
            t64 = time.time() - t0
            m64 = metric_summary(p64_dq, p64_vn, ref_dq, ref_vn, z)
            print(f"[precision] {key} fp64 done {t64:.1f}s pos={m64['position_RMSE_A']:.8e}", flush=True)
            del model64, payload64
            torch.cuda.empty_cache()
        z = g_double[0].atomic_numbers.reshape(-1).numpy().astype(int)
        if kind == "official":
            native_label, converted_label = "fp64_native", "fp32_converted"
            # metrics labels: row 1 native fp64, row 2 converted fp32
            summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind,
                                     precision="fp64_native", frames=len(indices), **m64, native=True))
            summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind,
                                     precision="fp32_converted", frames=len(indices), **m32, native=False))
            # discrepancy converted - native
            drow = dict(checkpoint=key, seed=seed, model=model_name, kind=kind, frames=len(indices),
                        native_precision="fp64", converted_precision="fp32",
                        **discrepancy_summary(p64_dq, p64_vn, p32_dq, p32_vn, ref_dq, ref_vn, "fp64_native", "fp32_converted"))
            discrepancy_rows.append(drow)
            rows_native = per_sample_rows(p64_dq, p64_vn, ref_dq, ref_vn, z)
            rows_conv = per_sample_rows(p32_dq, p32_vn, ref_dq, ref_vn, z)
            for r in rows_native:
                sample_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind, precision="fp64_native", **r))
            for r in rows_conv:
                sample_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind, precision="fp32_converted", **r))
        else:
            summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind,
                                     precision="fp32_native", frames=len(indices), **m32, native=True))
            summary_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind,
                                     precision="fp64_converted", frames=len(indices), **m64, native=False))
            drow = dict(checkpoint=key, seed=seed, model=model_name, kind=kind, frames=len(indices),
                        native_precision="fp32", converted_precision="fp64",
                        **discrepancy_summary(p32_dq, p32_vn, p64_dq, p64_vn, ref_dq, ref_vn, "fp32_native", "fp64_converted"))
            discrepancy_rows.append(drow)
            rows_native = per_sample_rows(p32_dq, p32_vn, ref_dq, ref_vn, z)
            rows_conv = per_sample_rows(p64_dq, p64_vn, ref_dq, ref_vn, z)
            for r in rows_native:
                sample_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind, precision="fp32_native", **r))
            for r in rows_conv:
                sample_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind, precision="fp64_converted", **r))
        # layerwise discrepancy for primary four (official + 3 B)
        if key in PRIMARY:
            if kind == "official":
                m64_l, _, _ = C.load_official_model(device=device, dtype="fp64")
                cap64 = run_layerwise_one(m64_l, kind, layer_graphs, device, "fp64")
                del m64_l; torch.cuda.empty_cache()
                m32_l, _, _ = C.load_official_model(device=device, dtype="fp32")
                cap32 = run_layerwise_one(m32_l, kind, layer_graphs, device, "fp32")
                del m32_l; torch.cuda.empty_cache()
                native, conv = "fp64_native", "fp32_converted"
                c_nat, c_conv = cap64, cap32
            else:
                m32_l, _, _ = C.load_dsrt_model(path, device=device, dtype="fp32")
                cap32 = run_layerwise_one(m32_l, kind, layer_graphs, device, "fp32")
                del m32_l; torch.cuda.empty_cache()
                m64_l, _, _ = C.load_dsrt_model(path, device=device, dtype="fp64")
                cap64 = run_layerwise_one(m64_l, kind, layer_graphs, device, "fp64")
                del m64_l; torch.cuda.empty_cache()
                native, conv = "fp32_native", "fp64_converted"
                c_nat, c_conv = cap32, cap64
            for lname in sorted(set(c_nat) & set(c_conv)):
                a = c_nat[lname].astype(np.float64); b = c_conv[lname].astype(np.float64)
                layer_rows.append(dict(checkpoint=key, seed=seed, model=model_name, kind=kind,
                                       layer=lname, native=native, converted=conv,
                                       n_elements=int(a.size),
                                       native_RMS=float(np.sqrt(np.mean(a ** 2))),
                                       converted_RMS=float(np.sqrt(np.mean(b ** 2))),
                                       rms_diff=float(np.sqrt(np.mean((b - a) ** 2))),
                                       max_abs_diff=float(np.max(np.abs(b - a))),
                                       relative_RMS_diff=float(np.sqrt(np.mean((b - a) ** 2)) / max(np.sqrt(np.mean(a ** 2)), 1e-30))))
        # free intermediate arrays
        del g_double, p64_dq, p64_vn, p32_dq, p32_vn, ref_dq, ref_vn
    def wcsv(path, rows):
        if not rows:
            return
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    wcsv(OUT / "precision_metrics.csv", summary_rows)
    wcsv(OUT / "precision_discrepancy.csv", discrepancy_rows)
    wcsv(OUT / "precision_per_sample.csv", sample_rows)
    wcsv(OUT / "precision_layerwise_discrepancy.csv", layer_rows)
    # compact summary
    def find(key, precision):
        return next(r for r in summary_rows if r["checkpoint"] == key and r["precision"] == precision)
    compact = {
        "settings_file": "precision_settings.json",
        "summary": {
            "official_native_fp64": find("official", "fp64_native"),
            "official_converted_fp32": find("official", "fp32_converted"),
            "seed1_B_native_fp32": find("seed1_B", "fp32_native"),
            "seed1_B_converted_fp64": find("seed1_B", "fp64_converted"),
            "seed2_B_native_fp32": find("seed2_B", "fp32_native"),
            "seed2_B_converted_fp64": find("seed2_B", "fp64_converted"),
            "seed3_B_native_fp32": find("seed3_B", "fp32_native"),
            "seed3_B_converted_fp64": find("seed3_B", "fp64_converted"),
        },
        "discrepancy_rows": discrepancy_rows,
        "layerwise_rows": layer_rows,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    C.write_json(OUT / "precision_summary.json", compact)
    print("PRECISION DONE", len(summary_rows), len(discrepancy_rows), len(layer_rows), flush=True)


if __name__ == "__main__":
    main()
