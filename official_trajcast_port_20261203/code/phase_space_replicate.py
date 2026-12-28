"""Frozen-weight multi-frame replication of the k=1 symplectic-structure probe.

Repeats the central-difference tangent-map defect probe on several fixed TRAIN/VAL
probe frames (first 4 TRAIN + first 4 VAL frames from probe_graphs.pt), with the
same probe-pattern construction applied per frame, and tests whether the ranking
between the k=1 defect and existing 500 ps behavior is stable across frames.

No training, no optimizer update, no TEST split.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
from phase_space_diagnostics import OUT, CONFIG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--n-train", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--k-steps", default="1")
    ap.add_argument("--include-a", action="store_true")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    k_steps = tuple(int(x) for x in args.k_steps.split(",") if x)
    cfg = json.loads(CONFIG.read_text())
    train_graphs, val_graphs = PSD.load_probe_graphs()
    frames = []
    for i in range(args.n_train):
        frames.append({"frame_id": f"train{i}", "split": "train", "graph": train_graphs[i]})
    for i in range(args.n_val):
        frames.append({"frame_id": f"val{i}", "split": "val", "graph": val_graphs[i]})
    # Precompute per-frame probe patterns deterministically
    for fr in frames:
        names, pats = PSD.build_probe_patterns(fr["graph"], seed=20261228)
        fr["pattern_names"] = names
        fr["patterns"] = pats
    items = PSD.checkpoint_table(cfg)
    if not args.include_a:
        items = [it for it in items if it["arm"] in ("B", "T0", "T1", "T2")]
    rows = []
    t0 = time.time()
    for item in items:
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        model, _ = PSD.load_model_from_payload(payload)
        for fr in frames:
            it0 = time.time()
            r = PSD.symplectic_probe_one_checkpoint(
                model, fr["graph"], fr["patterns"], fr["pattern_names"],
                eps=args.eps, k_steps=k_steps)
            row = {
                "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                "frame_id": fr["frame_id"], "split": fr["split"],
                "eps": args.eps,
                "s0_expected_max_abs_err": r.get("s0_expected_max_abs_err"),
            }
            for k in k_steps:
                kk = f"k{k}"
                if kk not in r:
                    continue
                sk = r[kk]
                row[f"{kk}_relative_frobenius_defect"] = sk["relative_frobenius_defect"]
                row[f"{kk}_max_abs_defect"] = sk["max_abs_defect"]
                row[f"{kk}_pair_defect_mean"] = float(np.mean(sk["canonical_pair_abs_deviation"]))
                row[f"{kk}_cross_leakage_rms"] = sk["cross_pattern_leakage_rms"]
                for pat in fr["pattern_names"]:
                    row[f"{kk}_pairdef_{pat}"] = sk["pattern_pair_defect"][pat]
            row["elapsed_s"] = time.time() - it0
            rows.append(row)
            print(json.dumps({"event": "frame_done", "id": item["id"], "frame": fr["frame_id"],
                              "k_defects": {f"k{k}": row.get(f"k{k}_relative_frobenius_defect") for k in k_steps},
                              "elapsed_s": row["elapsed_s"], "total_s": time.time() - t0}), flush=True)
    # Correlations per frame between defect metrics and existing behavior
    behavior = PSD.behavior_map()
    summaries = {}
    metric_cols = []
    for k in k_steps:
        kk = f"k{k}"
        metric_cols += [f"{kk}_relative_frobenius_defect", f"{kk}_pair_defect_mean",
                        f"{kk}_cross_leakage_rms",
                        f"{kk}_pairdef_local_internal", f"{kk}_pairdef_local_rotation",
                        f"{kk}_pairdef_long_wave_collective", f"{kk}_pairdef_local_collective_mixed"]
    metric_cols = [c for c in metric_cols if any(c in r for r in rows)]
    for col in metric_cols:
        per_frame = {}
        for fr in frames:
            fid = fr["frame_id"]
            ids = [it["id"] for it in items if it["id"] in behavior and it["id"] != "T1_seed2"]
            xs = [next(r[col] for r in rows if r["id"] == i and r["frame_id"] == fid) for i in ids]
            ys = [behavior[i]["D_raw"] for i in ids]
            zs = [behavior[i]["KE_internal"] for i in ids]
            ws = [behavior[i]["D_abs_error"] for i in ids]
            per_frame[fid] = {
                "rho_D_raw": PSD.spearman(xs, ys),
                "rho_KE_internal": PSD.spearman(xs, zs),
                "rho_D_abs_error": PSD.spearman(xs, ws),
                "n": len(ids),
            }
        rhos_D = [v["rho_D_raw"] for v in per_frame.values() if v["rho_D_raw"] is not None]
        rhos_K = [v["rho_KE_internal"] for v in per_frame.values() if v["rho_KE_internal"] is not None]
        summaries[col] = {
            "per_frame": per_frame,
            "D_raw_rho_min": float(min(rhos_D)) if rhos_D else None,
            "D_raw_rho_median": float(np.median(rhos_D)) if rhos_D else None,
            "D_raw_rho_max": float(max(rhos_D)) if rhos_D else None,
            "D_raw_positive_fraction": float(np.mean([r > 0 for r in rhos_D])) if rhos_D else None,
            "KE_internal_rho_min": float(min(rhos_K)) if rhos_K else None,
            "KE_internal_rho_median": float(np.median(rhos_K)) if rhos_K else None,
            "KE_internal_rho_max": float(max(rhos_K)) if rhos_K else None,
            "KE_internal_negative_fraction": float(np.mean([r < 0 for r in rhos_K])) if rhos_K else None,
            "D_raw_abs_ge_0p6_fraction": float(np.mean([abs(r) >= 0.6 for r in rhos_D])) if rhos_D else None,
        }
    # aggregate per-model over frames
    per_model = {}
    for it in items:
        mid = it["id"]
        mine = [r for r in rows if r["id"] == mid]
        rec = {"behavior": behavior.get(mid)}
        for col in metric_cols:
            vals = [r[col] for r in mine if col in r and r[col] is not None]
            rec[col] = {
                "mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        per_model[mid] = rec
    suf = ("_" + args.suffix) if args.suffix else ""
    result = {
        "config_sha256": R.sha256_file(CONFIG),
        "probe_graphs_sha256": R.sha256_file(OUT / "probe_graphs.pt"),
        "frames": [{"frame_id": fr["frame_id"], "split": fr["split"]} for fr in frames],
        "eps": args.eps, "k_steps": list(k_steps), "threads": args.threads,
        "rows": rows, "summaries": summaries, "per_model": per_model,
        "elapsed_s": time.time() - t0,
        "no_training_updates": 0, "test_split_used": False,
    }
    (OUT / f"replication{suf}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(OUT / f"replication{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "replication_done", "elapsed_s": time.time() - t0,
                      "n_rows": len(rows), "json": str(OUT / f"replication{suf}.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
