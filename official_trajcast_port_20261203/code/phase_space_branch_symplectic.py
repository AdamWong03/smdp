"""k=1 tangent-map defect under frozen-weight branch ablations (NO training)."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
from phase_space_diagnostics import OUT, CONFIG
from phase_space_branch_ablation import apply_variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    cfg = json.loads(CONFIG.read_text())
    train_graphs, val_graphs = PSD.load_probe_graphs()
    ref = train_graphs[0]
    names, patterns = PSD.build_probe_patterns(ref, seed=20261228)
    items = [it for it in PSD.checkpoint_table(cfg) if it["arm"] in ("B", "T0", "T1", "T2")]
    rows = []
    t0 = time.time()
    for item in items:
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        for variant in ["full", "collective_off", "proposal_only"]:
            it0 = time.time()
            model, _ = PSD.load_model_from_payload(payload)
            apply_variant(model, variant)
            r = PSD.symplectic_probe_one_checkpoint(
                model, ref, patterns, names, eps=args.eps, k_steps=(1,))
            sk = r["k1"]
            row = {
                "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                "variant": variant, "checkpoint": item["relpath"],
                "checkpoint_sha256": item["sha256"], "eps": args.eps,
                "k1_relative_frobenius_defect": sk["relative_frobenius_defect"],
                "k1_cross_pattern_leakage_rms": sk["cross_pattern_leakage_rms"],
                "k1_pair_defect_mean": float(np.mean(sk["canonical_pair_abs_deviation"])),
            }
            for pat in names:
                row[f"k1_pairdef_{pat}"] = sk["pattern_pair_defect"][pat]
            row["elapsed_s"] = time.time() - it0
            rows.append(row)
            print(json.dumps({"event": "branch_symplectic_done", "id": item["id"],
                              "variant": variant, "k1": row["k1_relative_frobenius_defect"],
                              "local_internal": row["k1_pairdef_local_internal"],
                              "elapsed_s": row["elapsed_s"], "total_s": time.time() - t0}), flush=True)
    suf = ("_" + args.suffix) if args.suffix else ""
    out = {"config_sha256": R.sha256_file(CONFIG), "eps": args.eps,
           "probe_graph": "results/phase_space_diagnostics/probe_graphs.pt train0",
           "rows": rows, "elapsed_s": time.time() - t0,
           "no_training_updates": 0, "test_split_used": False}
    (OUT / f"branch_symplectic{suf}.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    keys = list(rows[0].keys())
    with open(OUT / f"branch_symplectic{suf}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "branch_symplectic_finished", "n": len(rows),
                      "elapsed_s": time.time() - t0}, indent=2), flush=True)


if __name__ == "__main__":
    main()
