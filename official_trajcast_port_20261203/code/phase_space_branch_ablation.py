"""Frozen-weight inference-time branch ablation for DSRT checkpoints (NO training).

Compares, on the fixed TRAIN/VAL probe frames:
  full             : local proposal -> collective context -> refinement correction;
  collective_off   : collective output ds/dv set to zero (local proposal + refinement);
  proposal_only    : correction head output forced to zero (local proposal only).

For each variant: one-step mass-weighted loss / pos-vel RMSE, one-step kinetic-mode
bias, and 30-step deterministic NVE (no thermostat/momentum removal) KE drift.
No optimizer update, no TEST split use.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
from phase_space_diagnostics import OUT, CONFIG


class ZeroCollective(nn.Module):
    def forward(self, s, v, *args, **kwargs):
        return torch.zeros_like(s), torch.zeros_like(v)


class ZeroCorrectionHead(nn.Module):
    def forward(self, s, v):
        return s.new_zeros((s.shape[0], 2, 3))


def apply_variant(model, variant):
    if variant == "full":
        return model
    if variant == "collective_off":
        if model.collective is None:
            raise RuntimeError("model has no collective branch")
        model.collective = ZeroCollective()
        return model
    if variant == "proposal_only":
        model.correction_head = ZeroCorrectionHead()
        return model
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--nve-steps", type=int, default=30)
    ap.add_argument("--only", default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    cfg = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    train_graphs, val_graphs = PSD.load_probe_graphs()
    probe_graphs = train_graphs + val_graphs
    ref_graph = train_graphs[0]
    items = PSD.checkpoint_table(cfg)
    if args.only:
        wanted = set(args.only.split(","))
        items = [it for it in items if it["id"] in wanted]
    items = [it for it in items if it["arm"] in ("B", "T0", "T1", "T2")]
    variants = ["full", "collective_off", "proposal_only"]
    rows = []
    t0 = time.time()
    for item in items:
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        for variant in variants:
            it0 = time.time()
            model, model_cfg = PSD.load_model_from_payload(payload)
            apply_variant(model, variant)
            loss = PSD.mass_weighted_loss_on_graphs(model, model_cfg, probe_graphs)
            mode_bias = PSD.one_step_mode_energy_bias(model, model_cfg, train_graphs)
            nve = PSD.short_nve_rollout(model, ref_graph, steps=args.nve_steps)
            row = {
                "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                "variant": variant, "checkpoint": item["relpath"],
                "checkpoint_sha256": item["sha256"],
                "mass_weighted_loss": loss["mass_weighted_loss"],
                "mass_weighted_final": loss["mass_weighted_final"],
                "mass_weighted_proposal": loss["mass_weighted_proposal"],
                "position_RMSE_A": loss["position_RMSE_A"],
                "velocity_RMSE_A_fs": loss["velocity_RMSE_A_fs"],
                "one_step_internal_KE_bias_eV": mode_bias["internal_eV"],
                "one_step_translation_KE_bias_eV": mode_bias["translation_eV"],
                "one_step_rotation_KE_bias_eV": mode_bias["rotation_eV"],
                "one_step_total_KE_bias_eV": mode_bias["total_KE_eV"],
                "nve_steps": args.nve_steps,
                "nve_finite": nve.get("finite"),
                "nve_delta_total_KE_eV": nve.get("delta_total_KE_eV"),
                "nve_relative_delta_total_KE": nve.get("relative_delta_total_KE"),
                "nve_delta_internal_eV": nve.get("delta_internal_eV"),
                "nve_delta_translation_eV": nve.get("delta_translation_eV"),
                "nve_delta_rotation_eV": nve.get("delta_rotation_eV"),
                "elapsed_s": time.time() - it0,
            }
            rows.append(row)
            print(json.dumps({"event": "variant_done", "id": item["id"], "variant": variant,
                              "loss": row["mass_weighted_loss"],
                              "nve_dKE": row["nve_delta_total_KE_eV"],
                              "elapsed_s": row["elapsed_s"], "total_s": time.time() - t0}), flush=True)
    suf = ("_" + args.suffix) if args.suffix else ""
    result = {
        "config_sha256": R.sha256_file(CONFIG),
        "probe_graphs_sha256": R.sha256_file(OUT / "probe_graphs.pt"),
        "threads": args.threads, "nve_steps": args.nve_steps,
        "variants": variants, "rows": rows,
        "elapsed_s": time.time() - t0,
        "no_training_updates": 0, "test_split_used": False,
    }
    (OUT / f"branch_ablation{suf}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    if rows:
        keys = list(rows[0].keys())
        with open(OUT / f"branch_ablation{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "branch_ablation_done", "n_rows": len(rows),
                      "elapsed_s": time.time() - t0,
                      "json": str(OUT / f"branch_ablation{suf}.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
