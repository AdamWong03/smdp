"""Evaluate the three frozen original B checkpoints on official VAL1250."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
from torch_geometric.data import Batch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
from relational_transition import RelationalTransition

OUT = R.OUT / "p1_training"

def main():
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = R.load_config()
    val = R.load_graphs("val", cfg)
    if len(val) != 1250:
        raise RuntimeError(f"expected 1250 VAL graphs got {len(val)}")
    result = {}
    for seed in R.SEED_ORDER:
        ckpt = R.ROOT / cfg["p1_training"]["initial_checkpoints"][seed]
        payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        c = payload["config"]
        model = RelationalTransition(c["model"], rms_targets=tuple(c["normalization"]["rms_targets"]))
        model.load_state_dict(payload["model"], strict=True)
        model.to(device)
        t0 = time.time()
        metrics = R.val_rmse(model, val, device=device, batch_size=8)
        result[seed] = {
            "checkpoint": str(ckpt.relative_to(R.ROOT)),
            "checkpoint_sha256": R.sha256_file(ckpt),
            "selected_epoch": int(payload.get("epoch", -1)) + 1,
            "selected_optimizer_steps": int(payload.get("optimizer_steps", -1)),
            "val_metrics": metrics,
            "elapsed_s": time.time() - t0,
            "device": str(device),
        }
        print(json.dumps({"event": "baseline_eval", "seed": seed, **result[seed]}, indent=2), flush=True)
    R.write_json(OUT / "baseline_B_val_rmse.json", result)

if __name__ == "__main__":
    main()
