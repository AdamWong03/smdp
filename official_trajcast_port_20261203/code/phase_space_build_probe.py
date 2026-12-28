"""Build frozen small probe graph sets from official TRAIN/VAL caches (no TEST)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
OUT = R.OUT.parent / "phase_space_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dest = OUT / "probe_graphs.pt"
    if dest.exists() and not args.force:
        print("exists", dest); return
    t0 = time.time()
    torch.set_default_dtype(torch.float32)
    train_raw = torch.load(R.OUT / "p1_training/test_graphs8.pt", map_location="cpu", weights_only=False)
    val_graphs = R.load_graphs("val")
    if len(val_graphs) != 1250:
        raise RuntimeError(f"unexpected val count {len(val_graphs)}")
    val_raw = []
    for g in val_graphs[:8]:
        val_raw.append({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in g.to_dict().items()})
    payload = {"train": train_raw, "val": val_raw,
               "source": "official Water TRAIN first 8 frames (copied from Round15 preflight probe file derived from official TRAIN cache) and official VAL first 8 frames",
               "test_used": False}
    torch.save(payload, dest)
    meta = {"path": str(dest), "sha256": R.sha256_file(dest),
            "n_train": len(train_raw), "n_val": len(val_raw),
            "train_source": str(R.OUT / "p1_training/test_graphs8.pt"),
            "train_source_sha256": R.sha256_file(R.OUT / "p1_training/test_graphs8.pt"),
            "val_cache": str(R.CACHE / "water_val;P:64.pt"),
            "test_used": False, "elapsed_s": time.time() - t0}
    R.write_json(OUT / "probe_graphs_meta.json", meta)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
