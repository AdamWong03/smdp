"""Copy Round-13 lightweight artifacts to the research snapshot git repo.

Weights/checkpoints under runs/round13_* and internal work caches remain in the
experiment directory and are recorded with SHA-256/size in
results/round13/LARGE_ARTIFACTS_EXTERNAL.json. Existing Round 11/12 snapshot
files are never touched.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation")
EXP = ROOT / "experiments/official_trajcast_port_20261203"
SNAP_REPO = ROOT / "reproducibility/snapshot_20261127"
SNAP = SNAP_REPO / "official_trajcast_port_20261203"
OUT = EXP / "results/round13"


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    dst_results = SNAP / "results/round13"
    dst_results.mkdir(parents=True, exist_ok=True)
    copied = []
    # Reports, config, code
    for p in sorted(EXP.glob("ROUND13_*.md")):
        shutil.copy2(p, SNAP / p.name)
        copied.append(p.name)
    for p in sorted((EXP / "configs").glob("round13*")):
        (SNAP / "configs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, SNAP / "configs" / p.name)
        copied.append("configs/" + p.name)
    (SNAP / "code").mkdir(parents=True, exist_ok=True)
    for pat in ("round13*.py", "test_round13*.py"):
        for p in sorted((EXP / "code").glob(pat)):
            if p.is_file():
                shutil.copy2(p, SNAP / "code" / p.name)
                copied.append("code/" + p.name)
    # Results excluding local work dirs; ensure no stale copied files remain
    excluded = []
    keep = set()
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT)
        rels = str(rel)
        if rel.parts[0] in ("_work", "_short_work") or rels == "LARGE_ARTIFACTS_EXTERNAL.json":
            excluded.append({"path": str(p.relative_to(EXP)), "size_bytes": p.stat().st_size,
                             "sha256": sha256(p), "reason": "internal per-run work cache"})
            continue
        # Extra safety: avoid copying any checkpoint/large >50 MB into git
        if p.stat().st_size > 50 * 1024 * 1024:
            excluded.append({"path": str(p.relative_to(EXP)), "size_bytes": p.stat().st_size,
                             "sha256": sha256(p), "reason": "large result (>50 MB)"})
            continue
        dst = dst_results / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        keep.add(rels)
        copied.append("results/round13/" + rels)
    for p in sorted(dst_results.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(dst_results))
            if rel not in keep and rel != "LARGE_ARTIFACTS_EXTERNAL.json":
                p.unlink()
    # Register training run weights/checkpoints (all outside Git)
    runs = []
    for rd in sorted((EXP / "runs").glob("round13_*")):
        if not rd.is_dir():
            continue
        for p in sorted(rd.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(EXP))
            runs.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256(p),
                         "reason": "training checkpoint/optimizer/scheduler/RNG state (outside Git)"})
    all_excluded = excluded + runs
    large = {
        "note": "Round-13 training weights/checkpoints and internal work caches are intentionally kept in the experiment directory outside Git; hashes/sizes recorded here.",
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment_root": str(EXP),
        "excluded_from_git": all_excluded,
        "excluded_count": len(all_excluded),
        "excluded_total_bytes": sum(x["size_bytes"] for x in all_excluded),
        "excluded_total_GiB": sum(x["size_bytes"] for x in all_excluded) / 1024 ** 3,
        "weights_and_checkpoints_count": len(runs),
        "weights_and_checkpoints_total_GiB": sum(x["size_bytes"] for x in runs) / 1024 ** 3,
    }
    (dst_results / "LARGE_ARTIFACTS_EXTERNAL.json").write_text(json.dumps(large, indent=2) + "\n")
    print("copied", len(copied), "excluded", len(all_excluded),
          f"excluded_GiB={large['excluded_total_GiB']:.3f}", flush=True)


if __name__ == "__main__":
    main()
