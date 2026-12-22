"""Copy Round-13 Stage-2 lightweight artifacts to the snapshot repo.

Excludes Stage-2 training weights/checkpoints, NVT trajectory.extxyz files and
internal work caches; records them with SHA-256/size in
results/round13_stage2/LARGE_ARTIFACTS_EXTERNAL.json. Never touches Stage 1.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation")
EXP = ROOT / "experiments/official_trajcast_port_20261203"
SNAP_REPO = ROOT / "reproducibility/snapshot_20261127"
SNAP = SNAP_REPO / "official_trajcast_port_20261203"
S2 = EXP / "results/round13_stage2"


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    dst = SNAP / "results/round13_stage2"
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    excluded = []
    keep = set()
    for p in sorted(EXP.glob("ROUND13_STAGE2*.md")):
        shutil.copy2(p, SNAP / p.name); copied.append(p.name)
    for p in sorted((EXP / "configs").glob("round13_stage2*")):
        (SNAP / "configs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, SNAP / "configs" / p.name); copied.append("configs/" + p.name)
    (SNAP / "code").mkdir(parents=True, exist_ok=True)
    for p in sorted((EXP / "code").glob("round13_stage2*")):
        if p.is_file():
            shutil.copy2(p, SNAP / "code" / p.name); copied.append("code/" + p.name)
    for p in sorted(S2.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(S2); rels = str(rel)
        is_work = rel.parts[0] in ("_work", "_short_work", "_aborted_nvt")
        is_traj = (p.name == "trajectory.extxyz")
        is_large = p.stat().st_size > 50 * 1024 * 1024
        if is_work or is_traj or is_large or rels == "LARGE_ARTIFACTS_EXTERNAL.json":
            excluded.append({"path": str(p.relative_to(EXP)), "size_bytes": p.stat().st_size,
                             "sha256": sha(p), "reason": "large trajectory/weight/work cache" if not is_work else "internal work cache"})
            continue
        out = dst / rel; out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out); keep.add(rels); copied.append("results/round13_stage2/" + rels)
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(dst))
            if rel not in keep and rel != "LARGE_ARTIFACTS_EXTERNAL.json":
                p.unlink()
    # Stage-2 weights and checkpoints
    weights = []
    for rd in sorted((EXP / "runs").glob("round13_stage2_*")):
        if not rd.is_dir():
            continue
        for p in sorted(rd.rglob("*")):
            if p.is_file():
                weights.append({"path": str(p.relative_to(EXP)), "size_bytes": p.stat().st_size,
                                "sha256": sha(p), "reason": "Stage-2 checkpoint/full state (outside Git)"})
    all_ex = excluded + weights
    large = {
        "note": "Round-13 Stage-2 weights/checkpoints, 100 ps NVT trajectories and internal work caches remain in the experiment directory outside Git. Stage-1 artifacts/weights remain listed in results/round13/LARGE_ARTIFACTS_EXTERNAL.json and were not modified.",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment_root": str(EXP),
        "excluded_from_git": all_ex,
        "excluded_count": len(all_ex),
        "excluded_total_bytes": sum(x["size_bytes"] for x in all_ex),
        "excluded_total_GiB": sum(x["size_bytes"] for x in all_ex) / 1024 ** 3,
        "weights_and_checkpoints_count": len(weights),
        "weights_and_checkpoints_total_GiB": sum(x["size_bytes"] for x in weights) / 1024 ** 3,
        "nvt_trajectory_count": sum(1 for x in excluded if x["path"].endswith("trajectory.extxyz")),
        "nvt_trajectory_total_GiB": sum(x["size_bytes"] for x in excluded if x["path"].endswith("trajectory.extxyz")) / 1024 ** 3,
    }
    (dst / "LARGE_ARTIFACTS_EXTERNAL.json").write_text(json.dumps(large, indent=2) + "\n")
    print("copied", len(copied), "excluded", len(all_ex),
          f"excluded_GiB={large['excluded_total_GiB']:.3f}",
          f"traj_GiB={large['nvt_trajectory_total_GiB']:.3f}")


if __name__ == "__main__":
    main()
