"""Build the Git snapshot for the official TrajCast port experiment."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation")
EXP = ROOT / "experiments/official_trajcast_port_20261203"
SNAP = ROOT / "reproducibility/snapshot_20261127/official_trajcast_port_20261203"
OFFICIAL = ROOT / "reference/trajcast_published_water"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy(src: Path, rel: str, files: dict):
    if not src.is_file():
        return
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    files[rel] = {
        "size_bytes": dst.stat().st_size,
        "sha256": sha(dst),
        "source": str(src),
    }


def main():
    if SNAP.exists():
        shutil.rmtree(SNAP)
    SNAP.mkdir(parents=True)
    files = {}
    for name in [
        "README.md", "OFFICIAL_ENVIRONMENT.md", "OFFICIAL_DATA_PROVENANCE.md",
        "MODEL_PORT.md", "TRAINING_BUDGET.md", "RESULTS.md", "DEVELOPMENT_6A.md",
        "RESEARCH_DECISION.md",
    ]:
        copy(EXP / name, name, files)
    for path in sorted((EXP / "code").glob("*.py")):
        copy(path, f"code/{path.name}", files)
    for path in sorted((EXP / "configs").glob("*.json")):
        copy(path, f"configs/{path.name}", files)
    for path in sorted((EXP / "code_snapshot").glob("*")):
        if path.is_file() and path.suffix == ".py":
            copy(path, f"code_snapshot/{path.name}", files)
    for path in sorted((EXP / "code_snapshot/physics").glob("*.py")):
        copy(path, f"code_snapshot/physics/{path.name}", files)
    for path in sorted((EXP / "results").glob("*.json")):
        copy(path, f"results/{path.name}", files)
    for sub in ["published_nvt_10ps", "published_nve_10ps", "dsrt_nvt_10ps",
                "dsrt_nve_10ps", "published_nvt_10ps_seed43", "dsrt_nvt_10ps_seed43",
                "published_nvt_10ps_v2", "published_nve_10ps_v2",
                "dsrt6A_nvt_10ps", "dsrt6A_nve_10ps",
                "published_nvt_100ps_v2", "dsrt6A_nvt_100ps", "dsrt4p5_nvt_100ps"]:
        for name in ["analysis.json", "trajectory.protocol.json", "trajectory.log",
                     "blocks.json"]:
            copy(EXP / "results" / sub / name, f"results/{sub}_{name}", files)
    for name in ["history.jsonl", "status.json", "test_metrics.json",
                 "metadata.json", "config.json"]:
        copy(EXP / "runs/dsrt_official_water_5fs" / name, f"runs/{name}", files)
        copy(EXP / "runs/dsrt_official_water_5fs_6A_unweighted" / name,
             f"runs/6A/{name}", files)
    for name in [
        "published_endpoint_test.log", "published_nvt_10ps.log",
        "published_nve_10ps.log", "dsrt_official_water_5fs.log",
        "dsrt_official_water_5fs_6A_unweighted.log",
        "published_nvt_100ps_v2.log", "dsrt6A_nvt_100ps.log",
        "dsrt4p5_nvt_100ps.log",
    ]:
        copy(EXP / "logs" / name, f"logs/{name}", files)

    large = {
        "experiment": EXP.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "official_checkpoint": {
            "path": str(OFFICIAL / "published_checkpoint.pt"),
            "size_bytes": (OFFICIAL / "published_checkpoint.pt").stat().st_size,
            "sha256": sha(OFFICIAL / "published_checkpoint.pt"),
        },
        "official_data": {},
        "caches": {},
        "checkpoints": {},
        "trajectories": {},
    }
    for split, path in [
        ("train", OFFICIAL / "dataset/water/train.extxyz"),
        ("val", OFFICIAL / "dataset/water/val.extxyz"),
        ("test", OFFICIAL / "dataset/water_test.extxyz"),
    ]:
        large["official_data"][split] = {
            "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha(path),
        }
    for prefix, root in [("4p5", EXP / "cache_4p5"), ("6p0", EXP / "cache_6p0")]:
        for split, name in [("train", "water_train;P:64.pt"),
                            ("val", "water_val;P:64.pt"),
                            ("test", "water_test;P:64.pt")]:
            path = root / name
            if path.exists():
                large["caches"][f"{prefix}_{split}"] = {
                    "path": str(path), "size_bytes": path.stat().st_size,
                    "sha256": sha(path),
                }
    for name, path in [
        ("dsrt_best", EXP / "runs/dsrt_official_water_5fs/best.pt"),
        ("dsrt_last", EXP / "runs/dsrt_official_water_5fs/last.pt"),
        ("dsrt_6A_best", EXP / "runs/dsrt_official_water_5fs_6A_unweighted/best.pt"),
        ("dsrt_6A_last", EXP / "runs/dsrt_official_water_5fs_6A_unweighted/last.pt"),
    ]:
        if path.exists():
            large["checkpoints"][name] = {
                "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha(path),
            }
    for name, path in [
        ("published_nvt_10ps", EXP / "results/published_nvt_10ps/trajectory.extxyz"),
        ("published_nve_10ps", EXP / "results/published_nve_10ps/trajectory.extxyz"),
    ]:
        if path.exists():
            large["trajectories"][name] = {
                "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha(path),
            }
    for name, path in [
        ("dsrt_nvt_10ps", EXP / "results/dsrt_nvt_10ps/trajectory.extxyz"),
        ("dsrt_nve_10ps", EXP / "results/dsrt_nve_10ps/trajectory.extxyz"),
        ("published_nvt_10ps_seed43", EXP / "results/published_nvt_10ps_seed43/trajectory.extxyz"),
        ("dsrt_nvt_10ps_seed43", EXP / "results/dsrt_nvt_10ps_seed43/trajectory.extxyz"),
        ("published_nvt_10ps_v2", EXP / "results/published_nvt_10ps_v2/trajectory.extxyz"),
        ("published_nve_10ps_v2", EXP / "results/published_nve_10ps_v2/trajectory.extxyz"),
        ("dsrt6A_nvt_10ps", EXP / "results/dsrt6A_nvt_10ps/trajectory.extxyz"),
        ("dsrt6A_nve_10ps", EXP / "results/dsrt6A_nve_10ps/trajectory.extxyz"),
        ("published_nvt_100ps_v2", EXP / "results/published_nvt_100ps_v2/trajectory.extxyz"),
        ("dsrt6A_nvt_100ps", EXP / "results/dsrt6A_nvt_100ps/trajectory.extxyz"),
        ("dsrt4p5_nvt_100ps", EXP / "results/dsrt4p5_nvt_100ps/trajectory.extxyz"),
    ]:
        if path.exists():
            large["trajectories"][name] = {
                "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha(path),
            }
    (SNAP / "LARGE_ARTIFACTS.json").write_text(json.dumps(large, indent=2) + "\n")
    files["LARGE_ARTIFACTS.json"] = {
        "size_bytes": (SNAP / "LARGE_ARTIFACTS.json").stat().st_size,
        "sha256": sha(SNAP / "LARGE_ARTIFACTS.json"),
        "source": "generated",
    }
    manifest = {
        "experiment": EXP.name,
        "date": "2026-12-03",
        "files": files,
    }
    (SNAP / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksums = [f"{item['sha256']}  ./{rel}" for rel, item in files.items()]
    checksums.append(f"{sha(SNAP / 'MANIFEST.json')}  ./MANIFEST.json")
    (SNAP / "CHECKSUMS.sha256").write_text("\n".join(checksums) + "\n")
    print("copied", len(files), "files;",
          "checkpoints", len(large["checkpoints"]),
          "trajectories", len(large["trajectories"]),
          "caches", len(large["caches"]))


if __name__ == "__main__":
    main()
