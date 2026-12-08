"""Add Round 2 artifacts to the existing Git snapshot and rebuild manifests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation")
EXP = ROOT / "experiments/official_trajcast_port_20261203"
SNAP = ROOT / "reproducibility/snapshot_20261127/official_trajcast_port_20261203"
OFFICIAL = ROOT / "reference/trajcast_published_water"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy(src: Path, rel: str):
    if not src.is_file():
        return
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    for name in ["README.md", "OFFICIAL_ENVIRONMENT.md", "OFFICIAL_DATA_PROVENANCE.md",
                 "MODEL_PORT.md", "TRAINING_BUDGET.md", "RESULTS.md",
                 "DEVELOPMENT_6A.md", "LONG_TIME_4P5.md", "ANALYSIS_CORRECTIONS.md",
                 "ROUND2_RESULTS.md", "RESEARCH_DECISION.md"]:
        copy(EXP / name, name)
    for path in sorted((EXP / "code").glob("*.py")):
        copy(path, f"code/{path.name}")
    for path in sorted((EXP / "configs").glob("*.json")):
        copy(path, f"configs/{path.name}")
    for name in ["history.jsonl", "status.json", "test_metrics.json",
                 "metadata.json", "config.json"]:
        copy(EXP / "runs/dsrt_official_water_5fs_6A_mass" / name,
             f"runs/6A_mass/{name}")
    for path in sorted((EXP / "results").glob("*.json")):
        copy(path, f"results/{path.name}")
    subdirs = [
        "long_4p5_val0_500ps", "long_4p5_val600_500ps",
        "long_published_val0_500ps", "long_6A_mass_val0_500ps",
        "long_6A_mass_val600_500ps", "long_6A_mass_val0_2p5ns",
        "dsrt6A_mass_nvt_10ps", "dsrt6A_mass_nve_10ps",
        "dsrt6A_mass_nvt_100ps",
    ]
    for sub in subdirs:
        for name in ["analysis_v2.json", "analysis_part1_1p43ns.json",
                     "analysis_continuation2.json", "stable_window_observables.json",
                     "official_source_comparison.json",
                     "official_source_comparison_part1.json",
                     "trajectory.protocol.json", "trajectory.log"]:
            copy(EXP / "results" / sub / name, f"results/{sub}_{name}")
    for name in ["dsrt_official_water_5fs_6A_mass.log",
                 "long_4p5_val0_500ps.log", "long_4p5_val600_500ps.log",
                 "long_published_val0_500ps.log",
                 "long_6A_mass_val0_500ps.log", "long_6A_mass_val600_500ps.log",
                 "long_6A_mass_val0_2p5ns.log"]:
        copy(EXP / "logs" / name, f"logs/{name}")

    large = json.loads((SNAP / "LARGE_ARTIFACTS.json").read_text())
    for name, path in [
        ("dsrt_6A_mass_best", EXP / "runs/dsrt_official_water_5fs_6A_mass/best.pt"),
        ("dsrt_6A_mass_last", EXP / "runs/dsrt_official_water_5fs_6A_mass/last.pt"),
    ]:
        if path.exists():
            large["checkpoints"][name] = {"path": str(path),
                                          "size_bytes": path.stat().st_size,
                                          "sha256": sha(path)}
    for epoch in [100, 200, 300, 400]:
        path = EXP / f"runs/dsrt_official_water_5fs_6A_mass/checkpoints/epoch_{epoch:04d}.pt"
        if path.exists():
            large["checkpoints"][f"dsrt_6A_mass_epoch_{epoch}"] = {
                "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha(path)}
    for name, path in [
        ("long_4p5_val0_500ps", EXP / "results/long_4p5_val0_500ps/trajectory.extxyz"),
        ("long_4p5_val600_500ps", EXP / "results/long_4p5_val600_500ps/trajectory.extxyz"),
        ("long_published_val0_500ps", EXP / "results/long_published_val0_500ps/trajectory.extxyz"),
        ("long_6A_mass_val0_500ps", EXP / "results/long_6A_mass_val0_500ps/trajectory.extxyz"),
        ("long_6A_mass_val600_500ps", EXP / "results/long_6A_mass_val600_500ps/trajectory.extxyz"),
        ("long_6A_mass_val0_2p5ns_part1", EXP / "results/long_6A_mass_val0_2p5ns/trajectory.extxyz"),
        ("long_6A_mass_val0_2p5ns_continuation2", EXP / "results/long_6A_mass_val0_2p5ns/continuation2.extxyz"),
        ("dsrt6A_mass_nvt_100ps", EXP / "results/dsrt6A_mass_nvt_100ps/trajectory.extxyz"),
    ]:
        if path.exists():
            large["trajectories"][name] = {"path": str(path),
                                           "size_bytes": path.stat().st_size,
                                           "sha256": sha(path)}
    (SNAP / "LARGE_ARTIFACTS.json").write_text(json.dumps(large, indent=2) + "\n")

    files = {}
    for path in sorted(SNAP.rglob("*")):
        if not path.is_file() or path.name in {"MANIFEST.json", "CHECKSUMS.sha256"}:
            continue
        rel = str(path.relative_to(SNAP))
        files[rel] = {"size_bytes": path.stat().st_size, "sha256": sha(path)}
    manifest = {"experiment": EXP.name, "date": "2026-12-06", "files": files}
    (SNAP / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksums = [f"{item['sha256']}  ./{rel}" for rel, item in files.items()]
    checksums.append(f"{sha(SNAP / 'MANIFEST.json')}  ./MANIFEST.json")
    (SNAP / "CHECKSUMS.sha256").write_text("\n".join(checksums) + "\n")
    print("files", len(files), "snapshot MB", sum(v["size_bytes"] for v in files.values()) / 1e6)


if __name__ == "__main__":
    main()
