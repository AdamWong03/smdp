"""Copy Round-11 small artifacts from experiment dir to snapshot repo, excluding
large checkpoints/trajectories/.npz above threshold. Records excluded files in
snapshot results/round11/LARGE_ARTIFACTS_EXTERNAL.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path("/data2/wyd/research/foundation_mlip_adaptation")
EXP = ROOT / "experiments/official_trajcast_port_20261203"
SNAP = ROOT / "reproducibility/snapshot_20261127/official_trajcast_port_20261203"
H1H2 = ROOT / "code/h1h2"
MAX_BYTES = 25 * 1024 * 1024  # skip single result files >25 MB (record externally)


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def copytree_filtered(src: Path, dst: Path, rel_base: Path):
    excluded = []
    copied = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(rel_base)
        name = p.name
        if p.suffix in {".extxyz", ".pt", ".pth", ".chk", ".pkl"}:
            excluded.append({"path": str(rel), "reason": "large trajectory/checkpoint type",
                             "size_bytes": p.stat().st_size})
            continue
        # Per-trajectory analysis_v2.json files are multi-MB raw analysis
        # outputs (2.5 ns arrays alone are ~38 MB, 500 ps ~7 MB). Keep the
        # lightweight canonical summary tables/JSONs/plot data in Git and
        # leave these raw per-run outputs in the experiment directory.
        if (p.name == "analysis_v2.json" and p.stat().st_size > 2_000_000
                and ("/rollouts/" in str(rel) or "traj_published_matched_" in str(rel))):
            excluded.append({"path": str(rel),
                             "reason": "large per-run analysis_v2.json (>2 MB); canonical summaries in snapshot, full raw analysis in experiment dir",
                             "size_bytes": p.stat().st_size})
            continue
        if p.suffix == ".npz" and p.stat().st_size > MAX_BYTES:
            excluded.append({"path": str(rel), "reason": f"npz >{MAX_BYTES} bytes; kept in full experiment dir",
                             "size_bytes": p.stat().st_size, "sha256": sha(p)})
            continue
        if p.stat().st_size > MAX_BYTES and p.suffix not in {".json", ".csv", ".md"}:
            excluded.append({"path": str(rel), "reason": f"file >{MAX_BYTES} bytes",
                             "size_bytes": p.stat().st_size})
            continue
        if p.name == "trajectory.log" and p.stat().st_size > 2_000_000:
            excluded.append({"path": str(rel), "reason": "large trajectory log",
                             "size_bytes": p.stat().st_size})
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        copied.append(rel)
    return copied, excluded


def main():
    # reports
    for p in sorted(EXP.glob("ROUND11_*.md")):
        shutil.copy2(p, SNAP / p.name)
    # code: round11 scripts + modified core files + tests
    code_patterns = ["*round11*", "run_dsrt_rollout.py", "run_official_rollout.py",
                     "spectral_collective.py", "spectral_fixed_physical_utils.py"]
    copied_code = set()
    for pat in code_patterns:
        for p in sorted((EXP / "code").glob(pat)):
            if p.is_file():
                dst = SNAP / "code" / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                copied_code.add(p.name)
    # code_snapshot mirrors modified h1h2 core implementation for provenance
    for name in ["spectral_collective.py", "relational_transition.py"]:
        src = H1H2 / name
        if src.exists():
            dst = SNAP / "code_snapshot" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    # configs
    for p in sorted((EXP / "configs").glob("*round11*")):
        shutil.copy2(p, SNAP / "configs" / p.name)
    p = EXP / "configs/spectral_fixed_physical.json"
    if p.exists():
        shutil.copy2(p, SNAP / "configs" / p.name)
    # results/round11 filtered
    out_root = EXP / "results/round11"
    dst_root = SNAP / "results/round11"
    # clean previous copied round11 tree in snapshot to avoid stale omitted files
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    copied, excluded = copytree_filtered(out_root, dst_root, out_root)
    (dst_root / "LARGE_ARTIFACTS_EXTERNAL.json").write_text(json.dumps({
        "note": "Files omitted from Git snapshot because large or raw trajectories/checkpoints; kept in full experiment directory results/round11/",
        "experiment_root": str(EXP),
        "excluded": excluded,
    }, indent=2) + "\n")
    # code test log if exists
    testlog = EXP / "results/round11/tests"
    if testlog.exists():
        pass
    print("reports", len(list(EXP.glob("ROUND11_*.md"))))
    print("code files", len(copied_code), sorted(copied_code))
    print("result files copied", len(copied), "excluded", len(excluded))


if __name__ == "__main__":
    main()
