"""Copy Round-14 lightweight artifacts to the snapshot repo.

Excludes training weights/checkpoints/full states/logs, internal work caches
and files >50MB (recorded in results/round14/LARGE_ARTIFACTS_EXTERNAL.json).
Never modifies any Round-11/12/13 artifact.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R

ROOT = R.ROOT
SNAP_REPO = Path("/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127")
SNAP = SNAP_REPO / "official_trajcast_port_20261203"
OUT = R.OUT


def sha(p: Path):
    return R.sha256_file(p)


def main():
    dst = SNAP / "results/round14"
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    # code/config/report
    (SNAP / "configs").mkdir(parents=True, exist_ok=True)
    (SNAP / "code").mkdir(parents=True, exist_ok=True)
    for p in sorted(ROOT.glob("ROUND14*.md")):
        shutil.copy2(p, SNAP / p.name); copied.append(p.name)
    for p in sorted((ROOT / "configs").glob("round14*")):
        shutil.copy2(p, SNAP / "configs" / p.name); copied.append("configs/" + p.name)
    for p in sorted((ROOT / "code").glob("round14_*.py")) + [
            ROOT / "code/test_round14_preflight.py"]:
        if p.exists():
            shutil.copy2(p, SNAP / "code" / p.name); copied.append("code/" + p.name)
    keep = set()
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT)
        rels = str(rel)
        if rel.parts[0] in ("_work", "_short_work"):
            continue
        if p.stat().st_size > 50 * 1024 * 1024:
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        keep.add(rels)
        copied.append("results/round14/" + rels)
    # remove stale files not in keep (only under round14)
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(dst))
            if rel not in keep:
                p.unlink()
    print("copied", len(copied))
    for path in copied[:10]:
        print(" ", path)
    print("results files", len(keep))


if __name__ == "__main__":
    main()
