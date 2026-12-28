"""Copy post-Round-15 frozen-weight diagnostic artifacts to the snapshot repo."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

ROOT = R.ROOT
SNAP_REPO = Path("/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127")
SNAP = SNAP_REPO / "official_trajcast_port_20261203"
OUT = ROOT / "results/phase_space_diagnostics"


def copy(p, rel):
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)


def main():
    copied = []
    for name in ["PHASE_SPACE_DIAGNOSTICS_REPORT.md", "ROUND15_DECISION_REPORT.md"]:
        p = ROOT / name
        if p.exists():
            copy(p, name); copied.append(name)
    p = ROOT / "configs/phase_space_diagnostics.json"
    copy(p, "configs/phase_space_diagnostics.json"); copied.append("configs/phase_space_diagnostics.json")
    for p in sorted((ROOT / "code").glob("phase_space_*.py")) + [ROOT / "code/round15_make_report.py"]:
        copy(p, "code/" + p.name); copied.append("code/" + p.name)
    for p in sorted(OUT.glob("*")):
        if p.is_file() and p.stat().st_size <= 50 * 1024 * 1024:
            copy(p, "results/phase_space_diagnostics/" + p.name)
            copied.append("results/phase_space_diagnostics/" + p.name)
    print(json.dumps({"event": "snapshot_copy_done", "n_copied": len(copied),
                      "snapshot": str(SNAP)}, indent=2))


if __name__ == "__main__":
    main()
