"""Copy Round-15 lightweight artifacts to the snapshot repo and record external large artifacts."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

ROOT = R.ROOT
SNAP_REPO = Path("/data2/wyd/research/foundation_mlip_adaptation/reproducibility/snapshot_20261127")
SNAP = SNAP_REPO / "official_trajcast_port_20261203"
OUT = R.OUT

def big_record(p, kind):
    return {"path": str(p.relative_to(ROOT)), "size_bytes": p.stat().st_size,
            "sha256": R.sha256_file(p), "kind": kind,
            "reason_excluded_from_git": "large artifact (>50 MB); remains external in workspace"}

def main():
    # Record large artifacts (weights, trajectories, arrays, large logs) externally
    large = []
    for pat, kind in [
        ("runs/round15_*/final.pt", "P1 final checkpoint"),
        ("runs/round15_*/failed_partial.pt", "P1 failed partial checkpoint"),
        ("results/round15/p2_rollouts/rollouts/*/val*/trajectory.extxyz", "P2 full 500 ps trajectory"),
        ("results/round15/p2_rollouts/rollouts/*/val*/trajectory_100ps.extxyz", "P2 100 ps safety trajectory prefix"),
        ("results/round15/p2_rollouts/rollouts/*/val*/positions.f32.npy", "P2 full 5fs positions array"),
        ("results/round15/p2_rollouts/rollouts/*/val*/velocities.f32.npy", "P2 full 5fs velocities array"),
        ("results/round15/p2_rollouts/baseline_arrays/*", "frozen original-B compact arrays"),
        ("runs/round15_*/stats_diagnostics.jsonl", "P1 stats diagnostics"),
        ("runs/round15_*/training_curve.jsonl", "P1 training curve"),
    ]:
        for p in sorted(ROOT.glob(pat)):
            if p.is_file() and p.stat().st_size > 50 * 1024 * 1024:
                large.append(big_record(p, kind))
    # Also include large trajectories even if threshold check; final.pt <50MB but record weights too.
    seen = {x["path"] for x in large}
    for p in sorted(ROOT.glob("runs/round15_*/final.pt")) + sorted(ROOT.glob("runs/round15_*/failed_partial.pt")):
        if p.is_file():
            rp = str(p.relative_to(ROOT))
            if rp not in seen:
                large.append(big_record(p, "P1 checkpoint")); seen.add(rp)
    # Trajectory files >50MB recorded; also always list state/rng small in manifest copy by normal copy.
    R.write_json(OUT / "LARGE_ARTIFACTS_EXTERNAL.json", {
        "policy": "files >50MB (and all P1 final weights) remain external; hashes/sizes recorded here and in results/round15/MANIFEST.json",
        "artifacts": large,
    })
    # copy lightweight code/config/report/results
    (SNAP / "configs").mkdir(parents=True, exist_ok=True)
    (SNAP / "code").mkdir(parents=True, exist_ok=True)
    copied = []
    for p in [ROOT / "ROUND15_DECISION_REPORT.md", ROOT / "verify_dsrt_transport.py"]:
        if p.exists():
            shutil.copy2(p, SNAP / p.name); copied.append(p.name)
    for p in sorted((ROOT / "configs").glob("round15*")):
        shutil.copy2(p, SNAP / "configs" / p.name); copied.append("configs/" + p.name)
    for p in sorted((ROOT / "code").glob("round15_*.py")) + sorted((ROOT / "code").glob("round15_*.sh")):
        shutil.copy2(p, SNAP / "code" / p.name); copied.append("code/" + p.name)
    dst = SNAP / "results/round15"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    keep = set()
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT); rels = str(rel)
        if p.stat().st_size > 50 * 1024 * 1024:
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        keep.add(rels)
        copied.append("results/round15/" + rels)
    print(json.dumps({"event": "snapshot_copy_done", "n_copied": len(copied),
                      "n_large_external": len(large),
                      "snapshot_results": str(dst)}, indent=2), flush=True)

if __name__ == "__main__":
    main()
