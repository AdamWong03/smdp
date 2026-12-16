"""Audit Quartz RDF reference provenance and build both controls.

- Official snapshot RDF: official Quartz TEST ensemble (1000 frames, stride 5
  -> 200 frames), sampled snapshots, not a trajectory.
- Candidate PPPM-BKS MD RDF: 20 ps NVT candidate potential trajectory
  (`reference_md/traj.quartz.short`), not the official truncated-Coulomb MD.
"""

import glob
import json
import math
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream  # noqa: E402
from analyze_com_coupling import pair_rdf  # noqa: E402

OFFICIAL_TEST = Path(
    "/data2/wyd/research/foundation_mlip_adaptation/reference/"
    "trajcast_published_quartz/dataset/quartz/test.extxyz")


def rdf_rmse(candidate, reference):
    out = {}
    for name in candidate:
        r = np.asarray(candidate[name]["r_A"])
        g = np.asarray(candidate[name]["g"])
        rr = np.asarray(reference[name]["r_A"])
        rg = np.asarray(reference[name]["g"])
        mask = (r >= 1.2) & (r <= r[-1])
        out[name] = float(np.sqrt(np.mean(
            (g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return out


def wrap(pos, cell):
    frac = pos @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def build_references():
    old = json.load(open(ROOT / "results/quartz_reference_rdf.json"))
    # Official snapshot control (should reproduce old file exactly).
    frames = []
    for i, atoms in enumerate(ase.io.iread(
            str(OFFICIAL_TEST), index=":", format="extxyz")):
        if i % 5 == 0:
            frames.append(np.asarray(atoms.positions, dtype=float))
        if i == 0:
            z = np.asarray(atoms.get_atomic_numbers())
            cell = np.asarray(atoms.cell, dtype=float)
    frames = np.asarray(frames)
    pairs = [("Si-O", z == 14, z == 8), ("O-O", z == 8, z == 8),
             ("Si-Si", z == 14, z == 14)]
    ref_rdf = {}
    for name, m1, m2 in pairs:
        r, g = pair_rdf(frames, cell, np.where(m1)[0], np.where(m2)[0],
                        4.2, 84, name in ("O-O", "Si-Si"))
        ref_rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
    official = {
        "source": "official Quartz TEST snapshot ensemble",
        "path": str(OFFICIAL_TEST), "n_frames": int(len(frames)),
        "stride": 5, "rmax_A": 4.2, "bins": 84,
        "cell": cell.tolist(), "rdf": ref_rdf}
    for p in ref_rdf:
        assert np.allclose(ref_rdf[p]["g"], old["rdf"][p]["g"],
                           atol=1e-12), p
    (ROOT / "results/quartz_reference_rdf_official_snapshot.json").write_text(
        json.dumps(official, indent=2) + "\n")

    # Candidate PPPM-BKS MD control from short NVT trajectory.
    stream = read_dump_stream(ROOT / "reference_md/traj.quartz.short")
    first = next(stream)
    cell_md = first["cell"]
    z_md = np.where(first["type"] == 1, 14, 8)
    q = []
    for frame in [first] + list(stream):
        pos = frame["pos_unwrapped"]
        if pos is None:
            pos = frame["pos"]
        q.append(wrap(pos, cell_md))
    q = np.asarray(q)
    # discard first 5 ps (50 frames at 100 fs) for equilibration
    q = q[50:]
    md_rdf = {}
    for name, m1, m2 in pairs:
        r, g = pair_rdf(q, cell_md, np.where(m1)[0], np.where(m2)[0],
                        4.2, 84, name in ("O-O", "Si-Si"))
        md_rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
    candidate = {
        "source": "candidate PPPM-BKS NVT MD (20 ps, skip first 5 ps)",
        "path": str(ROOT / "reference_md/traj.quartz.short"),
        "n_frames": int(len(q)), "stride": 1, "rmax_A": 4.2, "bins": 84,
        "cell": cell_md.tolist(), "rdf": md_rdf,
        "caveat": "candidate buck/coul/long+PPPM, not exact official "
                  "truncated-Coulomb potential"}
    (ROOT / "results/quartz_reference_rdf_candidate_pppm.json").write_text(
        json.dumps(candidate, indent=2) + "\n")
    return official, candidate


def audit_all(official, candidate):
    dirs = []
    for sub in ("round6_quartz_linear", "round7_quartz_1ns"):
        for d in sorted((ROOT / "results" / sub).glob("*_val*_1ns")):
            if (d / "analysis.json").is_file():
                dirs.append(d)
    rows = []
    for d in dirs:
        ana = json.load(open(d / "analysis.json"))
        prod = ana.get("production") or ana["rdf"]["production"]
        ro = rdf_rmse(prod, official["rdf"])
        rc = rdf_rmse(prod, candidate["rdf"])
        name = d.name
        if d.parent.name == "round6_quartz_linear":
            tag, state = name.rsplit("_val", 1)
        else:
            tag, state = name.rsplit("_val", 1)
            state = state.replace("_1ns", "")
        rows.append({
            "dir": str(d.relative_to(ROOT)),
            "model_seed": tag, "state": state,
            "official_snapshot_rmse": ro,
            "candidate_pppm_md_rmse": rc,
        })
    metrics = ("Si-O", "O-O", "Si-Si")
    summary = {}
    for key in ("official_snapshot_rmse", "candidate_pppm_md_rmse"):
        summary[key] = {m: {
            "mean": float(np.mean([r[key][m] for r in rows])),
            "min": float(np.min([r[key][m] for r in rows])),
            "max": float(np.max([r[key][m] for r in rows])),
        } for m in metrics}
    return rows, summary


def main():
    official, candidate = build_references()
    rows, summary = audit_all(official, candidate)
    out = {
        "n_trajectories": len(rows),
        "reference_provenance": {
            "existing_quartz_reference_rdf.json":
                "official Quartz TEST snapshot ensemble (verified exact "
                "match to official test.extxyz stride 5, 200 frames)",
            "official_snapshot_reference":
                "results/quartz_reference_rdf_official_snapshot.json",
            "candidate_pppm_md_reference":
                "results/quartz_reference_rdf_candidate_pppm.json",
        },
        "summary": summary, "rows": rows}
    (ROOT / "QUARTZ_RDF_REFERENCE_AUDIT.json").write_text(
        json.dumps(out, indent=2) + "\n")
    lines = ["# QUARTZ_RDF_REFERENCE_AUDIT", "",
             "48 Quartz 1 ns trajectories (A/B/C × both training seeds × 8 "
             "states). Existing `results/quartz_reference_rdf.json` is "
             "**verified** to be the official Quartz TEST snapshot RDF "
             "(1000-frame test.extxyz, stride 5 -> 200 frames), NOT a "
             "candidate PPPM-BKS MD RDF. Earlier reports that described it as "
             "the candidate PPPM-BKS short reference were mislabeled; the "
             "numbers themselves used the official snapshot RDF.",
             "",
             "Controls regenerated:",
             "- Official snapshot: `results/quartz_reference_rdf_official_snapshot.json`.",
             "- Candidate PPPM-BKS MD: `results/quartz_reference_rdf_candidate_pppm.json` "
             "(20 ps NVT trajectory, first 5 ps skipped; not the official "
             "truncated-Coulomb MD).",
             "",
             "| reference | metric | mean RMSE | min | max |",
             "|---|---|---:|---:|---:|"]
    for key, label in (("official_snapshot_rmse", "official snapshot"),
                       ("candidate_pppm_md_rmse", "candidate PPPM MD")):
        for m in ("Si-O", "O-O", "Si-Si"):
            s = summary[key][m]
            lines.append(f"| {label} | {m} | {s['mean']:.4f} | "
                         f"{s['min']:.4f} | {s['max']:.4f} |")
    lines += ["", "Rows: see `QUARTZ_RDF_REFERENCE_AUDIT.json` for per-state "
              "official-vs-candidate reference RMSE. Differences are small "
              "for relative model comparisons, but absolute RMSE values are "
              "explicitly tied to the reference ensemble."]
    (ROOT / "QUARTZ_RDF_REFERENCE_AUDIT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
