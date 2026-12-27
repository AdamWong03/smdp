#!/usr/bin/env python3
"""Read-only verification of DSRT Water transport/event tables at the base snapshot.

Usage: python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203

Reads ONLY three base-snapshot inputs (never writes):
  1. results/round11/water_three_seed/water_runs_summary_round11.csv
     (26 CSV lines = header + 25 run rows; preserved verbatim in the output)
  2. results/round11/water_three_seed/three_seed_rollout_summary.csv
  3. results/round12/trajectory_consistency/trajectory_consistency_summary.csv

Outputs:
  * the preserved 26 CSV lines;
  * training-seed-stratified counts (3 unique training seeds; nested windows,
    temporal blocks, windows and initial states are never new training seeds);
  * the seed1 C VAL600 first sustained exchange event at 309.5 ps listed
    separately;
  * verification that archived D_GK_step plateau * 3 equals the Round-15
    corrected target values (old script double-divided by 3).

No pooled cross-seed statistics are computed; all per-seed summaries stay
stratified by the three training seed IDs.
"""
import csv, hashlib, json, sys
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203")
    root = Path(sys.argv[1]).resolve()
    paths = {
        "water_runs_summary_round11": root / "results/round11/water_three_seed/water_runs_summary_round11.csv",
        "three_seed_rollout_summary": root / "results/round11/water_three_seed/three_seed_rollout_summary.csv",
        "trajectory_consistency_summary": root / "results/round12/trajectory_consistency/trajectory_consistency_summary.csv",
    }
    for name, p in paths.items():
        if not p.is_file():
            raise SystemExit(f"missing base input {name}: {p}")
    print("INPUT_SHA256 " + json.dumps({k: sha256_file(p) for k, p in paths.items()}, sort_keys=True))

    lines1 = paths["water_runs_summary_round11"].read_text().splitlines()
    if len(lines1) != 26:
        raise SystemExit(f"expected 26 CSV lines (header + 25 rows), got {len(lines1)}")
    rows1 = list(csv.DictReader(lines1))
    if len(rows1) != 25:
        raise SystemExit("expected 25 data rows in 26-line preserved summary")
    print("PRESERVED_26_LINES_BEGIN")
    for line in lines1:
        print(line)
    print("PRESERVED_26_LINES_END")

    rows2 = list(csv.DictReader(open(paths["three_seed_rollout_summary"])))
    seed_ids = sorted({r["seed"] for r in rows2 if r.get("seed")})
    if len(seed_ids) != 3:
        raise SystemExit(f"expected exactly 3 training seeds, got {seed_ids}")
    by_seed = {}
    for r in rows2:
        s = r["seed"]
        d = by_seed.setdefault(s, {
            "rows": 0, "models": set(), "val_initials": set(), "regimes": set(),
            "windows_or_nested_rows": 0, "temporal_or_nested_notes": 0,
        })
        d["rows"] += 1
        if r.get("model"): d["models"].add(r["model"])
        if r.get("val") not in (None, ""): d["val_initials"].add(r["val"])
        if r.get("regime"): d["regimes"].add(r["regime"])
        reg = (r.get("regime") or "").lower()
        src = (r.get("source_dir") or "").lower()
        if "nested" in reg or "nested" in src or "2.5ns" in reg:
            d["windows_or_nested_rows"] += 1
        if "nested" in reg or "nested" in src:
            d["temporal_or_nested_notes"] += 1
    # Explicit non-new-seed classification: all rows are assigned to one of the
    # three training seed strata; windows/initial states/temporal blocks never
    # create extra seeds and no cross-seed pool is formed.
    non_new_seed = {
        "unique_training_seeds": len(seed_ids),
        "training_seed_ids": seed_ids,
        "by_training_seed": {
            s: {
                "rows": v["rows"],
                "models": sorted(v["models"]),
                "val_initials_nested_within_seed": sorted(v["val_initials"]),
                "regimes_nested_within_seed": sorted(v["regimes"]),
                "nested_or_longer_window_rows_within_same_seed": v["windows_or_nested_rows"],
                "nested_window_note_rows_within_same_seed": v["temporal_or_nested_notes"],
            } for s, v in by_seed.items()
        },
        "note": ("nested windows (500ps inside 2.5ns), temporal blocks and VAL0/VAL600 initial states "
                 "are factors inside the same training seed, never new training seeds; statistics are "
                 "reported per training seed and never pooled across them here"),
    }
    print("TRAINING_SEED_STRATIFICATION " + json.dumps(non_new_seed, sort_keys=True))

    # Also show row counts of the preserved 25-run table by training seed, without
    # pooling metrics across seeds. Seed ID is prefixed in run_id strings.
    counts_r1 = {}
    for r in rows1:
        rid = r.get("run_id", "")
        s = next((sid for sid in seed_ids if sid in rid), "unknown")
        counts_r1[s] = counts_r1.get(s, 0) + 1
    print("PRESERVED_TABLE_ROWS_BY_TRAINING_SEED " + json.dumps(counts_r1, sort_keys=True))

    ev = [r for r in rows1 if r["run_id"] == "seed1_20261204_C_val600_500ps"]
    if len(ev) != 1:
        raise SystemExit("seed1 C VAL600 309.5 ps event row missing or duplicated")
    e = ev[0]
    if abs(float(e["event_first_sustained_exchange_ps"]) - 309.5) > 1e-9:
        raise SystemExit("seed1 C VAL600 event time mismatch")
    print("EVENT_SEED1_C_VAL600_309.5PS_SEPARATE " + json.dumps({
        "training_seed_id": "seed1_20261204",
        "run_id": e["run_id"],
        "first_sustained_exchange_ps": float(e["event_first_sustained_exchange_ps"]),
        "max_exchange_count": int(e["event_max_exchange_count"]),
        "final_exchange_count": int(e["event_final_exchange_count"]),
        "max_assigned_OH_A": float(e["event_max_assigned_OH_A"]),
        "separate_from_other_seeds_windows_and_initial_states": True,
    }, sort_keys=True))

    rows3 = list(csv.DictReader(open(paths["trajectory_consistency_summary"])))
    expected = {"seed1_B": 0.17800, "seed2_B": 0.10885, "seed3_B": 0.08021,
                "official": 0.19236, "reference_MD_192": 0.19720}
    out = {}
    for r in rows3:
        n = r["name"]
        old = float(r["D_GK_step_plateau_10_50ps"])
        new = old * 3.0
        if n not in expected or abs(new - expected[n]) > 6e-6:
            raise SystemExit(f"GK correction check failed for {n}: old={old} corrected={new} expected={expected[n]}")
        out[n] = {"base_D_GK_step_plateau_10_50ps": old,
                  "corrected_D_GK_step_plateau_10_50ps": new,
                  "expected_corrected": expected[n],
                  "seed_stratum": (n.split("_")[0] if n.startswith("seed") else
                                   ("official" if n == "official" else "reference_MD"))}
    print("CORRECTED_GK_VERIFIED " + json.dumps(out, sort_keys=True))
    print("VERIFY_DSRT_TRANSPORT_PASS True (3 training seed strata; 26 preserved lines; 309.5 ps event listed separately)")


if __name__ == "__main__":
    main()
