"""Build results/round11/water_three_seed/ summary tables and paired diffs."""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round11/water_three_seed"
OUT.mkdir(parents=True, exist_ok=True)
PLOT = ROOT / "results/round11/plot_data"
AUD = ROOT / "results/paper_results_audit"
D_REF = 0.189463


def jload(p):
    return json.loads(Path(p).read_text())


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# copy audited existing two-seed summaries (small/medium CSV+JSON)
for name in ["water_05ns_summary.csv", "water_05ns_summary.json",
             "water_25ns_summary.csv", "water_25ns_summary.json",
             "water_25ns_normal_state.csv", "water_25ns_normal_state.json",
             "water_05ns_events.csv", "water_25ns_events.csv"]:
    src = AUD / name
    if src.exists():
        shutil.copy2(src, OUT / name)

# consolidated per-run summary from Round11 plot_data
if (PLOT / "water_runs_summary.csv").exists():
    shutil.copy2(PLOT / "water_runs_summary.csv", OUT / "water_runs_summary_round11.csv")

# paired differences from water_runs_summary.csv
rows = list(csv.DictReader(open(PLOT / "water_runs_summary.csv"))) if (PLOT / "water_runs_summary.csv").exists() else []
by = {(r["seed"], r["regime"], r["model"], str(r["val"])): r for r in rows if r.get("status") == "completed"}


def fnum(r, k):
    v = r.get(k)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except Exception:
        return None


paired = []
for regime in ["500ps", "2.5ns"]:
    for seed in ["seed1_20261204", "seed2_20261214"]:
        val_key = None
        for v in ["0", "600"]:
            models = ["A", "B", "C"] if regime == "500ps" else ["B", "C"]
            for full, short in [("B", "A"), ("C", "A"), ("B", "C")]:
                if full not in models or short not in models:
                    continue
                ra = by.get((seed, regime, full, v))
                rb = by.get((seed, regime, short, v))
                if not ra or not rb:
                    continue
                row = {"regime": regime, "seed": seed, "val": int(v),
                       "comparison": f"{full}_minus_{short}",
                       "n_pairs": 1,
                       "D_block_full_A2_per_ps": fnum(ra, "block_D_mean_A2_per_ps"),
                       "D_block_short_A2_per_ps": fnum(rb, "block_D_mean_A2_per_ps"),
                       "delta_D_block_A2_per_ps": (None if fnum(ra, "block_D_mean_A2_per_ps") is None or fnum(rb, "block_D_mean_A2_per_ps") is None
                                                   else fnum(ra, "block_D_mean_A2_per_ps") - fnum(rb, "block_D_mean_A2_per_ps")),
                       "delta_abs_D_error_vs_0.189463": (None if fnum(ra, "D_absolute_error_vs_0.189463") is None or fnum(rb, "D_absolute_error_vs_0.189463") is None
                                                         else fnum(ra, "D_absolute_error_vs_0.189463") - fnum(rb, "D_absolute_error_vs_0.189463")),
                       "delta_KE_total_eV": (None if fnum(ra, "KE_total_eV") is None or fnum(rb, "KE_total_eV") is None else fnum(ra, "KE_total_eV") - fnum(rb, "KE_total_eV")),
                       "delta_KE_internal_eV": (None if fnum(ra, "KE_internal_eV") is None or fnum(rb, "KE_internal_eV") is None else fnum(ra, "KE_internal_eV") - fnum(rb, "KE_internal_eV")),
                       "delta_RDF_RMSE_O-O": (None if fnum(ra, "rdf_rmse_O-O") is None or fnum(rb, "rdf_rmse_O-O") is None else fnum(ra, "rdf_rmse_O-O") - fnum(rb, "rdf_rmse_O-O")),
                       "event_full": ra.get("event_first_sustained_exchange_ps"),
                       "event_short": rb.get("event_first_sustained_exchange_ps"),
                       "source_full": ra.get("analysis_json"),
                       "source_short": rb.get("analysis_json")}
                paired.append(row)
write_csv(OUT / "paired_differences_two_seed.csv", paired)

# third seed status snapshot
run = ROOT / "runs/dsrt_round11_water_v1_seed20261218"
hist = []
if (run / "history.jsonl").exists():
    for line in (run / "history.jsonl").open():
        try:
            hist.append(json.loads(line))
        except Exception:
            pass
tm = jload(run / "test_metrics.json") if (run / "test_metrics.json").exists() else None
third = {
    "pre_registered_seed": 20261218,
    "config": "configs/dsrt_round11_water_v1_seed20261218.json",
    "base_run": "runs/dsrt_round11_water_v1_seed20261218",
    "base_status": "completed_with_test_metrics" if tm else ("running_training" if hist else "not_started"),
    "base_epochs_done": len(hist),
    "base_epochs_target": 400,
    "base_latest_epoch": hist[-1].get("epoch") if hist else None,
    "base_latest_optimizer_steps": hist[-1].get("optimizer_steps") if hist else None,
    "base_latest_epoch_seconds": hist[-1].get("epoch_seconds") if hist else None,
    "base_test_metrics_present": bool(tm),
    "continuation_configs": {k: f"configs/round11_water_{k}_seed20261218_50k.json" for k in ["A", "B", "C"]},
    "continuation_runs": {k: f"runs/round11_water_{k}_seed20261218_50k" for k in ["A", "B", "C"]},
    "planned_rollouts": {
        "A": ["VAL0 500 ps", "VAL600 500 ps"],
        "B": ["VAL0 2.5 ns with nested 500 ps window/state/RNG at 500 ps", "VAL600 2.5 ns with nested 500 ps window/state/RNG at 500 ps"],
        "C": ["VAL0 2.5 ns with nested 500 ps window/state/RNG at 500 ps", "VAL600 2.5 ns with nested 500 ps window/state/RNG at 500 ps"],
    },
    "watcher": "code/round11_watch_third_seed.sh",
    "notes": "No third-seed scientific result exists yet at snapshot time; base training must finish and A/B/C continuations/rollouts are queued. Do not treat planned third-seed results as completed.",
    "snapshot_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
(OUT / "third_seed_status.json").write_text(json.dumps(third, indent=2) + "\n")
(OUT / "README.md").write_text(
    "# Round-11 Water three-seed results directory\n\n"
    "- `water_05ns_summary.*`, `water_25ns_summary.*`, `water_25ns_normal_state.*`: "
    "audited two completed training-seed summaries (copied from `results/paper_results_audit/`).\n"
    "- `water_runs_summary_round11.csv`: consolidated per-trajectory Round-11 status/summary "
    "(includes Round-10 VAL300/VAL900 controls and Round-11 discoveries; running/unavailable entries marked).\n"
    "- `paired_differences_two_seed.csv`: within-seed/within-initial-state paired B-A, C-A, B-C "
    "differences for 0.5 ns and 2.5 ns completed runs (descriptive; no significance test; temporal blocks not replicates).\n"
    "- `third_seed_status.json`: pre-registered third-seed config/run status snapshot; running/incomplete "
    "at snapshot time (no fabricated results).\n"
    "- Continuous D/VDOS/MSD data are in `results/round11/plot_data/`.\n"
)
print("wrote", OUT, "paired rows", len(paired), "third seed", third["base_status"], third["base_epochs_done"])
