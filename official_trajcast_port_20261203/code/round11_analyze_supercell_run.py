"""Round-11 supercell single-run analysis using the frozen Round-10 definitions.

Usage:
  round11_analyze_supercell_run.py --label LABEL --trajectory PATH --out JSON
        [--cache-npz results/round10_super500_cache/fixed_B.npz]
        [--start-ps 20 --stop-ps 400]
Imports the exact analyze() implementation from
analyze_round10_water_super_500ps.py (RDF, KE partition, MSD/block D, COM VACF,
topology events).  When --cache-npz is provided, the previously sampled 0.1 ps
arrays (q,v,cell,mask,dt_ps) are used directly instead of re-reading the large
extxyz.  Window metrics below 1/formal diffusion block are labeled; for windows
shorter than 100 ps, block-D is expected to be None/not estimable and must not
be interpreted as a formal diffusion coefficient.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, str(ROOT))
from analyze_collective_dynamics_v2 import sample_extxyz  # noqa: E402
from analyze_round10_water_super_500ps import analyze  # noqa: E402

REF_JSON = EXP / "size_generalization/water_super_reference.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--raw-dt-ps", type=float, default=0.005)
    ap.add_argument("--start-ps", type=float, default=0.0)
    ap.add_argument("--stop-ps", type=float, default=0.0)
    ap.add_argument("--cache-npz", type=Path, default=None)
    args = ap.parse_args()
    ref = json.load(open(REF_JSON))
    ref_rdf = ref["rdf"]
    if args.cache_npz is not None and args.cache_npz.exists():
        d = np.load(args.cache_npz)
        q, v, cell, mask, dt_ps = (d["q"], d["v"], d["cell"], d["mask"],
                                   float(d["dt_ps"]))
        print("loaded cache", args.cache_npz, q.shape, dt_ps, flush=True)
    else:
        q, v, cell, mask, dt_ps = sample_extxyz(
            Path(args.trajectory), args.stride, args.raw_dt_ps, 8)
        print("loaded sampled extxyz", q.shape, dt_ps, flush=True)
    if args.stop_ps > 0 or args.start_ps > 0:
        times = np.arange(len(q)) * dt_ps
        stop = args.stop_ps if args.stop_ps > 0 else times[-1]
        sel = (times >= args.start_ps - 1e-9) & (times <= stop + 1e-9)
        q, v = q[sel], v[sel]
        print("window", args.start_ps, stop, "n", len(q), flush=True)
    result = analyze(args.label, q, v, cell, mask, dt_ps, ref_rdf, {})
    result["source_trajectory"] = str(args.trajectory)
    result["source_cache_npz"] = (str(args.cache_npz) if args.cache_npz else None)
    dur = float((len(q) - 1) * dt_ps)
    result["analysis_window_ps"] = [float(args.start_ps),
                                    float(args.stop_ps if args.stop_ps > 0 else dur)]
    if dur < 100.0 - 1e-9:
        # Do not present formal 100 ps block-D equivalents for short windows.
        result["oxygen_msd"]["blocks"]["formal_block_D_estimable"] = False
        result["oxygen_msd"]["blocks"]["note"] = (
            "window shorter than 100 ps formal block; any block-D/fit fields "
            "are not valid normal-state 100 ps block-D equivalents")
        result["oxygen_msd"]["fits"] = []
        result["oxygen_msd"]["blocks"]["D_mean_A2_per_ps"] = None
        result["oxygen_msd"]["blocks"]["D_std_A2_per_ps"] = None
        result["oxygen_msd"]["blocks"]["D_values_A2_per_ps"] = []
        result["oxygen_msd"]["blocks"]["n_blocks"] = 0
    else:
        result["oxygen_msd"]["blocks"]["formal_block_D_estimable"] = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["duration_ps", "T_K",
                                             "RDF_RMSE_vs_reference",
                                             "kinetic_partition_eV",
                                             "topology_events"]}, indent=2))


if __name__ == "__main__":
    main()
