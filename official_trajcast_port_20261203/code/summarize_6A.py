"""Assemble the machine-readable 6 A development comparison."""

import json
from pathlib import Path

import numpy as np

EXP = Path("/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203")
OUT = EXP / "results/physical_comparison_6A.json"


def load(path):
    return json.loads((EXP / path).read_text())


def rdf_rmse(d, pair):
    r = np.array(d["rdf"][pair]["r_A"])
    g = np.array(d["rdf"][pair]["g"])
    rr = np.array(d["reference"]["rdf"][pair]["r_A"])
    rg = np.array(d["reference"]["rdf"][pair]["g"])
    mask = (r > 1.2) & (r < 8.0)
    return float(np.sqrt(np.mean((g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))


def entry(path):
    d = load(path)
    return {
        "temperature_K": {k: d["temperature_K"][k] for k in
                          ["production_mean", "production_std",
                           "production_min", "production_max"]},
        "kinetic_partition_eV": d["kinetic_partition_eV"],
        "geometry": d["geometry"],
        "rdf_rmse": {p: rdf_rmse(d, p) for p in ["O-O", "O-H", "H-H"]},
        "diffusion_fit": d["diffusion"]["fit"],
    }


result = {
    "endpoint": {
        "published": load("results/published_endpoint_test.json")["metrics"],
        "dsrt_4p5_mass": load("runs/dsrt_official_water_5fs/test_metrics.json"),
        "dsrt_6p0_unweighted": load("runs/dsrt_official_water_5fs_6A_unweighted/test_metrics.json"),
        "dsrt_6p0_per_species": load("results/dsrt_6A_endpoint_test_perspecies.json"),
        "dsrt_4p5_per_species": load("results/dsrt_endpoint_test_perspecies.json"),
    },
    "nvt_10ps_seed42": {
        "published_v2": entry("results/published_nvt_10ps_v2/analysis.json"),
        "dsrt_6p0": entry("results/dsrt6A_nvt_10ps/analysis.json"),
    },
    "nve_10ps_seed42": {
        "published_v2": entry("results/published_nve_10ps_v2/analysis.json"),
        "dsrt_6p0": entry("results/dsrt6A_nve_10ps/analysis.json"),
    },
    "nvt_100ps": {
        "published_v2": entry("results/published_nvt_100ps_v2/analysis.json"),
        "dsrt_6p0": entry("results/dsrt6A_nvt_100ps/analysis.json"),
        "dsrt_4p5_mass": entry("results/dsrt4p5_nvt_100ps/analysis.json"),
        "blocks": {
            "published": load("results/published_nvt_100ps_v2/blocks.json")["blocks"],
            "dsrt_6p0": load("results/dsrt6A_nvt_100ps/blocks.json")["blocks"],
            "dsrt_4p5_mass": load("results/dsrt4p5_nvt_100ps/blocks.json")["blocks"],
        },
    },
    "timing": {
        "model_only_matched_precision": load("results/matched_inference_6A_precision.json"),
        "full_step_native": load("results/matched_full_step_timing.json"),
        "full_step_fp64": load("results/matched_full_step_timing_fp64.json"),
    },
    "protocol_audit": load("results/rollout_protocol_audit.json"),
    "objective_check": load("results/objective_check_6A.json"),
}
OUT.write_text(json.dumps(result, indent=2) + "\n")
print("wrote", OUT, OUT.stat().st_size)
