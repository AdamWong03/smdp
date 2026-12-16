"""Publish v1 evidence plus DSRT-C v2 spectral collective-context results."""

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
    docs = [
        "README.md", "OFFICIAL_ENVIRONMENT.md", "OFFICIAL_DATA_PROVENANCE.md",
        "MODEL_PORT.md", "TRAINING_BUDGET.md", "RESULTS.md",
        "DEVELOPMENT_6A.md", "LONG_TIME_4P5.md", "LONG_TIME_6A_MASS.md",
        "ANALYSIS_CORRECTIONS.md", "ROUND2_RESULTS.md", "PROTOCOL_AB.md",
        "CURRENT_ONLY_CONTROL.md", "RESEARCH_DECISION.md", "STATUS.md",
        "RESEARCH.md", "METHOD.md", "EXPERIMENTS.md", "WATER_RESULTS.md",
        "QUARTZ_RESULTS.md", "MECHANISM_ANALYSIS.md",
        "COMPUTATIONAL_EFFICIENCY.md", "NEXT_METHOD_V2.md",
        "METHOD_V2.md", "IMPLEMENTATION_V2.md", "INVARIANCE_TESTS_V2.md",
        "PHYSICAL_DIAGNOSTICS_V2.md", "WATER_RESULTS_V2.md",
        "QUARTZ_RESULTS_V2.md", "EFFICIENCY_V2.md", "RESEARCH_STATUS_V2.md",
        "WATER_STABILITY_DIAGNOSTICS_V2.md", "STABILITY_CONTROLS_V2.md",
        "IMPLEMENTATION_AUDIT_V2.md", "QUARTZ_ABC_ABLATION_V2.md",
        "ROUND3_REPORT.md", "RELATIVE_MOTION_LOSS_V2.md",
        "WATER_D0_D1_RESULTS_V2.md", "ROUND4_REPORT.md",
        "PROTOCOL_AUDIT_V2.md", "WATER_LOCAL_TRANSITION_V2.md",
        "ROUND5_REPORT.md", "FORMAL_EXPERIMENTS.md",
        "QUARTZ_ANALYSIS_CORRECTION_V2.md", "WATER_FORMAL_MATRIX.md",
        "QUARTZ_STABILITY_V2.md", "WATER_VDOS_SUMMARY.md",
        "QUARTZ_SCREEN_SUMMARY.md", "ROUND6_REPORT.md",
        "MOMENTUM_AUDIT_V2.md", "COM_PROTOCOL_V2.md",
        "ROUND6_QUARTZ_TABLE.md", "ROUND6_WATER_TABLE.md",
        "ROUND6_WATER_COMPARISON.md", "WATER_PROTOCOL_AUDIT_V3.md",
        "REFERENCE_MD_POTENTIAL.md", "PHYSICS_REGRESSION_TESTS.md",
        "COM_COUPLING_SUMMARY.md", "ROUND7_REPORT.md",
        "ENERGY_ANALYSIS_V2.md", "NVE_ENERGY_DRIFT.md",
        "EFFICIENCY_ROUND7.md", "ROUND7_QUARTZ_8STATE.md",
        "ROUND7_WATER_INDEPENDENT.md", "QUARTZ_FORMAL_STATS.md",
        "QUARTZ_ABC_8STATE.md", "PAPER_EVIDENCE.md", "METHODS_NMI.md",
        "SIZE_GENERALIZATION_AUDIT.md", "SIZE_GENERALIZATION_RESULTS.md",
        "WATER_RESUME_AUDIT_20261214.md", "ROUND8_WATER_2P5NS.md",
        "ROUND8_QUARTZ_15NS.md", "SUPERCELL_EVALUATION_AUDIT.md",
        "QUARTZ_RDF_REFERENCE_AUDIT.md", "COLLECTIVE_WAVEVECTOR_RESULTS.md",
        "MEDIUM_ROLLOUT_RESULTS.md", "SPECTRAL_SCALE_VALIDATION.md",
        "WATER_TWO_SEED_SYNTHESIS.md", "ROUND9_REPORT.md",
        "ROUND9_WATER_IND_2P5NS.md", "ROUND10_REPORT.md",
        "ROUND10_WATER_SUPER_500PS.md", "ROUND10_COLLECTIVE_DYNAMICS.md",
        "ROUND10_TRAINING_SEED_REPORT.md",
        "ROUND10_LOCAL_RELATION_ABLATION_AUDIT.md",
        "ROUND10_QUARTZ_FINAL.md", "ROUND10_EFFICIENCY.md",
        "PHYSICS_REGRESSION_TESTS.log", "SPECTRAL_FIXED_PHYSICAL_TESTS.log",
        "SUPERCELL_LABEL_TESTS.log", "SPECTRAL_COLLECTIVE_TESTS.log",
    ]
    for name in docs:
        copy(EXP / name, name)
    for path in sorted((EXP / "code").glob("*.py")):
        copy(path, f"code/{path.name}")
    for path in sorted((EXP / "code").glob("*.sh")):
        copy(path, f"code/{path.name}")
    for path in sorted((EXP / "code_snapshot").glob("*.py")):
        copy(path, f"code_snapshot/{path.name}")
    for path in sorted((EXP / "configs").glob("*.json")):
        copy(path, f"configs/{path.name}")
    for name in ["build_snapshot.py", "build_round2_snapshot.py",
                 "build_round3_snapshot.py"]:
        copy(EXP / name, name)

    for run, dest in [
        ("dsrt_official_water_5fs_6A_mass", "runs/6A_mass"),
        ("dsrt_official_water_5fs_6A_mass_current_only", "runs/6A_mass_current_only"),
    ]:
        for name in ["history.jsonl", "status.json", "test_metrics.json",
                     "metadata.json", "config.json"]:
            copy(EXP / "runs" / run / name, f"{dest}/{name}")
    for run in [
        "dsrt_c_v2_water_A_50k", "dsrt_c_v2_water_B_50k",
        "dsrt_c_v2_water_C_50k", "dsrt_c_v2_quartz_A_50k",
        "dsrt_c_v2_quartz_B_50k", "dsrt_c_v2_quartz_C_50k",
        "dsrt_c_v2_water_D0_20k", "dsrt_c_v2_water_D1_20k",
        "dsrt_independent_quartz_v1_seed20261213",
        "dsrt_independent_quartz_A_50k",
        "dsrt_independent_quartz_B_50k",
        "dsrt_independent_quartz_C_50k",
        "dsrt_independent_water_v1_seed20261214",
        "dsrt_independent_water_A_50k",
        "dsrt_independent_water_B_50k",
        "dsrt_independent_water_C_50k",
    ]:
        for name in ["history.jsonl", "status.json", "test_metrics.json",
                     "metadata.json", "config.json"]:
            copy(EXP / "runs" / run / name, f"runs/{run}/{name}")

    for path in sorted((EXP / "results").glob("*.json")):
        copy(path, f"results/{path.name}")
    for name in ["WATER_FORMAL_MATRIX.json", "QUARTZ_STABILITY_V2.json",
                 "WATER_VDOS_SUMMARY.json", "QUARTZ_SCREEN_SUMMARY.json",
                 "MOMENTUM_AUDIT_V2.json", "COM_COUPLING_SUMMARY.json",
                 "ROUND6_QUARTZ_TABLE.json", "ROUND6_WATER_TABLE.json",
                 "WATER_PROTOCOL_AUDIT_V3.json", "ENERGY_ANALYSIS_V2.json",
                 "NVE_ENERGY_DRIFT.json", "ROUND7_QUARTZ_8STATE.json",
                 "ROUND7_WATER_INDEPENDENT.json", "QUARTZ_FORMAL_STATS.json",
                 "QUARTZ_ABC_8STATE.json", "SIZE_GENERALIZATION_AUDIT.json",
                 "ROUND8_WATER_2P5NS.json", "ROUND8_QUARTZ_15NS.json",
                 "WATER_TWO_SEED_SYNTHESIS.json",
                 "QUARTZ_RDF_REFERENCE_AUDIT.json",
                 "FIXED_PHYSICAL_EQUIVALENCE.json",
                 "SPECTRAL_SCALE_VALIDATION.json",
                 "COLLECTIVE_WAVEVECTOR_RESULTS.json",
                 "MEDIUM_ROLLOUT_RESULTS.json",
                 "ROUND9_WATER_IND_2P5NS.json",
                 "ROUND9_WATER_IND_BOUNDARIES.json",
                 "ROUND10_WATER_SUPER_500PS_ANALYSIS.json",
                 "ROUND10_COLLECTIVE_DYNAMICS.json",
                 "ROUND10_COLLECTIVE_DYNAMICS_SUMMARY.json",
                 "ROUND10_TRAINING_SEED_SINGLE_STEP_original.json",
                 "ROUND10_TRAINING_SEED_SINGLE_STEP_independent.json",
                 "ROUND10_TRAINING_SEED_REPORT.json",
                 "ROUND10_NVT_VACF.json"]:
        copy(EXP / name, name)

    subdirs = [
        "long_4p5_val0_500ps", "long_4p5_val600_500ps",
        "long_published_val0_500ps", "long_6A_mass_val0_500ps",
        "long_6A_mass_val600_500ps", "long_6A_mass_val0_2p5ns",
        "published_nvt_100ps_v2", "dsrt4p5_nvt_100ps", "dsrt6A_nvt_100ps",
        "dsrt6A_mass_nvt_100ps", "dsrt6A_mass_nvt_10ps",
        "dsrt6A_mass_nve_10ps", "dsrt_nve_10ps", "dsrt6A_nve_10ps",
        "published_nve_10ps_v2", "protocol_published_A_100ps",
        "protocol_published_B_100ps", "dsrt6A_mass_protocolA_100ps",
        "long_6A_mass_val600_2p5ns", "quartz_30fs_full",
        "quartz_30fs_full_tdamp75", "quartz_30fs_full_tdamp75_val600",
        "quartz_30fs_full_tdamp75_val600_storedvel",
        "quartz_30fs_full_tdamp75_val300_1ns",
        "quartz_30fs_full_tdamp75_val900_1ns",
    ]
    patterns = [
        "analysis_v2.json", "analysis_v2_3d.json",
        "analysis_combined_2p5ns.json", "analysis_part1_1p43ns.json",
        "analysis_continuation2.json", "official_source_comparison*.json",
        "diffusion_3d_th*.json", "trajectory.protocol.json",
        "blocks.json", "stable_window*.json", "analysis.json",
        "endpoint_metrics*.json", "vdos_windows.json",
        "instability_diagnostics*.json", "bks_energy_samples.json",
        "analysis_15ns.json", "trajectory_15ns.protocol.json",
        "trajectory.protocol.json",
    ]
    for sub in subdirs:
        for pattern in patterns:
            for path in sorted((EXP / "results" / sub).glob(pattern)):
                # The old analysis.json is only useful for 10 ps screens; the
                # 100 ps old routine had a PBC-inflated diffusion value.
                if (path.name == "analysis.json" and "10ps" not in sub
                        and not sub.startswith("quartz")):
                    continue
                if path.name == "analysis_v2_3d.json":
                    continue
                copy(path, f"results/{sub}_{path.name}")
    for sub in ["nvt_10ps", "nve_10ps", "nvt_100ps", "nvt_500ps",
                "nvt_500ps_val0", "nvt_500ps_val600"]:
        for name in ["analysis_v2.json", "trajectory.protocol.json"]:
            copy(EXP / "results/dsrt6A_mass_current_only" / sub / name,
                 f"results/dsrt6A_mass_current_only_{sub}_{name}")
    copy(EXP / "results/dsrt6A_mass_current_only/endpoint_metrics_current_only.json",
         "results/dsrt6A_mass_current_only_endpoint_metrics.json")

    # DSRT-C v2: endpoint/analysis/instability JSONs, flattened by directory.
    for pattern in ["dsrt_c_v2_water_*/*.json", "dsrt_c_v2_water_*/*/*.json",
                    "quartz_v2_*/*.json", "water_B_controls/*/*.json",
                    "water_B_controls/*/*.csv", "water_D0_500ps_*/*.json",
                    "water_D1_500ps_*/*.json"]:
        for path in sorted((EXP / "results").glob(pattern)):
            if path.name == "analysis.json" and not path.parent.name.startswith("quartz_v2_"):
                continue
            rel = str(path.relative_to(EXP / "results")).replace("/", "_")
            copy(path, f"results/{rel}")

    # Round 5 formal Water / independent Quartz compact artifacts.
    round5_patterns = [
        "water_B_formal/*/events.json",
        "water_B_formal/*/vdos_windows.json",
        "water_B_formal/*/state_300k.json",
        "water_B_formal/*/topology_v2.json",
        "water_B_formal/*/analysis_v2_normal.json",
        "water_B_formal/*/trajectory.protocol.json",
        "water_v1_formal/*/events.json",
        "water_v1_formal/*/vdos_windows.json",
        "water_v1_formal/*/trajectory.protocol.json",
        "quartz_independent_*/*/analysis.json",
        "quartz_independent_*/*/instability.json",
        "quartz_independent_*/*/stability_v2.json",
        "quartz_independent_*/*/trajectory.protocol.json",
        "quartz_v2_*/stability_v2.json",
        "long_6A_mass_val0_2p5ns/analysis_v2.json",
        "long_6A_mass_val600_2p5ns/analysis_v2.json",
        "dsrt_c_v2_water_B/nvt_2p5ns_val0/analysis_v2.json",
        "dsrt_c_v2_water_B/nvt_2p5ns_val600/analysis_v2.json",
        "dsrt_c_v2_water_B/nvt_2p5ns_val0/events.json",
        "dsrt_c_v2_water_B/nvt_2p5ns_val600/events.json",
        "dsrt_c_v2_water_B/nvt_2p5ns_val600/local_transition_corrected.json",
    ]
    for pattern in round5_patterns:
        for path in sorted((EXP / "results").glob(pattern)):
            rel = str(path.relative_to(EXP / "results")).replace("/", "_")
            copy(path, f"results/{rel}")

    round6_patterns = [
        "round6_quartz_linear/*/com_coupling.json",
        "round6_quartz_linear/*/stability_v2.json",
        "round6_quartz_linear/*/analysis.json",
        "round6_quartz_linear/*/trajectory.protocol.json",
        "round6_water_linear/*/com_coupling.json",
        "round6_water_linear/*/analysis_v2.json",
        "round6_water_linear/*/events.json",
        "round6_water_linear/*/com_10ps.json",
        "round6_water_linear/*/trajectory.protocol.json",
        "round6_momentum_audit/*.json",
        "round6_com_existing/*.json",
        "water_B_formal/val0_seed42_frame0_2p5ns/analysis_v2.json",
        "water_B_formal/val0_seed42_frame0_2p5ns/com_coupling.json",
        "formal_round7/*",
        "round7_water_ind05/*/com_coupling.json",
        "round7_water_ind05/*/analysis_v2.json",
        "round7_water_ind05/*/events.json",
        "round7_water_ind05/*/vdos_windows.json",
        "round7_water_ind05/*/trajectory.protocol.json",
        "round7_quartz_1ns/*/com_coupling.json",
        "round7_quartz_1ns/*/stability_v2.json",
        "round7_quartz_1ns/*/analysis.json",
        "round7_quartz_1ns/*/trajectory.protocol.json",
        "round7_water_2p5ns_partial_analysis/*.json",
        "round7_water_2p5ns/*/com_coupling.json",
        "round7_water_2p5ns/*/analysis_v2.json",
        "round7_water_2p5ns/*/events.json",
        "round7_water_2p5ns/*/vdos_windows.json",
        "round7_water_2p5ns/*/normal_state/analysis_v2.json",
        "round7_quartz_15ns/*/com_coupling.json",
        "round7_quartz_15ns/*/stability_v2.json",
        "round7_quartz_15ns/*/analysis.json",
        "round7_quartz_15ns/*/trajectory.protocol.json",
        "round7_quartz_15ns/*/trajectory_part2.protocol.json",
        "round7_quartz_15ns/*/continuation.json",
        "round7_quartz_15ns_partial/*/com_coupling.json",
        "round7_water_2p5ns/*/state_300k.json",
        "round7_quartz_15ns/*/state_250k.json",
        "round7_quartz_15ns/*/state_375k.json",
        "round9_water_ind_2p5ns/*/com_coupling.json",
        "round9_water_ind_2p5ns/*/analysis_v2.json",
        "round9_water_ind_2p5ns/*/events.json",
        "round9_water_ind_2p5ns/*/vdos_windows.json",
        "round9_water_ind_2p5ns/*/normal_state/analysis_v2.json",
        "round9_water_ind_2p5ns/*/trajectory_part1.protocol.json",
        "round9_water_ind_2p5ns/*/trajectory_part2.protocol.json",
        "round9_water_ind_2p5ns/*/state_250k.json",
        "round9_water_ind_2p5ns/*/state_500k.json",
        "round10_training_seed_nvt/*/analysis_v2.json",
        "round10_training_seed_nvt/*/com_coupling.json",
        "round10_training_seed_nvt/*/events.json",
        "round10_training_seed_nvt/*/trajectory.protocol.json",
        "round10_water_super_500ps/*/trajectory.protocol.json",
        "round10_water_super_500ps/*/diagnostics.csv",
        "round10_water_formal_bc/*/analysis_v2.json",
        "round10_water_formal_bc/*/com_coupling.json",
        "round10_water_formal_bc/*/events.json",
        "round10_water_formal_bc/*/vdos_windows.json",
        "round10_water_formal_bc/*/trajectory.protocol.json",
        "round10_water_super_extension/*/trajectory.protocol.json",
    ]
    for pattern in ["reference_md/analysis.*.json", "reference_md/in.*",
                    "reference_md/data.*", "reference_md/out.*.short*",
                    "reference_md/log.*.short*", "reference_md/bad_units/in.*",
                    "reference_md/bad_units/log.*", "reference_md/bad_units/out.*",
                    "reference_md/out.water.nvt_2p5ns_fixed",
                    "reference_md/log.water.nvt_2p5ns_fixed",
                    "reference_md/analysis.water.nvt_2p5ns_msd.json"]:
        for path in sorted((EXP / pattern).parent.glob(Path(pattern).name)):
            copy(path, f"reference_md/{path.name}")
    for pattern in round6_patterns:
        for path in sorted((EXP / "results").glob(pattern)):
            if path.suffix == ".json" and path.stat().st_size > 20_000_000:
                continue
            rel = str(path.relative_to(EXP / "results")).replace("/", "_")
            copy(path, f"results/{rel}")

    # Round 8: compact size-generalization assets and in-progress summaries.
    sg = EXP / "size_generalization"
    for pattern in ["*.json", "*.tsv", "legacy_wrong_velocity_labels/*.json",
                    "in.*_super_eq", "in.quartz_original_short",
                    "data.water_super", "data.super.*.eq",
                    "*_super_initial.extxyz"]:
        for path in sorted(sg.glob(pattern)):
            if path.stat().st_size > 20_000_000:
                continue
            rel = path.relative_to(sg)
            copy(path, f"size_generalization/{rel}")

    large = json.loads((SNAP / "LARGE_ARTIFACTS.json").read_text())
    large["created"] = "2026-12-12T00:00:00+00:00"
    large["official_checkpoint"]["source_state_dict"] = {
        "path": str(OFFICIAL / "state_dict_e3nn.pt"),
        "size_bytes": (OFFICIAL / "state_dict_e3nn.pt").stat().st_size,
        "sha256": sha(OFFICIAL / "state_dict_e3nn.pt"),
        "repo": "ibm-research/trajcast.models-arxiv2025",
        "revision": "621f5933a1020c68ab7f9bc5071b1362499bbfa7",
    }
    for name, path in [
        ("dsrt_6A_mass_best", EXP / "runs/dsrt_official_water_5fs_6A_mass/best.pt"),
        ("dsrt_6A_mass_last", EXP / "runs/dsrt_official_water_5fs_6A_mass/last.pt"),
        ("dsrt_6A_mass_current_only_best",
         EXP / "runs/dsrt_official_water_5fs_6A_mass_current_only/best.pt"),
        ("dsrt_6A_mass_current_only_last",
         EXP / "runs/dsrt_official_water_5fs_6A_mass_current_only/last.pt"),
        ("dsrt_quartz_30fs_best",
         EXP / "runs/dsrt_official_quartz_30fs_4p5_mass/best.pt"),
        ("dsrt_quartz_30fs_last",
         EXP / "runs/dsrt_official_quartz_30fs_4p5_mass/last.pt"),
    ]:
        if path.exists():
            large["checkpoints"][name] = {
                "path": str(path), "size_bytes": path.stat().st_size,
                "sha256": sha(path)}
    for run in [
        "dsrt_c_v2_water_A_50k", "dsrt_c_v2_water_B_50k",
        "dsrt_c_v2_water_C_50k", "dsrt_c_v2_quartz_A_50k",
        "dsrt_c_v2_quartz_B_50k", "dsrt_c_v2_quartz_C_50k",
        "dsrt_c_v2_water_D0_20k", "dsrt_c_v2_water_D1_20k",
        "dsrt_independent_quartz_v1_seed20261213",
        "dsrt_independent_quartz_A_50k",
        "dsrt_independent_quartz_B_50k",
        "dsrt_independent_quartz_C_50k",
        "dsrt_independent_water_v1_seed20261214",
        "dsrt_independent_water_A_50k",
        "dsrt_independent_water_B_50k",
        "dsrt_independent_water_C_50k",
    ]:
        for name in ["best.pt", "last.pt"]:
            path = EXP / "runs" / run / name
            if path.exists():
                large["checkpoints"][f"{run}_{name[:-3]}"] = {
                    "path": str(path), "size_bytes": path.stat().st_size,
                    "sha256": sha(path)}
    trajectories = [
        ("long_6A_mass_val0_2p5ns_part1",
         EXP / "results/long_6A_mass_val0_2p5ns/trajectory.extxyz"),
        ("long_6A_mass_val0_2p5ns_continuation2",
         EXP / "results/long_6A_mass_val0_2p5ns/continuation2.extxyz"),
        ("long_6A_mass_val0_2p5ns_continuation4",
         EXP / "results/long_6A_mass_val0_2p5ns/continuation4.extxyz"),
        ("protocol_published_A_100ps",
         EXP / "results/protocol_published_A_100ps/trajectory.extxyz"),
        ("protocol_published_B_100ps",
         EXP / "results/protocol_published_B_100ps/trajectory.extxyz"),
        ("dsrt6A_mass_protocolA_100ps",
         EXP / "results/dsrt6A_mass_protocolA_100ps/trajectory.extxyz"),
        ("long_6A_mass_val600_2p5ns",
         EXP / "results/long_6A_mass_val600_2p5ns/trajectory.extxyz"),
        ("quartz_30fs_full_15ns",
         EXP / "results/quartz_30fs_full/trajectory.extxyz"),
        ("dsrt6A_mass_current_only_val0_500ps",
         EXP / "results/dsrt6A_mass_current_only/nvt_500ps_val0/trajectory.extxyz"),
        ("quartz_30fs_full_tdamp75_15ns_combined",
         EXP / "results/quartz_30fs_full_tdamp75/trajectory_15ns_combined.extxyz"),
        ("quartz_30fs_full_tdamp75_val600_15ns_combined",
         EXP / "results/quartz_30fs_full_tdamp75_val600/trajectory_15ns_combined.extxyz"),
        ("quartz_30fs_full_tdamp75_val600_storedvel_1ns",
         EXP / "results/quartz_30fs_full_tdamp75_val600_storedvel/trajectory.extxyz"),
        ("quartz_30fs_full_tdamp75_val300_1ns",
         EXP / "results/quartz_30fs_full_tdamp75_val300_1ns/trajectory.extxyz"),
        ("quartz_30fs_full_tdamp75_val900_1ns",
         EXP / "results/quartz_30fs_full_tdamp75_val900_1ns/trajectory.extxyz"),
        ("dsrt_c_v2_water_A_100ps",
         EXP / "results/dsrt_c_v2_water_A/nvt_100ps/trajectory.extxyz"),
        ("dsrt_c_v2_water_B_100ps",
         EXP / "results/dsrt_c_v2_water_B/nvt_100ps/trajectory.extxyz"),
        ("dsrt_c_v2_water_B_500ps_val0",
         EXP / "results/dsrt_c_v2_water_B/nvt_500ps_val0/trajectory.extxyz"),
        ("dsrt_c_v2_water_B_500ps_val600",
         EXP / "results/dsrt_c_v2_water_B/nvt_500ps_val600/trajectory.extxyz"),
        ("dsrt_c_v2_water_B_2p5ns_val0",
         EXP / "results/dsrt_c_v2_water_B/nvt_2p5ns_val0/trajectory.extxyz"),
        ("dsrt_c_v2_water_B_2p5ns_val600",
         EXP / "results/dsrt_c_v2_water_B/nvt_2p5ns_val600/trajectory.extxyz"),
        ("dsrt_c_v2_water_C_500ps_val0",
         EXP / "results/dsrt_c_v2_water_C/nvt_500ps_val0/trajectory.extxyz"),
        ("quartz_v2_B_val300_15ns",
         EXP / "results/quartz_v2_B_val300_15ns/trajectory.extxyz"),
        ("quartz_v2_B_val600_15ns",
         EXP / "results/quartz_v2_B_val600_15ns/trajectory.extxyz"),
        ("quartz_v2_B_val0_15ns",
         EXP / "results/quartz_v2_B_val0_15ns/trajectory.extxyz"),
        ("quartz_v2_B_val900_15ns",
         EXP / "results/quartz_v2_B_val900_15ns/trajectory.extxyz"),
        ("water_B_control_B0",
         EXP / "results/water_B_controls/B0/trajectory.extxyz"),
        ("water_B_control_B2",
         EXP / "results/water_B_controls/B2/trajectory.extxyz"),
        ("water_B_control_B0late",
         EXP / "results/water_B_controls/B0late/trajectory.extxyz"),
        ("water_B_control_replay_failed_partial",
         EXP / "results/water_B_controls/replay_failed/trajectory.extxyz"),
        ("quartz_v2_C_val300_15ns",
         EXP / "results/quartz_v2_C_val300_15ns/trajectory.extxyz"),
        ("quartz_v2_C_val600_15ns",
         EXP / "results/quartz_v2_C_val600_15ns/trajectory.extxyz"),
        ("water_D0_500ps_val0",
         EXP / "results/water_D0_500ps_val0/trajectory.extxyz"),
        ("water_D0_500ps_val600",
         EXP / "results/water_D0_500ps_val600/trajectory.extxyz"),
        ("water_D1_500ps_val0",
         EXP / "results/water_D1_500ps_val0/trajectory.extxyz"),
        ("water_D1_500ps_val600",
         EXP / "results/water_D1_500ps_val600/trajectory.extxyz"),
    ]
    for path in sorted((EXP / "results/water_B_formal").glob("*/trajectory.extxyz")):
        trajectories.append((f"water_B_formal_{path.parent.name}", path))
    for path in sorted((EXP / "results/water_B_formal").glob("*/state_300k.extxyz")):
        trajectories.append((f"water_B_formal_{path.parent.name}_state_300k", path))
    for path in sorted((EXP / "results/water_v1_formal").glob("*/trajectory.extxyz")):
        trajectories.append((f"water_v1_formal_{path.parent.name}", path))
    for tag in ("A", "B", "C"):
        for path in sorted((EXP / "results").glob(
                f"quartz_independent_{tag}_val*_1ns/trajectory.extxyz")):
            trajectories.append((f"quartz_independent_{tag}_{path.parent.name}", path))
    for path in sorted((EXP / "results").glob(
            "quartz_independent_B_val*_15ns/trajectory.extxyz")):
        trajectories.append((f"quartz_independent_B_{path.parent.name}", path))
    for path in sorted((EXP / "results").glob(
            "round6_quartz_linear/*/trajectory.extxyz")):
        trajectories.append((f"{path.parent.name}_linear", path))
    for path in sorted((EXP / "results").glob(
            "round6_water_linear/*/trajectory.extxyz")):
        trajectories.append((f"{path.parent.name}_linear", path))
    for path in sorted((EXP / "results").glob(
            "water_B_formal/val0_seed42_frame0_2p5ns/trajectory.extxyz")):
        trajectories.append(("water_B_val0_seed42_frame0_2p5ns", path))
    for path in sorted((EXP / "reference_md").glob("traj.*")):
        if path.is_file():
            trajectories.append((f"reference_md_{path.name}", path))

    for name, path in trajectories:
        if path.exists():
            size = path.stat().st_size
            old = large["trajectories"].get(name)
            if old and old.get("size_bytes") == size and old.get("sha256"):
                continue
            if "badunfix" in name:
                large["trajectories"][name] = {
                    "path": str(path), "size_bytes": size, "sha256": None,
                    "note": "invalid old unfixed-thermostat partial; metadata only"}
                continue
            if size > 8_000_000_000:
                large["trajectories"][name] = {
                    "path": str(path), "size_bytes": size, "sha256": None,
                    "note": "SHA-256 omitted for a >8 GB Round-5 artifact; "
                            "size is recorded and the path is preserved"}
                continue
            large["trajectories"][name] = {
                "path": str(path), "size_bytes": size, "sha256": sha(path)}
    (SNAP / "LARGE_ARTIFACTS.json").write_text(json.dumps(large, indent=2) + "\n")

    files = {}
    for path in sorted(SNAP.rglob("*")):
        if not path.is_file() or path.name in {"MANIFEST.json", "CHECKSUMS.sha256"}:
            continue
        rel = str(path.relative_to(SNAP))
        files[rel] = {"size_bytes": path.stat().st_size, "sha256": sha(path)}
    manifest = {"experiment": EXP.name, "date": "2026-12-12", "files": files}
    (SNAP / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksums = [f"{item['sha256']}  ./{rel}" for rel, item in files.items()]
    checksums.append(f"{sha(SNAP / 'MANIFEST.json')}  ./MANIFEST.json")
    (SNAP / "CHECKSUMS.sha256").write_text("\n".join(checksums) + "\n")
    print("files", len(files), "snapshot MB",
          round(sum(v["size_bytes"] for v in files.values()) / 1e6, 1))


if __name__ == "__main__":
    main()
