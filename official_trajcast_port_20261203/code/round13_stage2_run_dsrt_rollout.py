"""Run a trained DSRT checkpoint through the pinned official TrajCast Forecast engine.

Identical initial state, timestep, CSVR parameters, removed DOF and COM handling
as the published-checkpoint control.  This makes the physical comparison an
implementation-matched comparison rather than a comparison of two rollout codes.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ase.io  # noqa: E402

from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from trajcast.model.forecast_tools._momentum import ZeroMomentum  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402
from round13_model import BaselineRelationalTransition  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402


def load_dsrt(path, device, spectral_fixed_physical=False,
              spectral_system=None, spectral_phase=None,
              spectral_config_path=None,
              spectral_normalization_mode="training_cell",
              collective_position_source=None,
              collective_velocity_source=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model_config = config["model"]
    if spectral_fixed_physical:
        from spectral_fixed_physical_utils import (
            DEFAULT_CONFIG, fixed_physical_model_config, load_spectral_spec)
        if spectral_system not in {"water", "quartz"}:
            raise ValueError("--spectral-fixed-physical requires "
                             "--spectral-system water|quartz")
        cfg_path = (Path(spectral_config_path)
                    if spectral_config_path is not None else DEFAULT_CONFIG)
        if spectral_phase is None:
            spectral_phase = ("current"
                              if model_config.get("collective_context")
                              == "spectral_current" else "future")
        spec = load_spectral_spec(spectral_system, cfg_path)
        model_config = fixed_physical_model_config(
            model_config, spectral_system, phase=spectral_phase,
            config_path=cfg_path,
            normalization_mode=spectral_normalization_mode)
        payload["spectral_candidate"] = {
            "name": "spectral_fixed_physical",
            "system": spectral_system,
            "phase": spectral_phase,
            "physical_cutoff_Ainv": spec["physical_cutoff_Ainv"],
            "training_mode_count_K_train":
                spec["training_mode_count_K_train"],
            "training_cell_A": spec["training_cell_A"],
            "units": "A^-1",
            "config_file": str(cfg_path),
            "learned_weights": "original checkpoint, unchanged",
            "normalization_mode": spectral_normalization_mode,
        }
    elif spectral_normalization_mode != "training_cell":
        raise ValueError("current_cell normalization requires "
                         "--spectral-fixed-physical")
    if collective_position_source is not None or collective_velocity_source is not None:
        if model_config.get("collective_context") == "off":
            raise ValueError("collective source overrides require a model "
                             "with collective context enabled")
        model_config = dict(model_config)
        if collective_position_source is not None:
            model_config["collective_position_source"] = collective_position_source
        if collective_velocity_source is not None:
            model_config["collective_velocity_source"] = collective_velocity_source
        payload["round11_intervention"] = {
            "collective_position_source": collective_position_source,
            "collective_velocity_source": collective_velocity_source,
            "base_collective_context": config["model"].get("collective_context"),
            "base_position_source": config["model"].get("collective_position_source"),
            "base_velocity_source": config["model"].get("collective_velocity_source"),
            "ground_truth_future_used": False,
        }
    rms = config["normalization"]["rms_targets"]
    baseline = payload.get("baseline", {})
    alpha = float(baseline.get("alpha", 1.0))
    beta = float(baseline.get("beta", 1.0))
    model = BaselineRelationalTransition(model_config, rms_targets=rms,
                                         alpha=alpha, beta=beta)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    payload["round13_stage2_baseline"] = {
        "variant": baseline.get("variant"), "alpha": alpha, "beta": beta}
    return DSRTForecastAdapter(model), payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--ensemble", choices=["nvt", "nve"], required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--tdamp", type=float, default=50.0)
    parser.add_argument("--timestep", type=float, default=5.0)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-every", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--extra-dof", type=int, default=6)
    parser.add_argument("--zero-angular-every", type=int, default=100,
                        help="0 disables angular-momentum removal")
    parser.add_argument("--zero-linear-every", type=int, default=0,
                        help="0 disables linear-momentum removal")
    parser.add_argument("--init-velocities", action="store_true",
                        help="sample Gaussian 300 K velocities with zero net momentum")
    parser.add_argument("--diagnostics-log", type=Path, default=None,
                        help="optional per-step temperature/momentum/thermostat CSV")
    parser.add_argument("--diagnostics-every", type=int, default=100,
                        help="write diagnostics every N steps")
    parser.add_argument("--save-rng-at-step", type=int, default=0,
                        help="save CPU/CUDA RNG state after this step (0 disables)")
    parser.add_argument("--rng-output", type=Path, default=None,
                        help="output path for the saved RNG state")
    parser.add_argument("--save-state-at-step", type=int, default=0,
                        help="write one complete extxyz state after this step")
    parser.add_argument("--state-output", type=Path, default=None,
                        help="output path for the saved simulation state")
    parser.add_argument("--load-rng", type=Path, default=None,
                        help="restore CPU/CUDA RNG state before the rollout")
    parser.add_argument("--spectral-fixed-physical", action="store_true",
                        help="use the fixed-physical spectral operator "
                             "candidate with original checkpoint weights")
    parser.add_argument("--spectral-system", choices=["water", "quartz"],
                        default=None)
    parser.add_argument("--spectral-phase", choices=["future", "current"],
                        default=None,
                        help="override candidate phase; default follows "
                             "checkpoint collective_context")
    parser.add_argument("--spectral-config", type=Path, default=None,
                        help="explicit spectral_fixed_physical.json config")
    parser.add_argument("--spectral-normalization-mode",
                        choices=["training_cell", "current_cell"],
                        default="training_cell",
                        help="S2 training-cell K_train vs S3 current-cell K_current reconstruction normalization")
    parser.add_argument("--collective-position-source",
                        choices=["current", "proposed"], default=None,
                        help="frozen checkpoint intervention override for Fourier phase position")
    parser.add_argument("--collective-velocity-source",
                        choices=["current", "proposed"], default=None,
                        help="frozen checkpoint intervention override for collective aggregation velocity")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter, payload = load_dsrt(
        args.checkpoint, device,
        spectral_fixed_physical=args.spectral_fixed_physical,
        spectral_system=args.spectral_system,
        spectral_phase=args.spectral_phase,
        spectral_config_path=args.spectral_config,
        spectral_normalization_mode=args.spectral_normalization_mode,
        collective_position_source=args.collective_position_source,
        collective_velocity_source=args.collective_velocity_source)

    atoms = ase.io.read(str(args.initial), index=args.frame, format="extxyz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    protocol = {
        "units": "real",
        "run": args.steps,
        "temperature": args.temperature,
        "extra_dof": args.extra_dof,
        "timestep": args.timestep,
        "configuration": atoms,
        "model_type": "EfficientTrajCastModel",
        "model": adapter,
        "write": {"filename": str(args.output), "every": args.write_every},
        "device": str(device),
        "seed": args.seed,
    }
    if args.ensemble == "nvt":
        protocol["thermostat"] = {"Tdamp": args.tdamp}
        zero_linear = args.zero_linear_every > 0
        zero_angular = args.zero_angular_every > 0
        if zero_linear or zero_angular:
            # The official Forecast accepts one frequency.  When linear and
            # angular schedules differ, install a mixed module after building
            # the forecaster (linear every step, angular every N steps).
            freq = args.zero_linear_every if zero_linear else args.zero_angular_every
            protocol["zero_momentum"] = {
                "every": freq, "linear": zero_linear, "angular": zero_angular}
    if args.init_velocities:
        protocol["velocities"] = {
            "Temperature": args.temperature, "linear": True, "angular": True,
            "distribution": "gaussian"}

    forecaster = Forecast(protocol=protocol)
    if (args.ensemble == "nvt" and args.zero_linear_every > 0
            and args.zero_angular_every > 0
            and args.zero_linear_every != args.zero_angular_every):
        class _MixedMomentum(torch.nn.Module):
            def __init__(self, linear, angular, angular_every):
                super().__init__()
                self.linear = linear
                self.angular = angular
                self.angular_every = angular_every
                self.adjust_freq = 1
                self._step = 0

            def forward(self, graph):
                self._step += 1
                graph = self.linear(graph)
                if self._step % self.angular_every == 0:
                    graph = self.angular(graph)
                return graph

        linear = ZeroMomentum({"every": 1, "linear": True, "angular": False}).to(device)
        angular = ZeroMomentum({"every": 1, "linear": False, "angular": True}).to(device)
        forecaster.momentum = _MixedMomentum(
            linear, angular, args.zero_angular_every).to(device)
    initial_temperature = float(forecaster.temp(forecaster.start_graph))
    masses = forecaster.start_graph.atomic_masses.reshape(-1)
    velocities = forecaster.start_graph.velocities
    initial_com_speed = float(((masses[:, None] * velocities).sum(0) / masses.sum()).norm())
    metadata = {
        "ensemble": args.ensemble,
        "steps": args.steps,
        "timestep_fs": args.timestep,
        "duration_ps": args.steps * args.timestep / 1000.0,
        "initial_frame": args.frame,
        "initial_file": str(args.initial),
        "initial_temperature_K": initial_temperature,
        "target_temperature_K": args.temperature,
        "tdamp_fs": args.tdamp if args.ensemble == "nvt" else None,
        "extra_dof": args.extra_dof,
        "seed": args.seed,
        "zero_momentum": (
            f"every {args.zero_linear_every or args.zero_angular_every}, "
            f"linear={args.zero_linear_every > 0}, angular={args.zero_angular_every > 0}"
            if args.ensemble == "nvt" and (args.zero_linear_every > 0 or args.zero_angular_every > 0)
            else "none"),
        "init_velocities": bool(args.init_velocities),
        "output": str(args.output),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "selected_epoch": int(payload["epoch"]) + 1,
        "selected_optimizer_steps": int(payload.get("optimizer_steps", -1)),
        "checkpoint": str(args.checkpoint),
        "set_momenta": "omitted; DSRT mass-centers velocities internally",
        "initial_com_speed": initial_com_speed,
        "round13_stage2_baseline": payload.get("round13_stage2_baseline"),
    }
    if "spectral_candidate" in payload:
        metadata["spectral_candidate"] = payload["spectral_candidate"]
        metadata["spectral_operator"] = "spectral_fixed_physical"
        metadata["spectral_physical_cutoff_Ainv"] = payload[
            "spectral_candidate"]["physical_cutoff_Ainv"]
        metadata["spectral_normalization_mode_count"] = payload[
            "spectral_candidate"]["training_mode_count_K_train"]
        metadata["spectral_normalization_mode"] = payload[
            "spectral_candidate"].get("normalization_mode", "training_cell")
    if "round11_intervention" in payload:
        metadata["round11_intervention"] = payload["round11_intervention"]
    (args.output.with_suffix(".protocol.json")).write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata), flush=True)

    thermo_rows = []
    if args.diagnostics_log is not None:
        import csv
        from physics.units import KINETIC_TO_EV

        masses = forecaster.start_graph.atomic_masses.reshape(-1)
        orig_factor = None
        if forecaster.nvt:
            orig_factor = forecaster.thermo._get_rescale_factor

            def factor_logged(e_kin, step):
                alpha = orig_factor(e_kin, step)
                thermo_rows.append(float(alpha.detach().cpu()))
                return alpha

            forecaster.thermo._get_rescale_factor = factor_logged

        orig_timestep = forecaster._make_timestep

        def timestep_logged(frame, step):
            out = orig_timestep(frame, step)
            if step % args.diagnostics_every == 0:
                vel = out.velocities
                ke = 0.5 * KINETIC_TO_EV * float(
                    (masses[:, None] * vel ** 2).sum())
                momentum = (masses[:, None] * vel).sum(0)
                row = {
                    "step": step,
                    "time_ps": step * args.timestep / 1000.0,
                    "temperature_K": float(forecaster.temp(out)),
                    "kinetic_eV": ke,
                    "com_momentum_norm": float(momentum.norm()),
                    "com_speed": float(momentum.norm() / masses.sum()),
                    "thermostat_alpha": (
                        thermo_rows[-1] if thermo_rows else ""),
                }
                writer.writerow(row)
                handle.flush()
            return out

        forecaster._make_timestep = timestep_logged
        args.diagnostics_log.parent.mkdir(parents=True, exist_ok=True)
        handle = args.diagnostics_log.open("w", newline="")
        fieldnames = ["step", "time_ps", "temperature_K", "kinetic_eV",
                      "com_momentum_norm", "com_speed", "thermostat_alpha"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

    if args.load_rng is not None:
        rng = _ORIGINAL_LOAD(args.load_rng, map_location="cpu", weights_only=False)
        torch.set_rng_state(rng["cpu"])
        if torch.cuda.is_available() and "cuda" in rng:
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(json.dumps({"event": "rng_loaded", "path": str(args.load_rng)}), flush=True)

    if args.save_rng_at_step > 0 or args.save_state_at_step > 0:
        if args.save_rng_at_step > 0 and args.rng_output is None:
            raise ValueError("--save-rng-at-step requires --rng-output")
        if args.save_state_at_step > 0 and args.state_output is None:
            raise ValueError("--save-state-at-step requires --state-output")
        previous = forecaster._make_timestep

        def timestep_with_state(frame, step):
            out = previous(frame, step)
            if step == args.save_rng_at_step:
                state = {"cpu": torch.get_rng_state()}
                if torch.cuda.is_available():
                    state["cuda"] = torch.cuda.get_rng_state_all()
                args.rng_output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, args.rng_output)
                print(json.dumps({"event": "rng_saved", "step": step,
                                  "path": str(args.rng_output)}), flush=True)
            if step == args.save_state_at_step:
                atoms = out.ASEAtomsObject
                atoms.set_velocities(out.velocities.detach().cpu().numpy())
                atoms.arrays.pop("momenta", None)
                atoms.info.pop("step", None)
                atoms.info.pop("time_ps", None)
                args.state_output.parent.mkdir(parents=True, exist_ok=True)
                ase.io.write(str(args.state_output), atoms, format="extxyz")
                sidecar = {"step": int(step),
                           "time_ps": float(step * args.timestep / 1000.0),
                           "state": str(args.state_output),
                           "rng": (str(args.rng_output) if args.rng_output else None),
                           "tdamp_fs": args.tdamp,
                           "timestep_fs": args.timestep,
                           "seed": args.seed}
                args.state_output.with_suffix(".json").write_text(
                    json.dumps(sidecar, indent=2) + "\n")
                print(json.dumps({"event": "state_saved", **sidecar}), flush=True)
            return out

        forecaster._make_timestep = timestep_with_state

    try:
        forecaster.generate_trajectory()
    finally:
        if args.diagnostics_log is not None:
            handle.close()
    print("completed", flush=True)


if __name__ == "__main__":
    main()
