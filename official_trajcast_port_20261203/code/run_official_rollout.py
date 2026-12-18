"""Run the published TrajCast Water checkpoint with the pinned official Forecast engine.

The initial state is an official test frame (positions and velocities are read from
the extxyz arrays, not ASE's momenta alias).  NVT uses the official CSVR thermostat
with Tdamp = 50 fs (10 x the 5 fs horizon), 300 K target and 6 removed DOF, matching
the strongest setting recommended for large horizons in the supplementary.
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

import ase.io  # noqa: E402

from trajcast.model.forecast import Forecast  # noqa: E402
from trajcast.model.forecast_tools._momentum import ZeroMomentum  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--ensemble", choices=["nvt", "nve"], required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--tdamp", type=float, default=50.0)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-every", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--zero-linear-every", type=int, default=0,
                        help="Linear momentum removal cadence (0=off; native default off)")
    parser.add_argument("--zero-angular-every", type=int, default=100,
                        help="Angular momentum removal cadence (0=off; native default 100)")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    state = payload["model"]
    config["avg_num_neighbors"] = float(state["avg_num_neighbors"])
    model = EfficientTrajCastModel(
        config=config,
        rms_targets=payload["rms_targets"],
        mean_targets=[0.0, 0.0],
    )
    model.load_state_dict(state, strict=True)

    atoms = ase.io.read(str(args.initial), index=args.frame, format="extxyz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    protocol = {
        "units": "real",
        "run": args.steps,
        "temperature": args.temperature,
        "extra_dof": 6,
        "timestep": 5.0,
        "configuration": atoms,
        "model_type": "EfficientTrajCastModel",
        "model": model,
        "write": {"filename": str(args.output), "every": args.write_every},
        "device": str(device),
        "seed": args.seed,
    }
    if args.ensemble == "nvt":
        protocol["thermostat"] = {"Tdamp": args.tdamp}
        zero_linear = args.zero_linear_every > 0
        zero_angular = args.zero_angular_every > 0
        if zero_linear or zero_angular:
            # Official Forecast accepts one frequency.  When linear and
            # angular schedules differ, install a mixed module after building
            # the forecaster (linear every step, angular every N steps).
            freq = args.zero_linear_every if zero_linear else args.zero_angular_every
            protocol["zero_momentum"] = {
                "every": freq, "linear": zero_linear, "angular": zero_angular}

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
        "timestep_fs": 5.0,
        "duration_ps": args.steps * 5.0 / 1000.0,
        "initial_frame": args.frame,
        "initial_file": str(args.initial),
        "initial_temperature_K": initial_temperature,
        "target_temperature_K": args.temperature,
        "tdamp_fs": args.tdamp if args.ensemble == "nvt" else None,
        "extra_dof": 6,
        "seed": args.seed,
        "zero_momentum": (
            f"mixed: linear every {args.zero_linear_every}, angular every {args.zero_angular_every}"
            if (args.ensemble == "nvt" and args.zero_linear_every > 0 and args.zero_angular_every > 0
                and args.zero_linear_every != args.zero_angular_every)
            else ("every 100, angular only" if args.ensemble == "nvt" else "none")),
        "zero_linear_every": args.zero_linear_every,
        "zero_angular_every": args.zero_angular_every,
        "output": str(args.output),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "set_momenta": "omitted; published ConservationLayer buffers already zero",
        "initial_com_speed": initial_com_speed,
    }
    (args.output.with_suffix(".protocol.json")).write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata), flush=True)
    forecaster.generate_trajectory()
    print("completed", flush=True)


if __name__ == "__main__":
    main()
