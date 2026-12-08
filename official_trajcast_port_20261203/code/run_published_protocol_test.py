"""Published-checkpoint protocol sensitivity for the Figure 4 diffusion test."""

import argparse
import json
import sys
from pathlib import Path

import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")

import ase.io  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--extra-dof", type=int, default=3)
    parser.add_argument("--zero-angular", action="store_true")
    parser.add_argument("--init-velocities", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"], strict=True)
    atoms = ase.io.read(str(args.initial), index=args.frame, format="extxyz")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    protocol = {
        "units": "real", "run": args.steps, "temperature": 300.0,
        "extra_dof": args.extra_dof, "timestep": 5.0,
        "configuration": atoms, "model_type": "EfficientTrajCastModel",
        "model": model, "thermostat": {"Tdamp": 50.0},
        "write": {"filename": str(output), "every": 1},
        "device": str(device), "seed": args.seed,
    }
    if args.zero_angular:
        protocol["zero_momentum"] = {"every": 100, "linear": False, "angular": True}
    if args.init_velocities:
        protocol["velocities"] = {
            "Temperature": 300, "linear": True, "angular": True,
            "distribution": "gaussian",
        }
    forecaster = Forecast(protocol=protocol)
    metadata = {
        "checkpoint": str(args.checkpoint), "steps": args.steps,
        "extra_dof": args.extra_dof, "temperature_dof": int(3 * 192 - args.extra_dof),
        "zero_angular": args.zero_angular, "init_velocities": args.init_velocities,
        "seed": args.seed, "initial_temperature_K": float(forecaster.temp(forecaster.start_graph)),
        "set_momenta": "omitted; published ConservationLayer zeros linear momentum",
        "output": str(output), "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    output.with_suffix(".protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    forecaster.generate_trajectory()
    print("completed", flush=True)


if __name__ == "__main__":
    main()
