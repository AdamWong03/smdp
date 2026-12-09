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
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    rms = config["normalization"]["rms_targets"]
    model = RelationalTransition(config["model"], rms_targets=rms)
    model.load_state_dict(payload["model"])
    model.to(device).eval()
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
    parser.add_argument("--init-velocities", action="store_true",
                        help="sample Gaussian 300 K velocities with zero net momentum")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter, payload = load_dsrt(args.checkpoint, device)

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
        if args.zero_angular_every > 0:
            protocol["zero_momentum"] = {
                "every": args.zero_angular_every, "linear": False, "angular": True}
    if args.init_velocities:
        protocol["velocities"] = {
            "Temperature": args.temperature, "linear": True, "angular": True,
            "distribution": "gaussian"}

    forecaster = Forecast(protocol=protocol)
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
        "zero_momentum": (f"every {args.zero_angular_every}, angular only"
                          if args.ensemble == "nvt" and args.zero_angular_every > 0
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
    }
    (args.output.with_suffix(".protocol.json")).write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata), flush=True)
    forecaster.generate_trajectory()
    print("completed", flush=True)


if __name__ == "__main__":
    main()
