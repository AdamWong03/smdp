"""Time full autonomous Forecast steps for published and 6 A DSRT."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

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
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402

INITIAL = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz"


def load_official(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return DSRTForecastAdapter(model.to(device).eval())


def make_forecast(model, atoms, device):
    protocol = {
        "units": "real", "run": 100, "temperature": 300.0, "extra_dof": 6,
        "timestep": 5.0, "configuration": atoms,
        "model_type": "EfficientTrajCastModel", "model": model,
        "thermostat": {"Tdamp": 50.0},
        "zero_momentum": {"every": 100, "linear": False, "angular": True},
        "device": str(device), "seed": 42,
    }
    return Forecast(protocol=protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-checkpoint", type=Path, required=True)
    parser.add_argument("--dsrt-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--dsrt-float64", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    atoms = ase.io.read(INITIAL, index=0, format="extxyz")
    result = {"device": torch.cuda.get_device_name(device), "steps": args.steps, "models": {}}
    for label, loader, path, dtype in [
        ("official", load_official, args.official_checkpoint, torch.float64),
        ("dsrt", load_dsrt, args.dsrt_checkpoint, torch.float32),
    ]:
        if label == "dsrt" and args.dsrt_float64:
            dtype = torch.float64
        torch.set_default_dtype(dtype)
        model = loader(path, device)
        if label == "dsrt" and args.dsrt_float64:
            model = model.double()
        forecaster = make_forecast(model, atoms, device)
        frame = forecaster.start_graph
        for step in range(1, 4):
            frame = forecaster._make_timestep(frame, step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times = []
        for step in range(4, 4 + args.steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            frame = forecaster._make_timestep(frame, step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        mean = statistics.mean(times)
        result["models"][label] = {
            "checkpoint": str(path),
            "precision": str(dtype),
            "mean_step_s": mean,
            "median_step_s": statistics.median(times),
            "std_step_s": statistics.pstdev(times),
            "steps_per_s": 1.0 / mean,
            "ns_per_day": 86400.0 * 5.0 / 1.0e6 / mean,
            "samples": times,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
