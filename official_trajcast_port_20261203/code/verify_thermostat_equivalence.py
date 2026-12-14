"""Verify linear-momentum removal vs internal-velocity CSVR equivalence.

With zero initial COM momentum, (a) removing linear momentum after the
thermostat and (b) subtracting COM before the thermostat rescale and restoring
it after are mathematically equivalent.  This script runs both 20-step
trajectories with the same seed and compares positions/velocities.
"""

import sys
from pathlib import Path

import ase.io
import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402
from trajcast.model.forecast_tools._momentum import ZeroMomentum  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return DSRTForecastAdapter(model)


def make(protocol, device):
    return Forecast(protocol=protocol)


def main():
    device = torch.device("cuda")
    adapter = load(ROOT / "runs/dsrt_c_v2_water_B_50k/best.pt", device)
    atoms = ase.io.read(
        "/data2/wyd/research/foundation_mlip_adaptation/reference/"
        "trajcast_published_water/dataset/water/val.extxyz", index=0,
        format="extxyz")
    base = {
        "units": "real", "run": 20, "temperature": 300.0, "extra_dof": 6,
        "timestep": 5.0, "configuration": atoms,
        "model_type": "EfficientTrajCastModel", "model": adapter,
        "write": {"filename": "/tmp/verify_eq.xyz", "every": 100},
        "device": str(device), "seed": 42,
        "thermostat": {"Tdamp": 50.0},
    }

    # (a) official linear removal every step
    p1 = dict(base)
    p1["zero_momentum"] = {"every": 1, "linear": True, "angular": False}
    f1 = make(p1, device)
    frame1 = f1.start_graph
    with torch.no_grad():
        for step in range(1, 21):
            frame1 = f1._make_timestep(frame1, step)

    # (b) internal-velocity thermostat, no momentum module
    p2 = dict(base)
    f2 = make(p2, device)
    frame2 = f2.start_graph
    masses = frame2.atomic_masses.reshape(-1)
    original_forward = f2.thermo.forward

    def internal_forward(data, step):
        vel = data.velocities
        com = (masses[:, None] * vel).sum(0) / masses.sum()
        data.velocities = vel - com
        data = original_forward(data, step)
        data.velocities = data.velocities + com
        return data

    f2.thermo.forward = internal_forward
    with torch.no_grad():
        for step in range(1, 21):
            frame2 = f2._make_timestep(frame2, step)

    dp = float((frame1.pos - frame2.pos).abs().max())
    dv = float((frame1.velocities - frame2.velocities).abs().max())
    print({"max_position_diff_A": dp, "max_velocity_diff_A_per_fs": dv})


if __name__ == "__main__":
    main()
