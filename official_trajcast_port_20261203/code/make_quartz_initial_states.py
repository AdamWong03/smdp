"""Generate one Gaussian-init Quartz state per VAL frame for matched Round-7 runs."""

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

ROOT = Path(__file__).resolve().parent.parent


def load(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return DSRTForecastAdapter(model)


def main():
    device = torch.device("cuda")
    adapter = load(ROOT / "runs/dsrt_c_v2_quartz_B_50k/best.pt", device)
    outdir = ROOT / "results/round7_quartz_init"
    outdir.mkdir(parents=True, exist_ok=True)
    val = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
               "trajcast_published_quartz/dataset/quartz/val.extxyz")
    for frame in (0, 150, 300, 450, 600, 750, 900, 1050):
        atoms = ase.io.read(str(val), index=frame, format="extxyz")
        protocol = {
            "units": "real", "run": 1, "temperature": 300.0,
            "extra_dof": 3, "timestep": 30.0, "configuration": atoms,
            "model_type": "EfficientTrajCastModel", "model": adapter,
            "write": {"filename": "/tmp/round7_init.xyz", "every": 100},
            "device": str(device), "seed": 42,
            "velocities": {"Temperature": 300.0, "linear": True,
                           "angular": True, "distribution": "gaussian"},
        }
        forecaster = Forecast(protocol=protocol)
        graph = forecaster.start_graph
        out = atoms.copy()
        out.set_velocities(graph.velocities.detach().cpu().numpy())
        for key in ("momenta", "forces", "displacements", "update_velocities"):
            out.arrays.pop(key, None)
        out.info = {}
        path = outdir / f"val{frame}_seed42.extxyz"
        ase.io.write(str(path), out, format="extxyz")
        print(path, float(graph.velocities.norm()))


if __name__ == "__main__":
    main()
